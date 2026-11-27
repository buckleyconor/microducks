#!/usr/bin/env bash
# R4 — build the OFFLINE asset mirror that lets a station run with no internet at all.
#
# Why this exists (measured, not assumed): with egress denied, `isaaclab play` fails on
#   FileNotFoundError: Unable to find the file:
#     https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/
#     IsaacLab/Robots/PollenRobotics/MicroDuck/microduck_walk_backlash.usd
# i.e. the DUCK ITSELF is fetched from S3 at every run. Nothing about it is cached, so every
# "we staged the assets" claim was true only of the props, not the robot. Worse: when egress is
# blocked by packet DROP rather than DNS failure (how most venue wifi firewalls work), that fetch
# does not fail fast — the run sat for 15+ minutes in SYN_SENT and never started.
#
# The fix is upstream's own documented knob: `ISAACSIM_ASSET_ROOT` (isaaclab/utils/assets.py:192)
# replaces the asset root verbatim, so a local directory laid out like the Nucleus tree is used
# instead. This script builds that tree; the station manifest points the variable at it.
#
# Runs INSIDE the station, and must run ONLINE, once, on a machine with egress:
#   microk8s kubectl -n microduck-gym exec deploy/station -- bash /data/lab-scripts/fetch-mirror.sh
#
# Idempotent: existing files are re-verified, not re-downloaded, so re-running is a cheap audit.
# The list below is what THIS task set needs, discovered by breaking the run offline and reading
# what it asked for — not guessed. Add to FILES as tasks are added, then re-run offline-check.
set -euo pipefail

MIRROR="${MIRROR:-/data/lab/asset-mirror}"
BASE="${ASSET_BASE:-https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2}"
WALKER_CACHE="${WALKER_CACHE:-/workspace/isaaclab/.pretrained_checkpoints}"

# Paths are relative to the asset root and must match the remote tree exactly.
# Single files first — the velocity task's whole need, discovered by breaking it offline.
FILES=(
  "Isaac/IsaacLab/Robots/PollenRobotics/MicroDuck/microduck_walk.usd"
  "Isaac/IsaacLab/Robots/PollenRobotics/MicroDuck/microduck_walk_backlash.usd"
  "Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/IsaacContrib-Velocity-Rough-MicroDuck_backlash_newtonmjwarp_none_rsl_rl.pt"
)

# Everything the OBSTACLE task needs on top of that, by explicit name. Discovered by putting that
# task on the mirror and reading what it asked for:
#   Isaac/IsaacLab/Environments/Grid/default_ground_plane_checker_v1/default_ground_plane.usda
#   Isaac/Environments/Simple_Warehouse/Props/S_TrafficCone.usd   (its own cone, cfg line 151)
# The ground plane is a USD that references two sibling textures, so those are mirrored too -- USD
# that cannot find its siblings is precisely the "partial mirror" failure that breaks runs even when
# egress exists. Enumerated by hand because this public bucket will not list: a prefix URL answers
# 404 NoSuchKey rather than a key list, so `?list-type=2&prefix=` is not available here.
FILES+=(
  "Isaac/IsaacLab/Environments/Grid/default_ground_plane_checker_v1/default_ground_plane.usda"
  "Isaac/IsaacLab/Environments/Grid/default_ground_plane_checker_v1/Materials/Textures/default_ground_plane_albedo.png"
  "Isaac/IsaacLab/Environments/Grid/default_ground_plane_checker_v1/Materials/Textures/default_ground_plane_roughness.png"
  "Isaac/Environments/Simple_Warehouse/Props/S_TrafficCone.usd"
  "Isaac/IsaacLab/Robots/PollenRobotics/MicroDuck/microduck_allcollisions_backlash.usd"
  "Isaac/IsaacLab/Robots/PollenRobotics/MicroDuck/microduck_allcollisions.usd"
)

echo "== asset mirror: $MIRROR"
echo "== source     : $BASE"
mkdir -p "$MIRROR"

list_prefix() {   # $1 = prefix relative to the asset root -> one root-relative object per line
  python3 - "$BASE" "$1" <<'PY'
import re, sys, urllib.parse, urllib.request
base, rel = sys.argv[1], sys.argv[2].strip("/")
out = []
if not (rel.endswith(".usd") or rel.endswith(".usda")):        # a directory prefix
    prefix = urllib.parse.urljoin(base + "/", rel + "/")
    url = prefix + "?list-type=2&max-keys=200"
    xml = urllib.request.urlopen(url, timeout=60).read().decode()
    for key in re.findall(r"<Key>([^<]+)</Key>", xml):
        key = urllib.parse.unquote(key)
        if key.endswith("/"):
            continue
        out.append(key.split("Assets/Isaac/6.2/")[-1])
else:                                                          # a single named object
    out.append(rel)
print("\n".join(out))
PY
}

MISSING=0
for rel in "${FILES[@]}"; do
  dst="$MIRROR/$rel"
  mkdir -p "$(dirname "$dst")"
  if [ -s "$dst" ]; then
    printf '  [ok ] existing %s (%s)\n' "$rel" "$(du -h "$dst" | cut -f1)"
    continue
  fi
  # The walker checkpoint is almost always already on this volume from P1's play, so prefer the
  # local copy: it keeps the mirror buildable on a machine with restricted egress, and it is the
  # same bytes the task would have downloaded.
  local_hit="$(find "$WALKER_CACHE" -type f -name "$(basename "$rel")" 2>/dev/null | head -1)"
  if [ -n "$local_hit" ]; then
    cp "$local_hit" "$dst" && printf '  [ok ] copied   %s (%s, from the local cache)\n' "$rel" "$(du -h "$dst" | cut -f1)"
    continue
  fi
  if curl -sfL --max-time 300 -o "$dst" "$BASE/$rel"; then
    printf '  [ok ] fetched  %s (%s)\n' "$rel" "$(du -h "$dst" | cut -f1)"
  else
    rm -f "$dst"
    printf '  [FAIL] could not fetch %s\n' "$rel"
    MISSING=$((MISSING+1))
  fi
done

# A zero-byte file is the worst outcome: the resolver finds "the file", loads nothing, and fails
# somewhere much more confusing than "asset missing".
echo
echo "== verifying"
for rel in "${FILES[@]}"; do
  f="$MIRROR/$rel"
  if [ ! -s "$f" ]; then echo "  [FAIL] missing or empty: $rel"; MISSING=$((MISSING+1)); continue; fi
  case "$rel" in
    *.usd) head -c 4 "$f" | grep -q "PXR\|USD" || echo "  [warn] $rel does not look like USD (check it)";;
    *.pt)  python3 -c "import zipfile,sys; sys.exit(0 if zipfile.is_zipfile('$f') else 1)" \
             || { echo "  [FAIL] $rel is not a readable torch archive"; MISSING=$((MISSING+1)); continue; };;
  esac
  echo "  [ok ] $(du -h "$f" | cut -f1)  $rel"
done

# Audit trail: a future "why is this duck different" question is answered by checksums, not memory.
( cd "$MIRROR" && find . -type f -print0 | sort -z | xargs -0 sha256sum ) > "$MIRROR/MANIFEST.sha256"
echo
echo "== mirror size: $(du -sh "$MIRROR" | cut -f1)   manifest: $MIRROR/MANIFEST.sha256"

if [ "$MISSING" -gt 0 ]; then
  echo
  echo "INCOMPLETE (${MISSING} problem(s)). Do not point ISAACSIM_ASSET_ROOT at this mirror:"
  echo "a partial mirror breaks runs even when egress exists, which is worse than no mirror."
  exit 1
fi
echo
echo "Complete. The station manifest already sets ISAACSIM_ASSET_ROOT=$MIRROR;"
echo "prove it with:  ./scripts/offline-check.sh"
