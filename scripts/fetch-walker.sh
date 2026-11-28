#!/usr/bin/env bash
# P1 — fetch + smoke-test the pretrained MicroDuck WALKER policy (guide §Step 9).
# Runs INSIDE the station container.
#
# Upstream fetches the walker as a side effect of a `play` with `--checkpoint pretrained`;
# that also proves the checkpoint loads against the task's actor/critic shapes
# (61-input actor, 76-input critic, [512,256,128] MLP — guide §3) before anyone tries to
# warm-start from it. This is the offline-readiness gate for risk R4: after this runs, the
# walker and the MicroDuck robot USD are both on the persistent volume.
set -euo pipefail

TASK="${TASK:-IsaacContrib-Velocity-Rough-MicroDuck}"
PRESET="${PRESET:-backlash}"
OUT="${VIDEO_DIR:-/data/lab/videos}"
mkdir -p "$OUT"

cd /workspace/isaaclab

echo "== play with --checkpoint pretrained (downloads walker, loads it, simulates)"
# Marker for "produced by THIS run" -- the recorder writes next to the checkpoint, not into
# $OUT (VideoRecorderCfg.output_dir defaults to the checkpoint's directory and the play CLI
# exposes no flag for it), so a directory-scoped search would miss every video we ship.
MARKER=/tmp/.play-marker; touch "$MARKER"
# NB: `set +e` alone does NOT unset pipefail, so rc below is python's, not tail's.
set +e
uv run --project /workspace/isaaclab --no-sync isaaclab play \
  --task "$TASK" \
  --rl_library rsl_rl \
  --checkpoint pretrained \
  --num_envs 1 \
  --visualizer none \
  --video newton_gl \
  --video_length 60 \
  "presets=${PRESET}" 2>&1 | tail -40
rc=$?
set -e

echo
echo "== artifacts landed where? =="
echo "-- collected videos (in $OUT) --"
# Roots to search for mp4s. /workspace/isaaclab is the default, but the recorder writes next to the
# CHECKPOINT, and with ISAACSIM_ASSET_ROOT pointing at the offline mirror the checkpoint lives under
# the mirror — so searching only the repo tree silently misses every offline run's video, and this
# script would then report a successful play as "recorded nothing".
SEARCH_ROOTS=(/workspace/isaaclab "${ISAACSIM_ASSET_ROOT:-/data/lab/asset-mirror}")
mapfile -t NEW_VIDEOS < <(
  for r in "${SEARCH_ROOTS[@]}"; do
    [ -d "$r" ] && find "$r" -name '*.mp4' -newer "$MARKER" -printf '%T@ %p\n' 2>/dev/null
  done | sort -rn | awk '{print $2}')
for v in "${NEW_VIDEOS[@]}"; do
  dest="$OUT/${TASK}_${PRESET}_$(basename "$v")"
  cp -f "$v" "$dest" && echo "  $(du -h "$dest" | cut -f1)  $dest  (from $v)"
done
[ "${#NEW_VIDEOS[@]}" -gt 0 ] || echo "  none -- this run produced no mp4"
echo "-- cached pretrained checkpoints --"
# No -maxdepth: the S3-derived cache path is deeper than any fixed depth we'd guess, and a
# shallow limit made a successful walker fetch look like an empty cache.
find /workspace/isaaclab/.pretrained_checkpoints "${ISAACSIM_ASSET_ROOT:-/data/lab/asset-mirror}" -type f \
  \( -name '*.pt' -o -name '*.onnx' -o -name '*.json' \) -printf '%10s  %p\n' 2>/dev/null | tail -10 || \
  echo "  (no .pretrained_checkpoints tree yet)"
echo "-- exported ONNX (deployable form) --"
find /workspace/isaaclab -path '*exported*' -name '*.onnx' -printf '%10s  %p\n' 2>/dev/null | head -5 || true
echo "-- warm-start cache footprint (offline readiness) --"
du -sh /root/.cache/ov /workspace/isaaclab/.pretrained_checkpoints 2>/dev/null | sed 's/^/  /' || true

echo
echo "play rc=${rc}  (rc!=0 means the smoke run failed — video/artifact list above tells you how far it got)"
[ "$rc" -eq 0 ] || exit "$rc"

# P1's exit criterion is "an mp4 exists", not "python exited 0" -- a play that loads the
# walker and then fails in the recorder used to report success here.
if [ "${#NEW_VIDEOS[@]}" -eq 0 ]; then
  echo "FAIL: play succeeded but recorded nothing -- no mp4 newer than the run marker"
  exit 1
fi
echo "OK: walker loaded, ${#NEW_VIDEOS[@]} clip(s) recorded into $OUT"
