#!/usr/bin/env bash
# Reproduce the station's path anchors on the GB10, so nothing has to be re-pathed by hand.
#
#   sudo ./scripts/gb10-bootstrap-paths.sh                  # from the repo checkout
#   sudo BUNDLE=~/microduck-bundle ISAACLAB_TREE=~/projects/IsaacLab-802b8d5 ./scripts/gb10-bootstrap-paths.sh
#
# Why this exists rather than a copy-paste block in the guide: the pointers in the bundle are absolute
# (`/data/lab/policies/house/<ts>_model_N.pt`) and every consumer -- house-current.sh, the ledger lookup in
# course-score.sh and corridor-train.sh, freeze-house.sh -- reads `/data/lab/policies/house/house.csv`.
# Editing the pointers to match a new location is the one change nobody can verify later, so the prefix is
# reproduced instead. Needs root only to create /data and /workspace; nothing here runs a GPU.
#
# It is idempotent: re-running repairs a broken link and never overwrites a course card or a results row.
set -euo pipefail

[ "$(id -u)" = 0 ] || { echo "run as root: sudo $0" >&2; exit 2; }

# sudo resets HOME, so the operator's paths come from the account that invoked it.
SUDO_USER="${SUDO_USER:-}"
[ -n "$SUDO_USER" ] || { echo "SUDO_USER unset -- run this with sudo, not as a root shell" >&2; exit 2; }
USER_HOME="$(getent passwd "$SUDO_USER" | cut -d: -f6)"
OWNER_UID="$(id -u "$SUDO_USER")"
OWNER_GID="$(id -g "$SUDO_USER")"
OWNER="$OWNER_UID:$OWNER_GID"

REPO="${REPO:-$USER_HOME/projects/microducks}"
BUNDLE="${BUNDLE:-$USER_HOME/microduck-bundle}"
ISAACLAB_TREE="${ISAACLAB_TREE:-$USER_HOME/projects/IsaacLab-802b8d5}"
LAB=/data/lab

echo "== inputs"
printf '  %-14s %s\n' repo "$REPO" bundle "$BUNDLE" isaaclab "$ISAACLAB_TREE"
for d in "$REPO/scripts" "$BUNDLE/policies" "$BUNDLE/courses" "$ISAACLAB_TREE/source/isaaclab"; do
  [ -e "$d" ] || { echo "  [FAIL] missing $d -- set REPO/BUNDLE/ISAACLAB_TREE" >&2; exit 1; }
done

echo "== /data prefix (root:root, then handed to $SUDO_USER)"
install -d -m 0755 /data
install -d -o "$OWNER_UID" -g "$OWNER_GID" -m 0775 "$LAB" "$LAB/courses" "$LAB/results" "$LAB/logs" "$LAB/videos"

# The bundle flattens `house/`: its tarball carries the *contents* of /data/lab/policies/house, not the
# directory. So `house` is the symlink, not `policies` -- linking the other way round leaves
# /data/lab/policies/house/CURRENT missing, house-current.sh prints nothing, and every later command grades
# with "newest checkpoint" while looking healthy. Handle both layouts in case the exporter is fixed.
# A previous hand-run of the guide's recipe may have left /data/lab/policies as a symlink to the flat
# bundle; that is the layout this script exists to correct, so replace it rather than build inside it.
if [ -L "$LAB/policies" ]; then
  echo "  repairing: $LAB/policies is a symlink ($(readlink "$LAB/policies")) -- replacing with a directory"
  rm -f "$LAB/policies"
fi

if [ -d "$BUNDLE/policies/house" ]; then
  echo "  layout: nested (policies/house/) -- linking policies"
  install -d -o "$OWNER_UID" -g "$OWNER_GID" -m 0775 "$LAB/policies"
  ln -sfn "$BUNDLE/policies/house" "$LAB/policies/house"
else
  echo "  layout: flattened (policies/*.pt) -- linking policies/house -> bundle policies"
  install -d -o "$OWNER_UID" -g "$OWNER_GID" -m 0775 "$LAB/policies"
  ln -sfn "$BUNDLE/policies" "$LAB/policies/house"
fi
chown -h "$OWNER" "$LAB/policies/house"

# Course cards are copied, not linked: `corridor-eval.sh` and the authoring path write new lanes into
# /data/lab/courses, and a lane authored on the GB10 must not land back inside the read-only bundle.
cp -n "$BUNDLE/courses"/*.json "$LAB/courses/" 2>/dev/null || true
chown "$OWNER" "$LAB/courses"/*.json 2>/dev/null || true

# results.csv is a *file*; /data/lab/results/ is a directory nothing reads (kept for the log paths that
# assume it exists).
[ -f "$BUNDLE/results/results.csv" ] && cp -n "$BUNDLE/results/results.csv" "$LAB/results.csv" 2>/dev/null || true
[ -f "$LAB/results.csv" ] && chown "$OWNER" "$LAB/results.csv"

echo "== /workspace anchor (Appendix A's second path)"
install -d -m 0755 /workspace
ln -sfn "$ISAACLAB_TREE" /workspace/isaaclab

echo "== the two in-pod mount points, as symlinks (guide §3, §4(A))"
ln -sfn "$REPO/scripts" /data/lab-scripts     # train-warm.sh, corridor-eval.sh, gui-play.py
# Tasks come from the git checkout when it exists: that is the copy under review and the one that will be
# patched (the mount override landed there on 2026-12-01, and a bundle copy silently ran instead of it once
# already). The bundle's copy is byte-identical apart from that patch, so this only decides which edits take.
if [ -f "$REPO/tasks/sitecustomize.py" ]; then
  ln -sfn "$REPO/tasks" /data/lab-tasks
else
  ln -sfn "$BUNDLE/tasks" /data/lab-tasks
fi

echo "== verify"
fail=0
for ptr in CURRENT WARM_START; do
  p="$(cat "$LAB/policies/house/$ptr" 2>/dev/null | tr -d '\r')"
  if [ -z "$p" ]; then
    echo "  [FAIL] $ptr is empty or unreadable at $LAB/policies/house/$ptr" >&2; fail=1
  elif [ ! -f "$p" ]; then
    echo "  [FAIL] $ptr points at $p, which does not exist" >&2; fail=1
  else
    printf '  OK   %-11s -> %s\n' "$ptr" "$p"
  fi
done
[ -f "$LAB/policies/house/house.csv" ] && printf '  OK   %-11s %s rows\n' ledger "$(( $(wc -l < "$LAB/policies/house/house.csv") - 1 ))"
printf '  OK   %-11s %s\n' courses "$(ls "$LAB/courses"/*.json 2>/dev/null | wc -l) lane files in $LAB/courses"
printf '  OK   %-11s %s\n' isaaclab "$(readlink -f /workspace/isaaclab)"
printf '  OK   %-11s %s\n' lab-tasks "$(readlink -f /data/lab-tasks)"
printf '  OK   %-11s %s\n' lab-scripts "$(readlink -f /data/lab-scripts)"
# The bundle's own copy of the guide/scripts is the pre-52b9971 export; say so rather than let someone
# follow the wrong §2 recipe from it.
if grep -q 'Unpack so the pointers resolve' "$BUNDLE/microduck_gb10_deployment_guide.md" 2>/dev/null; then
  echo "  note: bundle guide carries the unpack recipe (52b9971 or later)"
else
  echo "  note: bundle guide predates 52b9971 -- follow the GitHub master guide, take artifacts from the bundle"
fi

[ "$fail" = 0 ] || { echo "bootstrap incomplete" >&2; exit 1; }
echo "paths are in place."
echo "next, as $SUDO_USER:  PYTHONPATH=/data/lab-tasks ./scripts/house-current.sh"
echo "then the 1-env walk (guide §6.1): CKPT=\"$(cat $LAB/policies/house/CURRENT)\" CORRIDOR_MOUNT=forward"
