#!/usr/bin/env bash
# Train the corridor policy.   ./scripts/corridor-train.sh [profile] [iterations]
#
# Two things here that a normal run does not need:
#   PYTHONPATH=/data/lab-tasks  -- makes tasks/sitecustomize.py visible, which is what registers
#                                  the task id, so the upstream tree stays untouched.
#   CORRIDOR_FIXED / CORRIDOR_SEED -- replay one exact course instead of re-rolling per reset.
#     A scored run wants FIXED=1: two checkpoints graded on literally the same lane, or the
#     comparison is between courses rather than between policies.
#
# Everything else -- monitor dir, calibration row, checkpoint precedence, VRAM peak -- is
# train-warm.sh, which already knows how to find the walker and how not to lie about startup time.
#
#   ./scripts/corridor-train.sh station-gui 200                      # tune
#   CORRIDOR_FIXED=1 CORRIDOR_SEED=7 ./scripts/corridor-train.sh station-full 150   # score
set -euo pipefail

NS=microduck-gym
# shellcheck source=lib-corridor-env.sh
. "$(dirname "$0")/lib-corridor-env.sh"
PROFILE="${1:-station-gui}"
ITERS="${2:-100}"

# A 45-minute run against a stale copy of the task is 45 minutes spent training physics that no
# longer exists, and nothing about it looks wrong while it happens.
if ! SYNC=$("$(dirname "$0")/task-sync-check.sh" 2>&1); then
  printf '%s\n' "$SYNC" | sed 's/^/  /'
  echo "  refusing to train against a pod whose tasks/ differ from the repo"
  exit 1
fi

# Every CORRIDOR_* the caller exported rides along — see lib-corridor-env.sh for why this is not a
# hand-picked list. The two variables the old list dropped were CORRIDOR_POOL_SLACK in training and
# CORRIDOR_DEST_SPEED in eval, and neither failure announced itself.
export CORRIDOR_FIXED="${CORRIDOR_FIXED:-0}" CORRIDOR_SEED="${CORRIDOR_SEED:-0}"
FWD=()
while IFS= read -r -d '' kv; do FWD+=("$kv"); done < <(corridor_forward_args)

microk8s kubectl -n "$NS" exec deploy/station -- env \
  PROFILE="$PROFILE" ITERS="$ITERS" \
  CKPT="${CKPT:-none}" \
  "${FWD[@]}" \
  bash -lc '
    cd /workspace/isaaclab
    PYTHONPATH=/data/lab-tasks \
    TASK=IsaacContrib-Corridor-MicroDuck \
    CKPT="$CKPT" \
    bash /data/lab-scripts/train-warm.sh "$PROFILE" "$ITERS"
  '
