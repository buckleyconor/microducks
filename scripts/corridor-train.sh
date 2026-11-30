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

# A policy is trained behind the sensor it was trained behind -- the same rule course-score.sh enforces at
# grading time, and the fine-tune needs it *more*, not less: it is 17 minutes of gradient spent teaching an
# observation. CURRENT is a forward-mount policy and the task's default is 'shipping', so a fine-tune that
# inherits the default moves the duck's eyes mid-run. Measured on the same lane and the same 600 iterations:
# shipping 50.0% crashes, forward 15.4% and best_x 1.49 -> 2.37 m. That is the observation, not the training.
# This block must sit above the forwarder's snapshot below, or the export it makes is forwarded by nobody.
HOUSE_LEDGER=/data/lab/policies/house/house.csv
if [ -n "${CKPT:-}" ] && [ "${CKPT:-none}" != none ]; then
  TRAINED_MOUNT=$(microk8s kubectl -n "$NS" exec deploy/station -- bash -lc \
    "grep -F '$CKPT' $HOUSE_LEDGER 2>/dev/null | tail -1 | cut -d, -f4" | tr -d '\r' | tail -1)
  if [ -n "$TRAINED_MOUNT" ] && [ -z "${CORRIDOR_MOUNT:-}" ]; then
    export CORRIDOR_MOUNT="$TRAINED_MOUNT"
    echo "  sensor mount: $TRAINED_MOUNT (from the house ledger -- the fine-tune keeps the ToF it was trained behind)"
  elif [ -n "$TRAINED_MOUNT" ] && [ "${CORRIDOR_MOUNT:-}" != "$TRAINED_MOUNT" ]; then
    echo "  [FAIL] CORRIDOR_MOUNT=$CORRIDOR_MOUNT but $CKPT was trained behind '$TRAINED_MOUNT'."
    echo "         Fine-tuning behind a different sensor teaches the policy an observation it never had."
    exit 1
  elif [ -z "$TRAINED_MOUNT" ] && [ "${CKPT#/data/lab/policies/house/}" != "$CKPT" ]; then
    echo "  [FAIL] $CKPT is in the house directory with no ledger row, so its training mount is unknown."
    echo "         Choose a ledgered one: make house"
    exit 1
  elif [ -n "$TRAINED_MOUNT" ]; then
    # Reached when the ledger answered *and* CORRIDOR_MOUNT already agreed with it. There was no such branch
    # before, so this case fell into the catch-all below and printed "no ledger row for this checkpoint" --
    # the message was printed on precisely the runs where the guard had worked, which makes the line useless
    # as evidence and reads like a warning on a healthy run.
    echo "  sensor mount: $CORRIDOR_MOUNT (matches the house ledger row for this checkpoint)"
  else
    echo "  sensor mount: ${CORRIDOR_MOUNT:-shipping (task default)} -- no ledger row for this checkpoint"
  fi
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
