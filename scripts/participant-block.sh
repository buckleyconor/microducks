#!/usr/bin/env bash
# A participant's block, in one command: fine-tune the preloaded duck with the recipe that is measured to
# work, then score what comes out.
#
#   ./scripts/participant-block.sh                 # 240 iterations (~16.4 min of gradient) on the default lane
#   COURSE=/data/lab/courses/jane.json ./scripts/participant-block.sh 200
#
# Why this exists as a script rather than a line on a card: every way we found to type this recipe slightly
# wrong produced a measured 0.0% arrival rate. Training at the default crawl band (no `CORRIDOR_DEST_SPEED`)
# collapses the policy to a duck that never leaves the launch pocket; omitting `CKPT` silently trains from
# scratch, which at this budget is not a bad duck but no duck (best_x -0.1 m to -0.3 m, 0 arrivals); leaving
# `CORRIDOR_COURSE_MIX` unset puts every reset on the participant's own lane and buys the freeze basin. The
# recipe is the result, so it is pinned here rather than recited.
#
# The two house policies have different jobs and this script is where that shows. The *grader* (`CURRENT`) is
# the fixed instrument every course is scored against and must never change mid-event. The *preload*
# (`WARM_START`) is the duck a participant fine-tunes from: it is deliberately one block behind the grader so
# there is a measured ~20-point gain left for them to earn (54.6% -> 73-78% at crawl). Warm-starting from
# `CURRENT` would start them at 78% with nowhere obvious to go, so the fallback below is a warning, not a
# silent substitute.
#
# This script has no code path to freeze-house.sh. Grading policy changes hands between blocks, by an
# operator, deliberately.
set -uo pipefail

NS="${NS:-microduck-gym}"
K="microk8s kubectl -n $NS"
HERE="$(cd "$(dirname "$0")" && pwd)"
HOUSE_DIR=/data/lab/policies/house
ITERS="${1:-240}"
COURSE="${COURSE:-/data/lab/courses/participant-demo.json}"
SEED="${SEED:-42}"
PROFILE="${PROFILE:-station-gui}"
# 128, not 32. The scored rollout is capped by wall time (the pod runs `timeout 330`), not by env count, so
# 128 envs costs the same 5.5 minutes and closes ~970 episodes instead of ~370. At 32 envs one arrival is
# 0.3% of the sample and a checkpoint that looked like a winner came third of four at 1,341 episodes -- the
# participant's own card deserves better than that.
ENVS_SCORE="${ENVS_SCORE:-128}"

read_pod() { $K exec deploy/station -- cat "$1" 2>/dev/null | tr -d '\r' | tail -1; }

WARM=$(read_pod "$HOUSE_DIR/WARM_START")
GRADER=$(read_pod "$HOUSE_DIR/CURRENT")
if [ -z "$WARM" ]; then
  echo "  no WARM_START file in $HOUSE_DIR -- refusing to guess which duck a participant should start from."
  echo "  The grader ($GRADER) is not it: a block warm-started from the grader has no measured gain left to"
  echo "  demonstrate. Set the preload:"
  echo "    $K exec deploy/station -- bash -c 'echo <frozen path> > $HOUSE_DIR/WARM_START'"
  exit 2
fi
if [ "$WARM" = "$GRADER" ]; then
  echo "  [FAIL] WARM_START and CURRENT are the same policy ($WARM)."
  echo "         Participants would start at the grader's own score and the block could not improve on it."
  echo "         Point WARM_START at the previous freeze (see house.csv) and try again."
  exit 2
fi
# The path lives in the pod, not on this filesystem -- a local `[ -s ]` against it is false even when the
# frozen weights are sitting happily in the station, which is the kind of failure that reads as a broken freeze.
$K exec deploy/station -- bash -lc "test -s '$WARM'" || { echo "  preload is missing or empty in the station: $WARM"; exit 2; }
$K exec deploy/station -- bash -lc "grep -qF '$WARM,' $HOUSE_DIR/house.csv" || {
  echo "  [FAIL] $WARM has no ledger row, so the ToF mount it was trained behind is unknown."
  echo "         Fine-tuning behind a sensor the policy never had teaches it an observation it does not have."
  exit 2
}
MOUNT=$($K exec deploy/station -- bash -lc "grep -F '$WARM,' $HOUSE_DIR/house.csv | tail -1 | cut -d, -f4" | tr -d '\r' | tail -1)

# One duck per station. 2,048 envs of training alongside someone else's run is both slower and a lie: the
# score measured under contention is not the score, and peak-VRAM numbers taken this way have already been
# misattributed once (notes/STATE.md, the 61.9 GiB that was two apps, not one).
BUSY=$($K exec deploy/station -- bash -lc "nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l" | tr -d '\r')
if [ "${BUSY:-0}" -gt 0 ]; then
  echo "  [FAIL] the GPU already has $BUSY compute process(es). Wait for the current run to finish:"
  $K exec deploy/station -- bash -lc "nvidia-smi --query-compute-apps=pid,used_memory --format=csv 2>/dev/null" 2>&1 | grep -v Defaulted | sed 's/^/         /'
  exit 2
fi

echo "  participant block"
echo "    preload (warm start): $WARM  [mount $MOUNT, from the ledger]"
echo "    grader  (unchanged):  $GRADER"
echo "    course:               $COURSE"
echo "    training:             $PROFILE x 2048 envs x $ITERS iters, seed $SEED"
echo "    recipe:               DEST_SPEED=0.40 (lateral authority) | course_mix=0.25 (25% pool) |"
echo "                          progress=0 arrival=100 new_ground=40 waypoints=25 life=-0.02 risk=-4 fail=-30 |"
echo "                          entropy=0.01 lr=1e-4 kl=0.02"
echo "    expectation:          starts at 54.6% arrives; five measured blocks at this recipe landed anywhere in"
echo "                          58.0-78.2% (typical ~70%) with crashes between 7% and 24%. It improves, but the"
echo "                          spread is ~20 points and one block improved by only 3.4 +-4.4 -- promise a range,"
echo "                          never a number. Crawl only: commanded at 0.40 every one of these regress."
echo

$K exec deploy/station -- bash -lc "touch /tmp/participant-block-marker"   # marks "checkpoints from THIS block"

env SEED="$SEED" CKPT="$WARM" CORRIDOR_MOUNT="$MOUNT" CORRIDOR_DEST_SPEED=0.40 \
  CORRIDOR_COURSE_FILE="$COURSE" CORRIDOR_COURSE_MIX=0.25 \
  CORRIDOR_REW_PROGRESS=0 CORRIDOR_REW_ARRIVAL=100 CORRIDOR_REW_NEWGROUND=40 CORRIDOR_REW_WAYPOINT=25 \
  CORRIDOR_REW_LIFE=-0.02 CORRIDOR_REW_RISK=-4 CORRIDOR_REW_FAIL=-30 \
  CORRIDOR_PPO_ENTROPY=0.01 CORRIDOR_PPO_LR=1e-4 CORRIDOR_PPO_KL=0.02 \
  "$HERE/corridor-train.sh" "$PROFILE" "$ITERS" || { echo "  training failed -- nothing was scored."; exit 1; }

RROOT=/workspace/isaaclab/logs/rsl_rl/microduck_obstacle_avoidance_tof_flat_backlash
# Found by "written after the marker", not "newest model file anywhere": the latter picks the right file while
# nothing else runs and somebody else's duck the moment a neighbouring save lands mid-block.
CKPT=$(microk8s kubectl -n "$NS" exec deploy/station -- bash -lc "find $RROOT -name 'model_*.pt' -newer /tmp/participant-block-marker 2>/dev/null | sort | tail -1" | tr -d '\r')

[ -n "$CKPT" ] || { echo "  no checkpoint found after training -- nothing was scored."; exit 1; }
echo
echo "  your duck: $CKPT"
env CORRIDOR_MOUNT="$MOUNT" "$HERE/course-score.sh" participant "$COURSE" --ckpt "$CKPT" \
  --envs "$ENVS_SCORE" --secs 180 --seed 7 --block "participant-block-$(date -u +%H%M%S)"

cat <<'NOTE'

  That card is YOUR DUCK on your course. The station's official course score is taken against the frozen
  grader, not your duck -- same command without --ckpt (or `make course-score`). Keep both: yours says how
  far you taught it, the grader's is what ranks your course against everyone else's.
  Neither number is comparable to a card printed under a different grader; house.csv says which was current.
NOTE
