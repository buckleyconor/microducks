#!/usr/bin/env bash
# Score a checkpoint on one fixed lane: arrivals, crashes, median time.
#
#   ./scripts/corridor-eval.sh [checkpoint] [envs] [seconds] [seed]
#
# COURSE=/data/lab/courses/my.json ./scripts/corridor-eval.sh auto 4 120   # score an authored lane
#
# With COURSE set, every env replays the participant's saved course instead of the seed-derived one,
# which is how "can my course be run, and how fast was the duck through it" gets answered honestly.
# Without it, the course is a pure function of SEED, so two checkpoints are graded on the same lane.
#
# Why this exists: every judgement so far has been inferred from reward terms, and the 250-iteration
# run proved that inference can be wrong in a flattering direction -- "reward 24" with an arrival term
# of 0.09 was a duck that walked forward and gave up. This prints the three numbers the event actually
# needs, on the course the participant will see.
#
# It runs `play`, not `train`, with CORRIDOR_FIXED=1 so every env replays a course derived from the
# seed rather than drawing a new one. Two checkpoints scored with the same seed are scored on the same
# lane; that is the whole point of the fixed mode.
#
# Timing note: run this on a quiet GPU. A play session alongside a 2,048-env training run does not
# fail, it just makes both slower, and a median finish time measured under contention is not the
# number you quote on stage.
set -uo pipefail

NS=microduck-gym
# shellcheck source=lib-corridor-env.sh
. "$(dirname "$0")/lib-corridor-env.sh"
CKPT="${1:-}"
ENVS="${2:-32}"
SECONDS_RUN="${3:-180}"
SEED="${4:-7}"
COURSE="${COURSE:-}"

# Train or evaluate against the bytes in this repo, not whatever the mount last held.
if ! SYNC=$("$(dirname "$0")/task-sync-check.sh" 2>&1); then
  printf '%s\n' "$SYNC" | sed 's/^/  /'
  echo "  refusing to score against a pod whose tasks/ differ from the repo"
  exit 1
fi

if [ -z "$CKPT" ]; then
  echo "usage: $0 <checkpoint.pt | auto> [envs] [seconds] [seed]"
  echo "       'auto' picks the newest model_*.pt under the rsl_rl root"
  exit 2
fi

K() { microk8s kubectl "$@"; }   # NOT `K=microk8s kubectl` -- that runs kubectl with K in its env
LOG=/data/lab/logs/corridor-eval.log

if [ "$CKPT" = "auto" ]; then
  CKPT=$(K -n "$NS" exec deploy/station -- bash -lc \
    'ls -1t /workspace/isaaclab/logs/rsl_rl/*/*/model_*.pt | head -1' 2>/dev/null | tail -1 | tr -d '\r')
  echo "== auto checkpoint: ${CKPT:-none found}"
  [ -n "$CKPT" ] || { echo "no checkpoints found"; exit 2; }
fi

# Refuse rather than produce a quiet zero. Scoring alongside a 2,048-env training run does not fail loudly:
# the play session gets starved, closes no episodes at all, and the wrapper used to report "no [corridor]
# lines -- either no episode closed in Ns or the run died", which reads like a broken eval and is really a
# busy GPU. One measurement made that way looked like a policy that never finishes an episode.
BUSY=$(K -n "$NS" exec deploy/station -- bash -lc 'pgrep -f "isaaclab tr[a]in" | wc -l' 2>/dev/null | tail -1)
if [ "${BUSY:-0}" -gt 0 ]; then
  echo "  refusing: a training run is live on the station (match count $BUSY)."
  echo "  An 8-env play session cannot finish a single episode against a 2,048-env run, and the"
  echo "  resulting 'no episodes closed' looks like a policy failure rather than a busy GPU."
  echo "  Wait for the run, or pass FORCE=1 if you accept a meaningless score."
  [ "${FORCE:-0}" = "1" ] || exit 1
fi

echo "== scoring $CKPT"
echo "   envs=$ENVS  seconds=$SECONDS_RUN  seed=$SEED  course=${COURSE:-seed-derived}  (fixed, play not train)"

FWD=$(corridor_forward_exports)

# NB: no positional arguments through `bash -lc` here -- with `bash -lc 'cmd' x`, x becomes $0, not
# $1, and an interpolated-empty checkpoint is a confusing way to spend a debug session. The path is a
# local path we control, so interpolating it is fine.
K -n "$NS" exec deploy/station -- bash -lc "
  cd /workspace/isaaclab
  export PYTHONPATH=/data/lab-tasks CORRIDOR_FIXED=1 CORRIDOR_SEED=$SEED
  # Forensics on for scoring, off for training: the same blocks cost ~50% more per iteration at
  # 2,048 envs, which is the difference between a 16-minute run and a 25-minute one, and 25 does
  # not fit the agenda. A scored rollout has no agenda, and it is where the diagnosis is wanted.
  export CORRIDOR_FORENSICS=1
  $FWD
  ${COURSE:+export CORRIDOR_COURSE_FILE=$COURSE}
  timeout $((SECONDS_RUN + 150)) uv run --project /workspace/isaaclab --no-sync isaaclab play \\
    --task IsaacContrib-Corridor-MicroDuck --rl_library rsl_rl \\
    --checkpoint '$CKPT' --num_envs $ENVS --visualizer none > $LOG 2>&1
  echo rc=\$?   # 124 is expected: play has no natural end, so the timeout is what stops it
"

echo
echo "== result"
LAST=$(K -n "$NS" exec deploy/station -- bash -lc "grep -a '\[corridor\]' $LOG | tail -1" 2>/dev/null | tail -1)
if [ -n "$LAST" ]; then
  echo "  $LAST"
else
  echo "  no [corridor] lines -- either no episode closed in ${SECONDS_RUN}s or the run died. Tail:"
  K -n "$NS" exec deploy/station -- bash -lc "tail -6 $LOG" 2>/dev/null | sed 's/^/    /'
  exit 1
fi

# Physics integrity first: a dropped MJWarp contact is a dropped collision, and both the wall penalty
# and the collision termination read contacts. A scored run with any of these warnings is not a score.
WARN=$(K -n "$NS" exec deploy/station -- bash -lc "grep -ac 'exceeded MJWarp limit' $LOG" 2>/dev/null | tail -1)
if [ "${WARN:-0}" = "0" ]; then
  echo "  [PASS] no dropped Newton contacts (nconmax is adequate for this scene)"
else
  echo "  [FAIL] $WARN dropped-contact warnings -- the sim discarded collisions. Raise"
  echo "         sim.physics.solver_cfg.nconmax in corridor_env.py and re-score; numbers below"
  echo "         describe a different physics scene than the one being shipped."
fi

# The diagnostic blocks are gated by CORRIDOR_FORENSICS (they cost real training time), so a scoring run
# that silently loses the variable still prints episodes and mean_speed and simply omits the crash,
# spawn-overlap and sensor columns. That omission reads as "this policy never crashes" instead of "the
# measurement stopped", and it happened on a real eval. So the gate is asserted, not assumed.
if [ "${FORENSICS:-1}" = "1" ] && ! K -n "$NS" exec deploy/station -- bash -lc "grep -qa forensics=on $LOG" >/dev/null 2>&1; then
  echo "  [FAIL] forensics were requested and the monitor did not report them on -- the crash,"
  echo "         spawn-overlap and sensor columns are missing, which reads as a policy result."
  exit 1
fi

# An arrival rate is only meaningful against something. Median time separates "finished" from
# "survived until the clock ran out", which mean episode length cannot do on its own.
ARRIVAL=$(printf '%s' "$LAST" | grep -oE 'arrived=[0-9.]+' | cut -d= -f2)
echo
echo "  reference: compare corridor runs against corridor runs, and grade courses only against house/CURRENT"
echo "  (make house; course-score.sh resolves it for you). Under the current grader a HIGH arrival rate"
echo "  means the course is too easy -- the card's 60-point term is suppression, so a course worth entering"
echo "  should still hold the duck back. What would really be wrong: a course graded by a different policy,"
echo "  or a cold 100-iteration run (mean_speed ~0.01 m/s) mistaken for a policy that chose to stop."
