#!/usr/bin/env bash
# Watch a policy run the lane in the Isaac Sim viewport, on this box's local X (D4: prod is WebRTC).
#
# Why this exists instead of `isaaclab play --viz kit`: the play CLI resolves the env cfg *before*
# it starts Kit, so the task module imports the venv's pxr (usd-exchange 26.8) into the process and
# Kit's own USD 0.25.11 libraries then fail to load -- 89 `pxrInternal_v0_25_11` undefined symbols,
# exit 1, no window. scripts/gui-play.py starts Kit first and imports the task afterwards; that is
# the only invocation that renders on this image. Reproduced against NVIDIA's own isaac-lab:3.0.0.
#
#   ./scripts/gui-play.sh                                  # newest checkpoint, 2 envs, 4 min
#   CKPT=/data/lab/runs/model_2347.pt NUM_ENVS=1 ./scripts/gui-play.sh
#   COURSE=/data/lab/courses/my_course.json ./scripts/gui-play.sh    # a course from the GUI editor
#   CAM_SWEEP=1 NUM_ENVS=32 ./scripts/gui-play.sh               # scripted follow/pull-back/truck shot for video
#
# To stop it: pkill -f gui-play.py *inside the pod* -- and use that exact pattern. The heavy process is
# `/opt/isaaclab-venv/bin/python3 /tmp/gui-play.py ...`, which does NOT contain the string "isaaclab -p", so a
# pattern aimed at the wrapper kills `timeout` and `uv run`, leaves Kit running as an orphan holding ~31 GiB,
# and still writing to the same log -- which looks exactly like a viewer that survived the kill. Measured:
# `pkill -f 'isaaclab -p /tmp/gui-play.py'` reported success and left the renderer at 23% utilisation.
#
# The camera knobs must be forwarded into the pod here, or the viewer runs with the env's defaults and the
# scripted shot silently never happens (the sweep prints SHOT lines, so the log says which one you got).
#
set -uo pipefail

NS="${NS:-microduck-gym}"
K="microk8s kubectl -n $NS"
TASK="${TASK:-IsaacContrib-Corridor-MicroDuck}"
NUM_ENVS="${NUM_ENVS:-2}"
RUNSECONDS="${RUNSECONDS:-240}"
COURSE="${COURSE:-}"
CKPT="${CKPT:-}"
FIXED="${FIXED:-1}"                            # a scored/GUI demo always replays one lane
SEED="${SEED:-7}"

# Watching a stale task is only confusing, not wrong, so warn rather than refuse.
"$(dirname "$0")/task-sync-check.sh" >/dev/null 2>&1 \
  || echo "[gui-play] WARNING: the pod's tasks/ differ from this repo; you may be watching old code"

# gui-play.py must be the file that gets exec'd, so sync it every time; a stale copy in the pod
# looks like a working script that quietly tests last week's behaviour.
$K exec -i deploy/station -- bash -lc 'cat > /tmp/gui-play.py' < "$(dirname "$0")/gui-play.py" 2>/dev/null

if [ -z "$CKPT" ]; then
  CKPT="$($K exec deploy/station -- bash -lc '
    find /workspace/isaaclab/logs/rsl_rl -name "model_*.pt" -printf "%T@ %p\n" 2>/dev/null |
    sort -n | tail -1 | cut -d" " -f2-' 2>/dev/null | tr -d '\r')"
  echo "no CKPT given, using the newest checkpoint: ${CKPT:-<none found>}"
fi
[ -n "$CKPT" ] || { echo "no checkpoint to load; train something first (make corridor-train)"; exit 2; }

# Which ToF mount is this policy about to be watched through? `course-score.sh` refuses a mismatch, and the
# rule exists because the two mounts measured 35 points apart on crash rate: a policy trained behind the
# forward sensor and demonstrated behind the shipping one is not the policy anyone trained. Watching has to
# honour it too, or the demo quietly becomes a different animal from the number on the leaderboard card.
MOUNT="${CORRIDOR_MOUNT:-}"
if [ -z "$MOUNT" ]; then
  MOUNT="$($K exec deploy/station -- bash -lc "awk -F, -v c='$CKPT' 'NR>1 && \$2==c {print \$4}' /data/lab/policies/house/house.csv 2>/dev/null | head -1" 2>/dev/null | tr -d '\r')"
  if [ -n "$MOUNT" ]; then
    echo "[gui-play] house ledger: this policy was trained behind the '$MOUNT' ToF mount; watching it through that one"
  else
    MOUNT="shipping"
    echo "[gui-play] NOTE: $CKPT is not in the house ledger, so assuming '$MOUNT' (the real hardware mount)."
    echo "           If it was trained with CORRIDOR_MOUNT=forward, pass CORRIDOR_MOUNT=forward -- otherwise"
    echo "           you are watching a policy behind a sensor it never had, and it will look inexpert."
  fi
fi

ARGS="--task $TASK --checkpoint $CKPT --num_envs $NUM_ENVS --seconds $RUNSECONDS --viz kit"
# The remote exits with the rollout's status, not the status of the echo after it (see gui-course.sh).
$K exec deploy/station -- bash -lc "
  cd /workspace/isaaclab &&
  PYTHONPATH=/data/lab-tasks CORRIDOR_FIXED=$FIXED CORRIDOR_SEED=$SEED CORRIDOR_MOUNT=$MOUNT \
  CAM_SWEEP="${CAM_SWEEP:-0}" CAM_CYCLE_S="${CAM_CYCLE_S:-42}" CAM_SWEEP_CYCLES="${CAM_SWEEP_CYCLES:-0}" \
  ${COURSE:+CORRIDOR_COURSE_FILE=$COURSE} \
  timeout $((RUNSECONDS + 300)) uv run --project /workspace/isaaclab --no-sync \
    isaaclab -p /tmp/gui-play.py $ARGS
  rc=\$?
  echo exit=\$rc
  exit \$rc"
