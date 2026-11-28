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

ARGS="--task $TASK --checkpoint $CKPT --num_envs $NUM_ENVS --seconds $RUNSECONDS --viz kit"
$K exec deploy/station -- bash -lc "
  cd /workspace/isaaclab &&
  PYTHONPATH=/data/lab-tasks CORRIDOR_FIXED=$FIXED CORRIDOR_SEED=$SEED \
  ${COURSE:+CORRIDOR_COURSE_FILE=$COURSE} \
  timeout $((RUNSECONDS + 300)) uv run --project /workspace/isaaclab --no-sync \
    isaaclab -p /tmp/gui-play.py $ARGS
  echo exit=\$?"
