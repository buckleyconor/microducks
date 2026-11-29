#!/usr/bin/env bash
# Open the course editor in the Isaac Sim viewport (local X; production is WebRTC).
#
#   ./scripts/gui-course.sh                                  # flat template, saves to /data/lab/courses/untitled.json
#   OPEN=/data/lab/courses/demo.json ./scripts/gui-course.sh # edit something existing
#   SAVE=/data/lab/courses/jane.json MINUTES=12 ./scripts/gui-course.sh
#
# Same invocation rule as gui-play.sh: `isaaclab play` cannot show a GUI on this image because it
# resolves the env cfg before Kit starts, which loads the venv's pxr 26.8 ahead of Kit's 25.11. This
# goes through `isaaclab -p <script>` so Kit comes up first. See scripts/gui-course.py.
#
# NOT YET EXERCISED. The widget surface was aligned with omni.ui 3.3.10 by reading its _ui.pyi
# (no combo_box factory, no TextField in this build), but the panel has never been opened.
set -uo pipefail

NS="${NS:-microduck-gym}"
K="microk8s kubectl -n $NS"
OPEN="${OPEN:-}"
SAVE="${SAVE:-/data/lab/courses/untitled.json}"
MINUTES="${MINUTES:-25}"
# AUTOTEST=1 presses the panel's own buttons and exits, which is the only way this has ever been tested
# without a human standing at the workstation.
AUTOTEST="${AUTOTEST:-0}"

"$(dirname "$0")/task-sync-check.sh" >/dev/null 2>&1 \
  || echo "[gui-course] WARNING: the pod's tasks/ differ from this repo; the editor may be old code"

# the script reads the course file from inside the pod, so a local path is useless here
if [ -n "$OPEN" ] && [ -f "$OPEN" ]; then
  echo "copying $OPEN into the pod as /data/lab/courses/from-host.json"
  $K exec -i deploy/station -- bash -lc 'cat > /data/lab/courses/from-host.json' < "$OPEN" 2>/dev/null
  OPEN=/data/lab/courses/from-host.json
fi

$K exec -i deploy/station -- bash -lc 'cat > /tmp/gui-course.py' < "$(dirname "$0")/gui-course.py" 2>/dev/null
EXTRA=""
[ "$AUTOTEST" = "1" ] && EXTRA="--autotest"

echo "editor on :0 — verbs are in the menu bar under 'MicroDuck Gym'; closes after ${MINUTES} min"
# The remote has to exit with the editor's status, not with the status of whatever `echo` follows it. A
# wrapper whose last command is an echo returns 0 no matter what the editor did, and the autotest failed
# inside exactly such a wrapper while the wrapper reported success.
$K exec deploy/station -- bash -lc "
  cd /workspace/isaaclab &&
  PYTHONPATH=/data/lab-tasks timeout $(( $(echo "$MINUTES" | cut -d. -f1) * 60 + 300 )) \\
  uv run --project /workspace/isaaclab --no-sync isaaclab -p /tmp/gui-course.py \\
    --viz kit --save-to '$SAVE' --minutes $MINUTES ${OPEN:+--open '$OPEN'} ${EXTRA}
  rc=\$?
  echo exit=\$rc
  exit \$rc"
