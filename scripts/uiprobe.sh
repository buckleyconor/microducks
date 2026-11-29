#!/usr/bin/env bash
# One Kit session that measures why the course editor's widgets do not build, and why prop rotation is
# refused, instead of guessing at either. See scripts/uiprobe.py for what it prints and why.
#
#   ./scripts/uiprobe.sh                 # same launch flags gui-course.sh uses
#   EXTRA=--enable_ui ./scripts/uiprobe.sh
#   SCRIPT=uiprobe2.py ./scripts/uiprobe.sh
set -uo pipefail

NS="${NS:-microduck-gym}"
K="microk8s kubectl -n $NS"
EXTRA="${EXTRA:-}"
SCRIPT="${SCRIPT:-uiprobe.py}"
OUT="${OUT:-logs/uiprobe}"
mkdir -p "$OUT"

$K exec -i deploy/station -- bash -lc 'cat > /tmp/uiprobe.py' < "$(dirname "$0")/$SCRIPT" 2>/dev/null

$K exec deploy/station -- bash -lc "
  cd /workspace/isaaclab &&
  PYTHONPATH=/data/lab-tasks timeout 420 \\
  uv run --project /workspace/isaaclab --no-sync isaaclab -p /tmp/uiprobe.py \\
    --viz kit ${EXTRA}
  echo exit=\$?" 2>&1 | tee "$OUT/probe.log" | grep -aE "\[probe\]|exit=" | cut -c1-190
