#!/usr/bin/env bash
# Does the course editor actually appear on screen — not "did the script return without raising".
#
# gui-proof.sh answers this for the rollout viewport; this answers it for the authoring panel, which is the
# thing participants have to see. Three separate things are checked, because each one has passed while the
# others failed in this project's history:
#
#   1. a window titled like the course editor exists on the X display at all,
#   2. the frame is not the idle desktop (pixel hash differs from the pre-launch baseline),
#   3. the panel's own widget text reached the process log (build_fn ran without raising, which is not the
#      same as the window being visible, and neither is the process still being alive).
#
#   ./scripts/gui-course-proof.sh            # ~6 min, window up for ~90 s
set -uo pipefail

NS="${NS:-microduck-gym}"
K="microk8s kubectl -n $NS"
OUT="${OUT:-logs/gui-course-proof}"
HOLD="${HOLD:-90}"                      # seconds to leave the panel up for capture
mkdir -p "$OUT/frames"
SIZE="${SIZE:-1280x720}"
# The capture happens on the host, because the X server belongs to the host session (D4) even though Kit
# runs inside the station.
export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/run/user/1000/gdm/Xauthority}"

snap() { ffmpeg -hide_banner -loglevel error -video_size "$SIZE" -f x11grab -i "${DISPLAY}.0" -frames:v 1 -y "$1"; }
windows() { xwininfo -root -tree 2>/dev/null | grep -oE '0x[0-9a-f]+ "[^"]+"' | sort; }

[ -r "$XAUTHORITY" ] || { echo "cannot read $XAUTHORITY — run this as the owner of $DISPLAY"; exit 2; }

echo "=== baseline (host X) ==="
windows > "$OUT/windows-before.txt"
snap "$OUT/frames/0000-baseline.png"
BASE=$(md5sum "$OUT/frames/0000-baseline.png" | cut -d' ' -f1)
echo "  baseline frame ${BASE:0:12}"

# Default target is the real editor; PANEL_SCRIPT/PANEL_ARGS let a 60-line window probe use the same capture
# path, so "is the panel visible" and "can a window be visible at all" are answered by the same instrument.
PANEL_SCRIPT="${PANEL_SCRIPT:-gui-course.py}"
PANEL_ARGS="${PANEL_ARGS:---viz kit --save-to /data/lab/courses/proof.json --minutes $((HOLD / 60 + 1))}"
$K exec -i deploy/station -- bash -lc 'cat > /tmp/panel.py' < "$(dirname "$0")/$PANEL_SCRIPT" 2>/dev/null

echo "=== launching the editor inside the station (up for ${HOLD}s) ==="
$K exec deploy/station -- bash -lc "
  cd /workspace/isaaclab &&
  PYTHONPATH=/data/lab-tasks timeout $((HOLD + 300)) \\
  uv run --project /workspace/isaaclab --no-sync isaaclab -p /tmp/panel.py \\
    ${PANEL_ARGS}
  echo exit=\$?" > "$OUT/editor-run.log" 2>&1 &
RUNPID=$!

ALIVE=0
for _ in $(seq 1 60); do
  sleep 5
  if grep -qa "STAGE_READY" "$OUT/editor-run.log" 2>/dev/null; then ALIVE=1; break; fi
  kill -0 $RUNPID 2>/dev/null || break
done
[ "$ALIVE" = 1 ] && echo "  [ok ] stage built, panel should be up" || echo "  [!! ] never reached STAGE_READY"

sleep 6
windows > "$OUT/windows-after.txt"
# A sequence, not a pair: the probe changes something every ~20 s, and the frame where the panel first
# appears is the one that names the missing call.
for i in 01 02 03 04 05 06; do snap "$OUT/frames/00$i-panel.png"; sleep 20; done
F1=$(md5sum "$OUT/frames/0001-panel.png" | cut -d' ' -f1)
F2=$(md5sum "$OUT/frames/0006-panel.png" | cut -d' ' -f1)
echo
echo "=== verdict ==="
if grep -qiE "course editor" "$OUT/windows-after.txt"; then
  echo "  [PASS] a window titled like the course editor exists on $DISPLAY"
  grep -iE "course editor" "$OUT/windows-after.txt" | sed 's/^/         /'
else
  echo "  [FAIL] no 'course editor' window. Windows now on the display:"
  tail -6 "$OUT/windows-after.txt" | sed 's/^/         /'
fi
[ "$F1" != "$BASE" ] && echo "  [PASS] frame differs from the pre-launch baseline" \
                     || echo "  [FAIL] frame identical to baseline — nothing was drawn"
[ "$F1" != "$F2" ] && echo "  [PASS] frame changes between captures (Kit is still compositing)" \
                   || echo "  [NOTE] two captures 5 s apart are identical; a static panel can look like a dead one"
grep -a "editor\] validate\|STAGE_READY" "$OUT/editor-run.log" | tail -2 | sed 's/^/         /'

kill -0 $RUNPID 2>/dev/null && kill $RUNPID 2>/dev/null
$K exec deploy/station -- bash -lc 'pkill -f "isaaclab -p /tmp/panel" || true' >/dev/null 2>&1
echo "  artifacts: $OUT/{windows-after.txt,frames/*.png,editor-run.log}"
