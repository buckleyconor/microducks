#!/usr/bin/env bash
# Does the course editor actually work on the participant's screen -- not "did the script return without raising".
#
# gui-proof.sh answers this for the rollout viewport; this answers it for authoring. What changed since this
# script was written: the editor no longer owns a window. omni.ui content only paints on surfaces Kit owns in
# this image (notes/STATE.md has the four-probe evidence), so the verbs live in the main window's menu bar and
# the verdicts in popup dialogs. Checking for a window titled "MicroDuck course editor" would now FAIL a
# perfectly working editor, which is the worst kind of check.
#
# So, in order of how much each one has lied before:
#   1. the menu host installed -- without it there is no way to validate or save, and the viewport looks fine
#   2. the stage built and all six slots exist, so there is something to drag
#   3. the frame differs from the pre-launch baseline, i.e. pixels were actually produced
#   4. with AUTOTEST=1, the verbs themselves are driven: prop swap, drag readback, refusal, save, reload.
#      A screenshot cannot see a closed menu, so driving the functions the menu items call is the proof; the
#      screenshot only proves the viewport is on screen.
#
#   ./scripts/gui-course-proof.sh                       # ~6 min, viewport up for ~90 s
#   AUTOTEST=1 ./scripts/gui-course-proof.sh            # also drives the verbs
set -uo pipefail

NS="${NS:-microduck-gym}"
K="microk8s kubectl -n $NS"
OUT="${OUT:-logs/gui-course-proof}"
HOLD="${HOLD:-90}"
mkdir -p "$OUT/frames"
SIZE="${SIZE:-1280x720}"
# Capture on the host: the X server belongs to the host session (D4) even though Kit runs inside the station.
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

EXTRA=""
[ "${AUTOTEST:-0}" = 1 ] && EXTRA="--autotest"
PANEL_SCRIPT="${PANEL_SCRIPT:-gui-course.py}"
PANEL_ARGS="${PANEL_ARGS:---viz kit --save-to /data/lab/courses/proof.json --minutes $((HOLD / 60 + 1)) $EXTRA}"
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
[ "$ALIVE" = 1 ] && echo "  [ok ] stage built" || echo "  [!! ] never reached STAGE_READY"

sleep 6
windows > "$OUT/windows-after.txt"
for i in 01 02 03; do snap "$OUT/frames/00$i-panel.png"; sleep 15; done
F1=$(md5sum "$OUT/frames/0001-panel.png" | cut -d' ' -f1)
F3=$(md5sum "$OUT/frames/0003-panel.png" | cut -d' ' -f1)

L="$OUT/editor-run.log"
have() { [ "$(grep -ac "$1" "$L" || true)" -gt 0 ] && echo 1 || echo 0; }
MENU=$(have "menu 'MicroDuck Gym' added")
SLOTS=$(have "props_spawned=6")
STAGE=$(have "STAGE_READY")
CTXERR=$(have "context manager protocol")
AUTOTEST_OK=$(have "reload_validates=True")
REFUSED=$(have "refused: .*cannot reach B")

echo
echo "=== verdict ==="
[ "$MENU" = 1 ] && echo "  [PASS] menu host installed — MicroDuck Gym is in the main window's menu bar" \
                || echo "  [FAIL] no menu host: a participant would have a viewport and no way to commit a course"
[ "$STAGE" = 1 ] && echo "  [PASS] stage built" || echo "  [FAIL] stage never built (see $L)"
[ "$SLOTS" = 1 ] && echo "  [PASS] all six prop slots exist to drag" \
                 || echo "  [FAIL] slots missing — participants would see an empty lane"
[ "$(md5sum "$OUT/frames/0001-panel.png" | cut -d' ' -f1)" != "$BASE" ] \
  && echo "  [PASS] frame differs from the pre-launch baseline" \
  || echo "  [FAIL] frame identical to baseline — nothing was drawn"
[ "$F1" != "$F3" ] && echo "  [PASS] frame changes between captures (Kit is still compositing)" \
                   || echo "  [NOTE] captures 15 s apart are identical; a static viewport can look like a dead one"
[ "$CTXERR" = 0 ] && echo "  [PASS] no omni.ui context-manager error (the dead-panel regression)" \
                  || echo "  [FAIL] tried to use ui.Window as a context manager again"
if [ "${AUTOTEST:-0}" = 1 ]; then
  [ "$AUTOTEST_OK" = 1 ] && echo "  [PASS] verbs driven end to end: swap, drag readback, save, reload validates" \
                        || echo "  [FAIL] the autotest did not reach a saved, revalidated course"
  [ "$REFUSED" = 1 ] && echo "  [PASS] a pocket-poking course is refused by name, not silently accepted" \
                     || echo "  [NOTE] refusal path not exercised this run"
fi
grep -a "editor\] validate\|autotest\] readback_error_m\|STAGE_READY" "$L" | tail -3 | sed 's/^/         /'

kill -0 $RUNPID 2>/dev/null && kill $RUNPID 2>/dev/null
POD=$($K get pods -l app=microduck-station -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
$K exec "$POD" -- bash -lc 'pkill -f "isaaclab -p /tmp/panel" || true' >/dev/null 2>&1
echo "  artifacts: $OUT/{windows-after.txt,frames/*.png,editor-run.log}"
cat <<'EON'

  What this cannot prove, and only eyes can: that the menu is readable and the dialog text is legible on the
  station display. Open it and look:

      EDITOR_ARGS="--viz kit --minutes 5" ./scripts/gui-course.sh

  In the menu bar: MicroDuck Gym -> slot: obstacle -> trash_can, then Validate course, then Save course.
EON
