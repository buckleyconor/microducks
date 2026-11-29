#!/usr/bin/env bash
# Run the watchable window probe on the workstation and tell me what a camera cannot.
#
#   MODE=viz  ./scripts/gui-eyeball.sh            # current event launch path (--viz kit)
#   MODE=none ./scripts/gui-eyeball.sh            # no visualizer flag at all
#   MODE=fullui HOLD=180 ./scripts/gui-eyeball.sh # full-UI Kit experience + --viz kit
#   SCRIPT=uiprobe8.py ./scripts/gui-eyeball.sh   # five windows, five widget-attachment patterns
#   SCRIPT=uiprobe9.py ./scripts/gui-eyeball.sh   # enable UI-ish extensions until content is painted
#   MODE=isaacsim SCRIPT=uiprobe9.py ...           # stock Isaac Sim experience, does it paint at all
#
# It runs in the foreground so the STEP banners and what you see can be correlated by eye, and it records a
# window-listing with map state every 10 s in the background, because "I don't see it" and "the X server says
# it is unmapped at 0x0+0+0" are different findings and only the second one is actionable.
set -uo pipefail

NS="${NS:-microduck-gym}"
K="microk8s kubectl -n $NS"
MODE="${MODE:-viz}"
HOLD="${HOLD:-150}"
OUT="${OUT:-logs/gui-eyeball}"
mkdir -p "$OUT"
export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/run/user/1000/gdm/Xauthority}"
[ -r "$XAUTHORITY" ] || { echo "cannot read $XAUTHORITY — run as the owner of $DISPLAY"; exit 2; }

case "$MODE" in
  viz)   ARGS="--viz kit" ;;
  none)  ARGS="" ;;   # omni.ui is not installed in the headless experience; UI probes die on import here
  isaacsim) ARGS="--experience /isaac-sim/apps/isaacsim.exp.full.kit --viz kit" ;;
  fullui) ARGS="--experience /workspace/isaaclab/apps/isaaclab.python.kit --viz kit" ;;
  *) echo "MODE must be viz | none | fullui | isaacsim"; exit 2 ;;
esac

SCRIPT="${SCRIPT:-uiprobe5.py}"
$K exec -i deploy/station -- bash -lc 'cat > /tmp/eyeball.py' < "$(dirname "$0")/$SCRIPT" 2>/dev/null

if [ "$SCRIPT" = "uiprobe8.py" ]; then
  echo "=== five windows are about to open, titled P1..P5 ==="
  echo "  report ONLY which titles contain visible text, and what the text says."
  echo "  P1 is a control and is expected to be blank; if a window shows text, its content also names the"
  echo "  mechanism that built it, so the text and the title together are the answer."
  echo "  Also note whether any window can be clicked (none of them have buttons; text is enough)."
  echo
fi
echo "=== watch the screen for a window titled UIPROBE-WATCH ==="
echo "  report back: (1) did it ever appear, at which STEP banner number?"
echo "               (2) what was the step/click counter reading, if readable?"
echo "               (3) is the Isaac Sim window itself bare (viewport + right-hand tool strip) or does it"
echo "                   have the normal menu bar and toolbars?"
echo "               (4) click CLICK ME if you can see it — the counter moving is a stronger result than"
echo "                   seeing it at all"
echo "               (5) check other workspaces / behind the main window before calling it absent"
echo

# Objective record: window ids, geometry and map state, sampled while the app is up.
(
  while :; do
    {
      echo "=== $(date -u +%H:%M:%S) ==="
      xwininfo -root -tree 2>/dev/null | grep -iE "uiprobe|isaac|isaaclab" | sed 's/^/  /'
      for id in $(xwininfo -root -tree 2>/dev/null | grep -iE "uiprobe|isaac" | grep -oE '0x[0-9a-f]+' | head -4); do
        printf '  %s ' "$id"
        xwininfo -id "$id" 2>/dev/null | grep -aE "Map State|Absolute upper-left|Width:|Height:" |
          tr '\n' ' ' | sed 's/  */ /g; s/^/  /'
        echo
      done
    } >> "$OUT/windows.log" 2>&1
    sleep 10
  done
) &
WATCHPID=$!
trap 'kill $WATCHPID 2>/dev/null' EXIT

$K exec -i deploy/station -- bash -lc "
  cd /workspace/isaaclab &&
  PYTHONPATH=/data/lab-tasks timeout $((HOLD + 300)) \\
  uv run --project /workspace/isaaclab --no-sync isaaclab -p /tmp/eyeball.py $ARGS --hold $HOLD
  echo exit=\$?" 2>&1 | tee "$OUT/run-$MODE.log" | grep -av "^\[20[0-9-]* [0-9:.]*\]"

echo
echo "  window sampling: $OUT/windows.log"
grep -ac "Map State" "$OUT/windows.log" 2>/dev/null | sed 's/^/    map-state samples: /'
grep -aiE "uiprobe" "$OUT/windows.log" 2>/dev/null | tail -4 | sed 's/^/    /'
