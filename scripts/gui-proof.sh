#!/usr/bin/env bash
# P1 GUI proof — the D4/D5 evidence item, scripted (notes/D5-course-layout.md, evidence 1).
#
# Question it answers: does the Isaac Sim (kit) viewport actually open on THIS VM's local X
# display — a VMware guest on a DC-96Q vGPU — or does it only ever work headless? Option A of
# the D5 course layout ("participants drag props in Isaac Sim") dies or lives on this answer,
# and "it printed no error" is not an answer. So this proves three separate things:
#
#   1. a NEW X window appeared on :0 that was not there before the run,
#   2. its pixels actually change (a 1x1 unmapped window or a black frame is not a viewport),
#   3. the app was still alive after ALIVE_SECONDS (kit often survives startup then dies on the
#      first GL swap, which a 30-second spot check reports as success).
#
# Runs the run INSIDE the station (that is where DISPLAY/XAUTHORITY are mounted, decision D4)
# and does the screen capture on the HOST, because the X server belongs to the host session.
#
#   ./scripts/gui-proof.sh                      # ~10 min, 4 envs, kit viewport
#   NUM_ENVS=1 RUNSECONDS=420 ./scripts/gui-proof.sh
#
# Artifacts: logs/gui-proof/{gui-run.log,frames/*.png,windows-before.txt,windows-after.txt}
set -uo pipefail

NS="${NS:-microduck-gym}"
K="microk8s kubectl -n $NS"
TASK="${TASK:-IsaacContrib-Velocity-Rough-MicroDuck}"
PRESET="${PRESET:-backlash}"
NUM_ENVS="${NUM_ENVS:-4}"
RUNSECONDS="${RUNSECONDS:-600}"
ALIVE_SECONDS="${ALIVE_SECONDS:-180}"       # must still be running at this mark to count
INTERVAL="${INTERVAL:-5}"
OUT="${OUT:-logs/gui-proof}"

export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/run/user/1000/gdm/Xauthority}"

command -v ffmpeg >/dev/null || { echo "need ffmpeg on the host for x11grab"; exit 2; }
command -v xwininfo >/dev/null || { echo "need xwininfo (x11-utils) on the host"; exit 2; }
python3 -c "import PIL" 2>/dev/null || { echo "need python3-pil on the host to compare frames"; exit 2; }
[ -r "$XAUTHORITY" ] || { echo "cannot read $XAUTHORITY — run this as the owner of :0"; exit 2; }

SIZE="$(xdpyinfo | awk '/dimensions:/{print $2; exit}' | sed 's/ pixels$//')"
[ -n "$SIZE" ] || { echo "cannot determine :0 resolution"; exit 2; }

rm -rf "$OUT"; mkdir -p "$OUT/frames"

snap() { ffmpeg -hide_banner -loglevel error -video_size "$SIZE" -f x11grab -i "${DISPLAY}.0" -frames:v 1 -y "$1"; }
windows() { xwininfo -root -tree 2>/dev/null | grep -oE '0x[0-9a-f]+ "[^"]+"' | sort; }

echo "=== preflight (container side) ==="
$K exec deploy/station -- bash -lc '
  ok=1
  test -S /tmp/.X11-unix/X0 && echo "  [ok ] X socket visible in container" || { echo "  [!! ] no /tmp/.X11-unix/X0"; ok=0; }
  test -r "${XAUTHORITY:-/run/user/1000/gdm/Xauthority}" && echo "  [ok ] Xauthority readable (${XAUTHORITY:-default})" || { echo "  [!! ] Xauthority not readable"; ok=0; }
  python3 - <<PY
import socket
try:
    s = socket.socket(socket.AF_UNIX); s.connect("/tmp/.X11-unix/X0")
    print("  [ok ] container can connect to the host X server")
except Exception as e:
    print("  [!! ] container cannot connect to X:", type(e).__name__, e)
PY' 2>&1 | grep -v "^Defaulted"

echo
echo "=== launching kit viewport run inside the station (${NUM_ENVS} envs, ${RUNSECONDS}s cap) ==="
windows > "$OUT/windows-before.txt"
snap "$OUT/frames/0000-baseline.png"

$K exec deploy/station -- bash -lc "
  cd /workspace/isaaclab && timeout ${RUNSECONDS} uv run --project /workspace/isaaclab --no-sync \
    isaaclab play --task '$TASK' --rl_library rsl_rl --checkpoint pretrained \
    --num_envs $NUM_ENVS --viz kit 'presets=${PRESET}'
  echo \"exit=\$?\"" > "$OUT/gui-run.log" 2>&1 &
RUNPID=$!
START=$(date +%s)
ALIVE_REPORTED=0
ALIVE=0

while :; do
  NOW=$(( $(date +%s) - START ))
  [ "$NOW" -lt "$RUNSECONDS" ] || break
  if kill -0 "$RUNPID" 2>/dev/null; then
    ALIVE_AT=$NOW
  else
    echo "  run exited on its own at t=${NOW}s"
    break
  fi
  snap "$OUT/frames/$(printf '%04d' "$NOW")s.png"
  if [ "$ALIVE_REPORTED" = 0 ] && [ "$NOW" -ge "$ALIVE_SECONDS" ]; then
    ALIVE=1; ALIVE_REPORTED=1
    echo "  [ok ] still running at t=${NOW}s (>= ${ALIVE_SECONDS}s liveness bar)"
  fi
  sleep "$INTERVAL"
done

if [ "$ALIVE_REPORTED" = 0 ]; then
  echo "  [!! ] process was gone before ${ALIVE_SECONDS}s — check $OUT/gui-run.log"
fi
wait "$RUNPID" 2>/dev/null || true
windows > "$OUT/windows-after.txt"
snap "$OUT/frames/9999-after.png"

echo
echo "=== evidence ==="
NEW_WINDOWS="$(comm -13 "$OUT/windows-before.txt" "$OUT/windows-after.txt" | grep -viE '\"(gjs|gnome-terminal-server|Xfdesktop|gsd-|ibus)' || true)"
if [ -n "$NEW_WINDOWS" ]; then
  echo "  [ok ] new X window(s) appeared on :0"
  echo "$NEW_WINDOWS" | sed 's/^/      /'
else
  echo "  [!! ] no new X window appeared"
fi

# Does the screen actually change after the baseline? A mapped-but-black viewport is exactly
# the failure a "window exists" check would wave through.
read -r BEST_DIFF BEST_FRAME < <(python3 - "$OUT" <<'PY'
import sys, glob, os
from PIL import Image
out = sys.argv[1]
base = Image.open(f"{out}/frames/0000-baseline.png").convert("L")
bw, bh = base.size
best = (0.0, "none")
for f in sorted(glob.glob(f"{out}/frames/*.png")):
    im = Image.open(f).convert("L").resize((640, 360))
    b = base.resize((640, 360))
    pa, pb = list(im.getdata()), list(b.getdata())
    diff = sum(abs(x - y) for x, y in zip(pa, pb)) / len(pa)
    if diff > best[0]:
        best = (diff, os.path.basename(f))
print(f"{best[0]:.1f} {best[1]}")
PY
)
echo "  largest screen change vs baseline : ${BEST_DIFF:-0} luma (frame ${BEST_FRAME:-none})"
echo "  (a viewport being drawn is single-digit-to-tens; noise alone is < 0.5)"

echo
echo "=== run log tail ==="
grep -iE "error|exception|traceback|window|GL|vulkan|rtx|exit=" "$OUT/gui-run.log" | tail -12 | sed 's/^/  /'

echo
echo "=================== VERDICT ==================="
DIFF_OK=0
python3 -c "import sys; sys.exit(0 if float('${BEST_DIFF:-0}') >= 2.0 else 1)" && DIFF_OK=1
if [ -n "$NEW_WINDOWS" ] && [ "$DIFF_OK" = 1 ] && [ "$ALIVE" = 1 ]; then
  echo "  GUI=ok     the Isaac Sim viewport opens on this box's local X."
  echo "             D5 option A is technically possible; the open question is now R2"
  echo "             (what it costs the 4,096-env training run), not whether it starts."
  exit 0
elif [ "$ALIVE" = 1 ]; then
  echo "  GUI=partial  the app survived ${ALIVE_SECONDS}s but no new window with changing"
  echo "               pixels was captured. Look at $OUT/frames/ before believing D5 option A."
  exit 1
else
  echo "  GUI=no       the viewport did not survive ${ALIVE_SECONDS}s on local X."
  echo "               Plan option B (web course designer) for the prototype, keep WebRTC for prod."
  exit 1
fi
