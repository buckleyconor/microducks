#!/usr/bin/env bash
# P5 dry run: is this station ready for a participant, right now, in one command?
#
#   ./scripts/p5-dryrun.sh              # ~30 s, no GPU work, safe while a run is in flight
#   ./scripts/p5-dryrun.sh --gpu        # adds a scored rollout on the newest checkpoint (~3 min)
#   ./scripts/p5-dryrun.sh --services   # adds services-check.sh -- READ THE WARNING FIRST
#
# Why one script: the event-day checks live in five different places today and two of them only fail
# in front of an audience (the passability rule, and the pod falling back to stale task code when the
# tasks mount disappears). This walks them in the order they would bite and prints one verdict.
#
# WARNING about --services: services-check.sh asserts that the station gives the GPU back by scaling
# the station down and up again. That deletes any training run in progress. Never run it while a
# participant's run is live, and never quote its timings as evidence about training speed.
set -uo pipefail

NS="${NS:-microduck-gym}"
K="microk8s kubectl -n $NS"
WANT_GPU=0
WANT_SERVICES=0
for a in "$@"; do
  case "$a" in
    --gpu) WANT_GPU=1 ;;
    --services) WANT_SERVICES=1 ;;
    *) echo "unknown option: $a"; exit 2 ;;
  esac
done

pass=0; fail=0; note=0
ok()   { echo "  [PASS] $1"; pass=$((pass+1)); }
bad()  { echo "  [FAIL] $1"; fail=$((fail+1)); }
nt()   { echo "  [NOTE] $1"; note=$((note+1)); }
head_() { echo; echo "== $1"; }

echo "MicroDuck Gym P5 dry run  $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "  repo    : $(git -C "$(dirname "$0")/.." rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "  station : $($K get deploy station -o jsonpath='{.status.readyReplicas}' 2>/dev/null || echo '?') ready"

# ---------------------------------------------------------------- 1. code identity
head_ "1. Task code is this checkout (the failure mode is silent: stale baked-in tasks/)"
if SYNC=$("$(dirname "$0")/task-sync-check.sh" 2>&1); then
  ok "pod task code matches repo ($(printf '%s\n' "$SYNC" | tail -1 | cut -d: -f2- | xargs))"
else
  printf '%s\n' "$SYNC" | sed 's/^/      /'
  bad "task code differs -- a run now would train different physics than the repo describes"
fi

# ---------------------------------------------------------------- 2. the passability rule
head_ "2. Passability rule (the one implementation the editor and the run share)"
if (cd "$(dirname "$0")/../tasks" && python3 -m microduck_gym.corridor selftest > /tmp/p5-corridor.txt 2>&1); then
  ok "corridor selftest $(grep -c '\[PASS\]' /tmp/p5-corridor.txt) checks, $(grep -oE '[0-9.]+ ms' /tmp/p5-corridor.txt | tail -1) per validate"
else
  bad "corridor selftest FAILED -- see /tmp/p5-corridor.txt"
fi

# The preview is a *separate* consumer of the validator, written by a different hand than the editor, and
# it had a bug that only this kind of check catches: `validate()` returns {"ok","problems"}, so unpacking
# it as `ok, reason = validate(...)` yields the two keys, and "ok" is a truthy string -- an illegal course
# would have been announced to participants as passable. So check the tool, not just the rule.
PREVIEW_DIR="$(cd "$(dirname "$0")/.." && pwd)"
printf '{"version":2,"slots":{"obstacle":{"prop":"traffic_cone","x":-2.10,"y":0.0,"yaw_deg":0.0}}}' \
  > /tmp/p5-preview-illegal.json
if CORRIDOR_TASKS_PATH="$PREVIEW_DIR/tasks" python3 "$PREVIEW_DIR/scripts/course-score.py" preview \
     --course-file /tmp/p5-preview-illegal.json > /tmp/p5-preview.txt 2>&1; then
  bad "course-score preview accepted a launch-pocket course -- participants would be told a lane is legal"
else
  grep -qi "launch pocket" /tmp/p5-preview.txt \
    && ok "participant preview refuses the pocket course with the validator's own sentence" \
    || bad "preview refused, but not with the pocket reason participants need to act on"
fi

# ---------------------------------------------------------------- 3. course round trip
head_ "3. Course file round trip: write v2, accept the legal one, refuse the illegal one"
REPO_TASKS="$(cd "$(dirname "$0")/../tasks" && pwd)" python3 - > /tmp/p5-course.txt 2>&1 <<'PY'
import json, pathlib, sys
sys.path.insert(0, __import__("os").environ["REPO_TASKS"])
from microduck_gym import corridor as c

good = {"version": 2, "slots": {
    "obstacle":  {"prop": "trash_can",    "x": -0.90, "y":  0.30, "yaw_deg": 0.0},
    "crate":     {"prop": "cardboard_box","x":  0.40, "y": -0.28, "yaw_deg": 0.0},
    "thin_post": {"prop": "traffic_cone", "x":  1.60, "y":  0.20, "yaw_deg": 0.0},
    "tall_box": None, "low_block": None, "cylinder": None}}
# same course, but the first prop shoved back into the launch pocket
bad_course = json.loads(json.dumps(good))
bad_course["slots"]["obstacle"]["x"] = -1.60
# and a prop that is not in the validated set
bogus = json.loads(json.dumps(good))
bogus["slots"]["obstacle"]["prop"] = "office_chair"

for label, spec, want in (("legal", good, True), ("pocket", bad_course, False), ("unknown prop", bogus, False)):
    placements = [v for v in spec["slots"].values() if v]
    try:
        verdict = c.validate(placements)
        got = verdict["ok"]
    except KeyError as e:
        got, verdict = False, {"problems": [f"unknown prop {e}"]}
    print(f"{label}: ok={got} want={want} :: {'; '.join(verdict['problems'])[:110]}")
    if got != want:
        sys.exit(1)
pathlib.Path("/tmp/p5-course.json").write_text(json.dumps(good))
PY
if [ $? -eq 0 ]; then
  sed 's/^/      /' /tmp/p5-course.txt
  ok "editor contract holds: legal course accepted, pocket and unknown-prop courses refused"
else
  sed 's/^/      /' /tmp/p5-course.txt
  bad "course validation disagrees with what the editor will show a participant"
fi

# ---------------------------------------------------------------- 4. station container health
head_ "4. Station container: GPU, mounts, asset mirror, no-egress variables"
STATION=$($K exec deploy/station -- bash -lc '
  ok=0; bad=0
  say()  { echo "  [PASS] $1"; ok=$((ok+1)); }
  sayb() { echo "  [FAIL] $1"; bad=$((bad+1)); }
  nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1 && say "GPU visible ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1))" || sayb "no GPU in container"
  [ -d /data/lab-tasks/microduck_gym ] && say "tasks mounted (ro bind of the repo)" || sayb "tasks/ not mounted -- the pod is running the image copy"
  [ -n "${ISAACSIM_ASSET_ROOT:-}" ] && say "ISAACSIM_ASSET_ROOT=$ISAACSIM_ASSET_ROOT" || sayb "ISAACSIM_ASSET_ROOT unset -- start-up will reach for the internet"
  for f in "$ISAACSIM_ASSET_ROOT/Isaac/IsaacLab/Robots/PollenRobotics/MicroDuck/microduck_allcollisions_backlash.usd" \
           "$ISAACSIM_ASSET_ROOT/Isaac/Environments/Simple_Warehouse/Props/S_TrafficCone.usd" \
           /workspace/isaaclab/assets/simready/box_cardboard_a01/simready_usd/sm_box_cardboard_a01_01.usd \
           /workspace/isaaclab/assets/simready/trashCan_office_black_a03/simready_usd/sm_trashCan_office_black_a03_01.usd \
           /workspace/isaaclab/assets/simready/table_bedside_b01/simready_usd/sm_table_bedside_b01_01.usd ; do
    [ -f "$f" ] || sayb "missing asset: $f"
  done
  [ -f /data/lab-tasks/sitecustomize.py ] && say "registration shim present" || sayb "sitecustomize.py missing -- task id will not register"
  echo "COUNTS $ok $bad"
' 2>&1 | grep -v "^Defaulted")
printf '%s\n' "$STATION" | grep -E "^  \[" | sed 's/^/    /'
counts=$(printf '%s\n' "$STATION" | awk '/^COUNTS/{print $2, $3}')
ok_n=$(set -- $counts; echo "$1"); bad_n=$(set -- $counts; echo "$2")
pass=$((pass + ${ok_n:-0}))
if [ "${bad_n:-1}" = "0" ]; then :; else fail=$((fail + ${bad_n:-1})); fi

# ---------------------------------------------------------------- 5. egress posture
head_ "4b. Knobs reach the pod, and the most recent run had every collision it computed"
if KNOBS=$("$(dirname "$0")/knob-forward-check.sh" CORRIDOR_MOUNT CORRIDOR_NCONMAX ENV_STATION_GUI 2>&1); then
  ok "knob forwarding verified (a dropped CORRIDOR_* silently trains the wrong thing)"
else
  printf '%s\n' "$KNOBS" | sed 's/^/      /'
  bad "a knob did not reach the pod -- see scripts/lib-corridor-env.sh"
fi

# A run with dropped contacts prints a climbing reward curve and writes checkpoints. Nothing looks wrong,
# and both the crash termination and the wall penalty are reading a buffer the solver truncated, so this is
# checked before anyone quotes a number from the newest run rather than after.
CONTACTS=$($K exec deploy/station -- bash -lc 'M=$(ls -1td /data/lab/logs/monitor/*/ 2>/dev/null | head -1); grep -ac MJWarp "$M/train.log" 2>/dev/null || echo 0' 2>/dev/null | tail -1)
if [ "${CONTACTS:-0}" = "0" ]; then
  ok "newest training run computed every collision (no MJWarp buffer overflow)"
else
  bad "$CONTACTS dropped-contact warnings in the newest run -- its arrivals and crash rate are fiction"
fi

head_ "4c. The grading policy exists, is frozen, and records the sensor it must be scored behind"
HOUSE=$($K exec deploy/station -- bash -lc '
  C=$(cat /data/lab/policies/house/CURRENT 2>/dev/null)
  if [ -z "$C" ]; then echo "none"; exit 0; fi
  ROW=$(grep -F "$C" /data/lab/policies/house/house.csv 2>/dev/null | tail -1)
  if [ ! -s "$C" ]; then echo "missing $C"; exit 0; fi
  [ -z "$ROW" ] && echo "unledgered $C" && exit 0
  echo "ok $(basename $C) mount=$(echo "$ROW" | cut -d, -f4) rows=$(wc -l < /data/lab/policies/house/house.csv)"' 2>/dev/null | tail -1)
case "$HOUSE" in
  ok*)  ok "house policy present and ledgered ($HOUSE)" ;;
  none) bad "no house policy frozen — every course score needs one grader (see make house, RUNBOOK 4b/6b)" ;;
  missing*) bad "CURRENT points at a checkpoint that is not there ($HOUSE)" ;;
  *) bad "CURRENT is not in the ledger, so its ToF mount is unknown ($HOUSE)" ;;
esac

head_ "5. No-egress posture (R4: the venue has no internet, and a DROP fails differently to a refusal)"
NP=$($K get networkpolicy -o custom-columns=NAME:.metadata.name --no-headers 2>/dev/null | tr -d '\r' | paste -sd, -)
if [ -n "$NP" ]; then
  ok "NetworkPolicy active: $NP"
  nt "with a block in place, any task whose assets are not mirrored dies 12 s in -- re-run offline-check per task shipped"
else
  nt "no NetworkPolicy applied (dev station: egress is on). The event build must apply one, then re-run ./scripts/offline-check.sh"
fi

# ---------------------------------------------------------------- 6. disk and backups
head_ "6. Backup and disk headroom"
BK=$($K exec deploy/station -- bash -lc 'du -sh /data/lab 2>/dev/null | cut -f1; df -h /data/lab | awk "NR==2{print \$4}"' 2>/dev/null | grep -v Defaulted | tr -d '\r')
used=$(printf '%s\n' "$BK" | sed -n 1p); free=$(printf '%s\n' "$BK" | sed -n 2p)
echo "      /data/lab using ${used:-?}, ${free:-?} free"
[ -n "$free" ] && ok "run logs and checkpoints have room (${free} free)" || nt "could not read free space"

# ---------------------------------------------------------------- optional GPU stages
if [ "$WANT_GPU" = "1" ]; then
  head_ "7. Scored rollout on the newest checkpoint (GPU -- nothing else may be running)"
  BUSY=$($K exec deploy/station -- bash -lc 'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits' 2>/dev/null | tail -1 | tr -d '\r')
  if [ "${BUSY:-0}" -gt 4000 ]; then
    nt "GPU already holds ${BUSY} MiB -- something is training. Refusing to score under contention:"
    nt "a median finish time measured next to a 2,048-env run is not the number you quote on stage."
    nt "re-run with --gpu when the GPU is quiet."
  else
    COURSE="" ./scripts/corridor-eval.sh auto 4 120 || bad "corridor-eval failed"
    pass=$((pass + 1))
  fi
fi

if [ "$WANT_SERVICES" = "1" ]; then
  head_ "8. Services + GPU-return assertion (this SCALES THE STATION and deletes in-flight runs)"
  ./scripts/services-check.sh || bad "services-check failed"
fi

# ---------------------------------------------------------------- verdict
echo
echo "=================== VERDICT ==================="
echo "  PASS=$pass FAIL=$fail NOTE=$note"
if [ "$fail" = "0" ]; then
  echo "  READY -- with $note note(s) above; the notes are the things that are true today and"
  echo "  will not be true on the day (egress on, GPU busy, GUI unproven over WebRTC)."
  exit 0
fi
echo "  NOT READY -- fix the FAILs. None of them are cosmetic: each one changes either what a"
echo "  participant sees or what a claimed number describes."
exit 1
