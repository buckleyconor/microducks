#!/usr/bin/env bash
# R4 — the no-egress acceptance test: prove a station can PLAY and TRAIN with the internet gone.
#
# Every offline-readiness claim in the spec (assets staged, walker cached, props downloaded, no NGC
# key needed) was written before a training run had ever completed on this box. This is the test that
# turns those into a measured statement, and it is the difference between "we cached things" and
# "nothing on the day depends on the venue's wifi".
#
# Structure, in the order that matters:
#   1. cut egress with a NetworkPolicy (same API Charmed K8s will use — not host iptables)
#   2. PROVE it is cut, with a control probe, before believing anything downstream. A test whose
#      blocking silently failed reports "offline run succeeded" while it was online the whole time.
#   3. play  (fetch-walker.sh: loads the cached walker, records a clip, fails if no mp4)
#   4. train (train-warm.sh, short: warm start from cache, a few iterations)
#   5. remove the policy and prove egress is back, so a "successful" test never leaves a station
#      that the next participant cannot use
#
#   ./scripts/offline-check.sh            # ~8 min, station restarts nothing
set -uo pipefail

K="microk8s kubectl"
NS="${NS:-microduck-gym}"
POLICY="${POLICY:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." >/dev/null && pwd)/k8s/infra/networkpolicy-offline-test.yaml}"
TRAIN_ENVS="${TRAIN_ENVS:-1024}"
TRAIN_ITERS="${TRAIN_ITERS:-10}"
PASS=0; FAIL=0
ok()  { echo "  [PASS] $1"; PASS=$((PASS+1)); }
bad() { echo "  [FAIL] $1"; FAIL=$((FAIL+1)); }

cleanup() {
  echo
  echo "== restoring egress"
  $K delete networkpolicy station-offline-test -n "$NS" --ignore-not-found >/dev/null 2>&1
  sleep 6
  RESTORED="$($K -n "$NS" exec deploy/station -- bash -lc \
    'timeout 8 curl -s -o /dev/null -w "%{http_code}" https://omniverse-content-production.s3.us-west-2.amazonaws.com/Assets/Isaac/6.2/ 2>/dev/null || echo BLOCKED' \
    2>/dev/null | tail -1)"
  # Any HTTP status means traffic flows. This S3 bucket root answers 404 to an unkeyed listing, so
  # asserting 200 here reported "egress still blocked" after a perfectly successful restore — the
  # test's own teardown crying wolf is exactly the kind of thing that trains people to ignore it.
  if [ "$RESTORED" != "BLOCKED" ] && [ "$RESTORED" != "000" ] && [ -n "$RESTORED" ]; then
    echo "  [ok ] egress restored (S3 answered HTTP $RESTORED)"
  else
    echo "  [!! ] egress STILL blocked — delete the policy manually:"
    echo "        microk8s kubectl -n $NS delete networkpolicy station-offline-test"
  fi
}
trap cleanup EXIT

blocked() {   # $1 = url  -> 0 if unreachable
  local code
  code="$($K -n "$NS" exec deploy/station -- bash -lc "timeout 8 curl -s -o /dev/null -w '%{http_code}' '$1' 2>/dev/null || echo BLOCKED" 2>/dev/null | tail -1)"
  [ "$code" = "BLOCKED" ] || [ "$code" = "000" ]
}

echo "== 0. preconditions (cache must be warm, or this tests the wrong thing)"
$K -n "$NS" exec deploy/station -- bash -lc 'test -d /workspace/isaaclab/.pretrained_checkpoints' >/dev/null 2>&1 \
  && ok "pretrained checkpoint cache present" || bad "no walker cache — run fetch-walker.sh online first"
$K -n "$NS" exec deploy/station -- bash -lc 'ls /workspace/isaaclab/assets/simready/*/' >/dev/null 2>&1 \
  && ok "SimReady props staged on the volume" || bad "SimReady assets missing from the volume"
# The asset mirror is the difference between "offline" and "waiting for S3". Assert it BEFORE
# cutting egress, because a missing mirror under a DROP-style block does not error: it hangs.
MIRROR="$($K -n "$NS" exec deploy/station -- bash -lc 'echo "${ISAACSIM_ASSET_ROOT:-}"' 2>/dev/null | tail -1)"
if [ -n "$MIRROR" ] && $K -n "$NS" exec deploy/station -- bash -lc \
     "test -s '$MIRROR'/Isaac/IsaacLab/Robots/PollenRobotics/MicroDuck/microduck_walk_backlash.usd" >/dev/null 2>&1; then
  ok "asset mirror present and referenced (ISAACSIM_ASSET_ROOT=$MIRROR)"
else
  bad "no asset mirror — build it first: microk8s kubectl -n $NS exec deploy/station -- bash /data/lab-scripts/fetch-mirror.sh"
  echo "  (with egress cut and no mirror, play does not fail — it sits in SYN_SENT. That is the finding.)"
  exit 1
fi

echo
echo "== 1. cut egress"
$K apply -f "$POLICY" >/dev/null 2>&1 || { bad "could not apply $POLICY"; exit 1; }
sleep 8
ok "NetworkPolicy applied (station pod, Egress, DNS only)"

echo
echo "== 2. control probe — is egress ACTUALLY gone?"
GATE=1
for u in https://omniverse-content-production.s3.us-west-2.amazonaws.com/Assets/Isaac/6.2/ \
         https://pypi.org/simple/ \
         https://nvcr.io/v2/; do
  if blocked "$u"; then ok "blocked: ${u#https://}"
  else bad "STILL REACHABLE: $u — the policy is not enforced, so any later PASS would be meaningless"; GATE=0; fi
done
$K -n "$NS" exec deploy/station -- bash -lc 'getent hosts kubernetes.default.svc.cluster.local >/dev/null 2>&1 && echo ok' 2>/dev/null | grep -q ok \
  && ok "cluster DNS still resolves (we cut egress, not service discovery)" || bad "cluster DNS broken — policy is broader than intended"
if [ "$GATE" = "0" ]; then
  echo
  echo "  Aborting: on a cluster whose CNI does not enforce NetworkPolicy, this test cannot be run"
  echo "  this way. Do not report the remaining steps as offline-verified."
  exit 1
fi

echo
echo "== 3. play offline (cached walker + local assets, records a clip)"
# A hard cap, not a hope: the failure this test exists to catch is a SILENT HANG, and a test that
# waits forever for it reports nothing at all.
PLAY_TIMEOUT="${PLAY_TIMEOUT:-420}"
$K -n "$NS" exec deploy/station -- bash -lc 'touch /tmp/offline-play.marker' >/dev/null 2>&1
PLAYLOG="$($K -n "$NS" exec deploy/station -- bash -lc \
  "timeout ${PLAY_TIMEOUT} bash /data/lab-scripts/fetch-walker.sh 2>&1; echo \"exit=\$?\"" | tail -25)"
if printf '%s' "$PLAYLOG" | grep -q "exit=124"; then
  bad "play STALLED under ${PLAY_TIMEOUT}s offline — the usual cause is an asset still resolving to a remote URL (ISAACSIM_ASSET_ROOT / mirror completeness)"
  printf '%s\n' "$PLAYLOG" | tail -4 | sed 's/^/        /'
elif printf '%s' "$PLAYLOG" | grep -q "OK: walker loaded"; then
  ok "play completed offline and recorded"
  printf '%s\n' "$PLAYLOG" | grep -E 'collected videos|48K|[0-9]+K  /data' | head -3 | sed 's/^ */        /'
else
  bad "play failed offline — a real finding, not a flake:"
  printf '%s\n' "$PLAYLOG" | grep -iE "error|Traceback|download|http|unable to find" | tail -6 | sed 's/^/        /'
fi

echo
echo "== 4. train offline (${TRAIN_ENVS} envs x ${TRAIN_ITERS} iters, warm start from cache)"
TRAIN_TIMEOUT="${TRAIN_TIMEOUT:-420}"
TRAINOUT="$($K -n "$NS" exec deploy/station -- bash -lc \
  "ENV_STATION_FULL=$TRAIN_ENVS timeout ${TRAIN_TIMEOUT} bash /data/lab-scripts/train-warm.sh station-full $TRAIN_ITERS 2>&1; echo \"exit=\$?\"" | tail -40)"
if printf '%s' "$TRAINOUT" | grep -q "exit=124"; then
  bad "training STALLED under ${TRAIN_TIMEOUT}s offline — same cause as a stalled play: a remote asset reference"
elif printf '%s' "$TRAINOUT" | grep -qE "run finished rc=0"; then
  ok "training run completed offline"
  printf '%s' "$TRAINOUT" | grep -E "warm start|steady-state|peak VRAM" | sed 's/^ */        /'
else
  bad "training failed offline:"
  printf '%s\n' "$TRAINOUT" | grep -iE "error|Traceback|download|Could not|resolve" | tail -8 | sed 's/^/        /'
fi

echo
echo "== 5. artifacts from the offline runs actually exist"
NEWVID="$($K -n "$NS" exec deploy/station -- bash -lc 'find /data/lab/videos -name "*.mp4" -newer /tmp/offline-play.marker 2>/dev/null | wc -l' 2>/dev/null | tail -1)"
[ "${NEWVID:-0}" -ge 1 ] && ok "offline play produced ${NEWVID} clip(s)" || bad "offline play produced no clips"
ROWS="$($K -n "$NS" exec deploy/station -- bash -lc 'tail -1 /data/lab/logs/calibration.tsv | cut -f6,9,12' 2>/dev/null | tail -1)"
printf '        newest calibration row (iters, s/iter, rc): %s\n' "${ROWS:-none}"

echo
echo "== Summary (offline)"
echo "  PASS=${PASS} FAIL=${FAIL}"
[ "$FAIL" -eq 0 ] || exit 1
