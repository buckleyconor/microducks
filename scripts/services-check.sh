#!/usr/bin/env bash
# P4 exit criteria — are the side services actually serving, and does the GPU come back?
#
# Written so "TensorBoard is deployed" cannot be reported as "participants can see their curve".
# Three claims are checked because they fail independently:
#   the pod is up        -> not the same as reachable
#   the route answers    -> not the same as serving DATA (a path-prefix mismatch returns 200 with
#                           no runs, which is the failure a browser shows as a blank page)
#   the station gives the GPU back -> tested nowhere else, and it is what breaks when a participant's
#                                     pod is deleted and the next one must schedule
#
#   ./scripts/services-check.sh                     # services + GPU-return assertion (~2 min)
#   SKIP_GPU_RETURN=1 ./scripts/services-check.sh   # skip the station restart
set -uo pipefail

K="microk8s kubectl"
NS="${NS:-microduck-gym}"
STATION_LABEL="${STATION_LABEL:-app=microduck-station}"   # NOT app=station; the Deployment's own
                                                         # selector is the only authority on this
PASS=0; FAIL=0
ok()  { echo "  [PASS] $1"; PASS=$((PASS+1)); }
bad() { echo "  [FAIL] $1"; FAIL=$((FAIL+1)); }

NODE="$($K get nodes -o jsonpath='{.items[0].metadata.name}')"
NODE_IP="$($K get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')"
PORT="$($K -n ingress get svc traefik -o jsonpath='{.spec.ports[?(@.port==80)].nodePort}' 2>/dev/null)"
PORT="${PORT:-80}"
BASE="http://${NODE_IP}:${PORT}/tensorboard"

sum_gpu() {
  # Counted from pod requests on THIS node, not from node.allocatable: allocatable is capacity and
  # never changes, so watching it would report "GPU returned" from the first sample and pass without
  # deleting anything.
  $K get pods -A -o json 2>/dev/null | python3 -c '
import json, sys
node, total = sys.argv[1], 0
for p in json.load(sys.stdin)["items"]:
    if p["spec"].get("nodeName") != node:
        continue
    if p.get("status", {}).get("phase") not in ("Running", "Pending"):
        continue
    for c in p["spec"]["containers"]:
        res = c.get("resources") or {}
        q = (res.get("limits") or {}).get("nvidia.com/gpu") \
            or (res.get("requests") or {}).get("nvidia.com/gpu") or 0
        try:
            total += int(q)
        except Exception:
            pass
print(total)' "$NODE"
}

wait_gpu() {   # $1 = expected total, $2 = seconds
  local deadline=$(( $(date +%s) + $2 ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    [ "$(sum_gpu)" = "$1" ] && return 0
    sleep 5
  done
  return 1
}

echo "== 1. viewer is running, and is not holding a GPU"
POD="$($K -n "$NS" get pods -l app=tensorboard -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)"
[ -n "$POD" ] && ok "tensorboard pod present (${POD})" || bad "no tensorboard pod — run: make services"
READY="$($K -n "$NS" get pods -l app=tensorboard -o jsonpath='{.items[0].status.containerStatuses[0].ready}' 2>/dev/null)"
[ "$READY" = "true" ] && ok "container ready" || bad "container not ready"
GPU_REQ="$($K -n "$NS" get deploy tensorboard -o jsonpath='{.spec.template.spec.containers[0].resources.limits.nvidia\.com/gpu}' 2>/dev/null)"
[ -z "$GPU_REQ" ] && ok "viewer requests no GPU (the station's card stays free)" \
                  || bad "tensorboard requests ${GPU_REQ} GPU — it will starve the station"

echo
echo "== 2. the route answers AND serves run data"
CODE="$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "${BASE}/")"
[ "$CODE" = "200" ] && ok "GET ${BASE}/ -> 200" || bad "GET ${BASE}/ -> ${CODE} (route/ingress problem)"
RUNS_JSON="$(curl -s --max-time 20 "${BASE}/data/runs")"
RUNS="$(printf '%s' "$RUNS_JSON" | python3 -c 'import json,sys
try:
    print(len(json.load(sys.stdin)))
except Exception:
    print(-1)' 2>/dev/null)"
if [ "${RUNS:-0}" -ge 1 ] 2>/dev/null; then
  ok "TensorBoard sees ${RUNS} run(s) on the station volume"
  printf '%s' "$RUNS_JSON" | python3 -c 'import json,sys
for r in json.load(sys.stdin)[:6]:
    print("        " + r.replace("/logs/rsl_rl/", ""))' 2>/dev/null
else
  bad "/data/runs returned no runs (got: $(printf '%s' "$RUNS_JSON" | head -c 70)) — 200 with no data is the path-prefix/volume failure mode"
fi
RO="$($K -n "$NS" get deploy tensorboard -o jsonpath='{.spec.template.spec.containers[0].volumeMounts[0].readOnly}' 2>/dev/null)"
[ "$RO" = "true" ] && ok "run logs mounted read-only" || bad "run logs are WRITABLE in the viewer"

echo
echo "== 3. GPU return after the station goes away"
if [ "${SKIP_GPU_RETURN:-0}" = "1" ]; then
  echo "  [ .. ] skipped (SKIP_GPU_RETURN=1)"
else
  BEFORE="$(sum_gpu)"
  echo "  scaling station to 0 (allocated GPUs now: ${BEFORE})..."
  $K -n "$NS" scale deploy/station --replicas=0 >/dev/null 2>&1
  # Poll allocation rather than pod-deletion events: a stale Failed pod from an old ReplicaSet is
  # never deleted by a scale-down, so `wait --for=delete` on the label hangs forever.
  if wait_gpu 0 240; then ok "GPU released after station delete (allocated ${BEFORE} -> 0)"
  else bad "GPU still allocated after station delete (allocated $(sum_gpu))"; fi
  echo "  scaling back to 1..."
  $K -n "$NS" scale deploy/station --replicas=1 >/dev/null 2>&1
  if $K -n "$NS" rollout status deploy/station --timeout=900s >/dev/null 2>&1; then
    AFTER="$(sum_gpu)"
    [ "${AFTER}" = "1" ] && ok "station rescheduled and holds the GPU again (allocated ${AFTER})" \
                        || bad "station back up but GPU allocation is ${AFTER}"
    if $K -n "$NS" wait --for=condition=Ready pod -l "$STATION_LABEL" --timeout=300s >/dev/null 2>&1; then
      ok "station Ready again (re-run 'make check' for the full 15 assertions)"
    else
      # `wait` on the label also waits for any Failed leftover pod, so fall back to a live check.
      if $K -n "$NS" exec deploy/station -- true >/dev/null 2>&1; then
        ok "station executable again (label-scoped wait blocked by a stale pod, not by the station)"
      else
        bad "station did not come back — run: make station"
      fi
    fi
  else
    bad "station did not roll out after rescale — run: make station"
  fi
fi

echo
echo "== Summary"
echo "  PASS=${PASS} FAIL=${FAIL}"
[ "$FAIL" -eq 0 ] || exit 1
