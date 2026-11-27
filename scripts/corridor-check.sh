#!/usr/bin/env bash
# Does the corridor task exist, and does the pod have the same bytes as the repo? No GPU, ~15 s.
#
# The second question is the one that saves time. tasks/ reaches the pod through a hostPath mount,
# so an edit lands instantly -- and so does a half-written file, or a file the pod read before the
# editor flushed. Checking the checksum is cheaper than the 40 seconds and one confusing traceback
# that a stale module costs.
set -uo pipefail

NS=microduck-gym
HERE="$(cd "$(dirname "$0")/.." && pwd)"
pass=0; fail=0
ok()  { echo "  [PASS] $1"; pass=$((pass+1)); }
bad() { echo "  [FAIL] $1"; fail=$((fail+1)); }

in_pod() { microk8s kubectl -n "$NS" exec deploy/station -- bash -lc "$1" 2>/dev/null; }
in_pod_noisy() { microk8s kubectl -n "$NS" exec deploy/station -- bash -lc "$1" 2>&1; }

echo "== corridor task check"

# 1. The validator is the rule both the designer and the simulator run, so it is tested first and
#    tested on the host: it must not need Isaac to answer "can the duck get through".
if (cd "$HERE/tasks" && python3 -m microduck_gym.corridor selftest > /tmp/corridor-selftest.log 2>&1); then
  ok "passability validator selftest ($(grep -c '\[PASS\]' /tmp/corridor-selftest.log) cases)"
else
  bad "passability validator selftest -- see /tmp/corridor-selftest.log"
  tail -5 /tmp/corridor-selftest.log | sed 's/^/         /'
fi

# 2. Same bytes on both sides of the mount.
for rel in microduck_gym/corridor.py microduck_gym/corridor_env.py sitecustomize.py; do
  want=$(sha256sum "$HERE/tasks/$rel" | cut -c1-16)
  have=$(in_pod "[ -f /data/lab-tasks/$rel ] && sha256sum /data/lab-tasks/$rel | cut -c1-16 || echo missing")
  if [ "$have" = "$want" ]; then ok "pod has repo bytes for $rel"; else bad "$rel: pod=$have repo=$want"; fi
done

# 3. Registration must happen with nothing but PYTHONPATH -- that is the entire integration, and it
#    has to work without importing isaaclab (the Kit app is not up yet at interpreter start).
reg=$(in_pod "cd /tmp && PYTHONPATH=/data/lab-tasks python3 -c '
import gymnasium
k=\"IsaacContrib-Corridor-MicroDuck\"
print(\"yes\" if k in gymnasium.registry else \"no\")
'")
if [ "$reg" = "yes" ]; then ok "task id registers from PYTHONPATH alone"; else bad "task id not registered (got: $reg)"; fi

# 4. The reward the event displays must be the reward the policy is optimised. This one runs from a
#    file (scripts/probe-progress.py), not from a snippet nested through kubectl + bash -lc: a probe
#    that fails as an empty string with its traceback swallowed is not a probe.
prog=$(in_pod_noisy "cd /tmp && PYTHONPATH=/data/lab-tasks python3 /data/lab-scripts/probe-progress.py" | tail -1)
if [ "$prog" = "0.00 0.50 1.00" ]; then
  ok "progress reads 0.00 / 0.50 / 1.00 at start / middle / finish"
else
  bad "progress along the lane is wrong (got: $prog)"
fi

echo
echo "== $pass PASS / $fail FAIL"
echo "Next: ./scripts/corridor-train.sh station-gui 2   # 2-iteration smoke, ~2 min"
[ "$fail" = 0 ]
