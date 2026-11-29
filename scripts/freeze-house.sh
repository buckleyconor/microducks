#!/usr/bin/env bash
# Freeze a checkpoint as THE house policy: the fixed policy every participant course is graded against, and
# the one participants fine-tune from during their block.
#
#   ./scripts/freeze-house.sh /workspace/isaaclab/logs/rsl_rl/.../model_599.pt --iters 600 --mount shipping
#   ./scripts/freeze-house.sh --show
#
# Why this is a script and not a symlink someone makes once: the house policy is the station's measurement
# instrument. Two courses scored by two different policies do not have comparable scores, and nothing in the
# numbers says so -- they both look like arrival rates. And a policy that was trained *on the scoring lane*
# has rehearsed one layout, so it would grade every course against a duck that has seen that homework.
#
# The remote half lives in a copied file with positional arguments. The first version of this script built
# the remote command by nesting quotes inside `bash -lc "..."`; it failed with "unexpected EOF while looking
# for matching `'". Because bash parses the whole -c string before running any of it, the freeze *looked*
# like it had worked (the frozen path was printed from a leftover run) while the provenance ledger stayed
# empty -- which is precisely the failure this script exists to prevent.
set -uo pipefail

NS="${NS:-microduck-gym}"
K="microk8s kubectl -n $NS"
HOUSE_DIR=/data/lab/policies/house
LEDGER=$HOUSE_DIR/house.csv

SHOW=0
CKPT=""
ITERS="?"
MOUNT="shipping"
POOL="yes"
NOTE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --show) SHOW=1; shift ;;
    --iters) ITERS="$2"; shift 2 ;;
    --mount) MOUNT="$2"; shift 2 ;;
    --fixed-course) POOL="no"; shift ;;
    --note) NOTE="$2"; shift 2 ;;
    *) CKPT="$1"; shift ;;
  esac
done

if [ "$SHOW" = 1 ]; then
  $K exec deploy/station -- bash -lc "
    echo 'current house policy (path only):'; cat $HOUSE_DIR/CURRENT 2>/dev/null | sed 's/^/  /' || echo '  (none frozen)'
    echo; echo 'ledger, header: timestamp,checkpoint_path,iters,mount,trained_on_pool,note'
    cat $LEDGER 2>/dev/null | sed 's/^/  /' || echo '  (empty)'" 2>&1 | grep -v Defaulted
  exit 0
fi

[ -n "$CKPT" ] || { echo "usage: $0 <checkpoint in the pod> [--iters N] [--mount shipping|forward] [--fixed-course] [--note '...'] | $0 --show"; exit 2; }

if [ "$POOL" = "no" ]; then
  echo "  refusing to freeze a fixed-course policy: it memorised one lane, and every course would be graded"
  echo "  against a duck that has seen that homework. Retrain on the random pool (CORRIDOR_FIXED=0)."
  exit 1
fi

REMOTE=/tmp/freeze-house-remote.sh
cat > "$REMOTE" <<'REMOTE'
set -e
CKPT="$1"; ITERS="$2"; MOUNT="$3"; POOL="$4"; NOTE="$5"
HOUSE_DIR=/data/lab/policies/house
test -f "$CKPT" || { echo "  checkpoint not found in the station: $CKPT"; exit 1; }
mkdir -p "$HOUSE_DIR"
ITER=$(basename "$CKPT" .pt | tr -dc 0-9)
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
DEST="$HOUSE_DIR/${STAMP}_model_${ITER}.pt"
cp "$CKPT" "$DEST"
test -s "$DEST" || { echo "  copy came out empty"; exit 1; }
# Carry the agent cfg with the weights. A frozen policy deliberately has no params/ directory beside it -- that
# is the point of copying it out of the run directory, so the grading artifact cannot be overwritten by the
# next run -- but `OnPolicyRunner` still needs a network definition to rebuild the policy, and a viewer that
# cannot load the checkpoint is not a demo. `scripts/gui-play.py` looks for exactly this filename, and falls
# back to the task's registered cfg (what `isaaclab play` and therefore scoring use) if it is missing.
AGENT="$(dirname "$CKPT")/params/agent.yaml"
if [ -f "$AGENT" ]; then
  cp "$AGENT" "$HOUSE_DIR/${STAMP}_model_${ITER}_agent.yaml"
  echo "  agent cfg sidecar: ${STAMP}_model_${ITER}_agent.yaml"
else
  echo "  NOTE: no params/agent.yaml beside $CKPT; viewers will fall back to the registered task cfg"
fi
# CURRENT holds the path and nothing else, so `$(cat CURRENT)` is directly usable as an argument.
# Provenance goes in the ledger, where it can be read but cannot be interpolated into a command by accident.
echo "$DEST" > "$HOUSE_DIR/CURRENT"
printf '%s,%s,%s,%s,%s,%s\n' "$STAMP" "$DEST" "$ITER" "$MOUNT" "$POOL" "$NOTE" >> "$HOUSE_DIR/house.csv"
echo "  frozen: $DEST"
echo "  provenance: iters=$ITERS mount=$MOUNT trained_on_pool=$POOL note=$NOTE"
echo "  ledger rows: $(wc -l < "$HOUSE_DIR/house.csv")"
echo "  use it:   CKPT=\$(cat /data/lab/policies/house/CURRENT) ./scripts/corridor-train.sh station-gui 100"
REMOTE

# `kubectl cp` addresses a pod, not a deployment -- `cp ... deploy/station:...` fails with
# "pods \"station\" not found", which looks like a dead station rather than a wrong argument.
POD=$($K get pods -l app=microduck-station -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
[ -n "$POD" ] || { echo "  no station pod found (label app=microduck-station)"; exit 1; }
$K cp "$REMOTE" "$POD:/tmp/freeze-house-remote.sh" 2>&1 | grep -v Defaulted
$K exec "$POD" -- bash /tmp/freeze-house-remote.sh "$CKPT" "$ITERS" "$MOUNT" "$POOL" "$NOTE" 2>&1 | grep -v Defaulted
