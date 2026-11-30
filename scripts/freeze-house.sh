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
USE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --show) SHOW=1; shift ;;
    --use) USE="$2"; shift 2 ;;
    --iters) ITERS="$2"; shift 2 ;;
    --mount) MOUNT="$2"; shift 2 ;;
    --fixed-course) POOL="no"; shift ;;
    --note) NOTE="$2"; shift 2 ;;
    *) CKPT="$1"; shift ;;
  esac
done

# Rollback: point the station's instrument back at an earlier frozen policy.
#
# Freezes are append-only -- the checkpoint is copied out of its run directory into the house directory with a
# timestamp prefix, and nothing in this script ever deletes one -- so "undo the freeze" is not a restore, it is
# re-pointing CURRENT and recording that it happened. Recording matters: `corridor-train.sh` looks up a
# checkpoint's ToF mount with `grep -F <path> house.csv | tail -1`, so the rollback row must carry the original
# mount in column 4 or the next fine-tune silently loses its sensor guard.
if [ -n "$USE" ]; then
  REMOTE_USE=/tmp/repoint-house-remote.sh
  cat > "$REMOTE_USE" <<'REMOTE_USE'
set -e
USE="$1"; NOTE_EXTRA="$2"
HOUSE_DIR=/data/lab/policies/house
LEDGER=$HOUSE_DIR/house.csv
case "$USE" in
  /*) DEST="$USE" ;;
  *) DEST=$(grep -F "$USE," "$LEDGER" 2>/dev/null | tail -1 | cut -d, -f2) ;;
esac
[ -n "$DEST" ] || { echo "  nothing frozen matches '$USE'; ledger rows:"; cut -d, -f1,2 "$LEDGER" | sed 's/^/    /'; exit 1; }
test -s "$DEST" || { echo "  frozen file is missing or empty: $DEST"; exit 1; }
ROW=$(grep -F "$DEST," "$LEDGER" | tail -1)
[ -n "$ROW" ] || { echo "  $DEST has no ledger row, so its provenance (mount especially) is unknown."; exit 1; }
PREV=$(cat "$HOUSE_DIR/CURRENT" 2>/dev/null | tr -d '\r')
if [ "$PREV" = "$DEST" ]; then echo "  already current: $DEST"; exit 0; fi
# Take the provenance columns from the original row rather than from the filename: DEST is the *frozen* name
# (20261130T145830Z_model_598.pt), and `tr -dc 0-9` over that yields 20261130145830598 as an iteration count.
ITER=$(echo "$ROW" | cut -d, -f3)
MOUNT=$(echo "$ROW" | cut -d, -f4)
POOLV=$(echo "$ROW" | cut -d, -f5)
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
echo "$DEST" > "$HOUSE_DIR/CURRENT"
printf '%s,%s,%s,%s,%s,%s\n' "$STAMP" "$DEST" "$ITER" "$MOUNT" "$POOLV" \
  "RE-POINTED as the grader (was ${PREV:-none}); original row: $ROW; $NOTE_EXTRA" >> "$LEDGER"
echo "  current policy: $DEST"
echo "  mount: $MOUNT (carried from the original row)"
echo "  ledger rows: $(wc -l < "$LEDGER")"
echo "  NB: scores taken while the other policy was current were measured against a different duck;"
echo "      results.csv names the checkpoint per row, so they can be told apart but not compared."
REMOTE_USE
  POD=$($K get pods -l app=microduck-station -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
  [ -n "$POD" ] || { echo "  no station pod found (label app=microduck-station)"; exit 1; }
  $K cp "$REMOTE_USE" "$POD:/tmp/repoint-house-remote.sh" 2>&1 | grep -v Defaulted
  $K exec "$POD" -- bash /tmp/repoint-house-remote.sh "$USE" "$NOTE" 2>&1 | grep -v Defaulted
  exit $?
fi

if [ "$SHOW" = 1 ]; then
  $K exec deploy/station -- bash -lc "
    echo 'current house policy (path only):'; cat $HOUSE_DIR/CURRENT 2>/dev/null | sed 's/^/  /' || echo '  (none frozen)'
    echo; echo 'ledger, header: timestamp,checkpoint_path,iters,mount,trained_on_pool,note'
    cat $LEDGER 2>/dev/null | sed 's/^/  /' || echo '  (empty)'" 2>&1 | grep -v Defaulted
  exit 0
fi

[ -n "$CKPT" ] || { echo "usage: $0 <checkpoint in the pod> [--iters N] [--mount shipping|forward] [--fixed-course] [--note '...']
       $0 --use <timestamp|path> [--note '...']   # roll the grader back to an earlier freeze
       $0 --show"; exit 2; }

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
echo "  grades with: \$(cat /data/lab/policies/house/CURRENT)   (course-score.sh picks this up by default)"
echo "  NB: participants warm-start from \$(cat /data/lab/policies/house/WARM_START), NOT from CURRENT -"
echo "        the preload is deliberately one block behind so a block still has a gain to earn."
REMOTE

# `kubectl cp` addresses a pod, not a deployment -- `cp ... deploy/station:...` fails with
# "pods \"station\" not found", which looks like a dead station rather than a wrong argument.
POD=$($K get pods -l app=microduck-station -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
[ -n "$POD" ] || { echo "  no station pod found (label app=microduck-station)"; exit 1; }
$K cp "$REMOTE" "$POD:/tmp/freeze-house-remote.sh" 2>&1 | grep -v Defaulted
$K exec "$POD" -- bash /tmp/freeze-house-remote.sh "$CKPT" "$ITERS" "$MOUNT" "$POOL" "$NOTE" 2>&1 | grep -v Defaulted
