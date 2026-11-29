#!/usr/bin/env bash
# Freeze a checkpoint as THE house policy: the one fixed policy every participant course is graded against,
# and the one participants fine-tune from during their block.
#
#   ./scripts/freeze-house.sh /workspace/isaaclab/logs/rsl_rl/.../model_599.pt --iters 600 --mount shipping
#   ./scripts/freeze-house.sh --show
#
# Why this is a script and not a symlink someone makes once: the house policy is the station's measurement
# instrument. If two courses are scored by different policies, their scores are not comparable, and nothing
# about the numbers says so — they both look like arrival rates. And a policy that trained *on the scoring
# lane* has memorised that lane, which would grade every participant against a duck that has seen the
# homework. So the freeze records what the policy was trained on, and refuses the ones that were trained
# fixed-to-one-course.
set -uo pipefail

NS="${NS:-microduck-gym}"
K="microk8s kubectl -n $NS"
HOUSE_DIR=/data/lab/policies/house
POINTER=$HOUSE_DIR/CURRENT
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
    echo 'current house policy:'; cat $POINTER 2>/dev/null | sed 's/^/  /' || echo '  (none frozen)';
    echo '  ledger header: timestamp,checkpoint_path,iters,mount,pool,note';
    echo; echo 'ledger:'; column -s, -t $LEDGER 2>/dev/null | sed 's/^/  /' || cat $LEDGER 2>/dev/null || echo '  (empty)'" 2>&1 | grep -v Defaulted
  exit 0
fi

[ -n "$CKPT" ] || { echo "usage: $0 <checkpoint in the pod> [--iters N] [--mount shipping|forward] [--fixed-course] [--note '...'] | $0 --show"; exit 2; }

# Refuse a policy that trained on one fixed lane. This is not pedantry: the scoring lane is derived from a
# seed, so a fixed-lane policy has rehearsed the exact layout several courses will be graded on, and its
# arrival rate would rank courses that happen to resemble its homework.
if [ "$POOL" = "no" ]; then
  echo "  refusing to freeze a fixed-course policy: it has memorised one lane, and every course would be"
  echo "  graded against a duck that has seen that homework."
  exit 1
fi

$K exec deploy/station -- bash -lc "
  set -e
  test -f '$CKPT' || { echo '  checkpoint not found in the station: $CKPT'; exit 1; }
  mkdir -p $HOUSE_DIR
  ITER=\$(basename '$CKPT' .pt | tr -dc 0-9)
  STAMP=\$(date -u +%Y%m%dT%H%M%SZ)
  DEST=$HOUSE_DIR/\${STAMP}_model_\${ITER}.pt
  cp '$CKPT' \"\$DEST\"
  ls -1 $HOUSE_DIR | grep -c '^' > /dev/null
  printf '%s\n' \"\$DEST  iters=$ITERS  mount=$MOUNT  pool=$POOL  note=$NOTE\" > $POINTER
  printf '%s,%s,%s,%s,%s,%s\n' \"\$STAMP\" \"\$DEST\" \"\$ITER\" '$MOUNT' '$POOL' '$NOTE' >> $LEDGER
  echo \"  frozen: \$DEST\"
  echo \"  pointer: $POINTER\"
  echo '  participants and scoring both read:  CORRIDOR_HOUSE_CKPT=\$(cat $POINTER | awk \"{print \\\$1}\")\"
" 2>&1 | grep -v Defaulted
