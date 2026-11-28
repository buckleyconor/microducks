#!/usr/bin/env bash
# Score a run AND leave a record, so a claim made on stage can be re-run next week.
#
#   ./scripts/log-result.sh jane --course /data/lab/courses/jane.json --block B3
#   ./scripts/log-result.sh baseline --ckpt auto                      # seed-derived lane
#
# Why not just keep the eval log: the thing that makes an event claim reproducible is the trio
# (course file, checkpoint, seed) sitting on one row next to the numbers. A log directory full of
# "[corridor] episodes=…" lines cannot be sorted, and "we got about 60% arrivals" cannot be re-run.
#
# The row lands in /data/lab/results.csv on the PVC (so it survives pod restarts) and the course file
# itself is copied alongside it, because the course is the participant's work product.
set -uo pipefail

NS="${NS:-microduck-gym}"
K="microk8s kubectl -n $NS"
WHO="${1:-anonymous}"; shift || true
CKPT="auto"
COURSE=""
BLOCK="-"
ENVS=8
SECS=180
SEED=7
while [ $# -gt 0 ]; do
  case "$1" in
    --ckpt) CKPT="$2"; shift 2 ;;
    --course) COURSE="$2"; shift 2 ;;
    --block) BLOCK="$2"; shift 2 ;;
    --envs) ENVS="$2"; shift 2 ;;
    --secs) SECS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    *) echo "unknown option: $1"; exit 2 ;;
  esac
done

OUT=$(COURSE="$COURSE" "$(dirname "$0")/corridor-eval.sh" "$CKPT" "$ENVS" "$SECS" "$SEED" 2>&1)
echo "$OUT"

LINE=$(printf '%s\n' "$OUT" | grep -a '\[corridor\]' | tail -1)
if [ -z "$LINE" ]; then
  echo "no [corridor] line: nothing recorded (the run failed or no episode closed)"
  exit 1
fi

# values can be negative (median_x=-0.41m) and carry units; the -? is what makes a
# duck that never leaves the pocket report a number instead of nothing.
pick() { printf '%s' "$LINE" | grep -oE "$1=-?[0-9.]+" | head -1 | cut -d= -f2; }
ARRIVED=$(pick arrived); CRASHED=$(pick crashed)
MEDIAN=$(grep -oE 'median_finish_or_death=[0-9.]+' <<<"$LINE" | cut -d= -f2)
P95=$(grep -oE ' [p]95=[0-9.]+' <<<"$LINE" | head -1 | cut -d= -f2)
MEDX=$(pick median_x); BESTX=$(pick best_x)
NARR=$(grep -oE 'arrivals: n=[0-9]+' <<<"$LINE" | cut -d= -f2)
if [ "${NARR:-0}" -gt 0 ]; then
  AMED=$(grep -oE 'median=[0-9.]+' <<<"$LINE" | tail -1 | cut -d= -f2)
  AP95=$(grep -oE 'p95=[0-9.]+' <<<"$LINE" | tail -1 | cut -d= -f2)
else
  AMED="-"; AP95="-"   # no arrivals: do not report the all-episode p95 as if it were a finish time
fi

# the actual checkpoint used, resolved the same way the eval resolves it
CKPT_RESOLVED=$(printf '%s\n' "$OUT" | grep -oE '/[^ ]+model_[0-9]+\.pt' | head -1)
COURSE_SAVED="-"
if [ -n "$COURSE" ]; then
  STAMP=$(date -u +%Y%m%d-%H%M%S)
  COURSE_SAVED="courses/$(basename "$COURSE" .json)-${STAMP}.json"
  $K exec deploy/station -- bash -lc "mkdir -p /data/lab/courses && cp '$COURSE' '/data/lab/$COURSE_SAVED'" \
    >/dev/null 2>&1
fi

ROW="$(date -u +%Y-%m-%dT%H:%M:%SZ),$BLOCK,$WHO,${CKPT_RESOLVED:-?},${COURSE_SAVED},seed$SEED,$ENVS,${ARRIVED:-?},${CRASHED:-?},${MEDIAN:-?},${P95:-?},${MEDX:-?},${BESTX:-?},${NARR:-0},${AMED:-?},${AP95:-?},$(git -C "$(dirname "$0")/.." rev-parse --short HEAD 2>/dev/null)"
HEAD="timestamp,block,who,checkpoint,course,course_key,envs,arrived_pct,crashed_pct,median_s,p95_s,median_x,best_x,arrivals_n,arrival_median_s,arrival_p95_s,git"

$K exec deploy/station -- bash -lc "
  touch /data/lab/results.csv
  [ -s /data/lab/results.csv ] || echo '$HEAD' > /data/lab/results.csv
  echo '$ROW' >> /data/lab/results.csv
  echo recorded:
  tail -2 /data/lab/results.csv" 2>&1 | grep -v "^Defaulted"
