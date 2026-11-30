#!/usr/bin/env bash
# Score one participant's course end to end: legality + difficulty preview, a scored rollout against a
# fixed checkpoint, and a number they can be ranked on.
#
#   ./scripts/course-score.sh jane /data/lab/courses/jane.json --block B3
#   ./scripts/course-score.sh baseline --seed-derived            # the reference lane, for comparison
#
# Two stages on purpose. The preview runs the validator before any GPU time is spent, so a participant
# who placed a prop in the launch pocket hears it in one second rather than after a 17-minute training
# run that refuses to load the course. The card runs afterwards and is computed only from measured
# numbers, because the honest headline for this station (the duck arrives about once in eight and cannot
# see the props it hits — notes/TOF-MOUNT.md) is a claim we have to be able to re-run, not narrate.
#
# NB: never run this while another participant is training on the station. The rollout is a `play`
# session: it does not kill their run, it just slows it down and slows itself down, and a score measured
# under contention is not the score.
set -uo pipefail

NS="${NS:-microduck-gym}"
K="microk8s kubectl -n $NS"
HERE="$(cd "$(dirname "$0")" && pwd)"

WHO="${1:-anonymous}"; shift || true
COURSE=""
SEED_DERIVED=0
BLOCK="-"
# The leaderboard number must come from one fixed policy, not from each participant's own run — otherwise
# a course's score is partly the participant's training luck, and two courses are not comparable. This used
# to default to `auto`, which quietly contradicted the promise the runbook makes out loud: with a rehearsal
# run sitting in the logs directory, `auto` graded the whole board with an unfrozen duck from somebody's
# block. The default is now house/CURRENT, resolved below; `--ckpt auto` still works and now has to be typed.
CKPT="${CORRIDOR_HOUSE_CKPT:-}"

# The house ledger records which ToF mount the reference policy was trained behind, because the sensor is
# part of the policy's input: score a forward-mount policy through the shipping mount and it is being graded
# on an observation it has never received, which produces a plausible-looking number about a different robot.
# So the mount follows the checkpoint unless the operator set CORRIDOR_MOUNT deliberately.
HOUSE_LEDGER=/data/lab/policies/house/house.csv
# 128, not 8. Every published number in this project is a 128-env score, and an 8-env card moves in steps of
# 12.5% — a card whose whole job is ranking courses cannot be printed at that resolution. Pass --envs 8
# deliberately when you just want to see something move.
ENVS=128
SECS=180
SEED=7
while [ $# -gt 0 ]; do
  case "$1" in
    --block) BLOCK="$2"; shift 2 ;;
    --ckpt) CKPT="$2"; shift 2 ;;
    --envs) ENVS="$2"; shift 2 ;;
    --secs) SECS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --seed-derived) SEED_DERIVED=1; shift ;;
    *) COURSE="$1"; shift ;;
  esac
done

if [ -z "$COURSE" ] && [ "$SEED_DERIVED" = 0 ]; then
  echo "usage: $0 <who> <course.json on the PVC> [--block B3] | $0 <who> --seed-derived"
  exit 2
fi

# ---------------------------------------------------------------- 1. legality + difficulty, before GPU
if [ -n "$COURSE" ]; then
  echo "== stage 1: is the course legal, and how hard does the validator think it is"
  LOCAL=/tmp/course-score-$$.json
  if ! $K exec deploy/station -- cat "$COURSE" > "$LOCAL" 2>/dev/null || [ ! -s "$LOCAL" ]; then
    echo "   cannot read $COURSE from the station — wrong path, or the file was never saved"
    rm -f "$LOCAL"; exit 1
  fi
  if ! CORRIDOR_TASKS_PATH="$HERE/../tasks" python3 "$HERE/course-score.py" preview --course-file "$LOCAL"; then
    echo
    echo "   refusing to score an illegal course: the simulator would refuse to load it too, and a"
    echo "   training run against it fails 17 minutes later with the same sentence you just got."
    rm -f "$LOCAL"; exit 1
  fi
  rm -f "$LOCAL"
else
  echo "== stage 1 skipped: seed-derived reference lane (no course file to validate)"
fi

# ---------------------------------------------------------------- 2. measured rollout + the record row
echo
echo "== stage 2: scored rollout (this is the slow part, ~$((SECS / 60 + 3)) min including Kit boot)"
# Named out loud because it is the fairness of the whole exercise: every course on the board is graded by
# this one policy, so a score ranks courses rather than training runs.
if [ -z "$CKPT" ]; then
  CKPT=$("$HERE/house-current.sh" 2>/dev/null | tail -1)
  if [ -z "$CKPT" ]; then
    CKPT=auto
    echo "   [warn] house/CURRENT is empty, so there is no frozen grader to score against."
    echo "          Falling back to the newest checkpoint: every card printed this way is a development"
    echo "          number. Freeze one first: make house CKPT=<ckpt> ITERS=<n> MOUNT=<mount>"
  fi
fi
if [ "$CKPT" = "auto" ]; then
  echo "   reference policy: NEWEST checkpoint (development mode — not a leaderboard grading policy)"
else
  echo "   reference policy: $CKPT"
  TRAINED_MOUNT=$($K exec deploy/station -- bash -lc \
    "grep -F '$CKPT' $HOUSE_LEDGER 2>/dev/null | tail -1 | cut -d, -f4" 2>/dev/null | tr -d '\r' | tail -1)
  if [ -n "$TRAINED_MOUNT" ] && [ -z "${CORRIDOR_MOUNT:-}" ]; then
    export CORRIDOR_MOUNT="$TRAINED_MOUNT"
    echo "   sensor mount: $TRAINED_MOUNT (read from the house ledger — the policy is graded behind the"
    echo "   ToF it was trained behind, not whatever the operator shell happens to export)"
  elif [ -n "$TRAINED_MOUNT" ] && [ "${CORRIDOR_MOUNT:-}" != "$TRAINED_MOUNT" ]; then
    echo "   trained behind: $TRAINED_MOUNT"
    echo "   [FAIL] CORRIDOR_MOUNT=$CORRIDOR_MOUNT but this policy was trained behind '$TRAINED_MOUNT'."
    echo "          That grades the course against a different robot than the one that was trained."
    exit 1
  fi
  # ...but an *empty* result used to fall through the same way, which is how the ledger can be bypassed:
  # /data/lab/policies/house/ holds four checkpoints and the ledger has three rows, so
  # 20261129T054749Z_model_599.pt is a house policy with no recorded mount. Grading the board with it
  # would have used whatever CORRIDOR_MOUNT the operator's shell happened to export -- the exact failure
  # the ledger exists to prevent. A checkpoint that lives in the house directory must have a row there.
  if [ -z "$TRAINED_MOUNT" ] && [ "${CKPT#/data/lab/policies/house/}" != "$CKPT" ]; then
    echo "   [FAIL] $CKPT is in the house directory but has no row in $HOUSE_LEDGER,"
    echo "          so the ToF mount it was trained behind is unknown. Refusing to grade a leaderboard"
    echo "          policy on an observation it may never have received."
    echo "          Choose a ledgered one: make house   (or freeze a new one: make house CKPT=... ITERS=... MOUNT=...)"
    exit 1
  fi
  if [ -z "$TRAINED_MOUNT" ]; then
    echo "   sensor mount: ${CORRIDOR_MOUNT:-<station default, not from the ledger>} (not a house policy, no ledger row)"
  fi
fi
OUT=$(COURSE="$COURSE" "$HERE/log-result.sh" "$WHO" ${COURSE:+--course "$COURSE"} \
        --ckpt "$CKPT" --envs "$ENVS" --secs "$SECS" --seed "$SEED" ${BLOCK:+--block "$BLOCK"} 2>&1)
echo "$OUT" | tail -20

LINE=$(printf '%s\n' "$OUT" | grep -a '\[corridor\]' | tail -1)
if [ -z "$LINE" ]; then
  echo "   no [corridor] line: the rollout died or no episode closed. See /data/lab/logs/corridor-eval.log"
  exit 1
fi

# ---------------------------------------------------------------- 3. the card
# Fields are cut on '=' rather than grepped for digits. `p95=38.9` contains a digit run that `grep -o`
# happily returns as 95, and `median_x=-0.41m` needs the minus sign kept; both of those mistakes were made
# once already and each produced a plausible wrong number rather than an error.
field() { printf '%s\n' "$LINE" | tr ' ' '\n' | grep -a "^$1=" | head -1 | cut -d= -f2- | tr -d 'm%s/'; }
BEST=$(field best_x); ARR=$(field arrived); CRASH=$(field crashed); EXIT=$(field lane_exit)
MED=$(field median_finish_or_death); EP=$(field episodes)
if [ -z "$BEST" ] || [ -z "$ARR" ] || [ -z "$CRASH" ]; then
  echo "   could not parse the rollout line; fields missing (best_x=$BEST arrived=$ARR crashed=$CRASH)"
  exit 1
fi
echo
# The sample size goes on the card because an arrival percentage without it invites reading two different
# kinds of number as one: at 32 envs a single arrival is 0.3% of the sample, and a 0.7% row is two ducks.
# `arrived` is also the only column whose resolution anyone is likely to quote, so the denominator belongs
# next to it rather than two files away in the rollout log.
if [ -n "${EP:-}" ]; then
  echo "   episodes: $EP closed (one arrival here is $(awk -v n="$EP" 'BEGIN{printf "%.1f", 100/n}')% of the sample)"
fi
python3 "$HERE/course-score.py" card --who "$WHO" --block "$BLOCK" \
  --best-x "$BEST" --arrived "${ARR%\%}" --crashed "${CRASH%\%}" \
  --lane-exit "$(printf '%s' "${EXIT:-0}" | tr -d '%')" \
  ${MED:+--median-s "$MED"}
echo
echo "   row written to /data/lab/results.csv (course + checkpoint + seed travel with the numbers)"
