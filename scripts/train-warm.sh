#!/usr/bin/env bash
# Warm-start fine-tune of the MicroDuck WALKER (decision D2) inside the station container.
#
#   usage: train-warm.sh [profile] [max_iterations] [extra isaaclab args...]
#
# Profiles (decision D6): two profiles so the calibration result can be shipped as config
# rather than folklore — `station-full` for headless training (4,096 envs), `station-gui`
# for a run that must coexist with the Isaac Sim viewport on the same GPU.
#
# Task/preset syntax is upstream's own (MicroDuck obstacle-avoidance write-up):
#   isaaclab train --task <id> --rl_library rsl_rl --num_envs N --max_iterations M \
#                  --seed S --device cuda:0 --visualizer none presets=backlash
set -euo pipefail

PROFILE="${1:-station-full}"; shift || true
MAX_ITERATIONS="${1:-500}"; shift || true

PROFILE_ENVS_STATION_FULL="${ENV_STATION_FULL:-4096}"
PROFILE_ENVS_STATION_GUI="${ENV_STATION_GUI:-2048}"

case "$PROFILE" in
  station-full) NUM_ENVS="$PROFILE_ENVS_STATION_FULL"; VISUALIZER=none ;;
  station-gui)  NUM_ENVS="$PROFILE_ENVS_STATION_GUI";  VISUALIZER=none ;;   # viewport holds the display
  *) echo "unknown profile '$PROFILE' (station-full | station-gui)" >&2; exit 2 ;;
esac

TASK="${TASK:-IsaacContrib-Velocity-Rough-MicroDuck}"
PRESET="${PRESET:-backlash}"
SEED="${SEED:-42}"
# Warm-start source: the pretrained walker fetched by fetch-walker.sh (P1). rsl_rl loads
# actor/critic + observation normaliser state from this .pt, which is what makes this a
# warm start rather than a fresh run (guide §Step 10.2).
# rsl_rl writes logs/rsl_rl/<task>/<timestamp>/ relative to the repo root -- that path
# is PVC-backed via the station Deployment, so runs survive a restart and TensorBoard can read them.
# Precedence is explicit -- $CKPT > $PRETRAINED_CKPT > the P1 walker cache > newest run. The old
# "newest model_*.pt wins" default broke calibration in two directions: with no prior run and no
# PRETRAINED_CKPT in the manifest it trained FROM SCRATCH while the banner still said "warm start",
# and with a prior run present, cell N+1 warm-started from cell N's output, so the calibration cells
# were not comparable. Every cell must start from the same baseline.
RUN_ROOT="${RUN_ROOT:-/workspace/isaaclab/logs/rsl_rl}"
# The walker's path is derived from its S3 URL, so it is long and must be discovered, not guessed.
WALKER="$(find /workspace/isaaclab/.pretrained_checkpoints -type f -name "${TASK}_${PRESET}_*_rsl_rl.pt" 2>/dev/null | sort | head -1)"
if [ "${CKPT:-}" = none ]; then
  # Explicit from-scratch run. Needed for tasks whose baseline is a *frozen* policy that rsl_rl
  # must not overwrite (obstacle avoidance trains a nav policy; the walker is in the env, not the
  # checkpoint). Without this sentinel the walker-cache fallback below would hand rsl_rl a
  # checkpoint with the wrong actor shape and it would die at load.
  CKPT=''; CKPT_SRC='none -- training from scratch (explicit)'
elif [ -n "${CKPT:-}" ]; then
  CKPT_SRC='explicit $CKPT'; CKPT_STAT=1
elif [ -n "${PRETRAINED_CKPT:-}" ]; then
  CKPT="${PRETRAINED_CKPT}"; CKPT_SRC='$PRETRAINED_CKPT'; CKPT_STAT=1
elif [ -n "$WALKER" ]; then
  CKPT="$WALKER"; CKPT_SRC='pretrained walker (P1 cache)'
else
  CKPT="$(ls -1t ${RUN_ROOT}/*/*/model_*.pt 2>/dev/null | head -1 || true)"
  if [ -n "$CKPT" ]; then CKPT_SRC='newest run (NOT the pretrained baseline)'
  else CKPT_SRC='none -- training from scratch'; fi
fi

# A hand-written checkpoint path that does not exist used to ride all the way into rsl_rl and die two
# minutes into startup -- after the banner had already promised a warm start, and in front of a
# participant. The event card named /data/lab/policies/house/model_599.pt, a file that has never existed:
# frozen house policies are timestamped. Paths chosen by the cache/newest-run branches came off the
# filesystem a moment ago, so only the two hand-written branches need the stat.
if [ "${CKPT_STAT:-0}" = 1 ] && [ ! -f "${CKPT}" ]; then
  echo "FATAL: warm-start checkpoint is not a file in this pod: ${CKPT}"
  echo "       frozen house policies are timestamped -- ask for the current one: ./scripts/house-current.sh"
  exit 1
fi

mkdir -p "$RUN_ROOT"
echo "== microduck warm-start"
echo "   task        : ${TASK} presets=${PRESET}"
echo "   profile     : ${PROFILE} (num_envs=${NUM_ENVS})"
echo "   iterations  : ${MAX_ITERATIONS}"
echo "   warm start  : ${CKPT:-<none>}  [${CKPT_SRC}]"
echo "   logs        : ${RUN_ROOT}"

cd /workspace/isaaclab

cmd=(uv run --project /workspace/isaaclab --no-sync isaaclab train
     --task "$TASK"
     --rl_library rsl_rl
     --num_envs "$NUM_ENVS"
     --max_iterations "$MAX_ITERATIONS"
     --seed "$SEED"
     --device cuda:0
     --visualizer "$VISUALIZER")
[ -n "${CKPT}" ] && cmd+=(--checkpoint "$CKPT")
cmd+=("$@")
cmd+=("presets=${PRESET}")

# Wall-clock the run and sample VRAM so the calibration table (P3) has real numbers
# next to the reward curve, not just a loss trace.
STAMP="$(date +%Y%m%d-%H%M%S)"
MON="/data/lab/logs/monitor/${TASK}-${PROFILE}-${STAMP}"
mkdir -p "$MON"
( while sleep 2; do nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw \
      --format=csv,noheader >> "$MON/vram.csv" 2>/dev/null; done ) &
MONPID=$!
START=$(date +%s)
set +e
"${cmd[@]}" 2>&1 | tee "$MON/train.log"
RC=${PIPESTATUS[0]}
set -e
kill "$MONPID" 2>/dev/null || true
ELAPSED=$(( $(date +%s) - START ))

echo
echo "== run finished rc=${RC} in ${ELAPSED}s  (${NUM_ENVS} envs x ${MAX_ITERATIONS} iters)"

# Dropped contacts are dropped physics, and nothing else about the run looks wrong: the reward curve
# climbs, the checkpoints get written, and the collision termination and wall penalty are both reading a
# contact buffer the solver quietly truncated. Two separate times this project has drawn conclusions about
# how "punishing" the lane is from a run that had this line in its log, so it gets said out loud here
# rather than left for someone to notice in a 40 MB file.
DROPPED=$(grep -ac "exceeded MJWarp limit" "$MON/train.log" 2>/dev/null || true)
if [ "${DROPPED:-0}" -gt 0 ]; then
  echo "   CAUTION: $DROPPED 'exceeded MJWarp limit' warnings — the solver DROPPED collisions."
  echo "            This run's arrivals/crashes/reward describe physics that did not happen."
  echo "            Raise sim.physics.solver_cfg.nconmax (CORRIDOR_NCONMAX) and re-run before quoting it."
fi
echo "   monitor: $MON"

# Peak VRAM. Two bugs lived here: awk had no input file (it read empty stdin and reported 0),
# and the GiB conversion used bc, which is NOT installed in the station image -- under set -e
# that killed the script before the calibration row was written, so a whole matrix run
# produced a header-only table. awk does both jobs and needs no new package.
PEAK_MIB=0
if [ -s "$MON/vram.csv" ]; then
  PEAK_MIB=$(awk -F', ' '{gsub(/ MiB/,"",$2); if($2+0>max) max=$2+0} END{printf "%d", max+0}' "$MON/vram.csv")
  awk -v m="$PEAK_MIB" 'BEGIN{printf "   peak VRAM: %.1f GiB\n", m/1024}'
fi

# rsl_rl prints its own "Training time: N seconds", measured after the app and the
# environment exist. The wall clock above also contains ~60-90 s of Isaac Sim start-up, which
# is real but paid once per session -- conflating the two is what makes an extrapolation to the
# event's 15-18 min training block wrong in both directions.
TRAIN_SECONDS="$(grep -oE 'Training time: [0-9.]+ seconds' "$MON/train.log" 2>/dev/null | tail -1 | grep -oE '[0-9.]+' || true)"
[ -n "$TRAIN_SECONDS" ] || TRAIN_SECONDS="$ELAPSED"
STARTUP_SECONDS=$(awk -v w="$ELAPSED" -v t="$TRAIN_SECONDS" 'BEGIN{d=w-t; printf "%.0f", (d>0)?d:0}')

# Divide by the iterations that actually happened. A killed or crashed run prints no
# "Training time" line at all, so the fallback above is wall time -- and dividing wall time by the
# REQUESTED count reported "2.14 s/iter" for a run that managed 18 iterations in 321 s (real answer
# 17.8). An extrapolation to the event's 18-minute block built on that would have been wrong by 8x
# in the flattering direction, which is the only direction that matters for a schedule.
DONE_ITERATIONS=$(grep -acE 'Learning iteration [0-9]+/' "$MON/train.log" 2>/dev/null || true)
[ -n "$DONE_ITERATIONS" ] || DONE_ITERATIONS=0
N_ITER="$MAX_ITERATIONS"
if [ "$DONE_ITERATIONS" -gt 0 ] && [ "$DONE_ITERATIONS" -ne "$MAX_ITERATIONS" ]; then
  N_ITER="$DONE_ITERATIONS"
  echo "   NOTE: $DONE_ITERATIONS of $MAX_ITERATIONS iterations completed (rc=$RC); rates are per completed iteration"
fi
awk -v t="$TRAIN_SECONDS" -v s="$STARTUP_SECONDS" -v n="$N_ITER" \
  'BEGIN{printf "   steady-state: %.2f s/iter over %s iters (app start-up: %s s, excluded)\n", t/n, n, s}'
RUN_DIR="$(ls -1td ${RUN_ROOT}/*/ 2>/dev/null | head -1)"
echo "   newest run: ${RUN_DIR}"


# Machine-readable line for the calibration table (P3). Appended to the persistent volume
# so results survive pod deletion and can be diffed across image rebuilds.
# Columns 7/8/9/10 are deliberate: wall (what a participant waits for), train-only (what the
# 15-18 min block actually consumes), s/iter from the train-only number, and start-up as its own
# figure so nobody has to guess whether a cell was slow or the app just booted.
TSV=/data/lab/logs/calibration.tsv
HEADER='date\ttask\tpreset\tprofile\tnum_envs\titerations\twall_seconds\ttrain_seconds\tsec_per_iter\tstartup_seconds\tpeak_vram_mib\trc\trun_dir'
if [ -f "$TSV" ] && [ "$(head -1 "$TSV")" != "$(printf "$HEADER")" ]; then
  # Old schema (the 11-column version predates the start-up split). Rotating it aside beats
  # appending rows that would be read through the wrong column names.
  mv "$TSV" "${TSV}.old-$(date -u +%Y%m%dT%H%M%SZ)"
fi
[ -f "$TSV" ] || printf "$HEADER\n" > "$TSV"
# Per *completed* iteration, same denominator as the printed figure above. Using the requested count here
# meant a run that died after 7 of 25 iterations was recorded at 2.00 s/iter when the real answer was
# ~7 — and unlike the console NOTE, the TSV row carries no warning with it. `calibrate.sh` already skips
# rows with a non-zero rc; this is for everyone who reads the table directly.
[ "$DONE_ITERATIONS" -gt 0 ] || DONE_ITERATIONS=1
SEC_PER_ITER=$(awk -v t="$TRAIN_SECONDS" -v n="$N_ITER" 'BEGIN{printf "%.3f", t/n}')
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$TASK" "$PRESET" "$PROFILE" \
  "$NUM_ENVS" "$MAX_ITERATIONS" "$ELAPSED" "$TRAIN_SECONDS" "$SEC_PER_ITER" "$STARTUP_SECONDS" \
  "$PEAK_MIB" "$RC" "${RUN_DIR}" >> "$TSV"
echo "   recorded in $TSV"
exit "$RC"
