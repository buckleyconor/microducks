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
if [ -n "${CKPT:-}" ]; then
  CKPT_SRC='explicit $CKPT'
elif [ -n "${PRETRAINED_CKPT:-}" ]; then
  CKPT="${PRETRAINED_CKPT}"; CKPT_SRC='$PRETRAINED_CKPT'
elif [ -n "$WALKER" ]; then
  CKPT="$WALKER"; CKPT_SRC='pretrained walker (P1 cache)'
else
  CKPT="$(ls -1t ${RUN_ROOT}/*/*/model_*.pt 2>/dev/null | head -1 || true)"
  if [ -n "$CKPT" ]; then CKPT_SRC='newest run (NOT the pretrained baseline)'
  else CKPT_SRC='none -- training from scratch'; fi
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
echo "   monitor: $MON"
PEAK_MIB=0
if [ -s "$MON/vram.csv" ]; then
  PEAK_MIB=$(awk -F', ' 'NR>1{gsub(/ MiB/,"",$2); if($2+0>max) max=$2+0} END{printf "%d", max}')
  printf "   peak VRAM: %.1f GiB\n" "$(bc -l <<< "${PEAK_MIB}/1024")"
fi
RUN_DIR="$(ls -1td ${RUN_ROOT}/*/ 2>/dev/null | head -1)"
echo "   newest run: ${RUN_DIR}"

# Machine-readable line for the calibration table (P3). Appended to the persistent volume
# so results survive pod deletion and can be diffed across image rebuilds.
TSV=/data/lab/logs/calibration.tsv
[ -f "$TSV" ] || printf 'date\ttask\tpreset\tprofile\tnum_envs\titerations\tseconds\tsec_per_iter\tpeak_vram_mib\trc\trun_dir\n' > "$TSV"
SEC_PER_ITER=$(bc -l <<< "scale=3; ${ELAPSED}/${MAX_ITERATIONS}")
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$TASK" "$PRESET" "$PROFILE" \
  "$NUM_ENVS" "$MAX_ITERATIONS" "$ELAPSED" "$SEC_PER_ITER" "$PEAK_MIB" "$RC" "${RUN_DIR}" >> "$TSV"
echo "   recorded in $TSV"
exit "$RC"
