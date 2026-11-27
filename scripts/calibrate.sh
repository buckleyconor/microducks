#!/usr/bin/env bash
# P3 — calibration matrix (decision D6 / risk R1).
# Runs INSIDE the station container.
#
# Why this exists: the guide claims "2048–4096 envs comfortably" on this GPU, which is a VRAM
# statement, and the event guide promises a 15–18 minute fine-tune, which is a wall-clock
# statement. Upstream's own datapoint is 4,096 envs x 3,000 iterations ~= 6 h on a GB10.
# Nobody has measured this card for this task, so the agenda cannot be frozen on a guess.
#
# Output: /data/lab/logs/calibration.tsv plus an extrapolation of iterations affordable inside
# the 20-minute training slot (event guide: 20–40 min block, 15–18 min of actual training).
set -euo pipefail

ENVS_LIST="${ENVS_LIST:-1024 2048 4096}"
CALIB_ITERS="${CALIB_ITERS:-80}"                 # short probe per cell, not a real run
BUDGET_SECONDS="${BUDGET_SECONDS:-1080}"          # 18 min of training inside the 20-min slot
# BASH_SOURCE and resolve before any cd (same failure class as build-image.sh).
SCRIPT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)/train-warm.sh"

for n in $ENVS_LIST; do
  echo
  echo "############### calibrating num_envs=${n} iterations=${CALIB_ITERS} ###############"
  ENV_STATION_FULL="$n" bash "$SCRIPT" station-full "$CALIB_ITERS" || \
    echo "  !! cell failed at num_envs=${n}; continuing so the rest of the matrix survives"
done

echo
echo "=========================== calibration results ==========================="
column -t -s $'\t' /data/lab/logs/calibration.tsv 2>/dev/null || cat /data/lab/logs/calibration.tsv

echo
echo "=================== iterations affordable in ${BUDGET_SECONDS}s ==================="
# Columns: 5 num_envs, 7 wall, 8 train_seconds, 9 s/iter, 10 startup, 11 peak MiB, 12 rc.
# The budget is charged for start-up once, then spent at steady state -- a participant's 20-minute
# block pays for Isaac Sim coming up before any iteration lands.
awk -F'\t' -v budget="$BUDGET_SECONDS" '
  NR==1 { next }
  $12=="0" && $9+0>0 {
    envs=$5; spi=$9+0; startup=$10+0; wall=$7+0
    iters=(budget-startup)/spi; steps=envs*iters
    printf "  %6s envs  %6.2f s/iter  start %3ss  -> %6.0f iters in budget  (%9.0f env-steps)  peak %5.1f GiB\n",
           envs, spi, startup, iters, steps, $11/1024
    if (best=="" || steps>beststeps) { beststeps=steps; best=envs" envs x "int(iters)" iters" }
    rows++
  }
  END {
    if (!rows) { print "  no passing rows -- every cell failed, see the log above"; exit }
    if (best!="") printf "\n  highest-throughput cell inside budget: %s\n", best
  }
' /data/lab/logs/calibration.tsv

echo
echo "Next: read the reward curves for these cells with scripts/read-tb.py and pick the"
echo "      largest env count whose *reward delta over the pretrained baseline* is real."
