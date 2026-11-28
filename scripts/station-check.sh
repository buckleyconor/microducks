#!/usr/bin/env bash
# P0/P1 exit-criteria probe. Runs INSIDE the station container.
# Usage (from host):  microk8s kubectl -n microduck-gym exec station -- bash -s < scripts/station-check.sh
set -uo pipefail

pass=0; fail=0
ok()   { echo "  [PASS] $1"; pass=$((pass+1)); }
bad()  { echo "  [FAIL] $1"; fail=$((fail+1)); }
head_() { echo; echo "== $1"; }

head_ "1. GPU visible in container"
if nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader 2>/dev/null; then
  ok "nvidia-smi works in container"
else
  bad "nvidia-smi failed in container (GPU not passed to pod)"
fi

head_ "2. Container sees the device-plugin GPU allocation"
echo "  NVIDIA_VISIBLE_DEVICES=${NVIDIA_VISIBLE_DEVICES:-<unset>}"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
n_gpu=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "${n_gpu}" -ge 1 ] && ok "${n_gpu} GPU(s) visible" || bad "no GPUs enumerated"

head_ "3. PyTorch / CUDA / Blackwell (sm_120) in the Isaac Lab venv"
uv run --project /workspace/isaaclab --no-sync python - <<'PY' 2>&1 | sed 's/^/  /' || true
import torch, sys
print("python      :", sys.version.split()[0])
print("torch       :", torch.__version__)
print("cuda avail  :", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("device      :", p.name)
    print("cc          :", f"{p.major}.{p.minor}")
    print("vram        :", f"{p.total_memory/1024**3:.1f} GiB")
    print("sm count    :", p.multi_processor_count)
PY
cc=$(uv run --project /workspace/isaaclab --no-sync python -c \
  'import torch;print(f"{torch.cuda.get_device_capability(0)[0]}.{torch.cuda.get_device_capability(0)[1]}")' 2>/dev/null)
if [ "${cc}" = "12.0" ]; then ok "compute capability 12.0 (Blackwell) recognised by torch"; else bad "unexpected compute capability: ${cc:-none}"; fi

head_ "4. Newton physics engine importable"
if uv run --project /workspace/isaaclab --no-sync python -c "import newton; print('  newton', getattr(newton,'__version__','?'))" 2>&1 | tail -1; then
  ok "newton imports"
else bad "newton import failed"; fi

head_ "5. MicroDuck tasks registered (P0 exit criterion)"
tasklist=$(uv run --project /workspace/isaaclab --no-sync isaaclab list_envs --keyword MicroDuck --show_presets 2>&1)
echo "${tasklist}" | grep -Ei "MicroDuck" | head -20 | sed 's/^/  /'
n_train=$(echo "${tasklist}" | grep -c "IsaacContrib-.*MicroDuck" || true)
if [ "${n_train}" -ge 1 ]; then ok "${n_train} MicroDuck task/preset lines found"; else bad "no MicroDuck tasks listed"; fi
for t in IsaacContrib-Velocity-Rough-MicroDuck IsaacContrib-ObstacleAvoidance-Flat-MicroDuck; do
  echo "${tasklist}" | grep -q "${t}" && ok "task present: ${t}" || bad "task MISSING: ${t}"
done

head_ "6. Warm-start task accepts the backlog preset"
if echo "${tasklist}" | grep -qi "backlash"; then ok "'backlash' preset exposed"; else bad "'backlash' preset not shown"; fi

head_ "7. Persistence + space"
df -h /data/lab 2>&1 | tail -1 | sed 's/^/  /'
wtest=$(touch /data/lab/.write-test 2>&1 && echo ok || echo no)
[ "${wtest}" = "ok" ] && ok "/data/lab writable as uid $(id -u)" || bad "/data/lab not writable (initContainer chown failed)"
for p in /isaac-sim/kit/cache /root/.cache/ov /root/.nv/ComputeCache; do
  touch "${p}/.w" 2>/dev/null && ok "writable: $p" || bad "not writable: $p"
done

head_ "7b. Tool-owned paths on the volume, not the container layer"
echo "  (guards the silent version of this bug: a restart deletes the walker cache and every run log)"
lab_dev=$(stat -c %d /data/lab)
for p in /workspace/isaaclab/.pretrained_checkpoints /workspace/isaaclab/logs /workspace/isaaclab/assets/simready; do
  if [ ! -d "$p" ]; then bad "missing: $p"; continue; fi
  d=$(stat -c %d "$p" 2>/dev/null)
  if [ "$d" = "$lab_dev" ]; then ok "on the station volume: $p"; else bad "CONTAINER LAYER (will be lost on restart): $p"; fi
done

head_ "8. Offline readiness: the asset mirror (R4)"
# This section exists because "assets staged" used to mean "props staged", while the DUCK was
# still fetched from S3 on every run. Measured by scripts/offline-check.sh: with egress denied,
# play fails on microduck_walk_backlash.usd, and when the block is a DROP rather than a DNS
# failure it does not fail fast — the run sat in SYN_SENT for 15+ minutes.
MIRROR="${ISAACSIM_ASSET_ROOT:-}"
if [ -z "$MIRROR" ]; then
  bad "ISAACSIM_ASSET_ROOT is unset — runs will fetch the robot from S3 at start-up"
else
  ok "ISAACSIM_ASSET_ROOT=$MIRROR"
  for rel in Isaac/IsaacLab/Robots/PollenRobotics/MicroDuck/microduck_walk.usd \
             Isaac/IsaacLab/Robots/PollenRobotics/MicroDuck/microduck_walk_backlash.usd \
             Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/IsaacContrib-Velocity-Rough-MicroDuck_backlash_newtonmjwarp_none_rsl_rl.pt; do
    f="$MIRROR/$rel"
    if [ -s "$f" ]; then
      ok "mirrored $(du -h "$f" | cut -f1)  ${rel##*/}"
    else
      bad "MISSING from mirror: $rel — a partial mirror breaks runs even WITH egress; rebuild with /data/lab-scripts/fetch-mirror.sh"
    fi
  done
  # The mirror must be on the volume, not the container layer (same trap as 7b).
  if [ "$(stat -c %d "$MIRROR" 2>/dev/null)" = "$(stat -c %d /data/lab 2>/dev/null)" ]; then
    ok "mirror is on the station volume"
  else
    bad "mirror is on the CONTAINER LAYER — it dies with the pod and every run re-downloads"
  fi
  du -sh "$MIRROR" /root/.cache/ov 2>/dev/null | sed 's/^/  /' || true
fi

head_ "Summary"
echo "  PASS=${pass} FAIL=${fail}"
[ "${fail}" -eq 0 ] || exit 1
