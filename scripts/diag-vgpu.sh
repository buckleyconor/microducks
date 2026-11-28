#!/usr/bin/env bash
# Diagnostic: is the vGPU (GRID "96Q" profile) breaking only the GL/video path, or Warp/Newton
# training as well? Determines whether the whole prototype can produce usable timing data.
# Run inside the station: bash /data/lab-scripts/diag-vgpu.sh
set -uo pipefail
cd /workspace/isaaclab

banner() { echo; echo "################ $1 ################"; }

banner "A. plain CUDA memory pool + CUDA graph support (no Isaac, no Newton)"
uv run --project /workspace/isaaclab --no-sync python - <<'PY'
import torch
print("torch", torch.__version__, "device", torch.cuda.get_device_name(0))
print("mem pool backend:", torch.cuda.get_allocator_backend())
try:
    torch.cuda.graphs.CUDAGraph
    x = torch.zeros(1024, device="cuda")
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            y = x + 1
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        y = x + 1
    g.replay(); torch.cuda.synchronize()
    print("CUDA graph capture: OK")
except Exception as e:
    print("CUDA graph capture: FAILED ->", type(e).__name__, str(e)[:200])
PY

banner "B. headless env step, no viewer, no video (physics only, 4 envs)"
timeout 600 uv run --project /workspace/isaaclab --no-sync isaaclab play \
  --task IsaacContrib-Velocity-Rough-MicroDuck \
  --rl_library rsl_rl --checkpoint pretrained \
  --num_envs 4 --visualizer none \
  presets=backlash 2>&1 | grep -viE "^\[Warning\]|Warning:" | tail -18

banner "C. headless TRAIN, tiny (64 envs x 3 iters) - the real question"
timeout 900 uv run --project /workspace/isaaclab --no-sync isaaclab train \
  --task IsaacContrib-Velocity-Rough-MicroDuck \
  --rl_library rsl_rl --num_envs 64 --max_iterations 3 \
  --seed 42 --device cuda:0 --visualizer none \
  presets=backlash 2>&1 | tail -25

banner "D. where the newton_gl viewer differs"
uv run --project /workspace/isaaclab --no-sync python -c "
import importlib
for m in ('newton_vis','isaaclab.sim.utils','warp'):
    try:
        mod=importlib.import_module(m); print(m,'->',getattr(mod,'__file__','?'))
    except Exception as e: print(m,'-> MISSING',type(e).__name__)
" 2>&1 | tail -5
