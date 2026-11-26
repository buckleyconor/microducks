#!/usr/bin/env bash
# GO/NO-GO probe for the CUDA memory-pool requirement (notes/BLOCKER-vgpu-mempool.md).
#
# Run this FIRST after any GPU/vGPU change. ~60 s, and it answers the only question that matters:
# can memory be allocated *during* a CUDA graph capture? If not, every MicroDuck run dies at the
# first physics step, and waiting on Isaac Sim will tell you nothing new.
#
#   ./scripts/check-mempool.sh          # probe inside the station pod (the lab's real torch+warp)
#   ./scripts/check-mempool.sh --host   # probe with a container instead, if the cluster is down
#
# Why the probes run inside the station: this host also holds a torch 2.9.0+cu126 image, and it
# cannot even initialise on this card ("no kernel image is available for execution on the
# device" -- no sm_120 kernels). Probing with the wrong wheel produces a confidently wrong NO-GO.
# --host therefore needs HOST_IMAGE to be a CUDA 13 / sm_120-capable torch build.
set -uo pipefail

MODE="${1:---station}"
NS="${NS:-microduck-gym}"
HOST_IMAGE="${HOST_IMAGE:-localhost:32000/microduck-gym/isaaclab-microduck:6.2.0-exp-microduck-802b8d5d-r2}"

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

# --- probe A: torch's native allocator inside a capture. Expected OK even on vGPU: torch
#     pre-serves memory, which is precisely why "CUDA graphs work" is a misleading all-clear.
cat > "$TMP/native.py" <<'PY'
import torch
try:
    torch.zeros(1, device="cuda"); torch.cuda.synchronize()
    print("device:", torch.cuda.get_device_name(0), "| torch:", torch.__version__)
    x = torch.zeros(64, device="cuda"); g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        y = x + 1
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        z = x + 1                     # allocation inside capture
    g.replay(); torch.cuda.synchronize()
    print("NATIVE_GRAPH=ok")
except Exception as e:
    print("NATIVE_GRAPH=fail", type(e).__name__, str(e)[:160])
PY

# --- probe B: THE GATE. cudaMallocAsync == CUDA stream-ordered memory pools == what Warp needs
#     to allocate mid-capture. Must be a fresh process: the allocator backend is fixed at init.
cat > "$TMP/async.py" <<'PY'
import torch
try:
    torch.zeros(64, device="cuda"); torch.cuda.synchronize()
    x = torch.zeros(64, device="cuda"); g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        y = x + 1
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        z = x + 1
    g.replay(); torch.cuda.synchronize()
    print("MEMPOOL=ok")
except Exception as e:
    print("MEMPOOL=fail", type(e).__name__, str(e)[:200])
PY

# --- probe C: the lab's actual code path -- Warp allocating inside its own graph capture.
cat > "$TMP/warp_probe.py" <<'PY'
import warp as wp
wp.init()
print("mempools_at_init:", wp.config.enable_mempools_at_init)
try:
    with wp.ScopedCapture() as cap:
        a = wp.empty((8,), dtype=float, device="cuda")
    wp.capture_launch(cap.graph); wp.synchronize()
    print("WARP_ALLOC_IN_CAPTURE=ok")
except Exception as e:
    print("WARP_ALLOC_IN_CAPTURE=fail", type(e).__name__, str(e)[:200])
PY

NATIVE=""; POOL=""; WARP=""

if [ "$MODE" = "--host" ]; then
  echo "=== host mode: probing with $HOST_IMAGE ==="
  docker image inspect "$HOST_IMAGE" >/dev/null 2>&1 || {
    echo "  image not present locally (needs the cluster's registry, or set HOST_IMAGE)"; exit 2; }
  run() { docker run --rm --gpus all "$@" -v "$TMP/$1:/p.py:ro" "$HOST_IMAGE" python3 /p.py 2>&1; }
  NATIVE=$(run native.py | grep -o "NATIVE_GRAPH=[a-z]*" | tail -1)
  POOL=$(run async.py -e PYTORCH_ALLOC_CONF=backend:cudaMallocAsync | grep -oE "MEMPOOL=(ok|fail).*" | tail -1)
  WARP="WARP_ALLOC_IN_CAPTURE=skipped in host mode (the lab uses Warp only inside the station)"
else
  echo "=== station mode: probing inside deploy/$NS/station with the lab's own torch + warp ==="
  microk8s kubectl -n "$NS" get deploy/station >/dev/null 2>&1 || {
    echo "  station not deployed yet -- run: make station"; exit 2; }
  push() {   # $1 = script file, $2.. = env assignments
    local f="$1"; shift
    local b64; b64=$(base64 -w0 "$TMP/$f")
    # base64 in, not stdin: a heredoc-fed `exec -i` stdin gets consumed by inner heredocs
    microk8s kubectl -n "$NS" exec deploy/station -- bash -lc \
      "echo $b64 | base64 -d > /tmp/$f; cd /workspace/isaaclab && $* uv run --project /workspace/isaaclab --no-sync python /tmp/$f" 2>&1
  }
  NATIVE=$(push native.py | grep -o "NATIVE_GRAPH=[a-z]*" | tail -1)
  POOL=$(push async.py "PYTORCH_ALLOC_CONF=backend:cudaMallocAsync" | grep -oE "MEMPOOL=(ok|fail).*" | tail -1)
  WARP=$(push warp_probe.py | grep -oE "WARP_ALLOC_IN_CAPTURE=(ok|fail).*" | tail -1)
  # surface the interpreter version so a wrong-wheel verdict can be spotted
  microk8s kubectl -n "$NS" exec deploy/station -- bash -lc \
    'cd /workspace/isaaclab && uv run --project /workspace/isaaclab --no-sync python -c "import torch;print(\"  torch:\",torch.__version__,\"| device:\",torch.cuda.get_device_name(0))"' 2>&1 | grep -v Defaulted
fi

echo
echo "  A  torch native allocator in capture : ${NATIVE:-<no output>}"
echo "  B  CUDA memory pools (the gate)      : ${POOL:-<no output>}"
echo "  C  Warp alloc inside graph capture    : ${WARP:-<no output>}"

echo
echo "=================== VERDICT ==================="
B_GO=0; C_GO=0
case "${POOL:-}" in *"MEMPOOL=ok"*) echo "  [ok ] CUDA memory pools available"; B_GO=1;;
                    *)             echo "  [!! ] CUDA memory pools UNAVAILABLE -> mjwarp cannot run";; esac
case "${WARP:-}" in
  *"=ok"*)       echo "  [ok ] Warp allocates inside capture -> MicroDuck's physics path is viable"; C_GO=1;;
  *"skipped"*)   echo "  [ ..] Warp not probed here; re-run without --host before trusting a GO";;
  *)             echo "  [!! ] Warp allocation in capture FAILS -> train/play still die at step 1";;
esac
case "${NATIVE:-}" in *"=ok"*) echo "  [ok ] (torch graphs alone work -- that was never the gate)";; esac

echo
if [ "$B_GO" = 1 ] && [ "$C_GO" = 1 ]; then
  echo "  GO     -> resume P1:  make check && bash /data/lab-scripts/fetch-walker.sh"
  exit 0
elif [ "$B_GO" = 1 ]; then
  echo "  PARTIAL-> mempools are back; confirm with probe C (station mode), then resume P1."
  exit 1
else
  echo "  NO-GO  -> the change did not fix it. Do not spend hours in Isaac Lab."
  echo "           Also check the vGPU profile: 'nvidia-smi -q | grep -iA2 Virtualization'."
  echo "           Options B/C in notes/BLOCKER-vgpu-mempool.md."
  exit 1
fi
