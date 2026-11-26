# BLOCKER — MicroDuck's physics backend cannot run on this prototype's GPU provisioning

**Severity:** stops P1 and P3 (and therefore the lab itself) on this machine. Not a code bug in our
harness, and not fixable in our manifests.
**Found:** during P1, first real `isaaclab play` on the station.
**Status:** needs an infrastructure decision (see Options).

---

## What the box is actually running

The deployment guide says the GPU is "passed through to the VM" and asks for KVM/VFIO. Reality, from
`nvidia-smi -q` and the loaded driver:

| | |
|---|---|
| Product Name | `NVIDIA RTX Pro 6000 Blackwell DC-96Q` |
| Product Brand | **NVIDIA RTX Virtual Workstation** |
| GPU Virtualization Mode | **VGPU** |
| Host driver package | `nvidia-linux-grid-580` (580.178.04) — **NVIDIA GRID driver** |
| Hypervisor | VMware (`systemd-detect-virt` = vmware) |

So this is a **vGPU (GRID) with a `96Q` profile**, not a passthrough and not a physical card. The
`-96Q` suffix is the vGPU profile name; it reports the full 96 GB, which is why it looked like a
passthrough from `nvidia-smi` alone.

## The failure

Every MicroDuck task dies at the first physics step, headless, with:

```
RuntimeError: Failed to allocate 256 bytes on device 'cuda:0':
  Failed to allocate memory during graph capture because memory pools are not supported
  on device 'cuda:0'.  Try pre-allocating memory before capture begins.
  mujoco_warp/_src/constraint.py:5046 make_constraint -> wp.empty((d.nworld,), dtype=int)
```

Reproduced in `play` (4 envs), in `train` (64 envs x 3 iters), and standalone in Warp with no Isaac
or Newton involved.

## Root cause (proved, not assumed)

`mujoco_warp` allocates GPU memory **while a CUDA graph is being captured**. That is only legal if
CUDA's stream-ordered memory pools work. On this GPU they do not:

| Probe | Result |
|---|---|
| `torch` CUDA graph capture, native allocator | **OK** — torch pre-serves memory, never calls cudaMalloc inside capture |
| Warp 1.17 at init | `Support for CUDA memory pools was not detected on devices ['cuda:0']` |
| `wp.empty()` inside `wp.ScopedCapture()` | **FAILED** — `Warp CUDA error 900: operation not permitted when stream is capturing` |
| pre-allocated `wp.array` + kernel launched inside capture | **OK** — so graphs themselves work; only *allocation during capture* is illegal |
| `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` (i.e. `cudaMemPool*`) | **FAILED on the first allocation**: `CUDA error: operation not supported` |

That last row is the one to show infrastructure: **the CUDA memory-pool API is not supported at all
by this vGPU/driver combination.** Newton even ships the guard for this
(`newton/_src/utils/is_graph_capture_allocation_enabled` → `device.is_mempool_enabled`) and its own
solvers honour it — but `mujoco_warp`, the backend MicroDuck is registered for, allocates anyway.

## Why the obvious workarounds do not apply (each checked)

| Idea | Outcome |
|---|---|
| Switch physics backend (`physics=physx` / `isaacsim_physx` / `ovphysx` / `newton_vbd`) | **Rejected by the task itself**: `ValueError: Typed preset selector(s) physics=physx did not match a selectable preset of that type for task 'IsaacContrib-Velocity-Rough-MicroDuck'`. MicroDuck registers mjwarp only, and `rough_env_cfg.py` sets mjwarp-only fields (`solver_cfg.nconmax`, `njmax`). |
| Use a pretrained checkpoint from another backend | **None exist**: every MicroDuck walker on the Nucleus bucket is `..._newtonmjwarp_...` (PhysX walkers exist only for Anymal/Spot/Go1/A1/Digit). |
| Disable CUDA graphs | No supported switch found in `mujoco_warp` (only `opt.graph_conditional` for conditional *nodes*, and `is_conditional_graph_supported()` is already True here). Newton's `kamino` has `use_cuda_graph`, mjwarp does not expose one. |
| Give the container UVM / fix device visibility | Not it: `/dev/nvidia-uvm`, `-uvm-tools`, `nvidia-uvm` module all present in pod and host; `/dev/nvidia-caps` absence is unrelated to mempools. |
| Pre-allocate inside Warp (`wp.config.enable_mempools_at_init` already True) | Warp *tried* to enable mempools and could not detect them; there is no allocator to pre-serve that makes a `cudaMallocAsync` legal mid-capture. |
| Video/visualizer path is the culprit | Ruled out: failure occurs with `--visualizer none` and no `--video` flag. |

## What this costs the event

1. **No prototype timing data.** The whole point of P3 is measuring env-count x iterations wall-clock
   for *this* card. Any number we get from a GB10 or a cloud card is not this card, so the 15–18 min
   fine-tune timebox still has no measured basis.
2. **The guide's headline claim is untested.** "2048–4096 envs comfortably" was never validated here.
3. **Production risk, and this is the important one.** The production plan is "Charmed Kubernetes
   cluster with RTX PRO 6000 GPUs". **If those are provisioned as vGPU/GRID VMs the same way, the lab
   does not run there either** — every participant pod fails at the first physics step. This is worth
   confirming in writing with whoever provisions the cluster *before* any further lab engineering,
   because it is a much cheaper question to ask now than to discover at load-in.
4. It also quietly invalidates the guide's §4 checklist (`IOMMU`, `vfio-pci`) — those items can pass
   while the lab still cannot run, which is exactly how this slipped through.

## Options

| | Option | Cost | Risk |
|---|---|---|---|
| **A** | **Re-provision this prototype station** as GPU passthrough / full-GPU (or a vGPU profile that exposes memory pools, e.g. a compute-class profile rather than the `Q` graphics profile). Then rerun P1+P3 unchanged (~1 h, everything is already built and cached). | Infra change on one VM | Needs whoever owns the ESXi host; a `pass-through`/compute profile may need a different GRID license |
| **B** | **Run P1/P3 on a GB10 station instead** (you already have GB10 instances for the event; it's a physical GPU and it's what NVIDIA's own reference numbers came from). Needs an **arm64** image build — same Dockerfiles, `--platform linux/arm64`, ~1 rebuild. | One arm64 image build + access to one GB10 | Timing data will describe the GB10, not the RTX PRO 6000 fleet — fine for "does the agenda fit", still missing the 6000 numbers |
| **C** | **Prototype on a cloud RTX PRO 6000 / RTX 6000 Ada bare-metal instance** for the calibration only, keeping this VM as the infra/k8s prototype. | ~1 instance-hour + egress for a 16 GB image (or push from this box) | Cost, and a different driver stack to keep honest about |
| **D** | Fork/patch `mujoco_warp` to preallocate inside capture (or push the fix upstream). | Days, on a pinned third-party lib, unknown how many allocations are affected | Divergence from the pinned Isaac Lab SHA the event depends on; performance unknown; **not recommended for an event** |

**Recommendation: A, with B as the fallback if the ESXi host can't be changed.** And separately,
regardless of which we pick: **get written confirmation of how the production GPUs are provisioned.**

## What is NOT blocked

Verified working on this box already: registry → image build → containerd pull → GPU pod
(12/12 station checks, Blackwell visible to torch, 21 MicroDuck tasks registered), anonymous NGC/Nucleus
pulls (no API key), the pretrained walker download + load (**ONNX export succeeded** — the checkpoint
itself is fine), and SimReady prop staging. The pipeline around the physics engine is sound; it is the
physics engine that cannot start.
