# GPU support on MicroK8s (GB10 workstation)

Bench notes for the GPU path on this deployment: why it is hand-wired rather than an addon or the
operator, what was verified, and what is still unvalidated. The lab deployment that depends on it is
`microduck_gb10_deployment_guide.md`; the sim-to-real plan that will need a CUDA compute test is
`notes/SIM2REAL-EVENT-PLAN.md`.

MicroK8s 1.35.6 (snap, `1.35/stable`) on Ubuntu 24.04.5, aarch64, NVIDIA GB10,
driver 580.178.04, container-toolkit 1.20.2 (already present for Docker).

## Why this is hand-wired

The `nvidia` addon no longer exists. It is absent from both the core and the
community addon repositories in 1.35 (`microk8s enable nvidia` returns
"Addon nvidia was not found in any repository"). The community repo is enabled;
there is simply no GPU addon in it.

The NVIDIA GPU Operator was deliberately **not** used. On an integrated ARM
GB10 with a pre-installed driver, the operator wants to own the driver
lifecycle — that is the combination that tends to wedge, and it would add a
component layer over a host we already control.

## What is actually configured

1. **containerd** — nothing changed. MicroK8s' own template
   (`/var/snap/microk8s/current/args/containerd-template.toml`) already declares
   runtime handler `nvidia-container-runtime` with
   `BinaryName = "nvidia-container-runtime"`, and that binary is on the host.
   No sudo, no config edit, no containerd restart was needed.

2. **RuntimeClass `nvidia`** (`runtimeclass.yaml`) — maps the name the upstream
   NVIDIA manifests expect onto that handler. Required because the default
   handler is `runc`.

3. **Device plugin** (`nvidia-device-plugin.yml`) — vendored from
   `NVIDIA/k8s-device-plugin` v0.17.4, `deployments/static/`, with two patches:

   - `runtimeClassName: nvidia` added. The upstream static manifest omits it, so
     on MicroK8s it runs under `runc` and sees no devices.
   - `NVIDIA_VISIBLE_DEVICES=all` and `NVIDIA_DRIVER_CAPABILITIES=utility,compute`
     added. The legacy `nvidia-container-runtime` hook only injects devices when
     these are in the container env. Images built `FROM nvidia/cuda` set them
     themselves; the device-plugin image does not.

4. Node label `nvidia.com/gpu.present=true` (convention, not required by the
   daemonset as configured).

## Verification performed

- `nvidia-smi` inside a pod on the `nvidia` RuntimeClass: sees `NVIDIA GB10`.
- Device plugin registered `nvidia.com/gpu` with kubelet; node capacity = 1.
- `gpu-smoke-test.yaml`, requesting `nvidia.com/gpu: 1`, Succeeded, and the GPU
  UUID inside the pod matches the host UUID
  (`GPU-<uuid>`) — i.e. the device plugin did the assignment, not just
  device passthrough.

## Known gaps / unvalidated

- **No CUDA compute test.** Only NVML/`nvidia-smi` and device assignment are
  proven. GB10 is Blackwell `sm_121`, which needs CUDA 13.x to compile for —
  `cuda:12.6.0-base` cannot build a kernel for it. Compile-path validation is
  still outstanding.
- **`memory.total` reports `[N/A]`** and the plugin logs
  `Ignoring error getting device memory: Not Supported`. Expected on GB10
  unified memory, not a fault. Consequence: no
  `nvidia.com/gpu.memory` resource, and no MIG-style slicing. One GPU, one pod.
- **No gpu-feature-discovery**, so there are no `nvidia.com/gpu.product` /
  `nvidia.com/gpu.family` node labels. Add
  `deployments/static/gpu-feature-discovery-daemonset.yaml` if anything needs to
  schedule on GPU model.
- **Not validated arm64 CUDA image availability** beyond `cuda:12.6.0-base`.
- GPU memory is unified from the 121 GB host pool. Docker- and
  containerd-hosted GPU workloads contend for the same memory; requesting
  `nvidia.com/gpu: 1` does not reserve any of it.

## Files

| File | Purpose |
| --- | --- |
| `runtimeclass.yaml` | RuntimeClass `nvidia` -> handler `nvidia-container-runtime` |
| `nvidia-device-plugin.yml` | Patched upstream v0.17.4 static daemonset |
| `gpu-smoke-test.yaml` | Requests 1 GPU, prints GPU UUID — re-run after upgrades |
