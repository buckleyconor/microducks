# MicroDuck RL Lab — Deployment Guide (Ubuntu VM + RTX PRO 6000)

Step-by-step technical setup for the 60-minute MicroDuck obstacle-course lab,
deployed on an **Ubuntu virtual machine** using **Docker** or **MicroK8s**, with
an **NVIDIA RTX PRO 6000 Blackwell** GPU passed through to the VM.

Complete every section on **each** VM before the event.

> Note: Container tags and driver versions move between releases. Treat the
> commands below as a scaffold and verify against the current official Isaac Sim,
> Isaac Lab, and NVIDIA Container Toolkit documentation for your pinned versions.

---

## 1. Hardware Requirements

### Per participant station (minimum)
| Item | Specification |
|---|---|
| GPU | **NVIDIA RTX PRO 6000 Blackwell** (Workstation Edition), passed through to the VM |
| GPU VRAM | **48 GB minimum for Isaac Sim’s “Ideal” tier**; many cards ship with **96 GB** |
| Host CPU | Intel Core i9 / AMD Ryzen 9 or Threadripper, **16 cores** recommended |
| Host RAM | **64 GB** recommended for the host plus VM |
| VM RAM | **32 GB minimum, 64 GB recommended** |
| VM Storage | **≥ 500 GB SSD**; 1 TB NVMe preferred |
| VM OS | **Ubuntu 22.04 or 24.04 LTS (x86_64)** |
| Network | Outbound HTTPS to NGC (`nvcr.io`) and Omniverse asset endpoints during setup |

The RTX PRO 6000 Blackwell is listed as the **Ideal** GPU tier for Isaac Sim, with
a VRAM requirement of **48 GB** (the card itself typically has 96 GB). It has RT
Cores, which Isaac Sim requires—data-center GPUs without RT Cores (A100, H100)
are not supported. **Linux container deployment is the only supported container
path**; Windows containers are not an option.

### Instructor / shared
| Item | Specification |
|---|---|
| Projector or large display | For instructor screen |
| Asset distribution | Shared network share or USB with pre-downloaded asset pack |
| Fallback media | Pre-recorded fine-tune + validation videos |

---

## 2. Software Requirements

| Component | Version / Notes |
|---|---|
| Host OS | Ubuntu 22.04/24.04 LTS (x86_64) |
| VM hypervisor | KVM/QEMU with **VFIO GPU passthrough** (or vGPU if licensed) |
| NVIDIA driver (VM guest) | Driver supporting Isaac Sim 5.1+ and CUDA 12.8; tested working with **580.173.02** on RTX PRO 6000 Blackwell |
| CUDA | 12.8+ (matches driver and Isaac Sim container) |
| Docker Engine | 24.0+ (if using Docker path) |
| Docker Compose | v2 plugin (if using Docker path) |
| NVIDIA Container Toolkit | 1.14+ (required for Docker GPU access) |
| MicroK8s | Latest stable (if using Kubernetes path) |
| NVIDIA GPU Operator | Installed via MicroK8s GPU add-on or Helm |
| NGC CLI + API key | For pulling Isaac Sim / Isaac Lab containers |
| TensorBoard | For training curve monitoring |

**Container-first approach:** Unlike the GB10 guide, you do **not** source-build
Isaac Sim. You pull the official Isaac Sim container from NGC, and Isaac Lab
layers its dependencies on top of that image.

---

## 3. Models & Assets

| Item | Source | Purpose |
|---|---|---|
| Isaac Sim container | `nvcr.io/nvidia/isaac-sim:<tag>` | Simulation runtime |
| Isaac Lab container | `nvcr.io/nvidia/isaac-lab:<tag>` (NGC) | RL training framework on top of Isaac Sim |
| Pretrained MicroDuck walking checkpoint | Provided by lab organizers | Warm-start foundation |
| SimReady USD asset library (subset) | Hugging Face — SimReady Central Library | Obstacle course objects |
| Starter obstacle-course stage (.usd) | Built by organizers | Base scene with MicroDuck placed |
| Warm-start fine-tune config | Built by organizers | Reward + PPO settings for target skill |

Isaac Lab’s NGC container is available for both **linux/amd64** and **linux/arm64**;
on an x86_64 Ubuntu VM you will pull the amd64 manifest.

MicroDuck policy architecture reference (for verification): 61-input actor,
76-input critic, `[512, 256, 128]` MLP.

---

## 4. VM & GPU Pre-Requisites Checklist

### Host / hypervisor
- [ ] BIOS: IOMMU enabled (VT-d / AMD-Vi)
- [ ] GPU bound to `vfio-pci` on the host (if using passthrough)
- [ ] GPU confirmed visible to the VM (`lspci -d 10de:`)
- [ ] VM configured with the GPU as a PCI passthrough device

### Inside the Ubuntu VM
- [ ] Ubuntu 22.04/24.04 installed and updated
- [ ] NVIDIA guest driver installed (580.173.02 or current production branch)
- [ ] `nvidia-smi` reports the RTX PRO 6000 and correct VRAM
- [ ] CUDA 12.8+ toolkit installed (`nvcc --version`)
- [ ] ≥ 500 GB free disk confirmed (`df -h`)
- [ ] Outbound HTTPS to `nvcr.io` and Omniverse asset endpoints verified
- [ ] Display/remote desktop working for Isaac Sim GUI (or headless workflow planned)

### Container runtime (choose one)
- [ ] **Docker path:** Docker Engine 24.0+, Compose v2, NVIDIA Container Toolkit 1.14+ installed and `--gpus all` test passes
- [ ] **MicroK8s path:** MicroK8s installed, `microk8s enable gpu` run, GPU Operator pods healthy, `microk8s kubectl` works

---

## 5. Step-by-Step Build

### Step 1 — Prepare the Ubuntu VM and GPU passthrough
1. On the host, enable IOMMU and bind the RTX PRO 6000 to `vfio-pci`.
2. Attach the GPU to the Ubuntu VM as a PCI passthrough device.
3. Boot the VM and confirm `lspci -d 10de:` shows the RTX PRO 6000.
4. Install the NVIDIA guest driver (580.173.02 or current production branch).
5. Verify: `nvidia-smi` shows the GPU, driver version, and VRAM (48 GB reported
   requirement; 96 GB if the card is the full variant).

### Step 2 — Install CUDA and container tooling
1. Install CUDA 12.8+ toolkit; confirm `nvcc --version`.
2. **Docker path:**
   - Install Docker Engine 24.0+ and the Compose v2 plugin.
   - Install the **NVIDIA Container Toolkit 1.14+**.
   - Configure the Docker runtime and test:
     `docker run --rm --gpus=all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi`
3. **MicroK8s path:**
   - Install MicroK8s.
   - Enable the GPU add-on: `sudo microk8s enable gpu`
   - Verify GPU Operator pods: `microk8s kubectl get pods -n gpu-operator`
   - Confirm the GPU is allocatable: `microk8s kubectl describe node | grep nvidia.com/gpu`

> Use `--gpus all` rather than the legacy `nvidia` runtime in Compose files;
> recent Isaac Lab container configurations have moved to this approach to avoid
> “unknown or invalid runtime name” errors.

### Step 3 — Authenticate to NGC and pull containers
1. Generate an NGC API key from the NVIDIA Developer Program.
2. Log in: `docker login nvcr.io` (username `$oauthtoken`, password = API key).
3. Pull the **Isaac Sim** container:
   `docker pull nvcr.io/nvidia/isaac-sim:<tag>`
4. Pull the **Isaac Lab** container:
   `docker pull nvcr.io/nvidia/isaac-lab:<tag>`
   (Isaac Lab images are ~12–15 GB compressed; expect amd64 manifest.)
5. For MicroK8s, use `microk8s ctr images pull` or configure an image pull
   secret for `nvcr.io`.

### Step 4 — Run and verify Isaac Sim in a container
1. Start the Isaac Sim container with GPU access:
   - Docker: `docker run --gpus all -it --rm nvcr.io/nvidia/isaac-sim:<tag>`
   - MicroK8s: deploy the provided pod/Helm chart with `nvidia.com/gpu: 1`
2. Confirm the Isaac Sim GUI or headless launcher starts and reports the RTX
   PRO 6000 as the rendering device.

### Step 5 — Install / launch Isaac Lab
1. Clone Isaac Lab if you are building the layered image:
   `git clone https://github.com/isaac-sim/IsaacLab.git`
2. Use the provided `docker/` directory, Dockerfile, and `docker-compose.yaml`
   to layer Isaac Lab onto the Isaac Sim base image.
3. Alternatively, run the **pre-built Isaac Lab NGC container** for headless
   training.
4. Verify environment discovery inside the container:
   `./isaaclab.sh -p -m isaaclab list_envs --keyword MicroDuck --show_presets`
   and confirm MicroDuck tasks appear.

### Step 6 — Register / verify the MicroDuck task
1. If MicroDuck is not in mainline Isaac Lab, install the organizer-provided
   task package into the container’s mounted workspace.
2. Re-run `list_envs` and confirm the MicroDuck train and play tasks are listed.

### Step 7 — Download and stage assets
1. Download the curated SimReady subset from Hugging Face to a mounted volume
   visible inside the container (e.g., `./assets:/workspace/assets`).
2. Confirm each asset is USD with collision, mass, and friction configured.
3. Reference the asset path in the starter stage.

### Step 8 — Prepare the starter stage
1. Open the organizer-provided starter `.usd` in Isaac Sim (inside the
   container, with a GUI or remote desktop).
2. Confirm MicroDuck is present, actuated, and has sensors configured.
3. Confirm ground plane, lighting, and example obstacles render correctly.
4. Save and re-open to confirm the stage loads cleanly.

### Step 9 — Prepare the warm-start checkpoint
1. Copy the pretrained MicroDuck checkpoint to a mounted volume.
2. Confirm the warm-start config points at the actor weights and observation
   normalization.
3. Run a short smoke test (`play`) with the checkpoint to confirm it loads and
   the duck moves.

### Step 10 — Configure the warm-start fine-tune
1. Set environment count to **2048–4096** — the RTX PRO 6000’s 48 GB+ VRAM
   comfortably handles the reference 4096-environment run that was used in
   NVIDIA’s MicroDuck workstation benchmark.
2. Set training iterations to a ~15–18 min timebox.
3. Confirm the reward function targets the chosen skill (e.g., ramp traversal).
4. Enable TensorBoard logging to a mounted log directory.

### Step 11 — Validation viewer
1. Confirm the play command works with visualization inside the container:
   `./isaaclab.sh -p scripts/... --task ... --checkpoint latest --viz ...`
   (verify flags against your Isaac Lab container version).
2. Confirm video capture or screen recording is available per station.

### Step 12 — Dry run (do this 24h before the event)
1. Run the full 60-minute agenda end-to-end on one VM.
2. Record actual timings for layout, fine-tune, and validation.
3. Adjust env count / iterations so fine-tuning fits the 20–40 min slot.
4. Capture fallback videos during this dry run.

---

## 6. Verification Checklist (pre-event)

- [ ] `nvidia-smi` OK inside the VM and inside the container on every station
- [ ] Isaac Sim container launches and detects the RTX PRO 6000
- [ ] Isaac Lab container lists MicroDuck tasks on every station
- [ ] Starter stage loads with MicroDuck actuated on every station
- [ ] Pretrained checkpoint loads and duck moves in the play viewer
- [ ] Warm-start fine-tune runs and logs to TensorBoard
- [ ] SimReady assets visible and placeable in the stage
- [ ] Fallback videos copied to every station
- [ ] Asset pack distributed (network share or USB)
- [ ] MicroK8s GPU Operator healthy (if K8s path) or `--gpus all` test passes (if Docker path)

---

## 7. Known Caveats & Risks

| Risk | Mitigation |
|---|---|
| GPU passthrough fails or is unstable | Verify IOMMU groups; test with a minimal CUDA container before the event |
| `nvidia` runtime errors in Compose | Use `--gpus all` / `driver: nvidia` with `capabilities: [gpu]` instead of the legacy runtime |
| MicroK8s containerd socket path mismatch | Configure the `CONTAINERD_SOCKET` override for MicroK8s in the GPU Operator values |
| NGC image pull rate limits or auth failure | Pre-pull all images 24–48h ahead; cache them on each VM |
| Container driver/CUDA mismatch | Pin the guest driver to 580.173.02 or the production branch matching the Isaac Sim container |
| MicroDuck task not in mainline Isaac Lab | Ship organizer task package into the container workspace; verify in dry run |
| VRAM limits when adding cameras | RTX PRO 6000 has ample VRAM, but monitor with `nvidia-smi dmon`; vision tasks can still spike memory |
| Training does not converge in timebox | Validate with pretrained checkpoint; discuss outcome |
| Isaac Sim GUI unavailable in headless VM | Use a remote desktop or the headless/streaming workflow; layout can be done via USD editing or a separate GUI session |

---

## 8. Troubleshooting Quick Reference

| Symptom | First check |
|---|---|
| `nvidia-smi` fails in VM | GPU passthrough / VFIO binding on host; guest driver installed |
| `nvidia-smi` fails in container | NVIDIA Container Toolkit installed; `--gpus all` used; runtime configured |
| Isaac Sim won’t launch in container | Driver/CUDA match; display/remote desktop; `/dev/dri` or GPU access |
| `list_envs` shows no MicroDuck | Task package installed? Container tag compatible? |
| Checkpoint fails to load | Path, architecture match (61/76, [512,256,128]) |
| Training loss flat | Env count, reward config, warm-start weights loaded |
| Assets have no physics | Not SimReady; add collision/mass/friction manually |
| MicroK8s GPU not allocatable | `microk8s enable gpu` run? GPU Operator pods healthy? containerd socket configured? |
| Out of memory during training | Reduce env count; check `nvidia-smi dmon` for spikes |