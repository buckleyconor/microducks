# MicroDuck RL Lab — Deployment Guide (Dell Pro Max with GB10)

Step-by-step technical setup for the 60-minute MicroDuck obstacle-course lab.
Complete every section on **each** GB10 workstation before the event.

> Note: Isaac Sim source-build steps and package versions change between
> releases. Treat the commands below as a scaffold and verify against the
> current official Isaac Sim / Isaac Lab documentation for your pinned version.

## 1. Hardware Requirements

### Per participant station (minimum)
| Item | Specification |
|---|---|
| Workstation | Dell Pro Max with GB10 (Grace Blackwell, aarch64) |
| Memory | Unified 128 GB pool (shared CPU/GPU) |
| Storage | ≥ 100 GB free (≈50 GB for Isaac Sim build + assets + checkpoints) |
| Display | 1080p or better |
| Input | Keyboard + mouse |
| Network | Access to Hugging Face and NVIDIA package sources during setup |

### Instructor / shared
| Item | Specification |
|---|---|
| Projector or large display | For instructor screen |
| Asset distribution | Shared network share or USB with pre-downloaded asset pack |
| Fallback media | Pre-recorded fine-tune + validation videos |

## 2. Software Requirements

| Component | Version / Notes |
|---|---|
| OS | Linux (Ubuntu-based) on aarch64; verify Dell Pro Max GB10 support matrix |
| NVIDIA driver | Version matching CUDA 13 |
| CUDA Toolkit | 13.x |
| GCC | 11 |
| Git + Git LFS | Required for Isaac Sim source build |
| Python | As required by Isaac Sim / Isaac Lab (use `uv` for env management) |
| Isaac Sim | Built from source for Arm64 (not pip install) |
| Isaac Lab | Installed on top of Isaac Sim |
| Newton | Physics engine bundled/configured via Isaac Lab |
| TensorBoard | For training curve monitoring |
| FreeCAD | Optional, only if doing manual asset edits |
| Blender | Optional, only if doing manual asset edits |

## 3. Models & Assets

| Item | Source | Purpose |
|---|---|---|
| Pretrained MicroDuck walking checkpoint | Provided by lab organizers | Warm-start foundation |
| SimReady USD asset library (subset) | Hugging Face — SimReady Central Library | Obstacle course objects |
| Starter obstacle-course stage (.usd) | Built by organizers | Base scene with MicroDuck placed |
| Warm-start fine-tune config | Built by organizers | Reward + PPO settings for target skill |

MicroDuck policy architecture reference (for verification): 61-input actor,
76-input critic, `[512, 256, 128]` MLP.

## 4. GB10 Pre-Requisites Checklist

- [ ] OS updated and rebooted
- [ ] NVIDIA driver installed and `nvidia-smi` reports the GB10 GPU
- [ ] CUDA 13 toolkit installed and `nvcc --version` confirms 13.x
- [ ] GCC 11 installed and selectable
- [ ] Git and Git LFS installed; `git lfs install` run
- [ ] ≥ 100 GB free disk confirmed (`df -h`)
- [ ] Python + `uv` installed
- [ ] Network access to Hugging Face and NVIDIA sources verified
- [ ] Display/remote desktop working for Isaac Sim GUI

## 5. Step-by-Step Build

### Step 1 — OS and driver prep
1. Update OS packages and reboot.
2. Install the NVIDIA driver matching CUDA 13.
3. Verify: `nvidia-smi` shows the GPU and driver version.

### Step 2 — Toolchain
1. Install GCC 11 and confirm `gcc --version`.
2. Install CUDA 13 toolkit; confirm `nvcc --version`.
3. Install Git and Git LFS; run `git lfs install`.

### Step 3 — Build Isaac Sim from source (Arm64)
1. Clone the Isaac Sim repository for your pinned release.
2. Follow the official Arm64 / aarch64 source-build instructions for that release.
3. Confirm disk headroom before building (≈50 GB).
4. Run the build (expect ~10–20 min on GB10).
5. Launch Isaac Sim once to confirm the GUI opens.

> Verify the exact build commands against the current Isaac Sim documentation.
> Do not run the x86 pip install path on GB10.

### Step 4 — Install Isaac Lab
1. Clone Isaac Lab at the version compatible with your Isaac Sim build. See https://build.nvidia.com/spark/isaac/instructions 
2. Create the environment with `uv` and install Isaac Lab against the local
   Isaac Sim.
3. Verify environment discovery:
   `uv run isaaclab list_envs --keyword MicroDuck --show_presets`
   and confirm the MicroDuck tasks appear.

### Step 5 — Register / verify the MicroDuck task
1. If MicroDuck is not in mainline Isaac Lab, install the organizer-provided
   task package.
2. Re-run `list_envs` and confirm the MicroDuck train and play tasks are listed.

### Step 6 — Download and stage assets
1. Download the curated SimReady subset from Hugging Face to a local folder.
2. Confirm each asset is USD with collision, mass, and friction configured.
3. Place assets in the shared asset directory referenced by the starter stage.

### Step 7 — Prepare the starter stage
1. Open the organizer-provided starter `.usd` in Isaac Sim.
2. Confirm MicroDuck is present, actuated, and has sensors configured.
3. Confirm ground plane, lighting, and example obstacles render correctly.
4. Save and re-open to confirm the stage loads cleanly.

### Step 8 — Prepare the warm-start checkpoint
1. Copy the pretrained MicroDuck checkpoint to the expected path.
2. Confirm the warm-start config points at the actor weights and observation
   normalization.
3. Run a short smoke test (`isaaclab play`) with the checkpoint to confirm it
   loads and the duck moves.

### Step 9 — Configure the warm-start fine-tune
1. Set environment count to **512–1024** (GB10 memory constraint).
2. Set training iterations to a ~15–18 min timebox.
3. Confirm the reward function targets the chosen skill (e.g., ramp traversal).
4. Confirm TensorBoard logging is enabled and the log dir is writable.

### Step 10 — Validation viewer
1. Confirm the play command works with visualization:
   `uv run isaaclab play ... --checkpoint latest --viz newton_gl`
   (verify flags against your Isaac Lab version).
2. Confirm video capture or screen recording is available per station.

### Step 11 — Dry run (do this 24h before the event)
1. Run the full 60-minute agenda end-to-end on one station.
2. Record actual timings for layout, fine-tune, and validation.
3. Adjust env count / iterations so fine-tuning fits the 20–40 min slot.
4. Capture fallback videos during this dry run.

## 6. Verification Checklist (pre-event)

- [ ] `nvidia-smi` OK on every station
- [ ] Isaac Sim GUI launches on every station
- [ ] `isaaclab list_envs --keyword MicroDuck` returns tasks on every station
- [ ] Starter stage loads with MicroDuck actuated on every station
- [ ] Pretrained checkpoint loads and duck moves in play viewer
- [ ] Warm-start fine-tune runs and logs to TensorBoard
- [ ] SimReady assets visible and placeable in the stage
- [ ] Fallback videos copied to every station
- [ ] Asset pack distributed (network share or USB)

## 7. Known Caveats & Risks

| Risk | Mitigation |
|---|---|
| Isaac Sim source build fails on Arm64 | Build 24h+ ahead; keep a known-good build image |
| MicroDuck task not in mainline Isaac Lab | Ship organizer task package; verify in dry run |
| GB10 memory limits env count | Cap at 512–1024; tune iterations to timebox |
| BAM actuator models are MuJoCo-oriented | Adapt actuator-model ideas into Isaac Lab; do not assume drop-in |
| Slow asset downloads at event | Pre-download everything; no live Hugging Face pulls |
| Training does not converge in timebox | Validate with pretrained checkpoint; discuss outcome |

## 8. Troubleshooting Quick Reference

| Symptom | First check |
|---|---|
| Isaac Sim won't launch | Driver/CUDA versions; GUI/display access; disk space |
| `list_envs` shows no MicroDuck | Task package installed? Isaac Lab version match? |
| Checkpoint fails to load | Path, architecture match (61/76, [512,256,128]) |
| Training loss flat | Env count, reward config, warm-start weights loaded |
| Assets have no physics | Not SimReady; add collision/mass/friction manually |
| Out of memory during training | Reduce env count; close other GPU consumers |