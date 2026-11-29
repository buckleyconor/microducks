# MicroDuck Gym — Prototype Environment Spec

**Target:** this box (single Ubuntu 24.04 VM + RTX PRO 6000 Blackwell, MicroK8s) as one lab station
**Production:** Charmed Kubernetes cluster, RTX PRO 6000 GPUs (+ separate GB10 stations)
**Status:** v0.3 — decisions D1–D9 taken (§11); **P0, P1, P2a, P3 done** (§6). Physics is unblocked
(X11 resolved); the open problem is scope, not infrastructure (R9 accepted with D2, R11 open). Latest
build log: T+245.
**Base doc:** `microduck_deployment_guide_rtxpro6000.md` (the "guide")

---

## 1. Scope

**In scope (prototype):** reproduce one participant station end-to-end — Isaac Sim + Isaac Lab +
MicroDuck task, SimReady assets, pretrained walker checkpoint, warm-start fine-tune inside a
wall-clock timebox, play-viewer validation, TensorBoard — and make it reproducible as a container
plus a MicroK8s pod so the design transfers to Charmed K8s.

**Out of scope (prototype):** real MicroDuck robot, ONNX→robot deploy, multi-station scaling
(1 GPU = 1 station here), GB10 Arm64 path (separate guide).

## 2. Prototype host — verified inventory

| Item | Value | vs guide §1 |
|---|---|---|
| GPU | `NVIDIA RTX Pro 6000 Blackwell DC-96Q`, 98,304 MiB, compute 12.0, PCI `0000:02:00.0` — **vGPU**: Product Brand *NVIDIA RTX Virtual Workstation*, `GPU Virtualization Mode: VGPU`, host driver `nvidia-linux-grid-580`. **CUDA memory pools: supported** (`make mempool` → GO, re-checked 2026-11-27 after the host change) | DC edition, 96 GB; **not** a passthrough (see X1/X11) |
| Driver | 580.178.04, open kernel module | guide tested 580.173.02 — newer same branch, OK |
| Virtualisation | `systemd-detect-virt` = **vmware**, GPU delivered as a **GRID vGPU (`96Q` profile)** | guide §4 assumes KVM/QEMU + VFIO passthrough — wrong shape *and* insufficient (X11) |
| CPU / RAM | 32 cores / 251 GiB / swap 2 GiB | exceeds minimums |
| Disk | `/` 2.0 TiB, 1.8 TiB free (single partition, no separate NVMe) | exceeds ≥500 GB |
| CUDA toolkit | `/usr/local/cuda-13.0` (nvcc not on PATH) | guide says 12.8+ — satisfied |
| Docker | 29.10.1 active, data-root `/mnt/docker`, nvidia runtime in daemon.json | present |
| NVIDIA Container Toolkit | 1.20.2 | ≥1.14 OK |
| MicroK8s | v1.36.2, containerd 2.2.3, single node `ubuntu-24-04` @ 192.0.2.10 | present |
| Addons enabled | dns, gpu/nvidia, helm3, cert-manager, ingress (traefik), hostpath-storage, metrics-server, ha-cluster | GPU path already in place |
| GPU Operator | `gpu-operator-resources` healthy; `nvidia-cuda-validator` Completed; **allocatable `nvidia.com/gpu: 1`** | guide §4 checklist already met |
| GUI | local X on `:0` (Xorg holds ~67 MiB of VRAM), active seat0 session; **no xrdp/VNC installed**, gdm enabled | guide §7 "headless VM" risk is live |
| Egress | nvcr.io 200, github 200, huggingface.co 200, pypi.nvidia.com 200, S3 asset bucket 200 | OK |
| Secrets | `~/.docker/config.json` has an **nvcr.io credential that returns 401** (stale/invalid); no HF token | see D3 |

## 3. Deviations from the guide (all verified, not assumed)

| # | Guide says | Reality / correction | Impact |
|---|---|---|---|
| X1 | §4 KVM/QEMU + VFIO host prep | Host is **VMware**; GPU already passed through and visible | Skip §4 host checklist entirely |
| X2 | §2/§5 "Isaac Sim 5.1+" | MicroDuck tasks need **Isaac Sim 6.2** (Isaac Lab `exp/microduck` pins `isaacsim==6.2.0.0`, container `nvcr.io/nvidia/isaac-sim:6.2.0`, Nucleus assets under `Assets/Isaac/6.2`) | Guide's version guidance is stale; use 6.2 |
| X3 | §3 "Isaac Lab NGC container" | `nvcr.io/nvidia/isaac-lab` **exists** (tags incl. `3.0.0`, amd64+arm64, ~15.6 GB compressed) but has **no MicroDuck tasks** — MicroDuck lives on branch `exp/microduck` only | Must layer `exp/microduck` (via upstream `docker/Dockerfile.base`) on `isaac-sim:6.2.0`; do not expect the stock `isaac-lab` image to work |
| X4 | §Step 3 NGC API key required | `isaac-sim:6.2.0` and `isaac-lab:3.0.0` **pull anonymously** (token endpoint is open; manifest HTTP 200; partial `docker pull` succeeded). MicroDuck USDs and `nvidia/simready-assets` are also public | Prototype needs **no NGC key**; key only needed if you want a private mirror/entitlements |
| X5 | §Step 6 "install organizer task package if not in mainline" | MicroDuck **is** upstream: `source/isaaclab_tasks/isaaclab_tasks/contrib/microduck/` on `exp/microduck` (flat/rough velocity, sitstand, standup, velstand, ballkick, groundpick, roulade, rollers, spin, ToF obstacle avoidance) | No mystery package; pin the branch SHA |
| X6 | §Step 10 "2048–4096 envs comfortably fits 48 GB" | Upstream reference: **16,384 envs × 1,500 iters** (full), and **4,096 envs × 3,000 iters ≈ 6 h on DGX Spark (GB10)** | A 15–18 min fine-tune is ~400–700 iters at 4,096 envs even on a fast card — must be **measured, not assumed** (§7) |
| X7 | Event guide "warm-start fine-tune the locomotion policy at an obstacle" | Upstream offers two *different* things: (a) `IsaacContrib-Velocity-Rough-MicroDuck` `presets=backlash` = warm-start **the walker**; (b) `IsaacContrib-ObstacleAvoidance-Flat-MicroDuck` = walker **frozen**, a new ToF nav policy trains from zero | Agenda content depends on which one → **D4** |
| X8 | §Step 7–8 "organizer starter .usd, drag-and-place" | Upstream **samples obstacle layouts in code** at reset (`assets/simready` props + cones + primitives); there is no GUI→training scene handoff in the repo | Manual GUI layout is real new engineering, not a config toggle → **D5** |
| X9 | §4 "CUDA 12.8+" | Branch pins `torch==2.11.0`, `warp-lang==1.17.0`, `newton[sim]@git 42f7def1`, `rsl-rl-lib==5.5.1`, **Python 3.12** | Blackwell needs the new stack; container path is the sane way to hold it |
| X10 | §5 treat Docker/MicroK8s as equivalent | **Docker's image store is invisible to MicroK8s containerd** (containerd 2.2.3). Built image must be exported/imported or served from a registry | Needs a decision on image flow → resolved as D7 (local registry) |
| X12 | §Step 7.2 "confirm each asset is USD with collision, mass, and friction configured" | On real SimReady packages, **collision and mass live only in the per-engine payload layers** (`payloads/instances_newton.usda` etc.). The root composition shows `collision=0` for all three curated props | Checklist run naively reports every asset as physics-less. Our verifier checks the **engine payload**, which is also why upstream spawns via `spawn_fixed_prop` instead of shipping prepared USDs |
| X11 | §1/§4 "GPU **passed through** to the VM", checklist = IOMMU + `vfio-pci` | The box is still a **GRID vGPU (`DC-96Q`)** — and yet CUDA memory pools **now work**: the fix was an **advanced VM setting in vSphere that exposes mempools to the guest** (no driver, profile, module or image change). `cudaMallocAsync` succeeds, Warp allocates inside graph capture, MicroDuck physics runs | **RESOLVED** (was the P1/P3 blocker). Two lessons stand: the guide's §4 checklist does not imply the lab runs — a mempool/CUDA-graph probe must be added to it — and `nvidia-smi -q` **cannot** be used to predict this: "DC-96Q / RTX Virtual Workstation / VGPU" reads identically before and after. It is also a *per-VM* flag, so a fleet can be mixed. See [`notes/BLOCKER-vgpu-mempool.md`](notes/BLOCKER-vgpu-mempool.md) |
| X13 | §Step 7–8 assume the **Isaac Sim GUI** is available for drag-and-place | **RETRACTED — the GUI works on this image; the diagnosis was wrong.** The failure was import order, not an ABI war: the image contains pxr **26.8** (venv `usd-exchange` 3.0.1) *and* Kit's own pxr **0.25.11**, which is what `omni.usd.libs-1.0.3+187cf21b` was built against, and whichever imports first wins. `isaaclab play` parses the env cfg *before* starting Kit, so the task module pulls 26.8 into the process and Kit's USD libraries then fail with ~89 `pxrInternal_v0_25_11` undefined symbols. Importing pxr before `AppLauncher` reproduces the same failure inside NVIDIA's own `nvcr.io/nvidia/isaac-lab:3.0.0` (83 errors, no window), so it is a CLI-ordering incompatibility with source-build containers, not a defect of our image. `scripts/gui-play.py` starts Kit first: 0 errors, scene renders, UI responsive. Second cause, also fixed: the cfg needs `isaaclab.app.sim_launcher.validate_launch(cfg, args)` applied, or `cfg.sim.visualizer_cfgs` is empty → `sim.is_rendering` False → `env.step()` renders with `skip_app_pumping=True` forever, which looks like "window open, nothing drawn, clicks ignored" | Native GUI authoring is available (see revised D5). Consequence to re-measure: R2 contention between the viewport and a 2,048-env training run, and `isaaclab play --viz kit` must be treated as unusable on this image everywhere it appears |
| X14 | §Step 9/§10 read as if installing Isaac Lab leaves a station self-contained | **The duck is fetched from the internet at every start-up.** `isaaclab_assets/robots/microduck.py:70` sets `usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/PollenRobotics/MicroDuck/microduck_walk.usd"`, and the backlash preset swaps in `microduck_walk_backlash.usd`; the pretrained walker is resolved the same way. With egress denied, `isaaclab play` fails on `FileNotFoundError: …/microduck_walk_backlash.usd`. **The failure shape is the dangerous part:** when the block is a packet DROP (typical venue wifi) rather than a DNS refusal, the run does not fail — it sat in `SYN_SENT` for **15+ minutes** and never started | Fixed with upstream's own documented knob, `ISAACSIM_ASSET_ROOT` (`isaaclab/utils/assets.py:192`), pointed at a **21 MB mirror** on the station PVC built by `scripts/fetch-mirror.sh` (two robot USDs + the walker checkpoint, laid out like the Nucleus tree). The station manifest sets it; `make check` now asserts the mirror is present and on the volume, because a *partial* mirror breaks runs even with egress. Verified offline end-to-end: play + train, 11 assertions (`./scripts/offline-check.sh`). **The list of mirrored paths is per-task** — when D5/P2b adds assets, they must be added to `fetch-mirror.sh` and the offline check re-run |

## 4. Pinned artifact manifest (each row verified live)

| Artifact | Pin | Verified |
|---|---|---|
| Isaac Sim container | `nvcr.io/nvidia/isaac-sim:6.2.0` (amd64+arm64) | manifest 200, anon pull OK |
| Isaac Lab (fallback base only) | `nvcr.io/nvidia/isaac-lab:3.0.0` | manifest 200; **no MicroDuck** |
| Isaac Lab source | `github.com/isaac-sim/IsaacLab` branch `exp/microduck`, SHA `802b8d5d` (2026-11-20), `VERSION=3.0.0` | branch API 200 |
| Install method | upstream `docker/Dockerfile.base` → uv 0.12.9 venv at `/opt/isaaclab-venv`, `UV_PYTHON=/isaac-sim/kit/python/bin/python3`, `UV_PYTHON_PREFERENCE=only-system` | Dockerfile read |
| Tasks | `IsaacContrib-Velocity-Rough-MicroDuck`, `IsaacContrib-ObstacleAvoidance-Flat-MicroDuck`, `presets=backlash` | blog + `preset_configs.py` |
| Pretrained walker | `isaaclab play --checkpoint pretrained` → cached under `.pretrained_checkpoints/…`, ONNX under Isaac `6.2` PretrainedCheckpoints prefix | S3 prefix listable, public |
| MicroDuck robot USDs | `ISAACLAB_NUCLEUS_DIR/Robots/PollenRobotics/MicroDuck/*.usd` (8 USDs) | `microduck_walk.usd` HTTP 200 |
| SimReady props | dataset `nvidia/simready-assets` @ `9d4556bfe80868c1d27a7a7ba1c2774e63e8cedd`: `box_cardboard_a01`, `trashCan_office_black_a03`, `table_bedside_b01` | all three 200, public |
| Python / RL | `python>=3.12,<3.13`, `rsl-rl-lib==5.5.1`, `torch==2.11.0`, Newton `1.8.0.dev0` @ git SHA | pyproject |
| Licences | robot geometry **CC BY-NC-SA 4.0** (non-commercial!) + Apache-2.0 code; SimReady/NGC EULA (`ACCEPT_EULA=Y`) | `UPSTREAM.md` |

## 5. Architecture (as built)

```
L1 Image     IsaacLab@exp/microduck docker/Dockerfile.base  built by docker/buildx, PUSHED to the
             in-cluster registry: localhost:32000/microduck-gym/isaaclab-microduck:6.2.0-exp-microduck-802b8d5
             base = nvcr.io/nvidia/isaac-sim:6.2.0 (anonymous pull, no NGC key)
L2 Station   ONE participant station = ONE Pod = ONE GPU (MicroK8s only, decision D1).
             namespace microduck-gym, nodeSelector nvidia.com/gpu.present=true, limits nvidia.com/gpu=1
L3 Harness   scripts/ run inside the pod: station-check, fetch-walker, fetch-assets,
             train-warm (profile-driven), calibrate, read-tb
Infra        registry:2.8.3 on NodePort 32000 (decision D7) — the bridge between docker-as-builder
             and containerd-as-runtime, and the rehearsal of the fleet's pull-through cache
```

**Change from draft v0.1:** one `station-data` PVC (200 Gi) with `subPath` mounts instead of four
separate PVCs. Rationale: on a single node, splitting buys nothing and doubles the failure surface.
The *production* split is: per-participant namespace, read-only `assets` PVC (or image-baked assets),
and a `logs` PVC per participant. Documented here so the prototype is not mistaken for the topology.

In-container paths: `/data/lab/{logs/monitor,logs/calibration.tsv,videos,courses}` for our own
artifacts, and — importantly — the paths **the tools own**, which are PVC-backed via `subPath`:
`/workspace/isaaclab/.pretrained_checkpoints` (walker `.pt` + ONNX), `/workspace/isaaclab/logs`
(rsl_rl runs + TensorBoard events), `/workspace/isaaclab/assets/simready` (props, because
`SIMREADY_ASSET_ROOT` is `<repo>/assets/simready`), plus upstream's own persistence contract
(`/isaac-sim/kit/{cache,data}`, `/root/.cache/ov`, `/root/.cache/nvidia/GLCache`,
`/root/.nv/ComputeCache`, …). Mounting the upstream cache set is what keeps Kit/Nucleus warm
between runs, which is how risk R4 ("no egress at the event") becomes achievable.
Because the image's runtime user is `isaaclab` (uid 1000) and K8s does not chown hostPath volumes,
an **initContainer runs as root and chowns every subPath** before the station starts.

> Found the hard way: the first version mounted only `/data/lab`, so the walker checkpoint, every
> training log and all 398 MB of props sat in the **container layer** and vanished on the first pod
> restart (`0 .pt / 0 .onnx` after a rollout). Anything a tool writes must be mounted where the
> tool writes it, not where we would prefer to look for it.

## 6. Build plan & exit criteria (phases re-cut for a MicroK8s-only station)

Because the station *is* a pod (D1), the old P4 "pod-ify later" phase disappears — pod mechanics are
P0 now, and the P0 gate is the same gate the guide's §6 checklist asks for.

| Phase | Work | Exit criterion | Status |
|---|---|---|---|
| **P0** | repo scaffold, registry, image build+push, station pod, task registration | image in registry; pod Running; `nvidia-smi` in container; `list_envs --keyword MicroDuck --show_presets` lists `IsaacContrib-Velocity-Rough-MicroDuck` | **DONE — 12 PASS / 0 FAIL** |
| **P1** | walker fetch + play smoke (video), and the **GUI proof**: does the Isaac Sim viewport run on this VM at all (local X, VMware passthrough, DC-96Q)? | walker `.pt`/`.onnx` on the PVC, mp4 exists, GUI verdict recorded (feeds D5) | **DONE** — walker `.pt` (4.84 MB) + `policy.onnx`/`policy.pt` on the PVC, 1080p/60-frame mp4 recorded and collected to `/data/lab/videos`, on the clean `-r3` image. **GUI verdict: GO**, after X13 was retracted — the viewport renders the corridor and takes input, via `scripts/gui-play.py` (Kit must start before the task imports pxr). Re-prove with `./scripts/gui-proof.sh`, which now drives that path |
| **P2** | pinned SimReady props at the exact `simready_usd/sm_*_01.usd` paths + physics verification; then **P2b** course-spec loader proof | props load with collision/mass; a hand-written course measurably changes duck behaviour | **P2a DONE** (3/3 props at expected paths, collision+mass verified in the newton payload). **P2b no longer blocked** by infrastructure — it is now the critical path for D5 |
| **P3** | **calibration matrix**: env count × iterations → wall-clock, s/iter, peak VRAM, reward delta; GUI-vs-headless contention measured alongside | a table that sets `--num_envs`/`--max_iterations` so the fine-tune lands in 15–18 min with measurable improvement | **DONE for timing; the improvement half FAILED and that is the finding** — 4,096 envs = 2.02 s/iter, 4.8 GiB peak, ~510 iters inside the 18-min budget, but reward is **flat** across all three cells: the walker is already converged, so 80 iterations of the *same task* improve nothing (§7a). GUI contention is moot: the GUI does not start (X13) |
| **P4** | TensorBoard + (if D5 front-end needs it) course designer exposed via Ingress; GPU-return-after-delete assertion | services reachable; `nvidia.com/gpu` back to 1 after pod delete | **DONE for TensorBoard — 9 PASS / 0 FAIL** (`make services`, `./scripts/services-check.sh`): route serves 8 run directories through Traefik, viewer holds no GPU, run logs read-only, GPU released on station scale-down and taken again on scale-up, station 15/15 afterwards. The course-designer route is **not** built — it waits on D5/R11 |
| **P5** | 60-min dry run of the agenda + fallback recordings | timed run; fallback videos written | deferred |

**D9 status:** P0, P1, P2a and P3 are complete. The vGPU memory-pool blocker is **cleared** (X11);
what replaced it is a scope question, not an infrastructure one: a short fine-tune of an already
converged walker does not visibly improve anything (§7a), so the lab's 15-minute training block needs
an objective that the pretrained policy is *bad* at — which is exactly the participant-built course
(P2b / D5). See [`notes/BLOCKER-vgpu-mempool.md`](notes/BLOCKER-vgpu-mempool.md) for the resolution
and [`notes/STATE.md`](notes/STATE.md) for where to pick up.


## 7. Timebox math (why P3 exists)

Upstream datapoints: 16,384 envs × 1,500 iters = full reference run; DGX Spark did 4,096 envs ×
3,000 iters ≈ **6 h** (≈7.2 s/iter). An RTX PRO 6000 is materially faster than GB10, so assume
2–4× ⇒ 4,096 envs ≈ 2–3.6 s/iter ⇒ **15–18 min buys ~250–500 iterations**. Consequence: the lab
must be a genuinely short warm-start with a *narrow* objective (per the event guide's expectation
setting), and the guide's "2048–4096 comfortably" claim is about **VRAM**, not **wall clock**. P3
turns this into measured numbers instead of a guess. If measurement says <15 min gives no
measurable delta, we change the agenda, not the physics.

## 7a. Measured calibration (P3, 2026-11-27, image `-r3`, `presets=backlash`, seed 42)

Source of truth is `/data/lab/logs/calibration.tsv` (also `logs/p3-calibrate-2.log`); the numbers
below are that table, not a re-derivation. `s/iter` is from rsl_rl's own `Training time`, so it
excludes Isaac Sim start-up, which is reported separately because a participant's block pays for it
once, not per iteration.

| num_envs | s/iter | start-up | peak VRAM | iters inside 18 min | env-steps | reward (first → last logged)
|---|---|---|---|---|---|---|
| 1,024 | 1.43 | 42 s | 2.2 GiB | ~725 | 0.74 M | 0.09 → 7.68 |
| 2,048 | 1.79 | 45 s | 3.1 GiB | ~579 | 1.19 M | 0.09 → 7.77 |
| **4,096** | **2.02** | **51 s** | **4.8 GiB** | **~510** | **2.09 M** | 0.09 → 7.02 |

Three things this says that the guide and §7 could not:

1. **VRAM is a rounding error.** 4.8 GiB against 96 GiB. The guide's "2,048–4,096 comfortably" is
   true and irrelevant — wall clock and *learning value* are the constraints, not memory. 8,192 envs
   is probably affordable; it is not obviously *useful* (see 3).
2. **The guide's estimate holds.** 510 iterations in 18 min at 4,096 envs sits inside the 250–500
   §7 estimate, and the DGX Spark figure (≈7.2 s/iter) is ~3.6× this card — the 2–4× assumption was
   right.
3. **Nothing improved, and that is the headline.** "0.09 → 7.7" is the reward *estimator* warming
   up: at iteration 2 every cell already reads ~7.2 and the curve is flat to noise after that
   (`read-tb.py` prints the tail precisely so this cannot be hidden). At 4,096 the terrain
   curriculum even drifts **down** (2.68 → 2.64) while the action-rate penalty grows (-0.28 → -0.31)
   — a slightly worse, slightly smoother duck. Warm-starting a converged walker on the same task
   for 80 iterations is a no-op dressed as training.

**Consequence for the agenda (needs a decision, see §12.6):** the training block must fine-tune
against something the pretrained walker is *not* good at. The natural candidate is the course each
participant builds (P2b), where the walker starts failing and reward has somewhere to go. Keeping
`backlash` + 80 iterations would produce a run that finishes on time, draws a flat line on
TensorBoard, and teaches nothing about why.

**Measured alternative, archived for the revisit (D2 was retained anyway).**
`IsaacContrib-ObstacleAvoidance-Flat-MicroDuck` — a nav policy (3 velocity commands from an 8×8 ToF
history) trained **from zero** over the frozen walker, which loads `exported/policy.pt`, i.e. the
file P1 already produces. At 2,048 envs × 80 iters: **4.24 s/iter, 30.3 GiB VRAM, GPU utilisation
median 32% / max 37%**, and the curve moves — reward banded by 10 iterations went
-19.6, -28.7, -15.3, -4.3, **+23.8**, +20.3, +7.4, +3.1 while mean episode length went
117 → 870. Three things to carry forward: (a) reward **peaked at band 5 of 8 and fell back**, so the
final checkpoint is not the best one and any participant run should keep the best-banded checkpoint,
not the last; (b) 30 GiB against 96 GiB and 32% utilisation means this task is per-step-overhead
bound, so 4,096 envs would cost ~2× the VRAM for little more throughput, and 2,048 is the right
profile here (D6's 4,096 is a *velocity-task* conclusion); (c) most of the task's reward lives
outside `Episode_Reward/*` — the terms sum to -0.45 where rsl_rl's console says +7.5, which is why
`read-tb.py` now reads the console curve rather than trusting the tag sum. A **second cell at the real
block length** (2,048 envs × 240 iters, 996 s ≈ 16.6 min wall, so it *fits* the 15–18 min slot) shows
the 80-iteration dip was a local wobble: bands -22.1, 12.7, 5.3, 9.3, 11.6, 15.5, 21.3, 18.8 with mean
episode length 246 → 830.

## 8. Acceptance criteria (maps guide §6)

Container: `nvidia-smi` ✓, RTX renderer = RTX PRO 6000 ✓, `list_envs` shows MicroDuck train+play ✓,
checkpoint loads & duck moves ✓ *(now with a recording to prove it: `logs/p1-walker-smoke.mp4` — the
clip is 60 frames of the walker actually walking, which is what "moves" was always asserting)*,
fine-tune writes TensorBoard scalars ✓, props load with physics ✓, **play and train complete with
egress cut ✓** (`./scripts/offline-check.sh`, and `make check` asserts the mirror that makes it true).
K8s: pod schedules on `nvidia.com/gpu:1` ✓, GPU returned after delete ✓ *(asserted at T+240 — this
✓ was written down long before anything tested it, and it is the only acceptance line in this section
that was true before it was verified)*, TensorBoard via Ingress ✓ *(same: true as of T+240)*,
manifests are plain YAML (no MicroK8s-only CRDs) so Charmed K8s is a straight port ✓.
Docs: every pin in §4 reproducible from `make` targets; deviations §3 reflected back into the guide.

## 8a. What the station may claim on stage (task-level, 2026-11-29)

Infrastructure acceptance above is about the platform being able to run. This is about whether the demo
content is worth showing, and it is deliberately narrow: a claim goes here only if a command reproduces it.

| Claim | Status | Reproduce |
|---|---|---|
| A participant course is validated before it can be trained on, with a human reason when refused | **yes** | `make corridor`, `python3 scripts/course-score.py preview --course-file …` |
| A corridor training run fits a 15–18 min block | **yes, but it is 100 iterations at 2,048 envs, not 200.** Measured 10.7–12.1 s/iter with every collision computed (zero MJWarp overflow), 31.0 GiB. The earlier ~4.9 s/iter was real but measured on a lane whose props were 1.4 m away from where the validator put them and a contact buffer full of six parked trash cans | `RUNBOOK §2`, `/data/lab/logs/calibration.tsv`, `make p5-dryrun` (asserts the newest run dropped nothing) |
| A scored rollout reports arrivals, crashes, lane exits, true finish time, and the sensor's own information horizon | **yes** | `./scripts/corridor-eval.sh <ckpt> 8 120`, then the `[corridor]` line |
| The duck avoids the props a participant places | **NO — see D13.** Its ToF returns a ~0.6 m disc of floor on this chassis; props are discovered by contact | `notes/TOF-MOUNT.md`, one command |
| Arrival rate on the reference lane, measured on 600-iteration policies | **0–4.3%, and that is the honest number for this sensor.** Same lane, same budget, one config line apart: shipping ToF mount crashes 50.0% of episodes, forward mount 15.4% (best_x +1.49 m → +2.37 m). Neither arrives; a 120 s clock changed nothing, and `mean_speed` is 0.05–0.08 m/s, so the duck reaches 58–63% of the lane and stops or dies there 
| Participants author courses in the native viewport | **unproven** — `gui-course.py` has never been exercised end to end | `make gui-course OPEN=… SAVE=…` (still a to-do, not a ✓) |
| The session can be projected over WebRTC | **unproven** on this image; local X viewport works via `gui-play.py` | blocked, listed in §12 |

Two honest notes on the middle rows. The 4.9 s/iter figure is quoted because it was measured twice on the
same profile and the difference between 16 and 25 minutes decides whether the block fits; and the arrival
rate row is left *empty* rather than filled with the old 7.8% precisely because the bug that invalidated it
was found four hours after that number was first said out loud.

## 9. Production-parity notes (MicroK8s → Charmed K8s)

- Keep pod YAML vanilla (`nvidia.com/gpu` resource, hostPath/local PV or a real StorageClass, NodePort/Traefik→Charmed ingress). MicroK8s GPU add-on already sets the containerd socket, so the guide's containerd caveat is a MicroK8s-only wart; Charmed K8s uses the GPU Operator charm instead.
- Node label to match on Charmed: `nvidia.com/gpu.product` here reports `NVIDIA-RTX-Pro-6000-Blackwell-DC-96Q` — use `family=blackwell` / `compute.major=12` selectors, not product string.
- 1 GPU = 1 station, no time-slicing/MPS: training + RTX rendering contend on one card (see R2).
- N participants × ~16 GB images ⇒ production wants a pull-through cache/mirror; prototype can validate one cheaply (D7).
- Charmed K8s will need the same `ACCEPT_EULA`, EULA-pinned image, and non-commercial model-licence posture (R5).

## 10. Risks

| ID | Risk | Mitigation |
|---|---|---|
| R1 | ~~Wall-clock ≠ guide claim (§7)~~ | **closed by measurement** — §7a: 4,096 envs = 2.02 s/iter, ~510 iters in 18 min, 4.8 GiB. The guide's estimate survives |
| R2 | Xorg + Isaac Sim GUI + 4k-env training on one GPU → contention | **RE-OPENED by the X13 retraction.** The viewport runs, so contention is real again. Preliminary shape: a 2-env GUI rollout sits at ~19% GPU utilisation alongside physics, but no calibration number has been taken with the GUI open — do not quote one until it has |
| R3 | `exp/microduck` is an experiment branch, moved 2026-11-20, may break under a newton/torch bump | pin SHA `802b8d5d`, bake into image, never `git pull` at the event |
| R4 | ~~Nucleus/S3 + HF pulls at event time~~ | **closed by measurement, not by hoping** — see X14. The robot USD and walker checkpoint *were* live fetches (and hung rather than failing under a DROP-style block); they are now a 21 MB on-volume mirror via `ISAACSIM_ASSET_ROOT`. Regression guard: `./scripts/offline-check.sh` (11 assertions) + the mirror assertions in `make check` (20). Any new asset must be added to `fetch-mirror.sh` |
| R5 | **Licence:** MicroDuck robot geometry is CC **BY-NC-SA** (non-commercial) | confirm event/commercial posture before the lab is sold externally |
| R6 | Only 2 GiB swap; a 4k-env OOM kills the run, not the box, but host RAM spikes with 16k envs | cap at 4,096 in configs; add `ulimit`/memory requests on the pod |
| R7 | ~~Stale nvcr.io credential~~ | **closed** — removed in P0; verified pulls still succeed anonymously with no credentials at all |
| **R8** | ~~vGPU provisioning blocks the physics engine entirely~~ | **closed 2026-11-27** — fixed from the hypervisor: an **advanced VM setting in vSphere that exposes CUDA memory pools** to the guest. Nothing in the guest was touched, which is exactly why every in-guest diagnostic reads the same on both sides of the fix. It is a **per-VM checkbox, not a provisioning class**, so a fleet of identical vGPU VMs can be a mix of GO and NO-GO. The ask for production is therefore: set the flag on every station VM, then prove it with `make mempool` — `nvidia-smi` and the guide's §4 checklist are not evidence. **Confirmed 2026-11-27 by the host owner: the production station VMs will be built with mempools exposed.** The probe stays on the load-in checklist regardless, because "will be exposed" describes an intention applied one VM at a time, and this is the one failure mode where the machine reports complete success from inside while unable to run a physics step |
| **R9** | **A warm-start fine-tune shows no improvement** (§7a): 80 iterations of `backlash` on the converged walker draws a flat line, so the event's centrepiece looks like a no-op to every participant watching TensorBoard | **OPEN BY DECISION** — D2 retained. Accepted consequence: the training block demonstrates the *mechanics* (warm start, TensorBoard, ONNX export) and cannot demonstrate learning. Mitigations if it becomes a problem, in order: harder preset/terrain so there is headroom; point it at the obstacle task, which measurably learns (§7a, last paragraph); or shorten training and spend the time on course design |
| R11 | Under D2, the drag-and-drop course (D5, the biggest work item) has **no effect on training** — the velocity task has no obstacle surface at all | Either scope the course to play/visualisation only (participants see their course, the duck walks terrain), or re-open D2. Do not let both decisions stand unexamined: P2b's cost is justified by the obstacle task, not by D2 |
| R10 | ~~The GUI no-go is an image defect that will hit production WebRTC too~~ | **RETRACTED with X13.** The GUI path works, so the production risk is different: prod runs WebRTC (livestream), which is a *different* AppLauncher code path from local X and has never been proven here. Prove it on the Charmed/K8s station before the event, not on the day |

## 11. Decisions taken (was: open decisions)

| ID | Question | **Decision** | Consequence in this build |
|---|---|---|---|
| D1 | Runtime path | **MicroK8s only, from the start** | Docker demoted to *builder*; image is pushed to the in-cluster registry; every probe runs inside a pod; phase plan re-cut (§6) |
| D2 | Participant task | **Warm-start the walker** *(retained 2026-11-27 after measuring the alternative; revisit if R9 stays unacceptable)* | `IsaacContrib-Velocity-Rough-MicroDuck` + `presets=backlash`; ToF obstacle-avoidance demoted to stretch content. **Consequence now measured, not theoretical:** the velocity task's scene is procedural terrain only (`rough_env_cfg.py` composes terrain proportions — no `spawn_fixed_prop`, no obstacle cells, no SimReady spawn), so under D2 a participant-dragged obstacle course has **no training consumer**. What a participant can actually change in D2 is terrain difficulty, which is a set of config numbers rather than something drag-and-drop expresses. The measured alternative (§7a) is recorded so revisiting costs a re-read, not a re-measurement |
| D3 | Secrets | **Build anonymous; delete stale credential** | done — `nvcr.io` entry removed from `~/.docker/config.json` (backup `/tmp/docker-config.backup.json`); no NGC key, no HF token anywhere in the build |
| D4 | GUI | **WebRTC in production, local X for the prototype** | Prototype side is now **proven working** (`scripts/gui-play.py`, `make gui-play`): window maps, corridor renders, UI takes input. Note for prod: `isaaclab play --viz kit` is unusable on this image (X13 retraction explains why), so any prod launcher must go through the Kit-first path too, and WebRTC/livestream itself is still unproven (R10) |
| D5 | Course layout | **REVISED after the X13 retraction: participants author the course in the Isaac Sim viewport. The web course designer is dropped.** | Rationale: the native editor was chosen over a web designer only after it was believed dead; it is not dead, and it removes an entire front-end (HTML designer, its JSON contract, its Ingress route) while giving participants the same 3D view they will watch the duck in. Consequences, in the order they bite: (1) the course hand-off is *stage → validator*, and `corridor.py` remains the single passability implementation (D11 unchanged); (2) prop **identity is fixed by the scene** — `reset_corridor_field` moves the six obstacle prims, it cannot swap which mesh a slot spawns — so a course is *slot-keyed*, and `CORRIDOR_COURSE_FILE` refuses any file that asks a slot to be a different prop; (3) `--num_envs` and the 256-course training pool still re-roll layouts during training, and the authored course is what gets *scored*; (4) R2 (GUI vs training GPU contention) and R10 (WebRTC) re-open. `notes/D5-course-layout.md` is kept for its decomposition but its option-B plan is superseded |
| D6 | Env count | **Start 4,096, land where calibration says, ship two profiles** | Calibration landed: **4,096 stays for D2's velocity task** (`station-full`) — 2.02 s/iter, 4.8 GiB, ~510 iters per 18-min block, highest-throughput cell (§7a). Note the number is task-specific: the obstacle task measured 4.0 s/iter at 2,048 with **30.3 GiB** and 32% GPU utilisation, so *that* one ships at 2,048. `station-gui` (2,048) stays in `train-warm.sh` for a GUI that does not start here (X13) |
| D7 | Image flow | **Local registry mirror** | `k8s/infra/registry.yaml`, registry:2.8.3, 150 Gi PVC, NodePort 32000, blob deletion on; docker→registry→containerd round trip **verified** |
| D8 | Scaling rehearsal | **Manifests only** | Pod spec is the unit (`nvidia.com/gpu: 1`, nodeSelector on `nvidia.com/gpu.present`); no GPU time-slicing — it would poison the timing data || D9 | Scope today | **P0–P3** | P4/P5 (services, dry run, fallback videos) explicitly deferred — **both have since been done**; the row is kept because it is what the earlier phases were planned against |
| D10 | Participant course | **Fixed 5.0 × 1.2 m corridor, A→B** — *"hard walls" in the original wording is superseded by D12: the walls are rules, not geometry* | Settled 2026-11-27, in answer to R11. Start line at the left wall, finish at the right, participant props anywhere inside, walls are obstacles too. Reward = progress toward B **and** collision-free **and** arrival. Chosen over a loop because a loop needs authored track geometry, a progress-around-track metric, and a heading command that survives four corners, while point-to-point needs one reward term, one arrival termination, and the `field_boundary` machinery that already exists. A→B also gives an unambiguous success bit to show on stage where laps are arguable |
| D12 | What a wall *is* | **A wall is a rule enforced by termination and a proximity cost, not a physical barrier.** Nothing in this pipeline resolves contact against the duck except the ground | Measured three independent ways, on the solver's own records (`mj_model`/`mj_data` via `scripts/newton-model-dump.py`, `scripts/prop-collision-control.py`, `scripts/wall-collision-probe.py`): placed dead inside the wall geom the duck moves 0.017 m in three steps with no collision reported; placed inside a cone it stays put for 30 steps; yet props end ~31–48% of real rollouts. So props are lethal by *detection* and not solid by *pushback* — which is upstream's own design (the obstacle task terminates on contact and never needs a prop to be a barrier). Upstream's walls are `CuboidCfg`-derived and carry no collider at all, and four attempts to author one (collision APIs, `defaultPrim` as Xform vs Mesh, articulation root, convex-hull approximation) each produced a geom that `mj_model` lists and MJWarp never resolves a contact for. Consequence: `lane_exit` fires where the duck's shell would overlap the wall (`HALF_W − 0.0555`), `wall_proximity` costs encroachment from `HALF_W − DUCK_CLEARANCE`, and the same two numbers feed the validator, so the promise made in the editor is the promise the run keeps. Effect was immediate and is the strongest evidence in favour: `field_boundary` went 0.59 → 0.79 → **0.0000** across the painted-wall, loose-line and derived-line versions, while `obstacle_collision` rose to 0.48 — the duck now engages the course instead of leaving the lane. Also removes a compute cost: the `wall_contacts` sensor is deleted (it reported 20–46 N centred and 0 N inside the wall). **Correction, same day, and it matters:** the cone half of that evidence is retracted — it was measured through a standalone script that builds `ManagerBasedRLEnv` directly, and on this image such a process gets a duck whose joints never move (saturated velocity commands, `|joint_vel|` ≈ 0.02; the actuators are driven by the `isaaclab play` pipeline). Whether props physically block anything is therefore *open*, and nothing in this row should be quoted as settled. What survives is the evidence from processes where the duck demonstrably walks: walls present in the scene and in `mj_model`, real rollouts ending 59% then 79% of episodes on `field_boundary`, and 0.0000 the moment the edge became a rule. Why the wall geom yields no contact is unexplained. Diagnostics must be written as env terms and run through `play`, not as standalone scripts — see `notes/STATE.md`. |
| D11 | Unpassable courses | **Refuse the placement, tell the participant why** | Lane stays 1.2 m rather than widening to make every placement legal. Passability is decided by one pure-stdlib implementation (`tasks/microduck_gym/corridor.py`) that both the GUI editor and the simulator call, because two implementations of "can the duck get through" is how an editor ends up approving courses the run then cannot load |
| D13 | What the event actually claims | **A measured contest, not avoidance.** A course's score is how badly a single fixed reference policy does on it (60% how far it got, 25% crashes, 10% lane exits, 5% arrivals); participants still train and watch their own duck, but the board is graded by the house policy so that scores rank courses rather than training runs | The duck's head ToF does not report the props that kill it: median nearest return 0.28 m at a true nearest-prop gap of 0.90 m, 88% of returns inside 0.6 m, `r=+0.26` between sensor and reality over 5,166 samples, control-confirmed by rotating the mount (`backward` 1/75 rays beyond 0.6 m vs `forward` 14/14) — see `notes/TOF-MOUNT.md`. A "learn to avoid your props" demo ends ~half its episodes on contact and an audience notices; the reframed claim is both reproducible and a better lesson: observation bounds policy |

Still open (asked, not yet answered): see §12.

## 11a. Two throughput lessons, because they will be relearned otherwise

* **A bigger contact buffer is not a fix for dropped contacts.** `nconmax` 400 → 1024 took a 2,048-env run
  from 10.7 s/iter to 99 s/iter and from 31 GiB to 63 GiB; at 1,024 envs the same buffer still cost
  25.6 s/iter. MJWarp pays for the buffer it is given, not for the contacts it resolves. The fix for
  overflow is a scene that generates fewer contacts — in this project's case, stop parking six unused props
  inside each other on one coordinate, which was producing 1,900 contacts/env in an *empty* lane.
* **Measure timing only on a run with zero `exceeded MJWarp limit` lines.** A run that overflows its contact
  buffer looks healthy: reward climbs, checkpoints land, and the collision termination and the wall penalty
  are both reading a truncated buffer. `train-warm.sh` now prints a CAUTION and `make p5-dryrun` asserts it
  on the newest run, because for two days this project attributed that overflow to the walls and drew
  conclusions about lane punishingness from runs that were actually counting trash cans stacked in a
  parking lot.

## 12. Not yet answered by any doc

1. Is there a target participant count / station count for the Charmed K8s fleet (drives mirror + per-namespace design)?
2. Are GB10 stations expected to share the same task/checkpoint pins (Arm64 image vs this x86 image ⇒ two image builds)?
3. Is the event commercial (licensing posture for CC BY-NC-SA robot geometry)?
4. Who owns the "starter stage" today — does an organizer `.usd` actually exist, or is upstream's code-sampled scene the starting point (D5)?
5. Do stations need egress at event time (drives how much we bake into the image)?
6. ~~What does the 15–18 minute training block actually optimise?~~ **Answered 2026-11-27: D2 is
   retained knowingly.** The block demonstrates the mechanics of a warm start (checkpoint loads,
   TensorBoard fills, ONNX comes out) and, on `backlash`, cannot demonstrate learning (§7a/R9). The
   obstacle task that would demonstrate it is measured and parked (§7a). The live question that
   replaced it is R11: if the participant-built course cannot influence D2's training, what is P2b
   for — training-adjacent play and visualisation, or is D2 reconsidered once the agenda is drafted
   against real minutes?

## 13. Build log

| Time | Step | Result |
|---|---|---|
| T+0 | Stale `nvcr.io` credential removed from `~/.docker/config.json` (D3) | remaining auths: none; pulls still work anonymously |
| T+0 | `microk8s enable registry` tried | **rejected**: 20 Gi PVC cap, no blob deletion — replaced by our own manifest |
| T+3 | `k8s/infra/registry.yaml` applied | 3 fixes needed: PVC volumes use `claimName` (not `name`); `registry:2.8` needs the `serve` subcommand and its binary is `/bin/registry` behind `/entrypoint.sh` (so override `args`, not `command`); a custom `storage:` block **replaces** the image default, so the `filesystem` driver must be restated or it dies with "no storage configuration provided" |
| T+6 | Registry live | `curl http://localhost:32000/v2/` → 200; containerd already trusts `http://localhost:32000` via microk8s `certs.d` |
| T+8 | Docker taught `insecure-registries` (`localhost:32000`, `192.0.2.10:32000`) | **round trip proven**: push ubuntu:latest → catalog lists it → pod scheduled on it → containerd pulled it |
| T+10 | IsaacLab cloned at pinned SHA `802b8d5d` (102 MB, LFS smudge skipped) | build script enforces the SHA and refuses to build otherwise |
| T+12 | Image build started (`scripts/build-image.sh`) | base `isaac-sim:6.2.0` pulled anonymously (10.53 GB layer @ ~100 MB/s), `uv sync` completed |
| T+55 | Image pushed; station pod applied | **manifest caught a real bug**: pod asked for tag `-802b8d5d` while the script produced `-802b8d5` → ErrImagePull. Fixed by making the *manifest* the single source of truth for the image ref (script now reads it), so they cannot drift |
| T+70 | `make check` (P0 exit criteria) | **12 PASS / 0 FAIL** — torch 2.11.0+cu130 sees cc 12.0 / 95.5 GiB / 188 SMs; newton 1.8.0.dev0 imports; 21 MicroDuck tasks registered incl. both target tasks; all PVC subPaths writable by uid 1000 |
| T+80 | P1 walker smoke, attempt 1 | failed on `ModuleNotFoundError: moviepy` — upstream ships no video backend and **no ffmpeg at all**. Fixed properly: rebuild with `--extra video` + `images/Dockerfile.station` overlay (ffmpeg, tmux, and an assertion that fails the *build* if the recording stack is missing) |
| T+95 | P1 attempt 2 | walker **downloaded and loaded** (`IsaacContrib-Velocity-Rough-MicroDuck_backlash_newtonmjwarp_none_rsl_rl.pt`, 4.84 MB) and **ONNX exported** — then failed in Warp/mujoco_warp |
| T+110 | Root-caused the Warp failure | **X11 / R8 blocker**: box is a GRID vGPU; `cudaMallocAsync` → `cudaErrorNotSupported`; allocations inside CUDA graph capture are illegal; mjwarp does exactly that. Proved standalone in Warp, and ruled out backend switch (task registers mjwarp only), other checkpoints (all MicroDuck walkers are newtonmjwarp), graph-disable, and UVM/device visibility |
| T+125 | Image build reproducibility | `bash -x` traced a silent wrong-context bug: `$(dirname "$0")/..` was resolved *after* `cd` into the Isaac Lab tree (which also has `scripts/`), pointing the overlay build at the wrong context. Fixed with `BASH_SOURCE` resolved before any `cd`; `./scripts/build-image.sh` now exits 0 end-to-end and pushes `-r2` |
| T+140 | P2a asset staging | 3/3 curated props downloaded and **present at the exact `simready_usd/sm_*_01.usd` paths upstream opens**. Physics check initially reported `collision=0` for all three — false alarm: collision + mass live only in the per-engine payload layers (`payloads/instances_newton.usda`), verified present (X12). Verifier corrected to check the engine payload |
| T+150 | `make lint` added | An unquoted multi-line comment in `fetch-assets.sh` reached the container as shell syntax and failed minutes later; `bash -n` + manifest YAML parse now gate this (all 7 scripts + manifests pass) |
| T+155 | Station converted Pod → **Deployment** | As a bare Pod, deleting it left **nothing to recreate it** (hit for real). Now `Deployment` + `Recreate` (RWO PVC) + a readiness gate, so a dead station self-heals — which is what production needs anyway |
| T+162 | Station on `-r2`, persistence audit | `ffmpeg 6.1.1` + `moviepy 1.0.3` confirmed baked in. But the audit exposed that the walker cache, `logs/` and the SimReady asset root were **container-local**: all three are now PVC `subPath` mounts, and the 337 MB of props were relocated to `/workspace/isaaclab/assets/simready` (the path `SIMREADY_ASSET_ROOT` actually uses) |
| T+170 | VM back from the GPU change; `make mempool` | **GO** — `MEMPOOL=ok`, `WARP_ALLOC_IN_CAPTURE=ok` on torch 2.11.0+cu130 / Warp 1.17, the lab's own interpreter. Blocker cleared. `nvidia-smi -q` is byte-for-byte unchanged by the fix (still `DC-96Q`, `VGPU`, same driver) → saved as `nvidia-smi-q-AFTER.txt` next to the pre-change file to prove that point |
| T+175 | First real `isaaclab play` in history | Physics and CUDA graph capture worked (`CUDA graph took: 0.86 s`). It then died in the **recorder**: `ModuleNotFoundError: No module named 'imageio_ffmpeg'`. r2's premise was wrong — moviepy imports `imageio.plugins.ffmpeg`, which imports `imageio_ffmpeg` at module scope unconditionally, so `/usr/bin/ffmpeg` being present is irrelevant |
| T+180 | Image `-r3` | Overlay now `pip install imageio-ffmpeg==0.8.1` **and** asserts the chain that actually failed (`ImageSequenceClip` + `get_exe()`), not just `import moviepy`. Rebuilt, pushed, redeployed: `make check` still 15/15, and the recording chain is proven from the image rather than from a hot-patched pod |
| T+185 | P1 exit criteria met | walker `.pt` 4.84 MB + `policy.onnx` + `policy.pt` on the PVC, and a 1,920×1,080 / 60-frame h264 clip. Two harness lies fixed on the way: the recorder writes beside the **checkpoint**, not into `/data/lab/videos` (so the collector missed every video), and `find -maxdepth 6` was shallower than the S3-derived cache path (so a populated cache printed as empty). `fetch-walker.sh` now fails the run if play exits 0 having recorded nothing |
| T+190 | Warm-start bug found before it corrupted calibration | `train-warm.sh` defaulted `CKPT` to "newest `model_*.pt`", which on a fresh volume is **nothing** → it trained from scratch while printing "warm start: <none>", and once any run existed, cell N+1 would warm-start from cell N. Precedence is now explicit: `$CKPT` > `$PRETRAINED_CKPT` > P1 walker cache > newest run (loudly labelled) |
| T+195 | GUI proof, scripted (`scripts/gui-proof.sh`) | NO-GO, but not for the reason D5 feared. Container→X is healthy (socket, Xauthority, an actual X connect). kit dies loading `omni.hydra.rtx`: `libomni.usdMdl.so` missing, then `undefined symbol: pxrInternal_v0_25_11__…`. Cause pinned: venv `pxr` is **USD 26.8**, hydra plugins built for **USD 25.11**, and Isaac's own `python.sh` has **no** `pxr` — the venv's `usd-core` is Isaac's USD in this image (X13) |
| T+200 | Calibration matrix, attempt 1 | All three cells ran to rc=0 and wrote **nothing**: `PEAK_MIB`'s awk had no input file, and the conversions used `bc`, which is not installed in the station image — under `set -e` that killed the script before the row was appended. Fixed with awk, and `wall` / `train` / `start-up` are now separate columns because rsl_rl's `Training time` excludes app boot |
| T+205 | Calibration matrix, attempt 2 | 1,024 → 1.43 s/iter, 2.2 GiB; 2,048 → 1.79, 3.1 GiB; 4,096 → **2.02 s/iter, 4.8 GiB, ~510 iters per 18-min block** (§7a). D6 lands on 4,096 |
| T+215 | Host fix identified | The mempool gate was opened from **vSphere advanced VM settings** (expose CUDA memory pools to the guest). No guest-side change, which is why every in-guest signature is identical either side of it — and why it is a **per-VM** flag, so a vGPU fleet can be a mix of GO and NO-GO stations |
| T+220 | Task-vs-plan check, prompted by the intended content (pre-baked course → drag obstacles → train the walking duck to avoid them) | That is `IsaacContrib-ObstacleAvoidance-Flat-MicroDuck`, **not** D2: nav policy over a frozen walker (`agents/rsl_rl_ppo_cfg.py`, `mdp/actions.py`), loading `exported/policy.pt` — the exact file P1 produced. Registered obstacle field = 8 named cells (`mdp/events.py:OBSTACLE_CELLS`) + 9 layout families + jitter/spacing/shuffle as plain `EventTerm` params. **D2 was retained anyway**, which surfaced R11: the velocity task spawns terrain only, no props, so a course cannot influence its training |
| T+225 | Obstacle task, first cell (2,048 envs × 80) | 4.24 s/iter, **30.3 GiB** VRAM, GPU utilisation **median 32% / max 37%** — the card is two-thirds idle, so this task is per-step-overhead bound and more envs buy little. Reward bands moved (-19.6 → +23.8) but peaked at band 5/8 and fell to 3.1, and the reward terms sum to -0.45 while the console says +7.5 → `read-tb.py` now reads rsl_rl's console curve, bands it, prints episode length, and flags when the peak band is not the last one |
| T+230 | Obstacle task, full-block cell (2,048 envs × **240**) | **996 s wall (16.6 min) — fits the 18-minute block**, 4.00 s/iter, 30.3 GiB, start-up 37 s. Reward bands: -22.1, 12.7, 5.3, 9.3, 11.6, 15.5, 21.3, 18.8; mean episode length 246 → 830. So the 80-iteration "peak then decay" was a local wobble, not a trend: over a whole block this task climbs. Archived for the day D2 is revisited |
| T+235 | GPU utilisation, corroborated from outside | The on-box sampler (median 32%, max 37%, VRAM flat at 30.3 GiB) matches what was seen watching the station by eye. Two consequences: D8's "no time-slicing" is protecting timing purity on a card that is 65% idle, and 4,096 envs on the obstacle task would cost ~2× VRAM (~60 GiB against 96) for little gain — D6's 4,096 is a **velocity-task** conclusion, obstacle ships at 2,048 |
| T+240 | P4 — TensorBoard exposed + GPU-return assertion | `make services` / `./scripts/services-check.sh`, **9 PASS / 0 FAIL**. Viewer reuses the station image (tensorboard 2.21 is already in its venv, so writer and viewer cannot drift), requests **no** GPU, and mounts only `isaaclab-logs` read-only. Verified through Traefik: route 200 **and** `/data/runs` lists 8 runs — 200-with-no-data is the path-prefix failure and looks identical in a browser. GPU released on scale-down, retaken on scale-up, station back to 15/15. Two harness lies fixed on the way: `make tb` port-forwarded the *station's* 6006, which only served anything if a human had started TensorBoard inside the pod; and the GPU check had to be written against **pod requests**, because `node.allocatable` is capacity and never moves — an implementation watching it would have reported "GPU returned" before deleting anything |
| T+245 | R4 no-egress acceptance test — **the run that found the real blocker** | Cut the station's egress with a NetworkPolicy (same API Charmed K8s uses), control-probed that it was really cut, then played. It hung: GPU idle, `Omniverse Hub` respawning, eight HTTPS connections stuck in `SYN_SENT`. Chased hub first (it respawns; `HUB__ARGS__DETECT_ONLY` did not help) — **the hang was not hub**. Blocking DNS instead made it fail fast and name the culprit: `FileNotFoundError …/microduck_walk_backlash.usd` — **the robot itself was being fetched from S3 on every run** (X14). Fix is upstream's documented `ISAACSIM_ASSET_ROOT` → a 21 MB mirror on the PVC (`scripts/fetch-mirror.sh`), asserted by `make check` (now **20 PASS**). Result: **offline play + train, 11 PASS / 0 FAIL**. Three harness lies fixed on the way: the teardown compared against HTTP 200 while that S3 bucket answers 404 to an unkeyed listing, so a successful restore reported "egress STILL blocked"; `fetch-walker.sh` searched only `/workspace/isaaclab` for videos, but with a mirror root the recorder writes under the mirror, so a good offline play would have been called "recorded nothing"; and the offline test needed hard timeouts, because the failure it exists to catch is a silent hang, and a test that waits forever reports nothing |
| T+250 | D2 retired for D10; the asset mirror turns out to be **per-task** | The block switches to `IsaacContrib-ObstacleAvoidance-Flat-MicroDuck` and a nav policy is pre-trained to ship with it. The 1,500-iteration run died in 12 s on `FileNotFoundError …/default_ground_plane.usda` — the mirror had been built from what the *velocity* task asked for, and the obstacle task also wants the default ground plane **plus its two sibling textures**, `S_TrafficCone.usd`, and `microduck_allcollisions_backlash.usd`. This is the partial-mirror hazard biting exactly as predicted, and **with egress available** — a mirror root that resolves some paths stops falling back to S3. Two notes for the log: this bucket will not list (a prefix URL answers `404 NoSuchKey`, so `?list-type=2` is no help and mirror contents are enumerated by hand), and the mirror script's own refusal logic earned its keep — it reported INCOMPLETE and declined to bless the mirror rather than letting a run start against it. Mirror now 7 assets, ~21 MB. **A `make check` pass on one task is not an offline guarantee for another** — `offline-check.sh` must be re-run per task shipped |
| T+255 | Corridor geometry, measured instead of guessed | Footprints from USD bbox queries: cardboard box 0.70 × 0.52 m, bedside table 0.46 × 0.58, trash can 0.40 × 0.30, traffic cone 0.34 × 0.33; the duck's visual bounds are 0.14 × 0.14 × 0.26 m. Laid against a 1.2 m lane that means a box turned across the lane leaves 0.25 m on each side — impassable, which is why D11 exists. The validator is stdlib-only and reduces to a disc robot: inflate every obstacle **and the lane walls** by half the required clearance, flood from A to B. The first version inflated only the obstacles and "box dead centre" validated as passable, because the duck's centre was permitted to sit 0.25 m from a wall it would have been touching — caught by a selftest case written from the design intent, not from the implementation's output. `python3 -m microduck_gym.corridor selftest`: **7/7** |
| T+260 | **X13 retracted — the GUI failure was import order** | Importing pxr before `AppLauncher` loads the venv's USD 26.8 into the process, and Kit's 25.11 libraries then fail; reproduced identically in NVIDIA's own `isaac-lab:3.0.0` (83 errors, no window), so it is not our image. `scripts/gui-play.py` starts Kit first → 0 pxr errors, `POST_KIT_PXR (0, 25, 11)`, corridor env builds, checkpoint loads, 6,200+ steps. Two dead ends recorded so nobody retries them: PyPI has no `usd-exchange` at 25.11 (3.0.x=26.8, 2.3.0/2.2.2=25.5), and shadowing `usd-core==25.11` onto PYTHONPATH cuts errors 93→6 then hard-crashes in `libusd_tf.so` from two copies of the same-version libraries |
| T+270 | **GUI=GO on local X** | The window mapped but showed an empty stage and ignored clicks until `isaaclab.app.sim_launcher.validate_launch(cfg, args)` was applied to the parsed cfg: without it `cfg.sim.visualizer_cfgs` is empty → `sim.is_rendering` False → `env.step()` calls `sim.render(skip_app_pumping=True)` forever, i.e. Kit's event loop is never pumped. With it: `VisualizerCfg(headless=False)`, `has_gui=True`, scene visible, UI responsive. `make gui-play` / `make gui-proof` now drive this path; `isaaclab play --viz kit` is unusable on this image and is struck from the docs |
| T+275 | D5 revised to native GUI authoring; web designer dropped; course hand-off built | Course file is **slot-keyed** (`{"version":1,"slots":{...}}`) because `reset_corridor_field` moves the six obstacle prims and cannot swap which mesh a slot spawns — `CORRIDOR_COURSE_FILE` therefore refuses a file that asks a slot to be a different prop (verified: `slot crate spawns cardboard_box, the course asks for 'trash_can'`), then runs the same `corridor.validate` as the editor (D11). Verified end-to-end through `scripts/gui-play.sh` with `COURSE=/data/lab/courses/demo.json`: duck runs the authored lane, `median_x=0.63 m`, 0 crashes. Still open: the editor UI itself, `DUCK_CLEARANCE` measured against real collision meshes, and R2 (viewport vs 2,048-env training) — no calibration number may be quoted with the GUI open |
| T+280 | Prop swapping (D5 follow-on) works; two silent-wrong bugs killed getting there | (1) `SLOT_ASSET_FOOTPRINT` said slot `obstacle` was a cardboard box; upstream actually spawns the scaled traffic cone there, so the validator reserved 0.70 x 0.52 m for a 0.23 m cone and refused legal courses. (2) Spawning all four props in all six slots and parking the losers is **observation-incompatible**: nav obs carry one clearance value per configured obstacle, so obs width changes and every checkpoint fails to load. Meshes are therefore swapped in place at scene build (the course file is known before the scene exists), keeping six prims and obs width identical. (3) Assigning a template `spawn` between scene entries shares one object and duplicates prim paths (`A prim already exists at path '/World/envs/env_0/cylinder'`); deepcopy on assign. Verified headless, 4/6 slots swapped, 3,776 steps, rc=0, 0 MJWarp warnings |
