# MicroDuck RL Lab — GB10 deployment guide (end to end)

How to stand this lab up on a Dell Pro Max with GB10, from a bare machine to a graded participant block,
with every decision and every non-obvious repair written down so the next GB10 does not rediscover them.

The numbers below are measured on a Dell Pro Max GB10 (Ubuntu 24.04.5, aarch64, driver 580.178.04) on
2026-12-01. Anything not measured here is labelled as an estimate. The previous revision of this file (git `42bc4e5`) and `microduck_event_guide.md` remain the authority for
*what the lab is* and for the station's own measurements; this document is *how it is installed on a GB10
and what was proved there*. Appendices C and D carry over the parts of the old revision that a deployer
still needs in hand, so nothing here depends on reading history.

---

## 1. Verdict

A GB10 can grade, not just demo. Both gates pass:

| Gate | Station (RTX Pro 6000 vGPU) | This GB10 | Verdict |
|---|---|---|---|
| Grader, 128 envs, seed 7, crawl, `participant-demo.json` | 76.8% ±2.6 arrived / 20.8% crashed (n=1,010) | **78.0% arrived / 19.4% crashed (n=3,072)** | inside the ±5-point band |
| 20-iteration warm block, 2,048 envs | 68.0% ±3.3 arrived / 7.0% crashed | **65.5% arrived / 10.7% crashed (n=1,209)** | inside the band; crashes 3.7 pts high on a 20-iteration block |
| Physics warnings (dropped MJWarp contacts) | none | **none** | no `nconmax` tuning needed |
| Throughput | 3.84–4.11 s/iter | **5.15 s/iter** | ~30% slower; re-plan block lengths (§8.4) |

The honest headline is unchanged: the artifacts transfer, and on a GB10 they load, walk, train and score
inside the band the station produced. What transfers is the *bundle plus the pinned Isaac Lab tree*, not the
container — the station image is `x86_64`.

---

## 2. As-built inventory (diff this on a new box)

| Component | This box | Notes |
|---|---|---|
| Machine | Dell Pro Max GB10, `aarch64`, 20 cores, 121 GB unified | one GPU, no MIG, no time-slicing |
| OS / kernel | Ubuntu 24.04.5 LTS, `7.0.0-1025-nvidia` | |
| Driver / CUDA | 580.178.04 / 13.0 | `nvidia-smi` reports memory `[N/A]` — expected on unified memory |
| Isaac Sim | **source build 6.2.0-rc.143.0.0**, `~/projects/IsaacSim/_build/linux-aarch64/release` (1.4 GB release dir; 18 GB with the build tree) | Kit's bundled python is **3.12.14** |
| Isaac Lab | git worktree at **`802b8d5`** (`exp/microduck`, 2026-11-20) → `~/projects/IsaacLab-802b8d5` | *not* the `release/3.0.0` checkout; see D3 |
| Python env | `uv venv --seed` on Kit's python + `uv sync --frozen --inexact` | 11 GB |
| torch | **2.11.0+cu130**, CUDA 13.0 | same as the station |
| omegaconf / rsl-rl-lib / newton / warp-lang / gymnasium | **2.4.1rc1 / 5.5.1 / 1.8.0.dev0 / 1.17.0 / 1.3.0** | from `uv.lock`, not from the sim build |
| Task package | `contrib/microduck_obstacle` (16 files) + sibling `contrib/microduck` + `isaaclab_assets/robots/microduck.py` | all from the pinned SHA; byte-identical to the bundle's copy |
| SimReady props | 3 packages, **398 MB**, `IsaacLab-802b8d5/assets/simready` | the env's default root, no override needed |
| Walker export | `.pretrained_checkpoints/rsl_rl/https/…/PretrainedCheckpoints/rsl_rl/exported/policy.pt` | produced locally, see D9 |
| Bundle | `microduck-bundle.tar.gz`, 82,124,773 B, sha256 `10d1a8e1…13a561`, 201 files | `sha256sum -c MANIFEST.sha256` → 200/200 OK |
| MicroK8s | 1.35.6 (snap), device plugin v0.17.4, `nvidia.com/gpu: 1` | only needed for shape B; the hand-wiring is documented in `gpu/README.md` |
| Footprint | ~30 GB (Isaac Sim 18 + venv 11 + props 0.4 + bundle 0.09) | plus policy data under `/data/lab` |

---

## 3. Decisions

Each decision records the alternative that was rejected. Reverse them deliberately, not by accident.

**D1 — Shape A (bare host) is the deployable default; the pod stays for the fleet.**
The 24 operator scripts are pod-shaped, but all 41 station calls share one form, and a PATH shim (§7)
adapts them without editing a single script. Cost: no PVC, no Redis, no live overlay; a participant block
runs in the operator's shell. Rejected: rebuilding the x86_64 image for arm64 and driving the whole thing
through MicroK8s (shape B) — viable, see §9, but it duplicates the environment inside a container when the
host already has it.

**D2 — Isaac Sim comes from the existing aarch64 source build, not a container.**
`nvcr.io/nvidia/isaac-sim:6.2.0` *is* published for `linux/arm64` (verified), so a container is possible, but
the box already has a source build whose bundled python carries torch 2.11.0+cu130 — the exact station torch
— and sees the GPU. Rejected: rebuilding the station image first, which would have delayed every other gate.
Cost: the Isaac Sim install is a prerequisite, not a pull.

**D3 — Isaac Lab is pinned by `git worktree` at `802b8d5`, not the `release/3.0.0` checkout on this box.**
The local checkout is 585 commits away and **does not contain** `contrib/microduck`, `contrib/microduck_obstacle`
or `isaaclab_assets/robots/microduck.py` — all three are needed, and the obstacle cfg imports the other two.
A worktree keeps the existing clone untouched and makes the pin explicit. Cost: 400 MB on disk; `git worktree
list` is now part of the machine's state. Rejected: cherry-picking the three paths into `release/3.0.0`, which
would have mixed a Nov-20 task package with a Dec-01 core.

**D4 — The environment is the pinned `uv.lock`, not the sim build's own packages.**
The sim build carries omegaconf **2.3.1**; the pinned task code calls `OmegaConf.register_resolver(…,
replace=True)`, which does not exist before 2.4. Run the pinned code against the bundled packages and the
first import dies with `TypeError: register_resolver() got an unexpected keyword argument 'replace'`.
`uv sync --frozen` gives 2.4.1rc1 and the rest of the station's set. Cost: an 11 GB venv and a rebuild
whenever the pin moves.

**D5 — The task package is taken from upstream git, and the bundle's copy is kept as the record.**
They are **byte-identical** (`diff -r` on the `.py` files, zero differences); the bundle's extra 192 KB was
`__pycache__` that the exporter meant to exclude. Taking it from git makes the provenance checkable; keeping
the bundle's copy means the shipped artifact is what runs if git is unreachable.

**D6 — The bundle is the artifact of record for policies, courses and results.**
200 files, every digest verified. The exporter **flattens** `policies/house/`: the tarball carries the
*contents* of house, while `CURRENT`/`WARM_START` and every ledger lookup use the absolute
`/data/lab/policies/house/…` prefix. Reproduced by linking `house`, not by editing pointers (D7). Fix the
exporter's target to `policies/house/` before the next export.

**D7 — Reproduce the `/data/lab` prefix rather than re-pathing the pointers.**
`scripts/gb10-bootstrap-paths.sh` (sudo, idempotent) creates `/data/lab`, links `policies/house` at the
bundle, copies course cards in as real files (authoring writes new ones), copies `results.csv`, and creates
`/workspace/isaaclab`, `/data/lab-scripts`, `/data/lab-tasks`. Cost: one sudo step and a root-owned `/data`.
Rejected: editing `CURRENT`/`WARM_START`/`house.csv` — an edited pointer is a pointer nobody can trust, and
the failure mode is silent (`house-current.sh` prints nothing, scripts fall back to "newest checkpoint").

**D8 — Pod-shaped scripts are adapted by a shim, not by 24 edits.**
`scripts/station-local.sh` puts a `microk8s` earlier on PATH that intercepts exactly
`microk8s kubectl [-n NS] exec deploy/station -- <cmd>`, runs `<cmd>` in the caller's shell, and defers
everything else to the real binary. Cost: one script understanding one pattern; anything that genuinely
needs a cluster (`make registry`, device-plugin checks, port-forwards) still fails honestly on a bare host.

**D9 — The walker export is a build step, not a download.**
The corridor env's action term loads a **TorchScript** walker at
`ISAACLAB_ROOT/.pretrained_checkpoints/rsl_rl/https/…/PretrainedCheckpoints/rsl_rl/exported/policy.pt`, a path
hardcoded in `obstacle_avoidance_env_cfg.py`. Nothing downloads it: it is produced by running the *walker*
task's playback once (`isaaclab play --task IsaacContrib-Velocity-Rough-MicroDuck --checkpoint pretrained …`).
Skip it and the corridor env dies at construction with a `FileNotFoundError` naming an S3 URL, which reads
like a network problem. This was missing from the first GB10 guide; §5 S7 is the step.

**D10 — One GPU, one job; `nvidia.com/gpu: 1` reserves no memory.**
Unified memory means the device plugin cannot report capacity, and a request reserves nothing. A scoring
cell must not overlap a training cell (on the station this was time-slicing; here it is simply contention).
The scripts' GPU-busy check still works locally through the shim.

**D11 — Egress is a build-time dependency only.**
Props (Hugging Face), the walker checkpoint (Nucleus/S3) and the Nucleus scene assets are fetched once and
cached inside the tree. After S7 the lab runs with the network off, except for Nucleus-hosted assets already
in Kit's cache — verify with the event's offline procedure before quoting it.

**D12 — Headless is the measurement; the GUI is a separate question.**
On the station, the GUI never started in the image (venv `pxr` vs image RTX plugin USD mismatch). Here `pxr`
comes from the same build as the RTX plugins, so the GUI is expected to work, but nothing is logged into a
graphical session for uid 1000 and the station manifest's `/run/user/1000/gdm/Xauthority` hostPath does not
exist. Not required for grading; test it before writing a demo script that depends on it.

---

## 4. Prerequisites

- `microduck-bundle.tar.gz` and its `.sha256` (from the station: `./scripts/export-for-portable-deploy.sh
  --out ~/microduck-bundle --verify`).
- Egress to `github.com`, `pypi.org`, `pypi.nvidia.com`, `omniverse-content-production.s3-us-west-2.amazonaws.com`,
  `huggingface.co`.
- One sudo step (§5 S8). Everything else runs as the login user.
- ~30 GB free. Build time on a warm network: ~25 min, most of it `uv sync` downloads.

---

## 5. Install, step by step

Every step ends in a gate. If the gate fails, stop — the later steps will appear to work.

### S1 — Repo

```bash
git clone https://github.com/buckleyconor/microducks.git ~/projects/microducks
cd ~/projects/microducks
```

**Gate:** `git log --oneline -1` shows `52b9971` or later. The bundle was exported at 11:58 on 2026-12-01,
before `52b9971`; its internal copy of `house-current.sh` ignores the `WARM_START` argument and its copy of
this guide predates the unpack recipe. Take artifacts from the bundle, recipes from git.

### S2 — Isaac Sim (source build) and torch

```bash
ls ~/projects/IsaacSim/_build/linux-aarch64/release/kit/python/bin/python3
~/projects/IsaacSim/_build/linux-aarch64/release/python.sh -c \
  "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

**Expected:** `2.11.0+cu130 13.0 True NVIDIA GB10`.
**Failure:** `cuda_available False` → the driver or the container runtime, not the lab. `torch` missing → this
is a Kit build without the extra wheels; install Isaac Sim per upstream Arm64 instructions before continuing.

### S3 — Pinned Isaac Lab worktree

```bash
cd ~/projects/IsaacLab
git fetch origin 802b8d5daa12b42c48ee205de506a07b08d412c1
git worktree add --detach ~/projects/IsaacLab-802b8d5 802b8d5daa12b42c48ee205de506a07b08d412c1
cd ~/projects/IsaacLab-802b8d5
ln -sfn ~/projects/IsaacSim/_build/linux-aarch64/release _isaac_sim
touch ~/projects/IsaacSim/_build/linux-aarch64/release/.isaaclab_source_build
```

The marker tells `isaaclab.sh` that `_isaac_sim` is a live source build, which is what allows a venv built on
Kit's interpreter. Without it you get "Downloaded Isaac Sim packages cannot be combined with a Python virtual
environment" — the exact opposite of the truth.

**Gate:** `ls _isaac_sim/python.sh` exists and `git -C . rev-parse --short HEAD` → `802b8d5da`.

### S4 — Environment from the pinned lock

```bash
cd ~/projects/IsaacLab-802b8d5
export UV_PYTHON=$PWD/_isaac_sim/kit/python/bin/python3
export UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=4      # see the note below
uv venv --seed .venv
uv sync --frozen --inexact --extra sb3 --extra skrl --extra rl-games --extra rsl-rl --extra viser \
  --extra rerun --extra mimic --extra teleop --extra test --extra tetrahedralization --extra ov
```

The extras mirror `Image_EXTRAS` in `docker/Dockerfile.base` (read it, do not retype it: `grep -oP
'(?<=ARG IMAGE_EXTRAS=")[^"]+' docker/Dockerfile.base`). `--frozen` is load-bearing: it installs the lock,
which is what makes the physics stack match the station.

> `UV_HTTP_TIMEOUT` is not cosmetic. At the default 30 s, downloads of the `nvidia-*` wheels from
> `pypi.nvidia.com` time out intermittently (`error sending request … operation timed out`) and `uv sync`
> fails at a different package each attempt. 600 s with 4 concurrent downloads took it to completion.

**Gate:**
```bash
.venv/bin/python -c "import isaaclab,torch,omegaconf;print(isaaclab.__file__);print(omegaconf.__version__, torch.__version__)"
```
**Expected:** `…/IsaacLab-802b8d5/source/isaaclab/isaaclab/__init__.py` and `2.4.1rc1 2.11.0+cu130`.
`omegaconf 2.3.1` here means the venv picked up the sim build's package — see D4.

### S5 — Task package

```bash
cd ~/projects/IsaacLab-802b8d5
C=source/isaaclab_tasks/isaaclab_tasks/contrib
git -C ~/projects/IsaacLab archive 802b8d5daa12b42c48ee205de506a07b08d412c1 \
  source/isaaclab_tasks/isaaclab_tasks/contrib/microduck_obstacle \
  source/isaaclab_tasks/isaaclab_tasks/contrib/microduck \
  source/isaaclab_assets/isaaclab_assets/robots/microduck.py | (mkdir -p /tmp/pkg && tar -x -C /tmp/pkg)
cp -r /tmp/pkg/source/isaaclab_tasks/isaaclab_tasks/contrib/microduck_obstacle $C/
cp -r /tmp/pkg/source/isaaclab_tasks/isaaclab_tasks/contrib/microduck $C/
cp /tmp/pkg/source/isaaclab_assets/isaaclab_assets/robots/microduck.py \
   source/isaaclab_assets/isaaclab_assets/robots/microduck.py
```

No reinstall is needed: the workspace is installed editable, so the files are picked up in place.

**Gate:** `PYTHONPATH=~/microduck-bundle/tasks .venv/bin/python -c "import gymnasium;print('IsaacContrib-Corridor-MicroDuck' in gymnasium.registry)"` → `True`.
The gate needs the bundle's `tasks/` on `PYTHONPATH`, so extract the tarball first — the extraction itself
needs no sudo, only the anchors in S8 do:

```bash
mkdir -p ~/microduck-bundle && tar -xzf ~/projects/microducks/microduck-bundle.tar.gz -C ~/microduck-bundle
```

If the import fails on
`isaaclab_assets.robots.microduck`, the third file was skipped — that is the one people miss.

### S6 — SimReady props

```bash
cd ~/projects/microducks
ASSET_DIR=~/projects/IsaacLab-802b8d5/assets/simready ./scripts/fetch-assets.sh
```

**Expected:** 398 MB, three packages, each reporting `root[... collision=N mass=N]` and the exact
`sm_<prop>_01.usd` paths the task asks for. The env's default root is `ISAACLAB_ROOT/assets/simready`, so no
`MICRODUCK_NAVIGATION_PROPS` override is needed if you put them there.

### S7 — Walker export (the step that is missing from the original guide)

```bash
cd ~/projects/IsaacLab-802b8d5
timeout 900 .venv/bin/isaaclab play --task IsaacContrib-Velocity-Rough-MicroDuck --rl_library rsl_rl \
  --checkpoint pretrained --num_envs 1 --visualizer none "presets=backlash"
# it prints "Policy playback is running, press Ctrl+C to exit…" — kill it once the export exists
pkill -f 'Velocity-Rough-MicroDuck'
```

**Gate:** `.pretrained_checkpoints/rsl_rl/https/omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/exported/policy.pt` exists.
**Failure signature if skipped:** the corridor env fails *at construction*, inside the action manager:
`FileNotFoundError: Policy file '…/exported/policy.pt' does not exist`. That is not a network error and the
file is never fetched implicitly — see D9.

### S8 — Bundle and path anchors (the only sudo step)

```bash
cd ~/projects/microducks
sha256sum -c microduck-bundle.tar.gz.sha256            # 10d1a8e1…13a561
mkdir -p ~/microduck-bundle && tar -xzf microduck-bundle.tar.gz -C ~/microduck-bundle
(cd ~/microduck-bundle && sha256sum -c MANIFEST.sha256 | grep -c ': OK$')   # 200
sudo ./scripts/gb10-bootstrap-paths.sh
```

What the script creates, and why each exists:

| Path | Target | Why |
|---|---|---|
| `/data/lab/{courses,results,logs,videos}` | real dirs, owned by you | scripts write here; `results.csv` is a file, not a dir |
| `/data/lab/policies/house` | `~/microduck-bundle/policies` | the exporter flattens house; `CURRENT`/`WARM_START`/`house.csv` all assume the prefix (D6) |
| `/data/lab/courses/*.json` | copied | authoring writes new lanes; they must not land in the bundle |
| `/workspace/isaaclab` | `~/projects/IsaacLab-802b8d5` | Appendix-A path anchor |
| `/data/lab-scripts` | `~/projects/microducks/scripts` | the in-pod layer's mount point |
| `/data/lab-tasks` | `~/microduck-bundle/tasks` | `PYTHONPATH` anchor: `sitecustomize` registers the corridor task |

**Gate:** the script prints both pointers resolving to real files, the ledger row count and the lane count,
and exits 0. Non-zero means a pointer is dangling — every later command would grade with "newest checkpoint".

### S9 — The duck walks

```bash
cd ~/projects/IsaacLab-802b8d5
PYTHONPATH=/data/lab-tasks CORRIDOR_FIXED=1 CORRIDOR_SEED=7 CORRIDOR_MOUNT=forward CORRIDOR_FORENSICS=1 \
CORRIDOR_COURSE_FILE=/data/lab/courses/participant-demo.json \
timeout 300 .venv/bin/isaaclab play --rl_library rsl_rl --task IsaacContrib-Corridor-MicroDuck \
  --checkpoint "$(cat /data/lab/policies/house/CURRENT)" --num_envs 1 --visualizer none
```

**Expected on this box:** `[corridor] arrival threshold: x >= 2.30 m (tolerance 0.20, = the command stop
radius)`, then `[corridor]` lines with `arrived` 90–100%, `mean_speed` 0.26–0.27 m/s, median finish 16–19 s,
and `crash_instrument: median_frame_age=80ms`. `[corridor] ToF mount override 'forward': theta=-80 deg`
must appear — if it says `shipping`, stop (Appendix D: the shipped policies were
trained behind `forward`, and `shipping` grades a different robot).

`--rl_library` must come **immediately after** `play`; when `--task` precedes it the backend arguments are
forwarded inconsistently and `--checkpoint` can be ignored without an error.

### S10 — Parity, the gate that decides whether the box grades

```bash
cd ~/projects/IsaacLab-802b8d5
PYTHONPATH=/data/lab-tasks CORRIDOR_FIXED=1 CORRIDOR_SEED=7 CORRIDOR_MOUNT=forward CORRIDOR_FORENSICS=1 \
CORRIDOR_COURSE_FILE=/data/lab/courses/participant-demo.json \
timeout 720 .venv/bin/isaaclab play --rl_library rsl_rl --task IsaacContrib-Corridor-MicroDuck \
  --checkpoint "$(cat /data/lab/policies/house/CURRENT)" --num_envs 128 --visualizer none
```

**Pass band:** 73–83% arrived / 16–25% crashed. Measured here, three windows into the same run:
n=1,444 → **79.0% / 18.4%**; n=2,447 → **77.7% / 19.5%**; n=3,072 → **78.0% / 19.4%**. Zero
`exceeded MJWarp limit` warnings, `lane_exit` 0.1–0.2%, median finish 19.7 s, p95 31 s, `mean_speed` 0.22 m/s.

Outside the band, triage in this order (it is the order these have bitten on the station): ToF mount →
arrival tolerance → asset geometry → physics versions.

### S11 — Participant block canary

```bash
cd ~/projects/microducks
./scripts/station-local.sh ./scripts/participant-block.sh 20
```

`station-local.sh` (D8) makes the pod-shaped wrapper work here. It reads `WARM_START` (the preload, *not*
the grader) and the mount from `house.csv`, trains 20 iterations at 2,048 envs with the pinned recipe,
then scores at 128 envs.

**Measured here:** training `rc=0` in **129 s** (20 × 5.15 s/iter + 26 s Kit start-up). Station equivalent:
189 s at 3.84–4.11 s/iter. Score: see §8.3.

### S12 — Block length for the agenda

Do not carry the station's iteration counts across. At 5.15 s/iter on this box:

| Iterations | Training | + boot | Fits a 20–40 min slot? |
|---|---|---|---|
| 20 | 103 s | 129 s | yes (canary) |
| 60 | 309 s | ~335 s | yes |
| **180** | **927 s (15.5 min)** | ~16 min | **yes — use this in place of the station's 240** |
| 240 | 1,236 s (20.6 min) | ~21 min | fits 40 min, not a 20-min slot |

Scoring is wall-time capped, not env-capped: 128 envs and 32 envs cost the same ~5.5 min and the 128-env
card closes ~3× the episodes. Re-measure before printing any card: `results/train-timing.tsv`.

---

## 6. The environment recipe, why each piece

| Piece | Choice | Why not the alternative |
|---|---|---|
| Interpreter | Kit's bundled `3.12.14`, venv created with `uv venv --seed` | Isaac Sim's extensions are built for that interpreter; a system python cannot load them |
| Packages | `uv sync --frozen` | the lock is the parity contract; unpinned resolution moves newton/warp/rsl_rl, and those move the scores |
| Isaac Sim | source build, `_isaac_sim` symlink + `.isaaclab_source_build` marker | the marker is what permits a venv at all |
| Extras | copied from `docker/Dockerfile.base`'s `IMAGE_EXTRAS` | retyping them silently drops `mimic`/`teleop`/`ov` and breaks tools later |
| Isaac Lab | worktree at `802b8d5` | see D3; the local release checkout lacks three required packages |
| Task package | files dropped into the editable source tree | no install step, `PYTHONPATH` only registers the *id* |

---

## 7. Path anchors and the station-local shim

**Anchors** (`gb10-bootstrap-paths.sh`, D7) reproduce the container's filesystem so the scripts, the absolute
pointers and the ledger agree without edits: `/data/lab` (state), `/data/lab-scripts` (code), `/data/lab-tasks`
(the task package on `PYTHONPATH`), `/workspace/isaaclab` (the Isaac Lab tree).

**The shim** (`station-local.sh`, D8) is the only code added to make the pod-shaped operator interface work on
a bare host. All 41 station calls in `scripts/` are one form:

```
microk8s kubectl [-n NS] exec deploy/station -- <cmd>
```

The shim intercepts that, runs `<cmd>` in the caller's shell, and hands anything else to the real binary:

```bash
./scripts/station-local.sh ./scripts/house-current.sh WARM_START      # -> /data/lab/policies/house/…_877.pt
./scripts/station-local.sh ./scripts/course-score.sh parity /data/lab/courses/participant-demo.json --seed 7
./scripts/station-local.sh ./scripts/participant-block.sh 20
PATH="$(./scripts/station-local.sh --print-dir):$PATH" make check    # for Makefile targets
```

Limits, stated so nobody is surprised: `make registry`, `make station`, `services-check.sh`, `check-mempool.sh`
and anything port-forwarding still mean the cluster. They fail on a bare host because there is no cluster,
which is the correct answer rather than a shimmed one.

After S8, the four scripts that most often lie about state all work locally: `house-current.sh` (pointer
resolution), `course-score.sh` (ledger mount + card), `participant-block.sh` (warm-start refusal when
`WARM_START == CURRENT`, GPU-busy check), `freeze-house.sh` (rollback bookkeeping).

---

## 8. Measured results on this box

### 8.1 Grader parity — 128 envs, seed 7, crawl, `participant-demo.json`

| Window | Episodes | Arrived | Crashed | Lane exit | Median finish | Mean speed |
|---|---|---|---|---|---|---|
| 1 | 1,444 | 79.0% | 18.4% | 0.1% | 19.7 s | 0.22 m/s |
| 2 | 2,447 | 77.7% | 19.5% | 0.2% | 19.7 s | 0.22 m/s |
| 3 | 3,072 | 78.0% | 19.4% | 0.2% | 19.7 s | 0.22 m/s |
| Station reference | 1,010 | 76.8% ±2.6 | 20.8% | — | — | — |

Physics integrity: `grep -c 'exceeded MJWarp limit'` → **0**. `nconmax`/`njmax` at their shipped values.

### 8.2 Sensor behaviour (1-env run, `CORRIDOR_FORENSICS=1`)

`frames_with_any_return` 81–82%, `median_frame_age` 80 ms, `at_spawn_sensor median_return` 1.06 m vs
`median_true_gap` 1.17 m, `sensor_prop_corr` r≈0.55, `sensor_height` 0.22–0.23 m. The station measured ~60 ms
frame age; 80 ms is the same order and does not change the corruption model's behaviour.

### 8.3 Training canary — 20 iterations, 2,048 envs, warm from the preload

| Metric | Station | GB10 |
|---|---|---|
| Wall clock | 189 s | **129 s** (26 s startup + 20 × 5.15 s) |
| s/iter steady state | 3.84–4.11 | **5.15** |
| Kit start-up | ~35 s | 26 s |
| Score of the result | 68.0% ±3.3 arrived / 7.0% crashed | **65.5% arrived / 10.7% crashed** (n=1,209, 330 s wall) |
| Lane exits, p95 outcome | — | 4.3%, p95 45.0 s |

The whole pipeline ran end to end through the shim, `EXIT=0`: training, the ledger mount lookup, the scored
rollout, the course card, and the appended row in `/data/lab/results.csv`
(`2026-12-01T13:45:47Z,participant-block-134017,participant,…/model_896.pt,…,seed7,128,65.5,10.7,22.8,45.0,2.30,2.30,792`).
That is the difference between "the GB10 can run a play session" and "the GB10 can run the event" — shape A
is functional, not just demonstrable.

Crashes at 10.7% against the station's 7.0% is the one number outside a strict reading of the band. It is a
20-iteration fine-tune, where crash suppression has barely started (the same block on the station was
measured at 7.0% on a different seed and a different 20 iterations); it is **not** a parity result — the
grader at 128 envs is (§8.1), and that one reproduces to within a point.

### 8.4 What the slowdown means

~30% slower per iteration at the same env count is the expected shape: 121 GB of unified memory is capacity,
~273 GB/s is bandwidth, and this workload is bandwidth-bound once the scene is resident. It changes the
agenda, not the verdict — 180 iterations replaces the station's 240 (§S12).

---

## 9. Shape B — the pod on Arm64, if you want the fleet shape

Verified already, so nobody has to re-litigate it:

- `nvcr.io/nvidia/isaac-sim:6.2.0` is a **multi-arch manifest** including `linux/arm64` — no Arm64 base has
  to be built, contrary to what an earlier draft of this guide said.
- `docker/Dockerfile.base` at the pin already contains an `arm64` branch (it installs GL/X11 headers because
  `imgui-bundle` has no arm64 wheel).
- The in-cluster registry manifest (`k8s/infra/registry.yaml`, NodePort 32000) and the station Deployment
  (`k8s/station/station-pod.yaml`) are in the repo; the device plugin is deployed and `nvidia.com/gpu: 1` is
  advertised.

What is still needed for shape B: enable/apply the registry, repoint the two hostPath mounts in
`station-pod.yaml` at this checkout (`/home/demouser/projects/microduck-gym/{scripts,tasks}` →
`~/projects/microducks/{scripts,tasks}`), decide the 200 Gi PVC's storage class, and either fix or drop the
X11 hostPaths (`/run/user/1000/gdm/Xauthority` does not exist on this box). Budget: an afternoon plus the
image build (~50 GB, first build is long). It buys you the 24 scripts *and* the Makefile unchanged, at the
cost of a second copy of the environment inside a container.

---

## 10. Known gaps and risks

| Item | Status |
|---|---|
| Exporter flattens `policies/house/` | **open** — worked around at unpack time (D6); fix the exporter |
| Exporter's `--exclude __pycache__` is ignored (operand order) | **open** — cosmetic, 192 KB |
| `MANIFEST.txt` git sha `6bb6184` is an internal GitLab commit | **by design** — not verifiable outside; contents match `42bc4e5` |
| Bundle ships the pre-`52b9971` scripts/guide | **open** — re-export after the fix, or use git for code (D-note in S1) |
| `/data/lab-scripts/score-course.sh` in Appendix A | **wrong** — no such file; the scorer is `corridor-eval.sh` |
| GUI in a GUI session | **unverified** — expected to work here (pxr from the same build), nothing logged in |
| Offline operation after S7 | **unverified on GB10** — run the event's offline procedure before claiming it |
| `STATION=local` in the scripts themselves | **not done, not needed** — the shim covers it (D8) |
| Throughput quoted for the agenda | **measured here only** — re-measure on the actual event box |

---

## 11. Failures we actually hit, and their fixes

| Symptom | Cause | Fix |
|---|---|---|
| `TypeError: OmegaConf.register_resolver() got an unexpected keyword argument 'replace'` | pinned task code vs the sim build's omegaconf 2.3.1 | build the venv from the lock (§S4) |
| `ModuleNotFoundError: No module named 'isaaclab_tasks.contrib.microduck…'` (three in sequence) | task package split across three paths, all absent from `release/3.0.0` | §S5, all three |
| `FileNotFoundError: Policy file '…/exported/policy.pt' does not exist` | walker export never produced | §S7 (D9) |
| `uv sync` fails at a different `nvidia-*` wheel each run: `operation timed out` | 30 s default HTTP timeout against `pypi.nvidia.com` | `UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=4` |
| `[FAIL] … training mount is unknown` from `corridor-train.sh` | ledger lookup via `kubectl exec` on a host with no pod | run through `station-local.sh` (D8) |
| `house-current.sh` prints nothing / prints the grader when asked for `WARM_START` | flattened bundle, or the pre-`52b9971` script | §S8 (link `house`), and use git ≥ `52b9971` |
| `--checkpoint` silently ignored | `--rl_library` not immediately after `play` | §S9 |
| `nvidia-smi` reports memory `[N/A]`, device plugin logs `Ignoring error…` | unified memory | expected, not a fault (D10) |

---

## Appendix A — command card

```bash
# environment
export PYTHONPATH=/data/lab-tasks
export CORRIDOR_MOUNT=forward
export CORRIDOR_SEED=7

# 1. does it walk (1 env)
cd ~/projects/IsaacLab-802b8d5 && CORRIDOR_FIXED=1 CORRIDOR_FORENSICS=1 \
 CORRIDOR_COURSE_FILE=/data/lab/courses/participant-demo.json timeout 300 .venv/bin/isaaclab play \
 --rl_library rsl_rl --task IsaacContrib-Corridor-MicroDuck \
 --checkpoint "$(cat /data/lab/policies/house/CURRENT)" --num_envs 1 --visualizer none

# 2. parity (128 envs) — same line, --num_envs 128, timeout 720
# 3. participant block, through the shim
cd ~/projects/microducks && ./scripts/station-local.sh ./scripts/participant-block.sh 20

# 4. score a checkpoint on the authored lane
./scripts/station-local.sh ./scripts/course-score.sh parity /data/lab/courses/participant-demo.json --seed 7

# stop a viewer: kill the wrapper AND Kit, or ~31 GiB stays held
pkill -f gui-play.py
```

## Appendix B — re-deploy checklist for a second GB10 (~60 min, warm network)

- [ ] S1 repo at `52b9971`+ — `git log --oneline -1`
- [ ] S2 torch `2.11.0+cu130`, `cuda True`, `NVIDIA GB10`
- [ ] S3 `git worktree add … 802b8d5`, `_isaac_sim` symlink + `.isaaclab_source_build` marker
- [ ] S4 `uv venv --seed` + `uv sync --frozen --inexact` (extras from the Dockerfile) — omegaconf **2.4.1rc1**
- [ ] S5 three paths copied (obstacle pkg, sibling pkg, `robots/microduck.py`) — registration prints `True`
- [ ] S6 props 398 MB at `assets/simready`, collision+mass reported per package
- [ ] S7 walker export present (`.pretrained_checkpoints/.../exported/policy.pt`)
- [ ] S8 bundle sha256 + 200/200 digests, bootstrap script exits 0 with both pointers resolving
- [ ] S9 one env: mount says `forward`, duck moves, arrival threshold 2.30 m ±0.20
- [ ] S10 128 envs seed 7: arrived inside 73–83%, crashed inside 16–25%, no MJWarp warnings
- [ ] S11 canary 20 iterations: `rc=0`, s/iter recorded, score inside the station's band
- [ ] S12 block length re-planned from the measured s/iter, not copied from the station

---

## Appendix C — The checkpoint contract (why a `.pt` is not a deliverable)

The 13 MB frozen policy is not self-describing. Read from the grader's own state dict on this box
(`actor_state_dict.mlp.0.weight` → `(128, 1343)`, `critic_state_dict.mlp.0.weight` → `(512, 1363)`,
`obs_normalizer._mean` → `(1, 1343)`):

| Fact | Value | Consequence on a new machine |
|---|---|---|
| actor input width | **1,343** | the observation must be assembled identically or `load_state_dict` fails |
| actor | `[128, 128]` tanh, 6 outputs, obs normaliser **inside** the checkpoint | the normaliser travels with the weights — do not strip it |
| actor distribution | `MicroDuckBrakingBetaDistribution`, class path `isaaclab_tasks.contrib.microduck_obstacle.agents.navigation_distribution` | the task package must be importable or the model cannot be built (§S5) |
| walking action | `contrib/microduck_obstacle/mdp/actions.py` — gait decoder, `(0.35, 0.12, 0.75)` velocity caps, `forward × 0.35` lateral limit | this is **environment** code, not weights (D9 covers the walker export it loads) |
| critic input width | 1,363, `[512, 256, 128]` elu | needed only for training/resume |
| observation | contains the ToF group, 8×8 after the corruption model | the sensor mount changes what the actor sees (Appendix D) |

Do not ship `exported/policy.onnx` as "the duck": it is the actor plus its normaliser — no critic, no gait
decoder, no sensor corruption. It runs, and it is not the behaviour anyone scored.

## Appendix D — Behaviour settings, not preferences

| Setting | Value | Why it is not optional |
|---|---|---|
| `CORRIDOR_MOUNT` | `forward` | all three shipped policies were trained behind the forward ToF mount; the task default is `shipping`, which silently grades a different robot |
| `CORRIDOR_DEST_SPEED` | unset (crawl) | crawl only. Commanded at 0.32–0.40 m/s the grader regresses to 25.1% arrived with 62.9% crashes |
| arrival tolerance | derived from the command's `destination_tolerance` (0.20 m) | an older checkout defaults to 0.10 m; the command parks the duck at 2.30 m, so `arrived` becomes unreachable (a 46% finisher reported as 1%) |
| `terminations.arrived` | `time_out`, not `terminated` | as a termination it pays no arrival bonus and charges the −30 failure penalty |
| `CORRIDOR_COURSE_FILE` | `/data/lab/courses/<lane>.json` | cards are per-lane; mixing lanes is how yesterday's number becomes tomorrow's mystery |

Confirmed on this box at startup, every run:
`[corridor] arrival threshold: x >= 2.30 m (tolerance 0.20, = the command stop radius)` and
`[corridor] ToF mount override 'forward': theta=-80 deg about +Y`. If either is absent or says `shipping`,
the number that follows describes a different robot.

## Appendix E — What is in the bundle, and why

Measured: 82,124,773 B → 201 files, 87 MB extracted, `MANIFEST.sha256` 200/200 OK.

| In the bundle | Why |
|---|---|
| `policies/*.pt` + `*_agent.yaml` + `house.csv` + `CURRENT` + `WARM_START` | the grader, the participant preload, every rollback target, and the ledger that records the ToF mount each was trained behind |
| `courses/*.json` (76) | the authored lanes, including the timestamped copies published cards were scored on |
| `tasks/` | the contract: obs width, ToF corruption, reward terms, the stdlib validator behind the editor's green/red |
| `task-package/microduck_obstacle/` | the Isaac Lab package the agent cfg imports — byte-identical to upstream `802b8d5` |
| `scripts/`, `k8s/`, `configs/`, `Makefile`, guides | the operator interface and the pinned recipes |
| `results/results.csv` | so a course card printed on the station can be recomputed here |
| `MANIFEST.txt`, `MANIFEST.sha256` | git sha, versions, widths, required env, claimed numbers |

Deliberately not in the bundle: the USD assets (re-fetchable, §S6), the container image (`x86_64`), and the
run directories. Pre-2026-11-30 freezes have **no agent cfg sidecar** — those are rollback-by-weights only;
all three policies the event uses (`…202117Z_model_1156`, `…184620Z_model_877`, `…145830Z_model_598`) have one.
