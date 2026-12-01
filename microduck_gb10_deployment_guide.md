# MicroDuck RL Lab — Deployment Guide (Dell Pro Max with GB10)

What actually has to move from this station to a GB10 workstation, and what has to be true on the
other side for the shipped ducks to behave the way they were scored.

Supersedes the planning version of this document, which described drag-and-place SimReady ramps and
`isaaclab play`. Neither is what the lab became. Everything below is measured on the current station
(2026-11-30) unless labelled as an estimate.

**Reference build being copied:** a Kubernetes "station" pod — Isaac Sim 6.2 image, Isaac Lab with a
`contrib/microduck_obstacle` task package, this repo's `tasks/` mounted at `/data/lab-tasks`, and a
persistent `/data/lab` (policies, courses, results). GPU: one 96 GiB vGPU slice of an RTX Pro 6000
Blackwell, `x86_64`, torch 2.11.0+cu130 / CUDA 13.0.

The honest headline for GB10: **the artifacts transfer; the container does not.** This image is
`x86_64` and GB10 is `aarch64`. Everything in the bundle is architecture-neutral (weights, JSON,
Python), but Isaac Sim itself must be installed on the GB10 from Arm64 sources, and every throughput
number in this document must be re-measured there before anyone quotes an agenda from it.

---

## 1. Why a `.pt` is not a deliverable

The frozen policy is 13 MB and not self-describing. From the grader's own state dict, read out today:

| Fact | Value | Consequence on a new machine |
|---|---|---|
| actor input width | **1,343** | the observation must be assembled identically, or `load_state_dict` fails |
| actor | `[128, 128]` tanh, 6 outputs, obs normaliser shipped in the checkpoint | normalisation travels with the weights — do not strip it |
| actor distribution | `MicroDuckBrakingBetaDistribution`, class path `isaaclab_tasks.contrib.microduck_obstacle.agents.navigation_distribution` | the task package must be installed or the model cannot even be built |
| walking action | `contrib/microduck_obstacle/mdp/actions.py` | the gait decoder, the `(0.35, 0.12, 0.75)` velocity caps and the `forward × 0.35` lateral limit are *environment* code, not weights |
| critic input width | 1,363, `[512, 256, 128]` elu | needed only for training/resume |
| observation contains the ToF group | 8×8 after the corruption model | the sensor mount changes what the actor sees — see §5 |

Every one of those lives outside the weights, in two places: this repo's `tasks/` (corridor env, ToF
corruption model, reward terms, validator) and the `contrib/microduck_obstacle` package that currently
rides inside the station image's Isaac Lab tree. That second one is not in the repo, so it must be
exported explicitly — the export script below does it, and refuses to produce a bundle without it.

**Do not ship `exported/policy.onnx` as "the duck".** rsl_rl writes an ONNX beside every run
directory; at ~67 KB + 768 KB of weights it is the actor plus its normaliser — no critic, no gait
decoder, no sensor corruption. It will run and it will not be the behaviour anyone scored.

---

## 2. Export, from the station's workstation

```bash
./scripts/export-for-portable-deploy.sh --out ~/microduck-bundle --verify
```

Measured output today: **79 MB, 132 files**, every digest re-checked after the tar is written.

| In the bundle | Why |
|---|---|
| `policies/*.pt` + `*_agent.yaml` + `house.csv` + `CURRENT` + `WARM_START` | the grader, the participant preload, every rollback target, and the ledger that says which sensor mount each was trained behind |
| `courses/*.json` (75 files) | the authored lanes, including the timestamped copies that published cards were scored on |
| `tasks/` | the contract: obs width, ToF corruption, reward terms, the stdlib validator behind the editor's green/red |
| `task-package/microduck_obstacle/` (364 KB) | the Isaac Lab package the agent cfg imports — distribution class and the walking action |
| `scripts/`, `k8s/`, `configs/`, `Makefile`, the guides | the operator interface and the pinned recipes |
| `results/results.csv` | so a course card printed here can be recomputed there |
| `MANIFEST.txt`, `MANIFEST.sha256` | git sha, versions, widths, required env, claimed numbers |

Deliberately **not** in the bundle: the USD assets (gigabytes, re-fetchable — `scripts/fetch-assets.sh`,
`make mirror`), the container image (`x86_64`), and the run directories (the frozen copies already carry
the weights, and the scoring scripts do not read the run dirs).

One caveat the export prints as a warning rather than hiding: the pre-2026-11-30 freezes have **no agent
cfg sidecar** — `freeze-house.sh` only started saving those on the 30th, and those run directories are
gone. Those policies are archive and rollback-by-weights only; `make watch` on them will not work on a
fresh machine. All three policies the event actually uses (grader `20261130T202117Z_model_1156`,
preload `20261130T184620Z_model_877`, predecessor `20261130T145830Z_model_598`) have sidecars.

---

### Unpack so the pointers resolve

`policies/CURRENT` and `policies/WARM_START` ship as **absolute paths** (`/data/lab/policies/house/...`), and
`house-current.sh`, `freeze-house.sh`, the ledger lookup and the scoring scripts all assume that prefix. So
reproduce the prefix instead of editing the pointers — a hand-edited pointer is a pointer nobody trusts, and
the whole reason `CURRENT` exists is that nobody has to remember a path. Read them with
`./scripts/house-current.sh` / `./scripts/house-current.sh WARM_START`; they take the pointer name as an
argument and refuse anything else, because printing the grader to someone who asked for the preload is the
failure that would go unnoticed.

```bash
tar -xzf microduck-bundle.tar.gz -C /tmp/mbundle           # the bundle is architecture-neutral
mkdir -p /data/lab/logs /data/lab/results
ln -s /tmp/mbundle/policies /data/lab/policies
ln -s /tmp/mbundle/courses  /data/lab/courses
cp /tmp/mbundle/results/results.csv /data/lab/results.csv   # cards reference courses/... relatively
ln -s ~/microduck-gym/scripts /data/lab-scripts             # the in-pod layer, for §4(A)
export PYTHONPATH=/tmp/mbundle/tasks                        # registers IsaacContrib-Corridor-MicroDuck
./scripts/house-current.sh                                  # must print the grader path, not nothing
```

If `house-current.sh` prints nothing, the pointers are not resolving and every later command will quietly
grade with "newest checkpoint" instead. That print is the check, not a nicety.

## 3. GB10 software bring-up

| Component | This station | On GB10 |
|---|---|---|
| Isaac Sim | 6.2.0 image (`ghcr.io/orberic/isaac-sim:6.2.0` lineage), x86_64 | **rebuild/install per upstream Arm64 instructions**; verify the pair actually resolves — do not assume a different major loads these cfgs |
| Isaac Lab | in that image, with `contrib/microduck_obstacle` present | install, then drop the bundled `task-package/microduck_obstacle` into `source/isaaclab_tasks/isaaclab_tasks/contrib/` and reinstall/editable-install |
| this task | `tasks/` mounted read-only at `/data/lab-tasks`, `PYTHONPATH=/data/lab-tasks`; `sitecustomize.py` registers `IsaacContrib-Corridor-MicroDuck` by string entry point | same trick works: point `PYTHONPATH` at the bundle's `tasks/`. Nothing is installed and the upstream tree stays untouched |
| torch / CUDA | 2.11.0+cu130, CUDA 13.0, Python 3.11 | whatever the Arm64 Isaac wheel set ships; **record it** — a mismatch changes physics, and physics changes the scores |
| rsl_rl / newton / warp | 6.0.2 / 0.2.0 / 1.10.0 | match as closely as the Arm64 wheels allow |
| TensorBoard | port-forward in the pod | plain `tensorboard --logdir` |
| microk8s | yes — **9 scripts shell into `deploy/station`** | see §4; this is the only real code gap |

Do not skip the physics-version point: arrival rate here moves by several points per training seed, and
a different solver/timestep story moves it by more than that. A GB10 station that cannot reproduce the
grader's number within tolerance (§6) cannot grade participants.

## 4. The scripts assume a pod — pick a shape

`corridor-train.sh`, `participant-block.sh`, `course-score.sh`, `gui-play.sh`, `house-current.sh`,
`freeze-house.sh` and friends all resolve the grader in the pod and `kubectl exec` an in-pod script
(`/data/lab-scripts/train-warm.sh`, `score-course.sh`), which is where the real command lives:

```bash
cd /workspace/isaaclab && uv run --project /workspace/isaaclab --no-sync \
  isaaclab train --task IsaacContrib-Corridor-MicroDuck --env.num_envs 2048 --headless ...
```

Three ways to land this on GB10, cheapest first:

- **(A) Bare workstation, run the in-pod layer directly.** Reproduce the two path anchors —
  `/workspace/isaaclab` (Isaac Lab) and `/data/lab` (policies/courses/results, e.g. by symlink) — and
  run `scripts/train-warm.sh`, `scripts/score-course.sh` and `isaaclab -p scripts/gui-play.py` locally.
  No k8s, no Redis, no live overlay. Everything the event needs works. **Not yet automated:** the host
  scripts would need a `STATION=local` exec shim plus a `LAB_ROOT` override; call it a day of work, and
  until it exists, run the in-pod layer by hand.
- **(B) Keep the pod shape and run microk8s on the GB10.** microk8s ships Arm64, so the deployment
  shape is reproducible; the image must be rebuilt for `aarch64` (`scripts/build-image.sh` with an
  Arm64 base). Zero script changes, more moving parts on a machine that is also the display.
- **(C) GB10 as client only.** Keep training/scoring on this station and use the GB10 for viewing.
  Cheapest and least educational; the participant's gain comes from training, so this is a fallback,
  not the plan.

Also note what the pod gives you that a bare box does not: the GPU slice is **not** an MPS-style share
but time-slicing, which is why a scoring cell cannot overlap a training cell and why nothing else should
hold the device (§7).

## 5. Required environment (behaviour, not preference)

| Setting | Value | Why it is not optional |
|---|---|---|
| `CORRIDOR_MOUNT` | `forward` | all three shipped policies were trained behind the forward ToF mount; the task default is `shipping`, which silently gives a plausible wrong number |
| `CORRIDOR_DEST_SPEED` | unset (crawl) | crawl-only. Commanded at 0.32–0.40 m/s the grader regresses to 25.1% arrived with 62.9% crashes |
| arrival tolerance | derived from the command's `destination_tolerance` (0.20 m) | an older checkout defaults to 0.10 m; the command parks the duck at 2.30 m, so `arrived` was unreachable and a 46%-finisher reported as 1% |
| `terminations.arrived` | `time_out`, not `terminated` | as a termination it paid no arrival bonus and charged the −30 failure penalty |
| `CORRIDOR_COURSE_FILE` | `.../courses/participant-demo.json` | cards are per-lane; mixing lanes is how yesterday's number becomes tomorrow's mystery |

A deployment that loads the weights and walks the duck but gets any of these wrong produces a number
that looks fine and grades nothing.

## 6. Verification on the GB10, in order

1. **Loads.** `isaaclab -p scripts/gui-play.py` with `CORRIDOR_MOUNT=forward CKPT=<grader>` and
   `ENVS=1`; the duck must walk. On this image `isaaclab play` cannot load a GUI (pxr import order), so
   use the script, not `play`.
2. **Parity (the gate).** Score the grader headless on `participant-demo.json`, seed 7, 128 envs, no
   knobs — `./scripts/course-score.sh parity /data/lab/courses/participant-demo.json --seed 7` now resolves
   the grader from `house/CURRENT` and the mount from the ledger by default, so this command *is* the
   parity test. Expect **76.8% ±2.6 arrived, 20.8% crashed** (n = 1,010; an independent re-run here came
   back 78.1% / 19.4% on n = 971, so treat that spread as the pass band). Inside ±5 points: the deployment
   is graded-equivalent. Outside that: suspect mount, arrival tolerance, asset geometry, then physics
   versions — in that order, because that is the order those things have bitten here.
3. **Training canary.** Run a short pinned block and score it:

   ```bash
   ./scripts/participant-block.sh 20                   # ~3 min train + ~6 min score here (ITERS is positional)
   ```
   Measured here on a 20-iteration block: **68.0% ±3.3 arrived, 7.0% crashed** at 128 envs. A GB10 that
   produces the same band has working gradients, working reward wiring and a working scorer.
4. **Throughput, then the agenda.** Read the s/iter line off `results/train-timing.tsv` (the block prints
   it). Here: **3.84–4.11 s/iter at 2,048 envs**, peak **31.0 GiB**, boot ~35 s. GB10 is 128 GB unified
   but roughly 273 GB/s, so on a memory *capacity* basis 2,048 envs is fine and on a *bandwidth* basis
   expect it to be slower. Until measured, quote no iteration count.
5. **Sensor behaviour spot-check.** `CORRIDOR_CRASH_INSTRUMENT=1` on a scoring run prints
   `median_ideal` (measured 0.06 m), how many frames were delivered and the median frame age (~60 ms).
   If the ideal return is present but the delivered return is absent, the near-field clip is the reason,
   not the geometry.

## 7. Timing budget for one participant block (what to re-measure)

Warm start from the preload, 2,048 envs, 75% authored lane / 25% pool, `DEST_SPEED=0.40`:

| Block | Measured here | Fits a 20–40 min slot? |
|---|---|---|
| 20 iterations | 189 s training | yes, and it already lands 68% — do not promise 15 minutes of "real" training |
| 60 iterations | 442 s | yes |
| 240 iterations | ~984 s (+35 s boot) → score ≈ 16.4 min | yes, **recommended** |
| 280 iterations | 1,153 s | fits; the last 40 iterations bought nothing measurable |

Outcome distribution from the preload across five warm blocks: **58–78% arrived, 7–24% crashed**.
The preload itself is **54.6% ±2.6 arrived, 10.7% crashed**. Scoring is not extra time worth planning
around: a 128-env × 180 s card measured **332 s wall** including boot, because the rollout is capped by
wall time rather than env count — 128 envs closes ~970 episodes for the same wait a 32-env card used to
spend closing ~370. Re-run this table on GB10 before printing the participant card; the percentages should
transfer, the minutes will not.

## 8. Known gaps and risks

| Item | Status |
|---|---|
| No `STATION=local` exec mode | **open.** §4(A). Until it exists, run the in-pod layer directly |
| GB10 throughput unknown | **open.** §6.4. The 240-iteration recommendation is a station number |
| Arm64 Isaac Sim/Lab pair | **open.** Verify the exact pair before the event; the cfg format has to load |
| Scripts default to the newest checkpoint | closed — `CURRENT`/`WARM_START` pointers + ledger mount; rollback is `make house USE=<timestamp>` |
| `arrived` metric bugs (threshold, termination) | closed 2026-11-30; both are asserted by the startup print `arrival threshold: x >= 2.30 m (tolerance 0.20, = the command stop radius)` |
| Course card discrimination | **open.** The grader's arrival rate compresses (74% at 4 cm of clearance, 82% at 19 cm), so "held the duck back" is a flatter axis than the card assumes; crash rate still separates (20.9% → 0.4%) |
| 61.9 GiB VRAM warnings | resolved as an attribution artifact: device-wide sampling while a GUI shared the slice. A quiet block peaks at 31.0 GiB |
| Viewer teardown | `pkill -f gui-play.py`; killing the `isaaclab -p` wrapper alone orphans Kit and leaves ~31 GiB held |

## 9. Order of operations, so a dead end costs an hour and not a week

Each step is a gate. Stop and resolve before buying the next one.

| # | Do | Cost | Gate — what kills the plan |
|---|---|---|---|
| 1 | Install the Arm64 Isaac Sim + Isaac Lab pair, launch any GUI sample | ~1 h | no Arm64 build for the pinned pair, or Kit boots and cannot import `pxr` the way this image does |
| 2 | Install `task-package/microduck_obstacle` into `isaaclab_tasks/contrib/`, set `PYTHONPATH` to the bundle's `tasks/`, list envs | ~15 min | the task id does not appear, or the agent cfg's distribution class will not import |
| 3 | Fetch the four validated props (`scripts/fetch-assets.sh` / `make mirror`), then load the lane with no network | ~20 min + download | an asset 404s or the lane fails to spawn offline |
| 4 | Unpack per §2, load the **grader** in `gui-play.py` at `ENVS=1`, `CORRIDOR_MOUNT=forward` | ~5 min | the duck does not walk, or `house-current.sh` prints nothing |
| 5 | **Parity gate**: score the grader, 128 envs, seed 7, crawl | ~6 min | outside 73–83% arrived / 16–25% crashed → triage mount, arrival tolerance, asset geometry, physics versions, in that order |
| 6 | `./scripts/participant-block.sh 20` (20 iterations), read s/iter and peak from `results/train-timing.tsv` | ~10 min | s/iter so slow that 240 iterations cannot fit the agenda slot — re-plan the block, not the physics |
| 7 | Compare that canary's scored card to the station's 20-iteration result (**68.0% ±3.3 arrived, 7.0% crashed**) | free, it is the same run | training works but the score is far off → reward or sensor wiring differs; fix that before spending 20 minutes on a real block |
| 8 | Pick the exec shape (§4): microk8s on Arm64, or `STATION=local` (~1 day), or run the in-pod layer by hand | 0–1 day | none — this is a choice, but make it before writing run-of-show notes |
| 9 | One full 240-iteration rehearsal end to end, recorded, and only then renumber the agenda | ~25 min | the arrival band does not reproduce → the GB10 can demo but should not grade |

Steps 5 and 9 are the only two that decide whether the GB10 is a grading station or a showcase box. Nothing
in the bundle needs to change between those verdicts; the agenda numbers do.

## Appendix A — the three commands, pod-free

Paths assume §4(A)'s anchors (`/workspace/isaaclab`, `/data/lab`) and an installed task package.

```bash
export PYTHONPATH=/data/lab-tasks                      # registers IsaacContrib-Corridor-MicroDuck
export CORRIDOR_MOUNT=forward                          # non-negotiable for these weights
export CORRIDOR_SEED=7 CORRIDOR_NUM_ENVS=2048

# 1. participant block (pinned recipe — copy it from scripts/participant-block.sh, do not hand-roll it)
CORRIDOR_COURSE_FILE=/data/lab/courses/participant-demo.json \
CORRIDOR_COURSE_MIX=0.25 CORRIDOR_DEST_SPEED=0.40 \
CORRIDOR_REW_PROGRESS=0 CORRIDOR_REW_ARRIVAL=100 CORRIDOR_REW_NEWGROUND=40 \
CORRIDOR_REW_WAYPOINT=25 CORRIDOR_REW_LIFE=-0.02 CORRIDOR_REW_RISK=-4 CORRIDOR_REW_FAIL=-30 \
CORRIDOR_PPO_ENTROPY=0.01 CORRIDOR_PPO_LR=1e-4 CORRIDOR_PPO_KL=0.02 \
CKPT=$(./scripts/house-current.sh WARM_START) \
  bash /data/lab-scripts/train-warm.sh station-gui 240

# 2. score it headless (crawl, no speed override, authored lane only)
bash /data/lab-scripts/score-course.sh <run_dir>/model_1156.pt \
     /data/lab/courses/participant-demo.json microduck 128

# 3. watch it (headless is the measurement; this is the demo)
isaaclab -p /data/lab-scripts/gui-play.py --enable_cameras \
  --env.scene.num-envs 16 --livestate.secs 2700
```

`scripts/participant-block.sh` wraps 1 and 2, refuses to start if `WARM_START == CURRENT` (nobody should
be beating the grader with the grader), and never touches the freeze list. Use it whenever the machine
has an exec path to reach it.
