# microduck-gym

Prototype station for the **MicroDuck Obstacle Course RL Lab** — a 60-minute hands-on session where
participants build an obstacle course, warm-start fine-tune a pretrained MicroDuck walking policy,
and validate the result in a viewer.

This repo is the *prototype environment* on one Ubuntu 24.04 VM with a dedicated RTX PRO 6000
Blackwell (96 GB) running **MicroK8s**. Production target is a Charmed Kubernetes cluster of the
same GPUs, plus separate GB10 stations.

| Document | What it is |
|---|---|
| [`PROTOTYPE_SPEC.md`](PROTOTYPE_SPEC.md) | The spec: verified host inventory, deviations from the vendor guide, pinned artifacts, build phases, risks, decisions |
| [`notes/D5-course-layout.md`](notes/D5-course-layout.md) | How participants author a course, what upstream already gives us, what we must build |
| [`EVENT_RUNBOOK.md`](EVENT_RUNBOOK.md) | The operator document: block timing, the pinned participant recipe, grading policy, and a failure playbook where every row is something that actually happened |
| `microduck_event_guide.md` | The 60-minute agenda and expectation-setting, rewritten 2026-11-30 against measured numbers |
| `microduck_deployment_guide_rtxpro6000.md` | The x86 deployment guide this prototype validates/corrects |
| [`microduck_gb10_deployment_guide.md`](microduck_gb10_deployment_guide.md) | GB10/Arm64 deployment: what transfers (weights, courses, code), what does not (the image), and the verification gate a new machine has to pass |

## Layout

```
k8s/infra/registry.yaml     in-cluster image registry (NodePort 32000), local pull cache
k8s/station/station-pod.yaml one participant station = one Pod = one GPU
scripts/build-image.sh      IsaacLab@exp/microduck -> image -> local registry
scripts/station-check.sh    P0/P1 exit-criteria probe, runs inside the station
scripts/fetch-walker.sh     fetch + smoke the pretrained walker (P1)
scripts/fetch-assets.sh     pinned SimReady props + physics verification (P2)
scripts/train-warm.sh       warm-start fine-tune, profile-driven, writes calibration.tsv (P3)
scripts/participant-block.sh  the pinned participant block (warm from WARM_START) + its scored result
scripts/freeze-house.sh     freeze the grading policy, or roll it back with --use <timestamp>
scripts/export-for-portable-deploy.sh  bundle policies/courses/code/manifest for another machine
scripts/arrival-curve.py    validator margin -> arrived/crashed, with 95% half-widths
scripts/calibrate.sh        env-count x iterations wall-clock matrix (P3)
scripts/read-tb.py          reward/throughput curves from a run's TensorBoard events
```

## Bring up from scratch

```bash
make registry          # image registry (already trusts containerd via microk8s certs.d)
make image             # ~40-60 min: pulls isaac-sim:6.2.0, uv-syncs Isaac Lab, pushes to registry
make station           # station pod + wait for Ready
make check             # GPU + torch/Blackwell + MicroDuck task registration
make calibrate         # P3: wall-clock matrix that fixes the agenda's timebox
```

Build tree lives at `/srv/microduck/build/IsaacLab` (pinned SHA, enforced by the build script);
station data on the `station-data` PVC (200 GiB) under `/data/lab` in the container.

## Non-obvious constraints

* **No NGC API key needed** — `nvcr.io/nvidia/isaac-sim:6.2.0`, the MicroDuck robot USDs,
  and `nvidia/simready-assets` are all anonymously pullable (verified).
* **The image's station runtime is MicroK8s only.** Docker is a builder here; its image store is
  not visible to containerd, which is why the local registry exists.
* **Wall-clock is the real constraint, not VRAM.** Upstream needed 4,096 envs x 3,000 iterations
  ~6 h on a GB10; the lab's ~20 minute block is a narrow warm start (240 iterations, 2,048 envs,
  3.84-4.11 s/iter measured 2026-11-30), and `make calibrate` is what turns that into numbers.
* **Speed is a training condition, not a shipping condition.** The working blocks train at
  `CORRIDOR_DEST_SPEED=0.40` and are scored and demoed at crawl; the same weights commanded to run drop
  from 76.8% to 25.1% arrivals. Crawl-band training does not work at all — four blocks scored 0.0%.
* MicroDuck robot geometry is **CC BY-NC-SA 4.0** (non-commercial); code is BSD-3/Apache-2.0.
