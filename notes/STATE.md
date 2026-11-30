# STATE — resume playbook

Last updated: 2026-11-27 (see `git log` for HEAD; spec §13 build log ends at T+210), station Running
on image **`-r3`**, `make check` **15 PASS / 0 FAIL**, physics **working** (`make mempool` → GO).

Phases: **P0 ✅ P1 ✅ P2a ✅ P3 ✅ P4 ✅** — P2b (course loader) and P5 (60-min dry run) remain.
The blocker is gone. The scope question that replaced it was **answered on 2026-11-27**: the block
switches to obstacle-avoidance navigation on a fixed 5.0 × 1.2 m A→B corridor (D10), and the loader's
first deliverable is the passability validator, which exists (`tasks/microduck_gym/corridor.py`).

**Production provisioning is answered:** the host owner confirmed the station VMs will expose CUDA
memory pools. `make mempool` still goes on the load-in checklist per station — the setting is applied
one VM at a time and this failure reports complete success from inside the guest.

---

## 1. Do this first when the VM is back (~2 min)

```bash
sudo microk8s start                      # if it did not autostart
microk8s kubectl wait --for=condition=Ready pods --all-namespaces --all --timeout=600s
cd ~/projects/microduck-gym
make mempool                             # GO / NO-GO in ~60 s — run it, do not reason about it
make check                               # 20 assertions, incl. the offline asset mirror
./scripts/services-check.sh              # 9 assertions: TensorBoard route + GPU return
```

Verification suite in ascending cost: `make check` (20) → `./scripts/services-check.sh` (9, restarts
the station) → `./scripts/offline-check.sh` (11, ~9 min, cuts egress and runs play + train).

**Why the probe is still step one.** The GPU provisioning text did *not* change between NO-GO and
GO: before and after the host fix, `nvidia-smi -q` says `DC-96Q`, *RTX Virtual Workstation*,
`Virtualization Mode: VGPU`, driver 580.178.04. Only the probe distinguishes the two states, so no
inference from the spec sheet counts as evidence — including for production stations at load-in.
NO-GO → stop and read [`BLOCKER-vgpu-mempool.md`](BLOCKER-vgpu-mempool.md) (the resolution section
says what was and was not recorded about the fix).

## 2. Where the prototype stands

| Thing | Location / value |
|---|---|
| Repo | `~/projects/microduck-gym` — spec §13 build log is the running history up to T+210 |
| Image | `localhost:32000/microduck-gym/isaaclab-microduck:6.2.0-exp-microduck-802b8d5d-r3` (tag is read from the station manifest — editing the manifest is how you version a rebuild) |
| Registry | Deployment `container-registry/registry`, registry:2.8.3, NodePort **32000**, 150 Gi PVC |
| Station | Deployment `microduck-gym/station` (Recreate), PVC `station-data` 200 Gi |
| Build tree | `/srv/microduck/build/IsaacLab` @ pinned `802b8d5d` (build script refuses any other SHA) |
| Walker | `.pt` 4.84 MB + `exported/policy.onnx` + `policy.pt` under `/workspace/isaaclab/.pretrained_checkpoints/...` (PVC) |
| P1 video | `/data/lab/videos/IsaacContrib-Velocity-Rough-MicroDuck_backlash_clip_0001.mp4` (1080p, 60 fr, 50 fps) and a copy at `logs/p1-walker-smoke.mp4` |
| P3 data | `/data/lab/logs/calibration.tsv`, snapshot in git: [`calibration-2026-11-27.tsv`](calibration-2026-11-27.tsv) |
| TensorBoard | `http://192.0.2.10:30093/tensorboard/` (Traefik NodePort), Deployment `microduck-gym/tensorboard`, no GPU, PVC read-only. `make services` to deploy, `./scripts/services-check.sh` (9 assertions) to prove it |
| Asset mirror | `/data/lab/asset-mirror` (21 MB on the PVC): both MicroDuck robot USDs + the walker checkpoint, laid out like the Nucleus tree, selected by `ISAACSIM_ASSET_ROOT` in the station manifest. Audit: `microk8s kubectl -n microduck-gym exec deploy/station -- bash /data/lab-scripts/fetch-mirror.sh` |
| Backups | `/srv/microduck/backup/` — **on this same disk**, see §5 |

Pins that must not drift: Isaac Lab `exp/microduck` @ `802b8d5daa12b42c48ee205de506a07b08d412c1`,
Isaac Sim `6.2.0`, SimReady `9d4556bfe80868c1d27a7ba1c2774e63e8cedd`, task
`IsaacContrib-Velocity-Rough-MicroDuck` + `presets=backlash`, `imageio-ffmpeg==0.8.1` (added in r3).

## 3. What P1 and P3 actually established

* **Physics works here.** First real `isaaclab play` passed CUDA graph capture and recorded video.
* **`-r2`'s video stack was a false green.** moviepy imports `imageio.plugins.ffmpeg`, which imports
  `imageio_ffmpeg` at module scope — system `ffmpeg` is irrelevant. r3 installs it in the venv and the
  Dockerfile now asserts the chain that actually broke.
* **GUI: NO-GO, for image reasons not X reasons** — venv `usd-core` = USD 26.8 vs `omni.hydra.rtx`
  built for USD 25.11; Isaac's own `python.sh` has no `pxr`. Repro/verdict: `./scripts/gui-proof.sh`
  (it proves new window + changing pixels + liveness, so a black frame can't pass). D5 is therefore
  option B; see `D5-course-layout.md`.
* **Calibration (18-min block, startup counted once):** 1,024 → 1.43 s/iter / 2.2 GiB / ~725 iters;
  2,048 → 1.79 / 3.1 GiB / ~579; **4,096 → 2.02 s/iter / 4.8 GiB / ~510 iters** (D6 lands on 4,096).
  VRAM is a rounding error against 96 GiB.
* **Warm start showed no improvement** — reward is flat from iteration 2 in all three cells, and the
  terrain curriculum drifts *down* at 4,096. `read-tb.py` now sums `Episode_Reward/*` (this rsl_rl
  build logs no `mean_reward` tag) and prints the tail, because "first → last" alone makes an
  estimator warming up look like learning.
* **The obstacle task, measured for the revisit** (`IsaacContrib-ObstacleAvoidance-Flat-MicroDuck`,
  2,048 envs × 80, from zero over the frozen walker): 4.24 s/iter, **30.3 GiB** VRAM, GPU utilisation
  median **32%**, reward bands -19.6 → +23.8, episode length 117 → 870, but peaking at band 5 of 8 and
  falling back — keep the best band, not the last checkpoint. Its reward mostly lives outside
  `Episode_Reward/*`, so `read-tb.py` reads rsl_rl's console curve now. **D2 was retained anyway;**
  the open question this creates is R11 (what is P2b for under D2?).
* **Offline works now, and did not before.** With egress cut, `isaaclab play` used to **hang**: the
  robot USD and the walker checkpoint were fetched from S3 on *every* run, and under a DROP-style
  block that is a 15-minute stall in `SYN_SENT`, not an error (spec X14 — and no, it is not Omniverse
  Hub, which was the plausible-looking suspect and a dead end). `ISAACSIM_ASSET_ROOT` now points at a
  21 MB mirror on the PVC; offline play + train is asserted by `./scripts/offline-check.sh` (11 PASS).
  **Any new asset goes into `scripts/fetch-mirror.sh` and the offline check gets re-run** — a partial
  mirror breaks runs even *with* egress, which is why `make check` asserts it.

## 4. Open items, in the order that unblocks the most

1. **D10 — the corridor replaces both D2's terrain and the layout-family question.** 5.0 m × 1.2 m
   lane, hard walls, props anywhere inside, A at the left wall, B at the right; reward is progress +
   collision-free + arrival. Blocked placements are refused **with a reason**, in the designer and in
   the simulator, from one implementation: `python3 -m microduck_gym.corridor selftest` (7/7). Open
   sub-decision inside it: `DUCK_CLEARANCE = 0.30 m` is the 0.14 m measured body width **plus a
   margin, not a measurement** — the collision mesh answers no offline bbox query, so confirm against
   the live physics scene before the clearance number goes into the designer.
2. **P2b — corridor task, then loader.** Next code is the env cfg on top of
   `IsaacContrib-ObstacleAvoidance-Flat-MicroDuck` (lane walls as colliders, goal reward, arrival
   termination, props read from a course file through `corridor.PROPS`), then the web designer that
   emits the same file. The 8-cell / 9-family randomiser is no longer the interface.
3. **Written confirmation of production GPU provisioning** — the failure mode is invisible to
   `nvidia-smi`, so ask for the probe result per station, not the spec.
4. **P5 — the 60-minute dry run** against the real agenda, plus fallback recordings for anything that
   cannot be redone live. Everything it needs now exists: a working physics run, a served TensorBoard,
   and measured timings to put next to each agenda line.
5. **R4 — done and guarded.** `./scripts/offline-check.sh` proves play + train with egress cut
   (11 PASS) and `make check` asserts the mirror. Ongoing duty: new assets → `fetch-mirror.sh` →
   re-run the offline check.
5. Optional experiment: pin `usd-core` to a 25.11-series build and re-run `gui-proof.sh`. Only worth
   the time if someone wants D5 option A back; it would be an upstream-shaped fix in our overlay.
6. Housekeeping: registry still serves stale tags `-802b8d5`, `-802b8d5d`, `-r2`, `-r2-stage1`;
   blob deletion is on, so untagging lets registry GC reap them.

## 5. Backups, and the honest caveat

`make backup` refreshes `/srv/microduck/backup/` (repo bundle, pinned Isaac Lab checkout, PVC
essentials, cluster state, `nvidia-smi` facts before/after the GPU change). Verified end to end last
session, including two bugs in the backup script itself.

**They live on the same virtual disk as the work.** Power-off is safe; a recreate/provision is not:

```bash
scp -r demouser@$(hostname -I | awk '{print $1}'):/srv/microduck/backup ~/Downloads/microduck-gym-backup/
```

Note the bundle name lags the tree — run `make backup` *after* committing, then check the new
`repo-<sha>.bundle` appears. Restore anywhere: `git clone /srv/microduck/backup/repo-<sha>.bundle microduck-gym`.

## 6. Rebuild from absolute zero (verified path, ~40–60 min, no secrets needed)

```bash
git clone <bundle-or-repo> microduck-gym && cd microduck-gym
make registry                                            # registry + containerd trust
sudo mkdir -p /srv/microduck/build && sudo chown $USER /srv/microduck/build
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch exp/microduck \
    https://github.com/isaac-sim/IsaacLab.git /srv/microduck/build/IsaacLab
make image                                               # pulls isaac-sim:6.2.0 anonymously
make station && make check && make mempool
```

Nothing needs an NGC key or HF token (verified twice). `docker` needs `insecure-registries:
["localhost:32000","192.0.2.10:32000"]` in `/etc/docker/daemon.json` — backup of the pre-edit file
is `/etc/docker/daemon.json.bak`, and the applied config is in the backup set as `docker-daemon.json`.

## 7. Clean shutdown (rather than a hard power off)

```bash
sudo microk8s stop && sudo systemctl stop docker && sync && sudo shutdown -h now
```

Nothing in this prototype lives only in RAM.

## T+265 GUI: root cause found, X13 retracted
X13 ("GUI impossible on this image, USD ABI clash") was wrong. The image holds two
pxr builds — venv `usd-exchange` 3.0.1 = USD 0.26.8, Kit's own = USD 0.25.11, which is
what `/isaac-sim/extscache/omni.usd.libs-1.0.3+187cf21b` was built against. Whoever
imports pxr first wins. `isaaclab play` resolves the env cfg *before* starting Kit, so
`corridor_env.py` -> `obstacle_avoidance_env_cfg.py` -> pxr pulls 26.8 into the process
and Kit's USD libs then fail (measured 89 `pxrInternal_v0_25_11` undefined symbols, exit 1).
Reproduced the same failure in NVIDIA's own `nvcr.io/nvidia/isaac-lab:3.0.0` by importing
pxr before AppLauncher (83 errors, no window) — it is an ordering bug, not an image defect.

`scripts/gui-play.py` starts Kit first, then imports the task. Result on our image:
POST_KIT_PXR (0,25,11), 0 pxr errors, corridor env built, checkpoint loaded, rollout
running (6200+ steps), and window `0x3400009 "Isaac Lab 3.0.0" ("IsaacSim") 1440x900`
mapped on :0. Viewport pixels still look dark/unrendered (41.8% pure black, 3400 unique
colours, 0.00% motion in the sampled centre) — needs the live eye of someone at the
screen plus a `--viz kit` render-mode check before this is called a pass.
Also recorded: `isaaclab play` in this image always pre-imports pxr, so the *play CLI*
cannot show a GUI here; gui-play.py is the supported path forward.

## T+270 GUI GO (was: frozen, empty stage)
gui-play.py showed Kit's window but an empty stage and a click-deaf UI. Cause: the
play CLI's `--viz kit` handling had been bypassed, so cfg.sim.visualizer_cfgs was empty
-> SimulationContext.is_rendering False -> env.step() called
`sim.render(skip_app_pumping=True)` forever: Kit's app loop never pumped, nothing drew.
Fix: call `isaaclab.app.sim_launcher.validate_launch(cfg, args)` between parse_env_cfg
and ManagerBasedRLEnv(cfg) — it is the shared "apply launcher selection to the cfg" step.
Result on the station image: scene visible in the viewport, UI responds to clicks,
7,400+ steps, 0 pxr errors. GUI is GO for the prototype (local X; WebRTC still prod-only).

## T+280 Prop swapping works; two silent bugs found on the way
D5 revision: participants pick which prop stands in each slot, not only where.
* `SLOT_ASSET_FOOTPRINT` was wrong for `obstacle`: upstream spawns the scaled traffic cone there,
  we validated it as a cardboard box (0.70x0.52 m), i.e. reserving ~0.47 m more lane than the mesh
  occupies and refusing courses that were fine. Now verified against the upstream scene cfg.
* First swap design spawned all 4 props in all 6 slots (18 extra prims) and parked the losers.
  It loaded, looked right, and broke checkpoints: navigation obs carry one clearance value per
  configured obstacle, so widening that set changes obs width -> `Error(s) in loading state_dict
  for MLPModel`. Replaced with mesh-in-place: the course file is known before the scene is built,
  so the six slots simply spawn the chosen meshes. Six prims in, six out, obs unchanged.
* `getattr(scene, slot).spawn = getattr(scene, template).spawn` shares one cfg object between two
  scene entries and the second spawn reuses the first's prim path ->
  `ValueError: A prim already exists at path '/World/envs/env_0/cylinder'`. deepcopy on assign.
Course file is v2 now (`{"version":2,"slots":{...}}`, free prop per slot). Verified headless with
4/6 slots swapped: loaded, validated, 3,776 steps, rc=0, 0 MJWarp warnings. Lane still does not
finish (median_x -0.41 m, 0 arrivals) -- the launch-pocket fix is next, unchanged.
Also: `make lint` caught a one-character typo (a docstring closed with `"` instead of `""`),
reported 138 lines below where it actually was.

## T+285 Launch pocket, then a 600-iter run to see if it matters
`corridor.LAUNCH_POCKET = 0.8` m behind the start line may hold no prop; `validate` refuses with the
near edge, the limit and the fix ("move it down the lane"), the sampler filter enforces the same
thing, and the selftest covers both sides of the line (9/9, still 2.06 ms per validate). Reason it
is a rule and not a tuning knob: the duck starts at x~-2.2 on a walker policy that cannot back up or
pivot in place, so a course the flood fill calls passable is still a wall if the first prop is inside
a stride of its nose. Warm-started run from model_2347, 2,048 envs x 600 iters, first iterations
4.74 s; arrival rate at the end is the number that decides whether the lane claim is real.
`scripts/gui-course.py` drafted (Kit-first editor: 24-variant stage, combo per slot,
Validate/Save through corridor.validate). Compiles, NOT yet exercised -- the omni.ui combo/transform
API calls are the parts most likely to be wrong.

## T+290 While the 600-iter run trains: two unknowns closed on CPU
* `scripts/duck-width.py` / `make duck-width` measures the duck from the staged asset: 7 spheres +
  1 mesh, envelope 0.128 (X) x 0.111 (Y) x 0.246 (Z) m, spawned unscaled. The collision envelope is
  *narrower* than the 0.14 m visual shell, so DUCK_WIDTH stays conservative on purpose; what remains
  unmeasured is leg splay mid-stride (this is a static pose), so DUCK_CLEARANCE 0.30 is now
  "measured envelope + stride/wobble room" instead of "0.14 plus a guess". The old claim that the
  collision geometry answered no bbox query was wrong: it answers fine, the two pxr builds in this
  image just disagree on API names (`GetTypeName`, `TransformAffine`).
* `scripts/gui-course.py` de-risked by reading `omni.ui-3.3.10/omni/ui/_ui.pyi` instead of guessing:
  there is no `ui.combo_box` factory and no TextField class in this build, so the editor panel is
  now Buttons + Labels (cycle prop per slot; save path from --save-to). Still unexercised -- but the
  calls it makes now exist.

## T+295 Waiting-out-the-run batch (all CPU, no GPU touched)
* `scripts/task-sync-check.sh` / `make task-sync`, wired into `corridor-train.sh` and
  `corridor-eval.sh` (refuse to run) and the two GUI wrappers (warn). Measured fact behind it:
  /data/lab-tasks is a **read-only** bind of the repo on /dev/sda2, so drift while the volume is
  attached is impossible -- the failure it guards is the volume missing from the manifest, which
  silently falls back to the stale tasks/ baked into the image. Writes from inside the pod are
  refused (`Read-only file system`), which is why nothing ever needed "syncing".
* `corridor-eval.sh` takes `COURSE=/data/lab/courses/x.json`, so a participant-authored lane can be
  scored, not just the seed-derived one.
* `scripts/gui-course.sh` + `make gui-course` wire the editor to one command; it copies a local
  course file into the pod (the editor reads paths pod-side) and runs `isaaclab -p` with `--viz kit`.
  Still flagged NOT YET EXERCISED.
* `notes/D5-course-layout.md` carries a superseded banner pointing at the revised D5, kept for its
  decomposition and cost estimates.

## T+300 P5 started: dry run + event runbook
* `scripts/p5-dryrun.sh` / `make p5-dryrun` (~30 s, no GPU, safe while a run is in flight): task-code
  identity, passability selftest, editor-contract round trip (legal accepted / pocket refused /
  unknown prop refused), station GPU+mounts+mirror assets+registration shim, egress posture, disk.
  First live pass here: PASS=8 FAIL=0 NOTE=1 (the note is egress being on, which is a dev-only truth).
  `--gpu` adds a scored rollout and *refuses* to run it under contention; `--services` adds the
  GPU-handback test and is documented as the one that scales the station and kills in-flight runs.
* `EVENT_RUNBOOK.md`: block shape and the measured timing budget (4.3-5.5 s/iter at 2,048 envs =>
  ~160 iters in 15 min, ~200 in 18, plus 90-150 s of startup that is NOT inside the block), T-minus
  checklist, facilitator script, command card, three named degraded modes, an 11-row failure
  playbook where every row is something that actually happened on this build, and a rollback ladder.
  Three of its claims were wrong on first draft and are now checked against the box: the pod label is
  `app=microduck-station` (not `station`), snapshots live on the host at /srv/microduck/backup (not in
  the pod), and `make station IMAGE=…` does nothing -- the image is hard-coded twice in the manifest.

## The walls were decoration; the first fix attempt does not fix it
* Push test (teleport the duck, release, let the solver settle): y=+0.68 settles at 0.692, +0.80 at
  0.803. The wall spans |y| 0.59-0.71. Nothing pushed it out. Upstream spawns walls as
  `tall_box.replace(...)` and `tall_box` is a `CuboidCfg` that asks for `collision_enabled=True` and
  delivers a subtree with no collision API in it. 59% `field_boundary` = walking through a painted
  line; the wall penalty was attached to a sensor watching untouchable geometry.
* Fix attempt 1: author a collision box USD with pxr (`_lane_wall_usd`), spawn it like the cone
  (`UsdFileCfg` + kinematic rigid body). Four failures found on the way, each one a lesson:
  no `defaultPrim` -> every wall prim an unresolved reference; a size-only filename cache served the
  previous recipe's file -> now a recipe sidecar; the asset's defaultPrim being the Mesh itself ->
  no articulation for the Newton view, it has to be an Xform wrapper with the Mesh as a child
  (that is how the cone is built); and `wall.prim_path` must point at the wrapper.
* Result: the env builds, `Read 1 mesh prims under /World/envs/env_0/wall_left with 8 vertices and 12
  faces`, the mesh is in the USD with PhysicsCollisionAPI + PhysicsMeshCollisionAPI. But a fresh eval
  on the newest checkpoint prints **lane_exit=77.5%** with `best_x=1.13m` (so the |x| branch cannot
  have fired): the duck still walks out sideways. The wall is present and still not colliding.
* Added to the arrival monitor: `lane_exit` is now counted and printed (`lane_exit=xx.x%`), which
  makes "the walls are decoration" readable out of a 3-minute eval instead of requiring TensorBoard
  termination tags that the eval never writes. This is the number that settles it, both ways.
* Two candidate next probes, both cheap, neither run yet:
  1. Dump the Newton/MJWarp model's bodies and geoms and grep for the wall. USD presence is not
     physics presence, and that distinction is exactly where this has been hiding.
  2. Spawn the wall from the cone's own USD with an anisotropic scale. Ugly as a barrier, decisive as
     an experiment: props demonstrably stop the duck (31% crash rate), so if a cone-walled lane stops
     it too, the problem is my authored asset; if not, it is how this task's walls are declared.

## Where the wall actually is (end of this thread of work)
* `newton-model-dump.py` decodes MJWarp's MuJoCo name blob (`mj_model.names` + `name_geomadr`, or
  `mujoco.mj_id2name`). It shows the walls ARE in the solver as bodies AND geoms:
  `_World_envs_env_0_wall_left` and `/World/envs/env_0/wall_left/lane_wall_102`, side by side with
  `/World/envs/env_0/Obstacle/S_TrafficCone_83`. So this is not a "the asset did not import" problem.
* Added the collision approximation the cone's exporter supplies and mine lacked:
  `PhysicsMeshCollisionAPI.approximation = "convexHull"` (recipe v5). Env builds, evals run, no
  warnings. The push test still says the duck stays where it was put: y=+0.80 settles at 0.804.
* So the open question is now narrow and instrumented: does the wall geom have a usable *shape*
  (geom_type / geom_dataid / mesh face count / contype / conaffinity / group) or is it a zero-face
  mesh? Next dump prints those per geom for wall vs cone side by side; that is one ~4-minute run.
* Two fixes waiting behind that answer, in order of preference:
  1. if the shape is wrong: spawn the walls through the props' own path (`spawn_fixed_prop`, the
     SimReady variant set that is proven to collide) instead of a hand-authored asset;
  2. if the shape is right and pairs still do not form: stop authoring a wall at all and make the lane
     edges ordinary obstacles — the same slot machinery that already stops the duck 31% of the time.
* Explicitly NOT done: no retrain started. Every arrival number from before this fix describes a lane
  with painted-on walls, and starting a fresh 600-iteration run before the wall collides would just
  produce another number with that caveat attached.

## The walls are a rule now, and that fixed the failure mode
* Measured three independent ways and they agree: nothing in this scene resolves contact against the
  duck except the ground. Placed dead inside the wall geom (which mj_data confirms sits at exactly
  (0.0, -0.66, 0.15) — placement was never the bug), the duck moves 0.017 m in three steps and no
  collision is reported. Placed inside the cone: stable to 1 cm over 30 steps, no collision reported.
  Yet props end 31% of real rollouts. So props are lethal by *detection*, not solid by *pushback* —
  which is upstream's design, not a defect: the obstacle task terminates on contact and never needs a
  prop to be a barrier. The lane was built on a physics guarantee this pipeline does not offer.
* Design fix instead of a geometry fix:
  - `lane_exit` line moved from HALF_W + 0.25 to `HALF_W - 0.0555` (duck's measured half-width), so the
    duck is terminated exactly where it would overlap the wall the participant can see. It *is* the
    wall now; the old docstring ("with hard walls this should be unreachable") is gone.
  - New `wall_proximity`: 0 at the centre line, 1 at the edge, with the penalty starting at
    `HALF_W - DUCK_CLEARANCE` — the validator's own envelope. One number now decides what a participant
    may build, what the duck is nudged away from, and where the run ends.
  - `wall_contacts` sensor deleted. It reported 20-46 N with the duck dead centre and 0 N inside the
    wall: the worst possible combination of answers. `obstacle_contacts` still excludes the walls, so a
    graze of the edge never lands in the crash rate.
* First iteration of the retrain (200 iters, 2,048 envs, event-shaped):
  `field_boundary: 0.0000` — first zero this project has ever produced, against 59% under the painted
  walls and 79% under the loose line — and `obstacle_collision` up to 0.48, meaning the duck now walks
  *into the course* instead of out of the lane. Iteration time 7.3 s (more contacts alive now).

## My own probes were driving a duck with dead actuators — and what that retracts
* `rollout-trace.py` on the *new* checkpoint: x pinned at -2.27 for 900 steps, action saturated
  (act_vx = -0.594), `|joint_vel|` ~0.02. On the *old* pre-change checkpoint: same freeze, act_vx
  -0.921, joints still still. A policy that commands max reverse and does not move is not a collapsed
  policy; it is an env that never got its actuators running.
* The difference is the entry point. `corridor-eval.sh` runs **`isaaclab play`**, and the play pipeline
  is what starts the simulation properly (the pxr import-order problem only bites `play --viz kit`;
  headless `play` is fine). Training works because `train_hydra` does the same thing. Every
  hand-rolled standalone script I wrote — `wall-collision-probe.py`, `prop-collision-control.py`,
  `rollout-trace.py`, `newton-model-dump.py` — builds `ManagerBasedRLEnv` directly and gets a duck that
  accepts commands and stands still.
* What that retracts: **the cone control.** "Placed inside a traffic cone the duck stays put with no
  collision reported" was measured with dead actuators and proves nothing about props. The wall
  conclusion stands on independent evidence from processes where the duck demonstrably walks: with the
  walls present in the scene and in `mj_model`, real rollouts ended 59% / 79% of episodes with
  `field_boundary`, and the same evals print 0.0000 the moment the boundary is a rule instead of
  geometry. What is *not* proven is why the wall geom produces no contact, and D12's claim that
  "nothing resolves contact" is broader than the evidence now supports. Corrected wording needed.
* Architectural lesson, worth more than the finding: on this image, instrument **inside the env** and
  run it through `play` (that is exactly why `arrival_monitor` works — it is a reward term, so it runs
  in whatever harness the caller uses). A standalone script is a second implementation of "how do you
  run this sim", and it silently disagrees with the first.
* Next: move the trace into the env as a `CORRIDOR_TRACE=1` term, re-run under `play`, and only then
  redo the cone/wall push test. Until that is done, the prop-solidity question stays open, and so does
  whether participants' props physically block anything.

## The axis "compensation" was a wall laid across the lane
* `mj_model` printed geom_size [0.06, 0.15, 2.56] for an authored (5.12, 0.12, 0.30) box. Read as a
  converter permutation, that looked like a bug to pre-compensate, so the authoring was pre-permuted.
  What it actually did was rotate the slab so it crossed the lane near the start line.
* The tell was not the crash rate, it was the coincidence: two unrelated checkpoints (model_2946 and
  model_199) both stopped at `best_x` = -2.15 and -2.17. Different policies do not converge on the
  same furthest point; a barrier does. Reverting the compensation (recipe v7, authored in lane order):
  crashed 84.6% -> 16.4%, and the duck escapes sideways again (lane_exit 79.5%) exactly as it does when
  the walls are visual.
* Consequence: the 200-iteration run in `2026-11-28_22-14-40` was trained against that slab, so it is
  not a usable policy, and the eval numbers logged from it describe the slab world. A clean retrain is
  running now (200 iters, 2,048 envs) and already reproduces the good signature: `field_boundary
  0.0000`, `obstacle_collision` 0.46, and 4.89 s/iter against the slab run's 7.3 — the slab was
  generating contacts of its own.
* Another harness gotcha, logged because it cost a cycle: prints from a reward term under `isaaclab play`
  appear **once** in the log, not every `print_every`. Step capture (CUDA graph) executes the term body at
  capture time; only a post-capture call reaches the log. So (a) an in-env trace cannot stream under
  `play`, and (b) the single `[corridor]` line an eval prints is the final cumulative state — it checks
  out (episodes x mean-length arithmetic closes: 8,960 steps x 4 envs / 73 episodes = 491 steps = 9.8 s,
  matching the reported 5.8 s median plus clock-capped tails) — but it is one sample, not a stream.

## Arrival timing was an artifact; the clock was never the constraint
* Upstream defines only two terminations (`obstacle_collision`, `field_boundary`) — there is **no arrival
  termination**, because the open-field task lets the duck walk on and reads the sticky `reached` flag
  later. In a 5 m lane that silently corrupted two numbers: "median arrival 45.0 s" was the episode clock,
  always, and a duck that reached B and kept walking tripped the |x| > 2.75 branch of `lane_exit`, so
  successes were being tallied as lane exits.
* Added `reached_finish` (time_out=False — a goal is a real terminal event, not a truncation), a true
  `finish_time` measured at the step B is first crossed, and per-episode sticky exit-branch counters.
  Scored on the fixed lane with the lane-slack checkpoint:
      arrived=12.3%  crashed=49.1%  lane_exit=31.6%  mean_speed=0.12 m/s
      finish_time: n=7 median=23.0s p95=30.6s        exits: sideways=18 past_end=0
      crash_forensics: n=29 median_gap=-0.06 m  no_contact=0 (0%)  median_|y|=0.08 m
* Therefore: **do not raise `destination_speed`.** The trigger for that decision (p95 arrival near the
  cap) was an artifact; true p95 is 30.6 s against a 45 s clock. SUPERSEDED BELOW: "what is left is
  steering" turned out to be wrong too — it is the observation. And the experiment I ran before noticing
  made it worse anyway — commanding up to 0.40 m/s *lowered* mean speed from 0.11 to 0.09, i.e. the policy
  does not track the cap. The clock has a third of its budget spare; what's left is steering.
* Crash forensics close the other open question: every crash had a prop surface-to-surface overlapping
  the duck (median -0.06 m) at the lane centre. `obstacle_collision` is not reporting phantoms, so the
  ~50% crash rate is genuine driving failure and the earlier idea of a spawn-time false positive is dead
  for scored runs.
* Two self-inflicted wounds logged so they don't get repeated: evals of ~50 episodes put ±5 points on an
  arrival rate, which is why the same checkpoint scored 6.7% then 15.9% minutes apart; and refactoring
  `lane_exit` into two predicate helpers produced `bitwise_or_cuda not implemented for Float` at the OR
  with nothing in the source explaining it, so the termination is back to the one expression that has
  always worked and the helpers serve the monitor only.


## The duck cannot see the props that kill it (this is the crash rate)
* Measured inside the env, convention-free, on the fixed lane with the lane-slack checkpoint:
      at_spawn_sensor: n=60  median_return=0.28 m  median_true_gap=0.90 m  returns_missing=20
                       rays_beyond_0.6m=157/1312
      sensor_prop_corr: r=+0.26 (n=5166 sampled steps)
      crash_forensics: median_gap=-0.07 m  no_contact=0 (0%)  median_|y|=0.07 m
  The launch-pocket rule guarantees the nearest prop is >= 0.8 m away at reset, and the measured
  median true gap of 0.90 m confirms the rule is doing its job. At that same moment the ToF's nearest
  valid return is 0.28 m. One third of spawns get no valid return at all, and 88% of all valid returns
  are inside 0.6 m. The observation is a small disc of floor around the duck's feet.
* So the ~45-50% crash rate is explained: `obstacle_collision` fires on real contact every time (0%
  false positives), and the policy's sensor does not report the thing it is contacting. Retraining
  longer cannot fix an observation that does not contain the obstacle, which is why the answer is not
  "more iterations".
* Geometry behind it: sensor at 0.13 m above the floor, `min_distance=0.12`, `max_distance=4.0`, mount
  offset `(0, 0, -0.083)` from the head body with an offset rotation of ~110 deg about +Y, and
  `mount_pitch_degrees=(-10, 10)` randomization. All four course props stand 0.46-0.89 m, so prop height
  is not the discriminator — the beam simply is not covering the lane ahead.
* Two mistakes of mine sat on top of this and are worth recording, because both were caught by evidence
  rather than by reading:
  - `getattr(tof.data, "quat_w", ...)` returned nothing, so the axis fell back to composing from
    `trunk_base` (the articulation has **no body named head** — it has `neck`, `neck_pitch_1`,
    `jaw_soft`), producing "eyes at 0.02 m pointing backwards". The attribute is `quat_w_world`.
  - Recomputed with that attribute the axis said backwards-and-up (`cos=-0.80, up=+0.63`) while the
    returns said the opposite (median 0.28 m, consistent with looking *down* at the floor). A camera
    frame convention I did not verify was the likeliest explanation, so the claim was dropped and
    replaced with the spawn measurement above, which needs no convention at all.
  - Also: naming a local variable `x` inside a reward term shadowed the lane-local `x` eight lines
    below, and the resulting tensor error named the *victim* line, not the culprit. Eight stats blocks
    share one function namespace in there.
* Consequences for the event, to be reflected in the runbook wording: do not promise "the duck learns to
  avoid your course". Promise arrival rate, and let the crash rate be the teaching moment — participants
  watch a duck discover their trash can by touching it, which is a truer and more interesting lesson
  about embodiment than a clean demo: observation bounds policy, and the fix is a sensor with a real
  information horizon, not more training.
* Next experiment, with a falsifiable hypothesis: point the ToF forward in a branch config (same lane,
  same validator, `CORRIDOR_MOUNT=forward`) and retrain 200 iterations. If the crash rate does not fall
  materially, the observation hypothesis is wrong and steering is back on the table. Note this would be
  a deliberate deviation from the real duck's hardware, so it ships as a labelled experiment, not as the
  station default.

## Reframe (D13) + the two knobs that were never reaching the pod
* `scripts/lib-corridor-env.sh` is now the only forwarder of `CORRIDOR_*` into the station; eval used a
  hand-picked list, training used a shorter one, and `make knob-check` / `corridor_forward_covers()` exist
  because a dropped knob is invisible: the run still prints plausible numbers and the difference you went
  looking for was simply never in the process. Voided by this: "raising `destination_speed` to 0.40 lowered
  mean speed 0.11→0.09" (both runs were baseline) and the first `CORRIDOR_MOUNT` comparison (identical
  numbers because both were baseline). Whether the duck tracks a faster command is untested again.
* ToF mount experiment, with a control: rotating the mount to face forward moves the sensor's information
  horizon from a floor disc to ~3 m — `rays_beyond_0.6m` 14/14 forward vs 1/75 backward, median return at
  spawn 3.23 m vs 0.38 m. Shipping mount is `(−0.94, 0, +0.34)` optical axis, 0.13 m off the floor. Write-up
  and reproduction command in `notes/TOF-MOUNT.md`. Retraining under `CORRIDOR_MOUNT=forward` in flight; if
  its crash rate does not move, the observation explanation is wrong and steering comes back.
* Forensics are now opt-in (`CORRIDOR_FORENSICS=1`, set by `corridor-eval.sh`, never in training). On
  because I left them ungated, a 2,048-env run measured **7.33 s/iter against ~4.9**, i.e. a 16-minute
  block became 25 minutes. Diagnostics that tax the thing participants are waiting for are not diagnostics.
* `crash_timing:` splits `instant` (first second, duck still at the start line — a reset-ordering transient:
  props land while the duck is still at its previous position) from `driven`. Early training showed
  `crashed=99.1%` at `median_finish_or_death=0.5s`; crash *forensics* alone could not tell these apart,
  because during that transient a prop genuinely is overlapping the duck. The earlier "0% false positives"
  claim stands only for scored evals, where median lifetime is 11–19 s.
* New participant-facing tooling: `scripts/course-score.py` (validator-backed difficulty preview + score
  card) and `scripts/course-score.sh` (preview → scored rollout → card, one CSV row), `make course-score`.
  Score is additive and explainable in one breath: 60% progress, 25% crashes, 10% lane exits, 5% arrivals.
  A bug found while building it: `validate()` returns `{"ok","problems"}`, so `ok, reason = validate(...)`
  unpacks the two *keys* — `ok` becomes the string `"ok"`, truthy — and an illegal course reports
  "passable: yes". Had it shipped, the preview would have green-lit launch-pocket violations that the
  simulator then refuses to load. The P5 preflight was checked and reads `verdict["ok"]` correctly.
* Runbook corrected rather than appended: §1 now says what the station can promise, §2 warns that
  `CORRIDOR_FORENSICS` in a training shell costs ~50% per iteration, §4 gained the crash line for
  facilitators, and the failure table's "the duck can't cover 5 m inside the clock" row is gone — that
  claim was debunked at 01:30 and had been sitting in the operator's hands for an hour.
* Dead code deleted rather than annotated: the `tof_axis` metric. Two versions produced confident opposite
  answers, and the convention-free spawn measurement replaced it.

## Props were being placed 1.4 m away from where the validator approved them
* `reset_corridor_field` wrote `default_root_state + course_pose`. The prop assets are authored at
  x = −1.4, y ∈ {−1.4, 0, +1.4}, so every placed prop carried that offset: a course pose of x = −0.70 put
  the prop at −2.10. Measured at reset, lane-local: duck at **−2.23 m**, nearest prop at **−2.10 m**, and
  `spawn_overlap: 14616/15018` resets with a prop inside the duck's envelope — the `obstacle` slot in
  13,010 of them. The launch pocket, which the validator enforces in the file, was being violated by the
  placement step that applied the file.
* Symptoms that this explains: `crashed=97.3%` with `median_finish_or_death=0.7s`; `best_x` pinned near the
  start; "reward climbs, arrivals never do"; and roughly every training run in the project's history,
  because the lane a policy trained on was not the lane the validator approved (props 1.4 m nearer the
  start and up to 1.4 m off laterally).
* Diagnosis chain, since the interesting part is that each step was only reachable after the previous
  instrument was proven wrong: `crash_timing` (added to test whether crashes were spawn artifacts) showed
  `instant=9250 driven=2779`; a 0.5 s grace on the collision term did **not** remove them, which ruled out
  stale contact history (a one-step artifact cannot survive 25 steps); `spawn_overlap` was added to name
  the slot, and its first version recorded *world* x across 2,048 envs spaced 14 m apart, so the median it
  printed meant nothing; lane-local coordinates then gave −2.10 against −2.23, and one static config print
  of `init_state.pos` confirmed the authored −1.4 without a GPU run at all.
* Fix: set position as `env_origin + pose` in the validator's frame, keeping only the authored height.
  Where an artist parked an asset is not part of the task definition.
* Post-fix, same 25 iterations, same fixed lane: `median_finish_or_death` 0.6 s → **4.4 s**,
  `best_x` −1.75 → **−0.28 m**, `mean_speed` 0.09 → **0.17 m/s**, episodes per log window 14,709 → 727,
  `crash_timing: instant=0 (0%) driven=418`, `spawn_overlap` absent, and the sensor finally agreeing with
  geometry: `median_return=0.84m` against `median_true_gap=0.79m`.
* Two runs are in flight to re-establish a real baseline: 200 iterations, 2,048 envs, fixed lane seed 7,
  forensics off, differing only in `CORRIDOR_MOUNT` (forward vs shipping). Everything scored before this
  is history, not baseline — including the three rows on `results.csv`.
* Unexplained and worth a follow-up: the same `+= default` path produced plausible placement during
  `play`-based eval (median true gap at spawn 0.90 m) while training showed the offset. The eval-side
  numbers may have been sampling a different code path, or the default buffer may be overwritten by the
  first reset in a long-lived env. Not load-bearing for the fix, but it is a hole in the story.

## Unused props were parked six deep on one point (contact spam, and a throughput myth)
* Attribution probes at 256 envs, same solver settings: props placed in the lane → 191,815 contacts
  (749/env); **every slot parked → 486,591 (1,900/env)**. Parking was a single coordinate for all six
  slots, so an "empty" lane stacked six rigid bodies inside each other and MJWarp generated contacts for
  every overlapping pair. That, not the walls, is where the `exceeded MJWarp limit` warnings this project
  has blamed on wall geometry for two days actually came from. Fixed by `park_y(slot_index)`: 1.6 m lateral
  separation, wider than the biggest footprint, well inside the 14 m env spacing.
* `nconmax=1024` is a trap, measured: at 1,024 envs it cost **25.60 s/iter** (against 10.70 at 2,048 envs
  with `nconmax=400`) and 63 GiB at 2,048 envs with a 99 s/iter collapse. MJWarp pays for the buffer, not
  the contacts, so a dropped-contact run is fixed by generating fewer contacts. Reverted to 400 with the
  pile gone: **zero warnings at 2,048 envs, 31.0 GiB**.
* The consequence for the agenda is unpleasant and true: with real collisions, a 2,048-env corridor run is
  **10.70 s/iter**, so the block is `100 iterations ≈ 17.8 min`, not `200 ≈ 16.6 min`. Every timing number
  in the runbook predating today was measured on a lane whose props were somewhere else, and §2 has been
  rewritten with the measured table rather than annotated.
* What is in flight while this is written: two 100-iteration cells, 2,048 envs, seed 7, forensics off,
  differing only in `CORRIDOR_MOUNT` (forward vs shipping) — the first comparison since the fixes that will
  produce a number worth putting on the results sheet.
* One clarification about the launch pocket, measured rather than derived: the duck's root sits at lane-local
  **x = −2.23 m** at reset, not at the nominal `START = (−2.5, 0)` the validator reasons about. With the
  measured envelope (0.128 m long) the nose is therefore around −2.17 m, so a prop legalised at the pocket
  limit of −1.70 is really about **0.47 m** ahead of the nose, not 0.80 m. That is still wider than the
  0.30 m the duck needs to squeeze past something, and `crash_timing` reports `instant=0` since the
  placement fix, so this is not currently biting — but the rule's name overstates what it guarantees, and if
  a course ever starts producing start-line collisions the first thing to change is `LAUNCH_POCKET`, which
  should be measured from the nose (−2.17) rather than from a nominal point 0.27 m behind the duck.

## What 600 honest iterations buy: a duck that has decided not to move
* First training run since the placement fix that is worth quoting: **600 iterations, 2,048 envs, 8.90
  s/iter, 89.7 min, zero dropped contacts**, trained on the random pool (never the scoring lane), scored on
  the seed-7 reference lane: **arrived 0.0%, crashed 50.0%, lane_exit 0.0%, mean_speed 0.05 m/s,
  median_x −0.64 m, best_x 1.49 m**.
* Read that together with the sensor measurement and it is not a training failure, it is a *coherent* one.
  On the shipping mount the head ToF reports a disc of floor (nearest valid return ~0.3 m against a true
  nearest-prop gap ~0.9 m). A policy with no usable observation of the hazard cannot buy avoidance by
  moving, and moving is what kills it, so the reward-maximising thing it can learn is to stand still. The
  cold 100-iteration cells (mean_speed 0.01–0.03) were an early picture of the same optimum, not an
  undertrained walker.
* Consequence for the event, and it is the one decision that matters: either the station's demo policy stays
  hardware-faithful and the activity is *about* the fact that half the runs die on a prop the duck could not
  see, or the ToF is mounted forward (`CORRIDOR_MOUNT=forward`) and avoidance becomes learnable at the price
  of no longer describing the real duck's head. The forward 600-iteration cell finishes ~07:20; the two
  numbers side by side are the argument, whichever way they fall.
* Frozen as the house policy so the ledger has a first row:
  `/data/lab/policies/house/20261129T055353Z_model_599.pt` (`make house`).

## Three reference policies, one course, two scores
* The reward weights are now movable (`CORRIDOR_REW_PROGRESS/ARRIVAL/RISK/RATE/FAIL/WALL`, printed once per
  run as `rewards: progress=… arrival=…` because a reward shape that isn't logged can't be compared). The
  bold cell — forward mount, progress 12, arrival 80, risk −2, fail −10, 300 iterations — is the first run
  today with a nonzero arrival rate: **arrived 4.3%, crashed 66.0%, mean_speed 0.08 m/s, best_x +2.40 m**.
  Boldness buys progress and buys crashes, in that order; it does not buy finishing.
* A 120 s clock scored **arrived 0.0%** on the forward 600-iteration policy. So the story is not "the clock is
  too short"; at 0.05–0.08 m/s the duck covers 58–63% of the lane and stops or dies there. The runbook's
  failure table now says that instead of the clock story, and says `mean_speed` must be quoted with any claim
  about why nothing arrived.
* Same course, two frozen graders, two honest scores: **28/100** under the faithful cautious policy (reached
  63%, crashed 2.5%) and **37/100** under the bold forward-mount one (reached 58%, crashed 25%). The grader's
  personality dominates the number, which is the whole argument for exactly one frozen policy grading the
  board — and the reason `course-score.sh` now refuses to score a policy behind a ToF mount it did not train
  behind, reading the mount from the house ledger instead of the operator's shell.
* A course can have comfortable routing margin and still be refused: the illegal demo fixture reports
  bottleneck 0.39 m / margin +0.09 m — *better* than the legal fixture's 0.38/+0.08 — and is rejected because
  a cardboard box pokes through the lane wall. Routing margin and wall-poking are independent failure modes,
  so participants must be shown the validator's sentence, never just a margin number.

## The participant editor, exercised for the first time: it boots now, and it still has no UI
`scripts/gui-course.py --autotest` (via `AUTOTEST=1 ./scripts/gui-course.sh`) drives the panel's own buttons
without a human at the workstation. It got the corridor stage up (`STAGE_READY props per slot=4 slots=6`) for
the first time ever, after four fixes found by that one command:

1. **`save()` sub-scripted `validate()`, which returned None** — the participant presses Save at the end of
   their 12 minutes and the panel dies with `TypeError: 'NoneType' object is not subscriptable`. Found by
   reading, before any run.
2. **The editor cfg was built by subclassing `MicroDuckCorridorEnvCfg`, which is not self-sufficient.** The
   task registration injects the articulation and several observation terms; a bare subclass carries isaaclab's
   MISSING sentinel (`_Preset`) in `scene.robot` and `observations.joint_pos`, and dies as
   `_Preset object has no attribute 'prim_path'` / `term 'joint_pos' is not of type ObservationTermCfg`. Both
   look like a broken task registration and are the opposite. Fixed by taking `parse_env_cfg(...)` — the same
   path `isaaclab play` and gui-play.py use — and mutating it (`apply_editor_mods`).
3. **`UsdGeom.Xformable.GetOps()` does not exist in Kit's USD 25.11**; `GetOrderedXformOps()` does. Same family
   as `Prim.GetVisibility`/`TraverseAllPrims` being absent: Kit's pxr is not the venv's pxr, so API guesses have
   to be checked inside Kit, not against documentation.
4. **Writing the rotate op raises a `UsdStage` `SetValueException` on every prop** (`yaw write refused`, 12
   prims). That used to be fatal during construction; it is now reported and skipped, because a participant who
   never rotates anything should not lose the session to a field that is 12% of the file. Yaw authoring is
   therefore **not available** on this build, and the line to fix is `_put`'s `ops[1].Set(...)`.

Still broken, and it is the reason the editor is not event-ready: **`omni.ui._ui.Window` does not support the
context manager protocol in this build**, so `_build_ui` cannot construct the panel and no buttons exist to
click. Everything *below* the UI works: stage, prop variants, position writes, the validator call, the writer.

What this changes for the event: authoring through the native viewport is **not ready**, and the fallback that
is already proven end to end is the file path — a course JSON, validated by `corridor.validate` (which gives
participants the sentence, not just a verdict), loaded with `CORRIDOR_COURSE_FILE`, and scored by
`course-score.sh`. That chain ran three times today against real checkpoints (`demo-legal` scored 28 and
37/100 under the two graders). So the agenda survives; the drag-and-drop promise does not.

## The editor is fixed except for the one thing a screenshot can prove
`AUTOTEST=1 ./scripts/gui-course.sh` now runs the whole panel contract green: every prop variant exists in
the stage (18/18), moves read back **exactly** (`readback_error_m` 0.0 on both probed slots), yaw writes, the
flat template validates, a slot can be emptied, `--open` loads, and Save writes a course the **simulator
then runs and scores** (`editor-authored` reached 96% of the lane, crashed 99%, 32/100). Seven defects had to
die to get there — Save sub-scripting `None`, the cfg built outside the task registration, `GetOps`, the
rotate-op type, `ComputeLocalTransformation`, `{"prop": null}` round-tripping as a prop named `None`, and the
`obstacle` slot's prim actually being called `Obstacle` (that one silently discarded every move a
participant made on that slot, and only showed up as a 0.7 m "readback error").

What is **not** fixed: the panel never appears on screen. A minimal `ui.Window` with `build_fn`,
`visible=True` and `focus()` reports itself visible, an X window exists under the app title, and frames
captured 20 s apart across `visible`/`auto_resize`/dock attempts show only the viewport — and one frame shows
the app window unmapped entirely. `dock_in_window`/`deferred_dock_in` want a host window id this build
doesn't expose and `omni.kit.window.content_manager` isn't installed, so there is no way to dock it into the
main window from here. Tried with the default `--viz kit` launch and with
`--experience /workspace/isaaclab/apps/isaaclab.python.kit` (full UI); neither shows widgets. Evidence:
`logs/gui-course-proof/` plus `scripts/uiprobe3.py`, which is the 60-line window test, and
`scripts/gui-course-proof.sh`, which is the capture harness that made "it constructed fine" falsifiable.

So: the authoring *logic* is done and tested; the authoring *surface* is unresolved, and the JSON path stays
the event's authoring route. The honest framing for the day is that participants write a course and the
station refuses it with a reason, which is the same rule the sim enforces — the drag-and-drop version is a
Kit UI integration problem, not a corridor problem.

## Four human probes later: floating omni.ui windows cannot be painted in this image
The observer's reports, in order: `build_fn` windows mapped as grey boxes with a title bar and no content; a
second window with no content stayed invisible until a widget was attached to it (so widgets auto-parent to
the newest window, and an empty window never maps); five windows, five attachment patterns, and only
`ui.VStack()` + `add_child` even mapped — still blank; then a dock-preference window blank too, while
Isaac Sim's own menus, tool strip and content browser — which are omni.ui — rendered text normally.

Conclusion, and it is the kind that changes the design rather than the code: **omni.ui content only paints on
surfaces Kit owns** — the main window's menus, toolbar and popup dialogs. A `ui.Window` in this build gets a
window-manager frame whose client area is never composited. That is not fixable from the editor, so the
editor's shape has to change: menu commands and dialogs for verbs and verdicts, the viewport and translate
gizmo for placement. The placement machinery is already measured good (readback exact, prim leaves correct,
validator gating), so this is a restructuring of the panel, not a rewrite of the editor.

Why every earlier guess looked plausible: `Window.__init__` is
`Window(title, dockPreference=DockPreference.DISABLED, **kwargs)` with a fixed kwarg list (`visible`, `width`,
`auto_resize`, `raster_policy`, …) and **no** `build_fn`, and pybind11 accepts names it then ignores — so
`build_fn=` "worked" and drew nothing. `omni.kit.menu.utils.add_menu_items(menu, name, menu_index, ...)` wants
`MenuItemDescription(name=…, sub_menu=…, onclick_fn=…)`; a dict is refused with
"menu X is not a MenuItemDescription". `MessageDialog`'s first positional is **`width`**, so
`MessageDialog("title", "text")` sets the width to a string, the constructor dies before `_widget` exists, and
a half-built dialog sits there with a dead OK button — which is precisely what the observer saw. All three
signatures came from the shipped Python under `/isaac-sim/extscache/...`, which is readable; the mistake all
along was coding against the venv's `_ui.pyi` stub and the internet's older examples instead of the source
next to the runtime. `scripts/uiprobe11.py` is the rebuilt interaction: menu + dialogs, no floating window.

## The editor is menu-hosted now, and it works (`a8196a7..`, autotest green)
`scripts/uiprobe11.py` established the interaction with a human observer: dialog appears, OK dismisses it,
menu verbs reach their handlers, and a pocket-poking course comes back refused with the validator's sentence.
`scripts/gui-course.py` is rebuilt on that: `MicroDuck Gym` in the main window's menu bar, six slot submenus
(four props plus `empty`), Validate / Summary / Save, verdicts in dialogs, placement still by dragging with
the translate gizmo. Autotest: `menu_host=installed`, `variant_prims missing=0/18`,
`readback_error_m={'obstacle': (0.0, 0.0), 'crate': (0.0, 0.0)}`, `saved version=2 props=3
reload_validates=True`.

Two more API facts, both from the shipped Python under `/isaac-sim/extscache/` rather than a stub: a menu is
`MenuItemDescription(name=…, sub_menu=[…], onclick_fn=…)` handed to `add_menu_items(menu, name, menu_index)`,
and `MessageDialog` neither shows itself (`show()`) nor survives being unreferenced (`PopupDialog.__del__`
destroys it) — so a dialog the participant is reading has to be held by the editor, or it disappears mid-
sentence. `scripts/gui-course-proof.sh` stopped checking for a window title, which would now fail a working
editor, and asserts the menu host, six slots, non-baseline pixels, and — under `AUTOTEST=1` — the verbs.

D5 is back on the table as written: native-viewport authoring, with the caveat that participants must be told
to look at the menu bar. What is still unevaluated is whether the *lane* is legible enough on the station
display for layout work — that is an eyes-on question, not an API one.

## Participant feedback, and the one fix that turned out to be an observation change
Four complaints from a first-time user of the editor, all acted on: the default view was perspective and too
close to see the course (`_overhead_view`, `/OmniverseKit_Persp` at z=6.2, identity rotation is already
top-down; menu verb *View: overhead, whole lane*, retried until the viewport has a camera); a drag took the
office drawers' wheels off (clicking selects a sub-mesh — `_select` now puts the gizmo on the asset root after
every placement, with *Re-select last prop for the gizmo* for when a click grabs a part); "objects outside the
course" were the 21 unused variants the spawner parks beside the lane (`_hide_unused` + `MakeInvisible`; they
cannot be deleted without changing the observation width and breaking checkpoint loading); and the walls hid
the lane.

The wall was not cosmetic, and that is the finding worth keeping. Lowering it felt like a sightline change: the
wall resolves no contact against the duck at any height, so no height contains anything. But `head_tof`'s
`mesh_prim_paths` covers every name in `OBSTACLE_CELLS`, **including `wall_left` and `wall_right`** — the wall
is a ray target, so its height is in the policy's observation, right where the lane edge is decided. The frozen
house policies were trained behind 0.30 m walls, so 0.30 stays the default for training and scoring
(`CORRIDOR_WALL_H` is the knob), and the editor deliberately runs 0.18 because 0.30 is taller than the duck's
measured 0.246 m envelope. Authoring may deviate because no policy runs there; a grader may not. Wanting the
short wall in training is a re-freeze, not a relabel.

Also found while testing this: `scripts/gui-course.sh` returned 0 while python was raising, because the remote
`bash -lc` string ended in `echo exit=$?` — the wrapper's exit code was the echo's. The autotest had been
failing inside a wrapper that reported success. It now propagates the editor's status, which is how the
visibility failure above actually got caught the second time.

## Second participant pass: the camera fix had not fixed anything, and `Prim.Traverse` was why
Four more reports from the same person, and two of them were fixes that only looked applied.

**The camera.** `overhead view on /OmniverseKit_Persp at z=6.2` printed while the view stayed exactly as Kit
left it: the viewport owns its camera state and pushes *it* to USD, so a raw `xformOp:translate` write is
overwritten next frame. `ViewportCameraState` (`omni.kit.viewport.utility.camera_state`) writes through
`omni.kit.commands`, which is the channel the viewport listens on; `set_position_world` + `set_target_world`
+ `frame_viewport_prims` on the two walls now lands at `pos=(0.0, -1.75, 7.82) target=(0.0, 0.0, 0.09)`,
verified by reading the state back *after* 30 `app.update()` calls rather than trusting the call that set it.
Two API traps in the same block: `position_world`/`target_world` are properties, and calling one raised
`TypeError: 'Vec3d' object is not callable` *inside the try*, which fell back to the raw-op path and printed a
success line -- an except-and-continue that converted a typo into a silent no-op.

**"The drawers came apart" again.** `Prim.Traverse` does not exist in Kit's pxr, and the first sub-part fix
called it inside a `try/except`, so it walked nothing, found no parts, and did nothing -- while the autotest
reported `subpart_drag=UNTESTED` instead of failing. `GetChildren` recursion (`walk_prims`) finds the real
structure: 375 descendants, 28 with translate ops, `Placement/Asset/Geometry/...`. Absorbing the dragged
part's delta into the root and restoring the part now measures `root_moved_by=(0.13, 0.07)` against an asked
for `(+0.13, +0.07)`, and it runs on a timer so a prop never stays in pieces. The other half of the bug was
staleness: a snapshot records paths under a *variant*, so after any prop swap the comparison was against the
prop that used to be in that slot -- hence the self-check that re-snapshots when the recorded root is not the
current one.

**Props floating, and the duck mid-lane.** The editor wrote `z=0.02` for every prop while the simulator leaves
z alone at 0.0 -- two centimetres of authoring-only float, and exactly the kind of small disagreement with the
run that used to be a 1.4 m disaster. Now `z=0.0` and measured per asset: `floor_gap_m={'obstacle': 0.0,
'crate': 0.0, 'low_block': 0.0}`, composed from mesh points because `Prim.GetWorldExtent` is absent,
`Imageable.ComputeWorldBound` raised a pxr ErrorException, and `BBoxCache(time, paths)` raised TypeError. The
duck was sitting at the env origin, which for a lane centred on the origin is the middle of the course, because
the editor never called `env.reset()`; it does now, so the duck is where the run puts it (`-2.18` to `-2.27`
against a nominal A of `-2.50`), and the menu says plainly that the duck is not a prop and cannot be dragged.

Standing rule from this stretch: for any claim about what the participant can *see*, print the value that
describes the screen (camera position, mesh extent, visibility token), not the fact that a setter returned.

## Post-reboot preflight (node came back ~20:00; the station pod is 2 min old)
The cluster restarted while nobody was looking — every system pod shows a restart ~2 min in, the old
`station-bbf8f56f5-wmmkd` is left as an `Unknown` record on `ubuntu-24-04`, and a replacement is up. A
reboot is exactly the event the vGPU gate exists for, so the preflight was run rather than assumed:

* `./scripts/p5-dryrun.sh`: **PASS=12 FAIL=0 NOTE=1**, repo `c252b0d`, 1 replica ready. Task code matches
  the repo, corridor selftest 9/9 at 2.81 ms/validate, the participant preview refuses the launch-pocket
  course with the validator's own sentence, GPU visible as `RTX Pro 6000 Blackwell DC-96Q`, knobs forward,
  the newest run computed every collision, house policy ledgered (`20261129T085034Z_model_299.pt`,
  mount=forward, 3 rows), 1.6 T free. The one note is the standing one: no NetworkPolicy, so the no-egress
  posture is unproven until the event build applies one and `offline-check.sh` re-runs.
* `./scripts/check-mempool.sh`: **GO** on the re-provisioned slice — torch 2.11.0+cu130, memory pools
  present, and warp allocates inside graph capture, which is the check that gated P1 and P3.
* TensorBoard answers, and here the check nearly produced a false alarm: `GET /` returns **404 with 9
  bytes**, because the deployment runs `--path_prefix=/tensorboard`. `/tensorboard/` is 200 with 205 KB of
  UI, `/tensorboard/data/runs` lists the runs, and the scalar tags include today's
  `microduck_obstacle_avoidance_tof_flat_backlash/2026-11-29_05-53-08`. `services-check.sh` already probes
  the prefixed URL, but `make tb` forwarded a port and said nothing, so an operator opening the forwarded
  root reads "TensorBoard is down". `make tb` now prints the URL that works, and the runbook's training-day
  step 6 carries the station URL (`http://192.0.2.10:30093/tensorboard/`, re-derive with `make svc-check`
  because a reinstall moves the nodePort).

Three holes with teeth, all of them between an operator's keyboard and the policy that grades the board:

1. **The card's `HOUSE=` path has never existed.** It read `HOUSE=/data/lab/policies/house/model_599.pt`,
   but frozen policies are timestamped, and the directory holds four of them
   (`20261129T054749Z_model_599.pt`, `20261129T055353Z_model_599.pt`, `20261129T085033Z_model_599.pt`,
   `20261129T085034Z_model_299.pt`) plus `CURRENT`, `house.csv`, `exported/` and one `_agent.yaml` sidecar
   each — two of those checkpoints are also named `model_599.pt`, so the card's path was not even
   unambiguous. The consequence was a 17-minute block ending in a load error, in front of a participant.
   The card now says
   `HOUSE=$(./scripts/house-current.sh)`, verified to emit exactly one line naming a file that exists in
   the pod.
2. **Nothing checked the warm-start path before the run.** `train-warm.sh` accepted any non-empty `$CKPT`
   as `explicit $CKPT` and handed it to rsl_rl, so the bad path above would have failed at checkpoint-load
   time, after startup. It now stats the two hand-written branches (`$CKPT`, `$PRETRAINED_CKPT`) and exits;
   measured `0.36 s` to refusal with the bogus path, and the real CURRENT path still prints
   `warm start : ... [explicit $CKPT]`. The walker-cache and newest-run branches came off the filesystem a
   moment earlier, so they are not stat'd.
3. **The ledger could be bypassed by a checkpoint that lost its row — found because the bypass was already
   sitting on the disk.** `course-score.sh` reads the ToF mount out of `house.csv` and refuses a score when
   the operator's `CORRIDOR_MOUNT` disagrees with it, but the lookup was only checked in its *non-empty*
   branch: an empty lookup (no row, or no ledger at all) fell straight through to the station default, which
   is the silent-wrong-sensor grading the ledger was written to stop. And an empty lookup was reachable:
   `/data/lab/policies/house/` holds four checkpoints, the ledger has three rows, and
   `20261129T054749Z_model_599.pt` is the orphan. The timestamps say where it came from: `freeze-house.sh`
   landed 04:19 with the nested-`bash -lc` bug that copied the checkpoint while the ledger append silently
   never ran, it was fixed at 05:54, and the orphan's mtime is 05:47:49 — squarely inside that window, and
   it is the only checkpoint without a row. (Its `_agent.yaml` reads 19:41 because `freeze-house`/
   `gui-play` backfilled sidecars by hash last night; that is not its age.) Any of the four paths is one
   tab-completion away on grading day. `course-score.sh` now refuses a checkpoint that lives in the house
   directory without a ledger row, before the rollout: measured refusal in stage 2 with no GPU touched, and
   the two ledgered paths still resolve — `20261129T085034Z_model_299.pt -> forward`,
   `20261129T085033Z_model_599.pt -> shipping`. The orphan itself is left on disk as evidence rather than
   deleted; it is 600 iterations on the random pool like the two that are listed, but its mount is unknown
   and both mounts are already covered, so it is a candidate for deletion, not for a back-filled row that
   would be a guess.

Still not run, on purpose: `make svc-check` (it scales the station down and up to prove GPU handback —
safe right now since nothing is training, but it deletes any run in flight, so it is a decision, not a
preflight step) and `offline-check.sh` (needs the NetworkPolicy applied, i.e. the event build). The viewer
framing question from the last session is also still open: the camera auto-fits `env_0` and sits at x=+7
rather than on the lane centre.

## Pruned the void-era run history (option b: no backup first, deliberately)
1.5 GB of checkpoints against 1.6 T free is not a space problem, and saying so was the honest answer.
The reason to prune is that stale checkpoints are *reachable* — `train-warm.sh`'s `ls -1t` newest-run
branch and `corridor-eval.sh auto` will happily warm-start or grade from a policy the validator never
approved — so the prune cut on the same 02:55 lane-fix line the MEMO voids everything above.

Rule applied: delete a run dir if it holds no `model_*.pt` at all (5 failed launches) or if its newest
checkpoint predates the fix. Chosen and applied in one pass, kept out of the repo on purpose — a
timestamp-driven auto-deleter pointed at the directory behind a leaderboard is the wrong kind of
convenience, so what is recorded here is the rule, and the manifest is on the PVC.

* **Freed:** 1,090 MB across 41 run dirs (1,065 MB of checkpoints, 14 MB of TensorBoard events); history
  1.5 G → **401 M**, run dirs 51 → **10**, all post-fix.
* **Manifest written before the deletion:** `/data/lab/pruned-checkpoints-20261129T201457Z.txt` (43 KB) —
  every deleted path with size, mtime and sha256, so a pruned row is still identifiable even though it can
  no longer be re-run.
* **What it cost:** three `results.csv` rows stop being re-runnable — `rule-walls`, `needle-lanes`,
  `lane-slack`, all 2026-11-28 and all void by the same lane finding. `TOF-MOUNT.md`'s measurement table
  was taken on `2026-11-28_23-31-41/model_199.pt`, one of them, which that document already flags as
  measured on a lane the validator never approved. The CSV itself was not touched: 11 lines, 17 columns,
  same as before.
* **What survived, checked:** all three ledgered house policies plus sidecars and `CURRENT`; the five
  post-fix dirs the valid rows and house parents name; and the newest-checkpoint fallback now resolves to
  `2026-11-29_07-41-37/model_299.pt`, i.e. the house parent, not yesterday's physics. TensorBoard went
  47 runs → 10, which makes the curve wall the valid era only — better for the demo, not just smaller.
  `p5-dryrun.sh` after the prune: PASS=12 FAIL=0 NOTE=1, unchanged.

**One retraction from the entry above.** I said labelling the orphan `20261129T054749Z_model_599.pt`'s
mount "would be a guess". It isn't: its source run, `2026-11-29_04-18-08`, is post-fix and survived, so the
mount is recoverable from that run's params and event files rather than reconstructed by inference. That
makes ledger-it-properly or delete-it a real choice instead of a coin flip.

Still open, and it is the one that matters more than the prune: the last backup is Nov 27 14:31, so the
401 MB that survived is covered by the fixed `backup.sh` only once `make backup` actually runs.

## First real walk-through of the participant fine-tune block — it found a sensor bug and a wrong number
Ran the block end to end the way an operator would: `CORRIDOR_COURSE_FILE=/data/lab/courses/participant-demo.json
CKPT=$(./scripts/house-current.sh) ./scripts/corridor-train.sh station-gui 100`, then scored before and after
on the same lane. Three findings, one of them bad.

**The fine-tune would have moved the duck's eyes mid-run.** `CURRENT` is a **forward**-mount policy
(`house.csv` column 4) and the task's default is `mount = os.environ.get("CORRIDOR_MOUNT", "shipping")`,
while the training command on the card set no mount at all. So 17 minutes of gradient would have been spent
teaching an observation the policy never had — the exact failure `course-score.sh` already refuses at
grading time, and the stakes are in the playbook's own row: same lane, same 600 iterations, shipping 50.0%
crashes vs forward 15.4% and best_x 1.49 → 2.37 m. `corridor-train.sh` now reads the mount from the ledger
the same way scoring does, exports it, refuses a contradicting `CORRIDOR_MOUNT` in the operator's shell, and
refuses a house-directory checkpoint with no ledger row; a run-dir checkpoint (a participant's own) prints
`no ledger row` and takes the default, which is deliberate — refusing those would block the thing
participants actually do. Five branches tested by exec'ing a prefix of the script, no training launched:
derive, contradict, unledgered-house-path, run-dir-path, and `CKPT=none` saying nothing. Live proof in the
real run: `sensor mount: forward (from the house ledger…)`, `[corridor] ToF mount override 'forward':
theta=-80 deg`, and `/proc/<pid>/environ` on three training pids showing `CORRIDOR_MOUNT=forward` and
`CORRIDOR_COURSE_FILE=/data/lab/courses/participant-demo.json`.

**A number that looks like a dropped prop isn't.** Course mode printed
`[corridor] course meshes applied: 2 of 6 slots swapped` for a course with **3** props. The counter skips a
slot whose chosen prop already equals that slot's default (`SLOT_ASSET_FOOTPRINT`: obstacle→traffic_cone,
crate→cardboard_box, cylinder→bedside_table), and the demo course asks for `crate: cardboard_box` — already
there. 3 props placed, 2 mesh swaps, correct. Say the arithmetic out loud next time; the line reads like
"one prop went missing" and this repo has already had a real props-not-where-they-were-approved incident.

**The timing in §2 is pool mode, and the fine-tune is not pool mode.** The run took `rc=0`, 297 s of
training for 100 iterations at 2,048 envs, **2.97 s/iter** steady state, 56 s start-up, 31.0 GiB, and
`no dropped Newton contacts` — the same scene class the 10.70 s/iter row is quoting. Course mode pins one
authored lane for every env instead of re-rolling a validated course per env per reset; why that is 3.3×
cheaper I have not established, and the number stands either way. Practical consequence, written into §2 and
the agenda row: the 15–18 minute block contains ~300 iterations of fine-tuning, not 100.

**And the result itself is the bad one.** Same course file (sha256 `010588f7…` in all three copies —
`course-score.sh` stamps its own copy per row), same mount, seed 7, 8 envs, 180 s, forensics on:

| policy | arrived | crashed | furthest x | course score |
|---|---|---|---|---|
| house `20261129T085034Z_model_299.pt` | 0.0% | 25.5% | +0.10 m (52% of lane) | 40 |
| fine-tuned `model_398.pt` (100 iters, their lane) | 0.0% | 0.0% | −0.33 m (43%) | 39 |

Arrival did not move; the duck stopped crashing by stopping, `median_finish_or_death` 45.0 s both times, and
`mean_speed` sat at 0.05-0.06 m/s. That is the "a duck that has decided not to move" finding from the
600-iteration study showing up at 100 iterations on a single lane, and it means the agenda's premise —
"fine-tune on top of the house policy and hopefully improve completion" — is currently untested rather than
merely optimistic. Raising the iteration count is the obvious lever (the budget now demonstrably allows it)
and the reward shape is the second: this policy is on the bold-reward setting (progress=5.0 arrival=30.0
risk=-4.0 rate=-5.0 fail=-30.0 wall=-2.0 as printed), and the `-rate` term punishes exactly the slow
shuffling that a cautious 100-iteration update converges to. Test the lever off-stage before it goes in the
agenda; do not discover it in front of a queue.

**Also inferred from mtimes, not tested:** the `demo-legal` row (08:49:56Z) names a *run-dir* checkpoint, and
`house.csv` has mtime 08:50:34 — 38 seconds later. So that score read no ledger row and graded a
forward-trained policy behind the shipping sensor. Its `best_x 0.39` is a mount-mismatched number, which is
what you would expect from a forward duck running blind; run-dir paths can still bypass the ledger today
(the print says so), and that is the remaining hole in this rule.

## The two levers tested, and neither one buys an arrival
Ran the two 300-iteration fine-tunes back to back off `CURRENT`, same lane
(`participant-demo.json`, sha256 `010588f7…`), same forward mount on every train *and* every score, seed 7,
8 envs, 180 s. `rc=0` both, 2.63 s/iter, 31 GiB, no dropped contacts, 823 s wall each including start-up.
B's applied weights are printed in its own log (`progress=12.0 arrival=80.0 risk=-2.0 rate=-5.0 fail=-10.0
wall=-2.0`), which is the only reason the comparison is trustworthy.

| policy | arrived | crashed | furthest x | course score |
|---|---|---|---|---|
| house `model_299.pt` (baseline) | 0.0% | 25.5% | +0.10 m (52%) | 40 |
| 100 iters, current weights | 0.0% | 0.0% | −0.33 m (43%) | 39 |
| A: 300 iters, current weights | 0.0% | 0.0% | −0.38 m (42%) | 40 |
| B: 300 iters, bold weights | 0.0% | 2.4% | −0.13 m (47%) | 37 |

Three things come out of this and none of them is what the agenda assumes.

1. **Neither lever moved completion.** Arrivals: zero, four configs. Triples the iterations on the same
   weights and the duck goes *backwards* (−0.33 → −0.38 m) while staying at 0% crashes; bolder weights buy
   progress relative to A (+0.25 m) and bring the crashing back (2.4%), still short of the unmodified house
   policy. The ordering *within* training agrees: median_x A −1.35 m vs B −0.58 m, so the reward shape is
   doing something real — it just isn't enough, on this lane.
2. **The metric cannot see the thing it is meant to measure.** A scored rollout at 8 envs × 180 s is ≈50
   episodes; the training runs produced 1 arrival in 6,836 (A) and 1 in 7,135 (B) episodes with `best_x
   2.40 m` and a 22.8 s arrival time for B — arrival is reachable at roughly 1 in 7,000, so at 50 episodes
   the expected count is 0.007 and `arrived=0.0%` is the *arithmetic*, not a verdict on the course or the
   duck. `furthest x` resolved a difference on the same rollouts where `arrived` could not. Either the demo
   metric becomes progress (`furthest x` / % of lane), or scoring needs ~32+ envs to stand any chance of
   seeing a sub-1% rate — and a card that reports 0.0% for every course a participant designs is a card that
   tells them their work did nothing.
3. **Hypothesis worth testing before the event, not on stage:** the house policy does better on this lane
   *before* any fine-tuning because the lane is punishing in exactly the way the reward punishes — tightest
   gap 0.38 m, +0.08 m margin over duck+stride, the preview literally says "tight — good course, expect
   crashes". A cautious gradient update on a lane where every advance risks `risk` and `fail` converges on
   not advancing, which is what A is. On the seed-7 reference lane the same `model_299` policy scores
   arrived 4.3% / `best_x 2.40`, so the policy can arrive; the fine-tune is being asked to improve on a
   course that makes forward motion locally irrational. The cheap test is the one I did not have time for:
   fine-tune on a *passable-with-margin* course and score there, versus on the tight one.

Also: `model_400.pt` and `model_500.pt` survive in both fine-tune dirs, so the trajectory question — does
the fine-tune peak early and then decay into freezing — is answerable with two 6-minute scores and no
training. That is the next experiment if someone wants the mechanism rather than the headline.

## The shaped fine-tune works: 61% -> 98% of the lane, and the first arrival on a participant course
Implemented as knobs (`CORRIDOR_REW_NEWGROUND`, `CORRIDOR_REW_WAYPOINT`, `CORRIDOR_REW_LIFE`,
`CORRIDOR_COURSE_MIX`, `CORRIDOR_PPO_ENTROPY/LR/KL`), all defaulting to today's behaviour, then ran
300 iterations on `participant-demo.json` off `CURRENT`: `new_ground=40/m` (and `progress` silenced rather
than doubled), `waypoint=25` at 25/50/75%, `life=-0.02/step`, `arrival=100 fail=-10 risk=-2`,
`course_mix=0.25`, `entropy=0.01 lr=1e-4 desired_kl=0.02`. Smoke first: 256 envs × 2 iters, `rc=0`, with
the three shapes and `applied entropy=0.01 lr=0.0001 desired_kl=0.02` read back off a built config, not
echoed from the shell. Two import-time traps found by that smoke run rather than by reading: `algorithm` is
not a class attribute on a `@configclass` (upstream itself reaches for `MicroDuckPPORunnerCfg().algorithm`),
and a print of *requested* values would have hidden exactly that.

What PPO did under the new shape, quartile means over the 300 iterations:

| | arrival term | arrived (termination) | time_out | collision | policy std |
|---|---|---|---|---|---|
| before: 300 iters, old shape | 0.0000 all the way | ~0 | 32% → 99% | 15% → 0.05% | 0.30 → 0.22 |
| now: shaped + mixed + exploring | 0.004 → 0.28 | 0.65% → **19.8%** | 25% → 20% | 26% → 60% | 0.41 → 0.50 |

Scored on the authored lane, 32 envs × 180 s, seed 7, forward mount on both sides, `course_mix` unset so
every scoring env runs the participant's lane:

| policy | arrived | furthest x | median outcome | crashed | course score |
|---|---|---|---|---|---|
| house `model_299.pt` | 0.0% | +0.56 m (61%) | 45.0 s (clock) | 25.7% | 35 |
| shaped fine-tune `model_598.pt` | **0.3%** | **+2.40 m (98%)** | 16.8 s | 94.5% | 30 |

So the diagnosis was right: the objective, not the iteration count. Three changes were needed together —
pay only for new ground (remove the survive-where-you-are income), put reachable sub-goals inside the
credit-assignment horizon, and keep exploration on (`entropy_coef` was 0.0 with `desired_kl=None`) with
batch diversity (`course_mix=0.25`). None of them is "train longer": the earlier 300-iteration run on the
old shape went *backwards*.

Two costs, both real and both written down. **Crashing is now the dominant outcome at 94.5%** — that is the
`fail=-10 / risk=-2` half of the bold settings talking, and it is the dial to turn back toward `-30/-4` for
a duck that finishes rather than charges. And **the arrival that did land took 40.1 s against a 45 s cap**,
which is the runbook's own documented trigger: "if the 95th-percentile finish time needs more than ~40 s,
raise the commanded speed instead of the clock". A 98%-of-the-lane duck is being timed out at the line, so
`CORRIDOR_DEST_SPEED` (or `CORRIDOR_EPISODE_S`) is the single highest-value next knob — the improvement is
already there and the clock is what is hiding it.

**VRAM, flagged because it is an event-day failure mode, not a curiosity:** the mixed run peaked at
**61.9 GiB** against the 31.0 GiB every previous 2,048-env run used. `course_mix` puts pool courses into
25% of envs and something about that geometry mix roughly doubles the footprint on the DC-96Q slice. It ran
clean, but 61.9 GiB is not a number to discover in front of a queue: either lower the mix, lower
`CORRIDOR_NCONMAX`, or re-run `make mempool` and a scored rollout on the exact event config and write the
measured peak into the runbook before the day.

## Softened dials, measured: median x −0.12 → +1.45 m and crashes 94.5% → 55.1%, and still no arrival
The shaped fine-tune's own costs were `fail=-10 / risk=-2` (baseline −30/−4), so the pair was moved back and
everything else held: same warm start (`20261129T085034Z_model_299.pt`), same shape (`new_ground=40/m`,
`waypoints=25` at 25/50/75%, `life=-0.02/step`, `arrival=100`), same `course_mix=0.25`, same
`entropy=0.01 lr=1e-4 desired_kl=0.02`, same forward mount, 300 iterations, seed 42, 2,048 envs. Weights were
read back off the built reward table (`approach -4.0`, `failure -30.0`, `goal_arrival 100.0`), not echoed from
the shell, because a knob forwarded is not a knob applied.

| policy | arrived | median x | furthest x | median time | crashed | course score |
|---|---|---|---|---|---|---|
| harsh (`fail −10 risk −2`) | 0.3% | −0.12 m | +2.40 m (98%) | 16.8 s | 94.5% | 30 |
| soft (`fail −30 risk −4`) | 0.0% | **+1.45 m** | +2.36 m (97%) | 21.6 s | **55.1%** | 20 |

Scored on the authored lane, 32 envs × 180 s, seed 7, forward mount both sides, `course_mix` unset
(`results.csv` rows 2026-11-29T22:31:35Z and 2026-11-30T09:15:36Z, same course bytes).

In-training quartiles over the 300 iterations say the same story from the other side: arrived
0.4% → 14.6% (harsh ended at 10.6%), collision 74.0% → 31.9% (harsh ended at 73.7%), time_out
0.4% → **52.2%** (harsh 15.2%). So the dials did what the argument predicted — a duck that finishes rather
than charges — and the headline they bought is the first *positive* median distance ever measured on this
lane: the duck now gets past the trash can and the box instead of dying at the box's face at x = −0.10 m.

What they did not buy is completion, and the reason is arithmetic: `p95 = 45.0 s` against a 45 s clock, i.e.
the clock is still the terminator. This is the second independent measurement pointing at the same lever —
the harsh run's single arrival took 40.1 s of 45 — so `CORRIDOR_DEST_SPEED` is now the cell to run, per the
runbook's own rule ("if the 95th-percentile finish time needs more than ~40 s, raise the commanded speed
instead of the clock"). Nothing has been frozen into `house.csv`: the grader is still
`20261129T085034Z_model_299.pt`.

## 61.9 GiB was never the training run — the peak VRAM line charges the GPU to whoever prints it
`notes/STATE.md` recorded "the mixed run peaked at 61.9 GiB against the 31.0 GiB every previous 2,048-env run
used" and blamed `course_mix`. It was not `course_mix`. The softened run above used the identical
`course_mix=0.25` at 2,048 envs on a quiet GPU and its own line prints **peak VRAM: 31.0 GiB**
(`2026-11-30_08-49-43`, calibration row 2026-11-30T09:08Z).

The mechanism is in `train-warm.sh`: the monitor loop samples
`nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw` — *device-wide* — every 2 s into `vram.csv`,
and the peak is the max of that column. The shaped run overlapped a 32-env GUI viewer from 22:00 to 22:13, and
31.0 + 31.0 is 62.0. Anything that else is on the GPU — a viewer, a scored rollout, another participant's
play session — is folded into the next run's "footprint", which is exactly how a non-issue became an
event-day risk item.

Two consequences, both cheap: the number to write into the runbook for the 2,048-env fine-tune cell is
**31.0 GiB**; and the peak line should either be sampled per-process or refuse to print while a second compute
app exists on the device, because a peak that silently includes someone else's session is not a measurement of
this run at all. Same class of harness lie as `CORRIDOR_DEST_SPEED` not being forwarded and `make tb`
port-forwarding the station's own 6006: the output is plausible, and it is about the wrong thing.

## The `CORRIDOR_DEST_SPEED` cell: the clock was real, but the lever has to be trained, not commanded
Same lane, same 32 envs × 180 s, seed 7, forward mount on every row, `results.csv`
rows 2026-11-29T22:31:35Z → 2026-11-30T10:29:49Z. "Replayed fast" is the *soft* policy with
`CORRIDOR_DEST_SPEED=0.40` at play time and nothing else changed; "trained fast" is a fresh 300-iteration
fine-tune with the same soft shape and the same knob set at train time as well.

| policy | commanded speed | arrived | median x | furthest x | median time | crashed | score |
|---|---|---|---|---|---|---|---|
| harsh (`fail −10 risk −2`) | 0.15–0.35 | 0.3% (1) | −0.12 m | +2.40 m | 16.8 s | 94.5% | 30 |
| soft (`fail −30 risk −4`) | 0.15–0.35 | 0.0% (0) | **+1.45 m** | +2.36 m | 21.6 s | **55.1%** | 20 |
| soft, replayed fast | **0.32–0.40** | 0.0% (0) | +1.13 m | +2.38 m | **12.4 s** | **93.5%** | 30 |
| soft, trained fast | 0.32–0.40 | **0.7% (2)** | +0.12 m | +2.40 m | 13.4 s | 67.1% | 23 |

`destination speed raised to 0.32-0.40 m/s (was 0.0-0.35)` was read back out of the pod's own log on both
speed runs, because the last time this knob was "tested" it never reached the process (TOF-MOUNT §What it
invalidates) and both of those runs were the baseline.

Three things come out of it, and the first one is the reason to run it:

1. **Raising the commanded speed is not a scoring change, it is a policy change.** The soft policy replayed
   at 0.32–0.40 m/s does exactly what the clock argument predicted to the *timing* (median outcome 21.6 →
   12.4 s) and then does something the argument did not predict: crashes go 55.1% → **93.5%** and arrivals
   stay at zero. The walker's tracking and the `approach` term's braking margin were learned for commands
   sampled in 0.15–0.35; hand the same weights a faster command and it overshoots into the props it was
   already barely avoiding. Nobody should ship "raise the speed" as a runbook fix.
2. **Trained at the raised speed, the duck finishes with room to spare.** Two arrivals out of ~285 episodes
   (0.7%), and the arrival took **28.1 s against the 45 s cap** — the first time in this project that a
   completion has had 17 s of slack rather than 4.9 s. So the runbook's trigger fired correctly: the clock
   *was* clipping, and speed is the right lever *when the policy is trained under it*.
3. **The trade is real and it is in the median.** Fast-trained moves the median outcome from +1.45 m down to
   +0.12 m and crashes from 55.1% to 67.1%: more ducks finish, many more ducks die earlier, and the
   distribution is bimodal rather than better. And at 32 envs × 180 s an arrival rate of 0.7% is still two
   events — `arrived` remains a metric that cannot see what it is measuring, exactly as the A/B study said.
   `furthest x` and the median time are what a leaderboard should carry.

VRAM, third confirmation: this cell also printed **peak 31.0 GiB** at 2,048 envs with `course_mix=0.25`
(`2026-11-30_10-03-29`, 3.87 s/iter, rc=0). The 61.9 GiB figure stays dead.

Still not frozen: nothing new is in `house.csv`, so the grader remains
`20261129T085034Z_model_299.pt`. The open decision is which of these two ducks the event actually ships —
the soft/slow one that gets to +1.45 m and never finishes, or the fast one that finishes twice in 285 and
crashes two thirds of the time.

## The speed sweep, one policy: crashes 39% → 93% across one knob, and zero arrivals at *every* play-time speed
The `CORRIDOR_DEST_SPEED` cell above left a question the row could not answer, because it changed the policy
and the speed in the same step. So the speed was swept with the **policy held fixed** — the soft-slow
checkpoint (`2026-11-30_08-49-43/model_598.pt`) replayed at four command bands, same authored lane, 32 envs
× 180 s, seed 7, forward mount, `results.csv` blocks `sweep-0.25 / 0.30 / 0.35` plus the earlier
`dest-speed-040`. Remember the knob's own semantics: it sets `lin_vel_x=(lo, hi)` and
`forward_min_speed = 0.8·hi`, so `0.30` means commands sampled in 0.24–0.30, not 0–0.30.

| commanded band | mean | arrived | median x | furthest x | median outcome time | crashed | course score |
|---|---|---|---|---|---|---|---|
| 0.20–0.25 | 0.225 | 0.0% | **+1.50 m** | +2.36 m | **45.0 s (clock)** | **39.0%** | 16 |
| 0.15–0.35 (training default) | 0.25 | 0.0% | +1.45 m | +2.36 m | 21.6 s | 55.1% | 20 |
| 0.24–0.30 | 0.27 | 0.0% | +1.41 m | +2.36 m | 17.9 s | 62.7% | 22 |
| 0.28–0.35 | 0.315 | 0.0% | +1.18 m | +2.37 m | 14.7 s | 83.3% | 27 |
| 0.32–0.40 | 0.36 | 0.0% | +1.13 m | +2.38 m | **12.4 s** | **93.5%** | 30 |

Read it as one axis, monotone in both directions. Crashes rise with commanded speed across a **54-point
range from a single knob** (39.0% → 93.5%) while the furthest point barely moves (+2.36 → +2.38 m) and the
median declines gently (+1.50 → +1.13 m) — speed does not buy progress, it buys *earlier outcomes*
(median 45.0 → 12.4 s) and a higher share of them being collisions. The low end fails a different way: at
0.20–0.25 the median outcome time *is* 45.0 s, i.e. the clock terminates most episodes, and the score of 16
is the course looking weakest precisely because the duck is never punished into stopping.

And the headline correction to the previous section's reasoning: **arrivals did not appear anywhere on this
ladder.** 0.0% at four play-time speeds and ~1,140 episodes total. The only measured arrivals in the project
come from a policy *trained* at 0.32–0.40. So "raise the commanded speed" is not a lever the operator can
pull at scoring time even in principle: the cone (`lateral_limit = 0.35 × forward`) does need speed to give
the duck sideways authority, but a policy trained at 0.15–0.35 has never been given the manoeuvre, and
handing it faster commands produces exactly what the table shows — the same bad decisions, arriving sooner,
with less time to recover and no new ability to translate around the prop. Speed is a **training condition**,
not a runbook dial. Next cell: train at 0.24–0.30 and score there, to see whether the arrival survives a
lower trained speed or whether 0.36 mean is genuinely the floor for completion.

## Trained at 0.30: the fine-tune peaks mid-run and then decays into freezing — and the newest checkpoint is the bad one
The sweep left one question: is the arrival a property of the 0.32–0.40 band, or of *having been trained at
some speed that gives the cone authority*? Trained the same soft shape at `CORRIDOR_DEST_SPEED=0.30`
(commands sampled 0.24–0.30, read back as `destination speed raised to 0.24-0.30 m/s`), 300 iterations,
2,048 envs, rc=0 in 1116 s, 3.61 s/iter, peak 31.1 GiB, and scored **at the matched speed** on the same
authored lane, 32 envs × 180 s, seed 7, forward.

| checkpoint | arrived | furthest x | median outcome time | crashed | held-back points |
|---|---|---|---|---|---|
| `model_400` (mid-run) | 0.2% (1 arrival, **23.3 s**) | **+2.40 m (98%)** | 11.5 s | 89.2% | 1.2 / 60 |
| `model_598` (final) | 0.0% | **+0.20 m (54%)** | **45.0 s (clock)** | **2.5%** | 27.6 / 60 |

Two answers, one of them unwelcome.

1. **The arrival is not a 0.40-m/s phenomenon.** A duck trained at a mean 0.27 m/s arrived once in ~285
   episodes at 23.3 s against the 45 s clock. So the cone argument holds directionally — the policy needs
   *some* lateral authority, and it needs to have been trained where it has it — but there is nothing special
   about 0.40, and the previous section's "speed is a training condition" should be read as "the trained band
   changes what policy survives to the end", not as a threshold.
2. **This run collapsed between iteration 400 and 598, and the collapse is invisible in the final numbers if
   you only ever score the newest checkpoint.** It went from charging (98% of the lane, 89% crashes, one
   arrival) to standing at 54% of the lane with a 2.5% crash rate and the clock as its terminal event. The
   late-iteration training block already said so: time_out 84.5%, collision 13.3%, arrived 1.1%. That is the
   reward economics working as designed and then too well — with `life=-0.02/step`, `risk=-4`, `fail=-30` and
   a gap it cannot thread, the cheapest remaining policy is to stop moving, and once stopped the crash rate
   falls to 2.5%, which removes the only signal that would push it back. The 0.40-trained run finished at
   0.7% arrived because it never found that basin inside 300 iterations; the 0.30 run did.

Consequence for the harness, not just this run: `train-warm.sh`'s newest-run `ls -t` branch,
`corridor-eval.sh auto`, and anything that takes "the newest checkpoint" will ship the frozen duck. The
trajectory check that used to be a hypothesis ("does the fine-tune peak early and then decay into freezing —
answerable with two 6-minute scores and no training") is now answered: **yes, it can, within one run.**
Checkpoint selection is therefore part of the recipe, and a 300-iteration fine-tune should be scored at more
than its last iteration before anything is frozen into `house.csv`.

## `arrived` was unreachable: the destination command parks the duck 20 cm short of B, and the fix is 46% → not 0.7%
The margin ladder was the plan — score the *same* policy on lanes with validator margin +0.19 m and +0.28 m,
built with `corridor.difficulty` and shipped as `medium-lane.json` / `open-lane.json`. It produced the
crash half of the ladder cleanly and then produced a number that could not be true:

```
margin +0.28 m:  crashed 0.0%   median_x +2.32 m   best_x +2.36 m   arrived 0.0%
```

A duck that crosses 99% of the lane without crashing once, in 307 episodes, and never "arrives". The reason is
two thresholds set by different people. `MicroDuckNavigationCommand` stops requesting motion once the duck is
within `destination_tolerance = 0.2` m of its destination ("request a stop for the rest of the episode after
arrival" — and `MicroDuckWalkingAction` turns a zero request into zero command, bypassing the acceleration
limits), while `reached_finish` and the monitor's sticky flag want `x >= FINISH[0] − 0.10` = **+2.40 m**
against a lane whose B is +2.50 m. The command therefore parks the duck at ~+2.30 m and the flag needs
+2.40 m: **a duck that obeys its destination can never be recorded as arriving**, and every `arrived` event
this project has ever counted is a coast-over — which is why they all looked like fast, rare, 23–40 s
events, and why `best_x = 2.40` showed up only on rows that had arrivals.

Two knobs now exist, one per direction of the fix, both defaulting to today's behaviour:
`CORRIDOR_ARRIVE_TOL` (count the park as an arrival) and `CORRIDOR_STOP_RADIUS` (make the duck walk to the
line). The env also prints the pair on start-up and **warns when they disagree**, because the failure mode is
silent — the column stays plausible and the conclusion ("the duck cannot finish this lane") is flat wrong:

```
[corridor] arrival threshold: x >= 2.40 m (tolerance 0.10); navigation command stops the duck within
0.20 m of B (x >= 2.30 m)  <-- WARNING: ... `arrived` can only count coast-overs ...
```

Measured on the same checkpoints, the two fixes agree, which is what makes this a finding rather than a
definition change:

| lane | policy | envs | fix | arrived | crashed | arrival median / p95 |
|---|---|---|---|---|---|---|
| authored (+0.08 m margin) | fast-trained | 128 | none (old) | **0.9%** | 59.7% | — |
| authored | fast-trained | 128 | `ARRIVE_TOL=0.20` | **46.4%** | 51.7% | 21.1 / 24.9 s |
| authored | fast-trained | 128 | `STOP_RADIUS=0.05` | **46.9%** | 51.2% | 22.4 / 25.8 s |
| open (+0.28 m) | soft-slow | 32 | `ARRIVE_TOL=0.20` | 99.3% | 0.7% | 21.3 s |
| open (+0.28 m) | soft-slow | 32 | `STOP_RADIUS=0.05` | **87.4%** | **0.4%** | 21.8 / 31.3 s |

Two independent corrections producing 46.4% and 46.9% on the same rollouts is the confirmation: the ducks were
finishing all along and the scoreboard was not counting them. The remaining ceiling on the authored lane is
crashing (51.2%), not the clock and not the sensor, and the open-lane row (87.4% strict arrival, 0.4% crashes,
p95 31.3 s of a 45 s cap) says what the ceiling is when the geometry allows the manoeuvre.

The crash half of the margin ladder, measured under the *old* metric and therefore a conservative lower
bound on everything: margin +0.08 m → 55.1% crashed; +0.19 m → 46.0%; +0.28 m → **0.0%**, same policy, same
seed, same lane length. And the checkpoint sweep on the 0.30 run came back with a peak one checkpoint wide:
`model_300` best_x +0.21 m (the warm start, not yet trained), `model_400` +2.40 m with an arrival and 89.2%
crashes (the peak), `model_500` +2.36 m at 15.3% crashes (already retreating), `model_598` +0.20 m at 2.5%
(frozen). Newest is the worst of the four.

Two consequences for the harness before anything else is believed: score at **128 envs** (1,157 episodes per
cell, so a rate like 46.9% has error bars rather than vibes — at 32 envs it cannot), and never take "the
newest checkpoint" from `train-warm.sh`'s `ls -t` branch or `corridor-eval.sh auto` without scoring it
against its neighbours. `house.csv` still points at `20261129T085034Z_model_299.pt`; the freeze decision is
now a real one to make, with real numbers behind it.

## The clearance law, and the freeze shootout at 128 envs
Six scored rollouts, one policy per row except where noted, `STOP_RADIUS=0.05` so arrival means the duck
actually walked to within 10 cm of B, 128 envs × 180 s, seed 7, `CORRIDOR_MOUNT=forward`. `./scripts/
arrival-curve.py --block '(ladder|shootout).*'` reproduces the table from `results.csv` and recomputes each
lane's validator margin from the timestamped course copy that was actually scored, so the pairing cannot drift.

**Margin → arrival, same checkpoint (`2026-11-30_10-03-29/model_598`, commanded at the 0.32–0.40 band it was
trained at), same seed, same 5 m lane, only the prop offsets differing:**

| validator margin | episodes | arrived (±95%) | crashed | arrival median / p95 |
|---|---|---|---|---|
| +0.04 m (needle) | 1,322 | 17.1% ±2.0 | 80.0% | 21.6 / 25.4 s |
| +0.08 m (`participant-demo`) | 1,109 | 46.9% ±2.9 | 51.2% | 22.4 / 25.8 s |
| +0.19 m | 1,085 | 62.4% ±2.9 | 36.3% | 20.6 / 24.2 s |
| +0.26 m | 1,043 | **98.7% ±0.7** | 0.2% | 19.4 / 23.0 s |

That is the claim the event card can carry: for this duck, arrival rate is a function of the course's
tightest clearance, roughly linear from ~17% at 4 cm of margin to ~99% at 26 cm, and the *duck* is the
constant. It is measured, not modelled, and it is what a participant's course design actually buys them.
Note what it says about `participant-demo.json` itself: at +0.08 m it sits below the middle of its own
policy's curve, and the validator's "tight — good course, expect crashes" verdict was the correct read.

**Freeze shootout, all four candidates on `participant-demo.json` at their own trained command band:**

| candidate | episodes | arrived | crashed | arrival median / p95 |
|---|---|---|---|---|
| house `20261129T085034Z_model_299.pt` | 673 | **0.0%** | 25.3% | — |
| soft-slow `08-49-43/model_598` | 896 | 37.4% ±3.2 | 51.1% | 26.1 / 34.8 s |
| fast-trained `10-03-29/model_598` @0.40 | 1,109 | **46.9%** ±2.9 | 51.2% | **22.4 / 25.8 s** |
| 0.30-run `11-34-37/model_400` | 1,341 | 12.9% ±1.8 | 86.6% | 24.1 / 27.3 s |

Three things fall out of this table. The shipped house policy does not finish the lane at all — 0 arrivals
in 673 episodes, and it is the duck every participant score is currently normalised against. The best
candidate is the fast-trained one, better on both the rate and the time distribution (its p95, 25.8 s, sits
well inside the 45 s cap; the soft duck's does not, at 34.8 s). And `model_400`, which the 32-env sweep had
picked as "the peak of the 0.30 run" on the strength of one arrival, is the *second worst* of the four when
given 1,341 episodes instead of 285 — a single arrival at 32 envs is not a checkpoint signal, it is noise
with a story attached. Any checkpoint decision made at 32 envs should be treated as a hypothesis until it
survives 128.

Two harness changes came out of the same pass. `course-score.sh` now prints the sample size on the card
(`episodes: 1,109 closed (one arrival here is 0.1% of the sample)`) because the arrival column is the one
anyone quotes and the denominator lived two files away in the rollout log. And `arrival-curve.py` exists so
margin and arrival are read from the same row of the same file, joined through the scored course copy.

Open before anything is frozen: the fast-trained duck's 46.9% is conditioned on being *commanded* at
0.32–0.40 m/s, and `freeze-house.sh` records a mount but has nowhere to record a command band. Either score
it at the default crawl band too (one 8-minute cell, and if it collapses the freeze is a trap for anyone who
plays it without the knob) or make the band part of the ledger row. `house.csv` still points at
`20261129T085034Z_model_299.pt` — unchanged, deliberately, until that is settled.

## The speed knob is a training condition, not a scoring one — the trained-fast duck keeps its arrivals at the crawl band
The gate on freezing `2026-11-30_10-03-29/model_598` was that its 46.9% was measured while *commanded* at
0.32–0.40 m/s, and `freeze-house.sh` has nowhere to record a command band. Scored again on the authored lane,
128 envs, strict arrival, this time with no speed knob at all (the default 0.15–0.35 band):

| candidate (authored lane, n as shown) | arrived | crashed | arrival median / p95 |
|---|---|---|---|
| fast-trained @ crawl band (n=653) | **45.0% ±3.8** | **16.8%** | 28.8 / 38.3 s |
| fast-trained @ 0.40 (n=1,109) | 46.9% ±2.9 | 51.2% | 22.4 / 25.8 s |
| soft-slow @ crawl (n=896) | 37.4% ±3.2 | 51.1% | 26.1 / 34.8 s |
| house @ crawl (n=673) | 0.0% | 25.3% | — |

The rate holds (45.0 vs 46.9, inside each other's intervals) and the crash rate falls to a third. Commanding
it faster buys earlier finishes — p95 25.8 s against 38.3 s — and nothing else. So the speed result from the
sweep stands up from the other side: high speed is what *gave* the policy lateral authority during training,
and the policy keeps it; it is not something the duck needs at play time. If the event wants fast finishes
it can ask for the knob; if it wants a low-crash demo duck it should not.

Which makes the freeze decision concrete and, for the first time, backed by a sample that can carry it:
`2026-11-30_10-03-29/model_598.pt`, mount `forward`, played at the default band, arrives 45% of the time on
the lane the participants are authoring against and crashes 17%, versus the currently shipped house duck at
0% arrivals in 673 episodes. Still not frozen — that changes what every participant score is normalised
against, and it is an event decision, not a cleanup.

## Frozen: `20261130T145830Z_model_598.pt`, crawl-only — and what a participant's 18 minutes actually buys
House policy is now `/data/lab/policies/house/20261130T145830Z_model_598.pt` (ledger row 4, mount `forward`,
agent-cfg sidecar copied). Crawl-only by decision: commanding it at 0.32–0.40 m/s buys earlier finishes and
nothing else (46.9% vs 45.0% arrivals, overlapping intervals) while tripling crashes (51.2% vs 16.8%). Its
headline number is measured **knobless** — no `CORRIDOR_ARRIVE_TOL`, no `CORRIDOR_STOP_RADIUS`, no speed —
because the arrival tolerance is now *derived* from the command's own `destination_tolerance` rather than set
beside it, so the two cannot drift apart again: `arrived 46.4% ±3.8, crashed 15.1%, n=661`.

Two provenance caveats, both in the ledger note. `CORRIDOR_COURSE_MIX` is the fraction of resets sent to the
*pool*, not to the authored lane, so the 0.25 this policy was trained with means 75% of its gradient saw
`participant-demo.json` — the mix flag reads backwards from the way its name suggests and the printed line is
the only place that says which is which. And the check that this is not homework: scored on `medium-lane`
(margin +0.19 m, a layout it never trained on) it returns **64.9% ±3.5 arrived, 10.8% crashed**, which is the
clearance law's own prediction for that margin to within 2.5 points. The demo-lane number is geometry, not
memorisation.

### A success was filed under "failure": `arrived` was a `terminated`, not a `time_out`
`self.terminations.arrived` was built as `DoneTerm(func=reached_finish, time_out=False)`, and Isaac gives an
episode only two endings — `terminated` (the duck failed) and `time_out` (it stopped for a reason that is not
the duck's fault). Two reward terms read the failure bucket: `failure` (`mdp.terminated_penalty`, weight −30)
charges exactly once whenever `terminated` is set, and `goal_arrival` (`NavigationGoalArrival`) gates its
payout on `~termination_manager.terminated`, updating `_safe` *before* it computes the event. So on the step a
duck reached B, arriving paid **nothing** and then cost **30**. Under the historical 0.10 m tolerance reaching
B was a ~1-in-150 event, so the inverted incentive fired about as often as anyone could notice. Aligning the
tolerance made arrivals ~46% of episodes and the mislabel became load-bearing. Now `time_out=True`; TensorBoard
confirms the fix on a live fine-tune (`goal_arrival` 0.0000 → **+0.0926**/episode, `failure` −0.083, arrivals
10.6% of training episodes). Same class as the bug `reached_finish`'s own docstring was written to prevent —
a success tallied as a failure — one layer further down.

### Four measured 18-minute blocks, and all four made the duck worse
Every cell is 240 iterations at 2,048 envs (`station-gui`, 654–825 s of training, which is what 18 minutes
buys) scored on `participant-demo.json`, seed 7, knobless. Baseline is the frozen policy's own 46.4%.

| cell | start | arrived | crashed | furthest x |
|---|---|---|---|---|
| naive recipe, seed 42 | scratch (`CKPT` unset) | 0.0% | 0.2% | −0.12 m |
| naive recipe, seed 43 | scratch | 0.0% | 0.0% | −0.33 m |
| guided recipe | scratch | 0.0% | 6.2% | −0.08 m |
| **guided recipe** | **the frozen duck** | **0.0%** | 4.2% | **+1.16 m** |

Scoring the fine-tuned run's own intermediate checkpoints gives the shape of the damage: 46.4% at iteration
600 (the frozen duck itself), **18.2%** at 700, **2.4%** at 800, **0.0%** at 837 — a monotone collapse with
more than half the arrivals gone inside the first 100 iterations. Note the two failure modes are different:
from scratch the duck never leaves the launch pocket (best_x −0.1 to −0.3 m in 240 iterations, so an 18-minute
from-scratch block is not a bad duck, it is no duck at all), while warm-started it still walks to +1.16 m and
simply stops finishing. The training curves say why: `mean_reward` goes +0.79 → −10.9, `blocked_fraction`
0.18 → 0.78, `time_out` terminations 0.4% → 76%, and `mean_std` barely moves (0.498 → 0.503) — this is not
exploration collapse, it is a policy being paid to be careful at 0.13 m/s, where lateral authority is
0.35 × v ≈ 0.05 m/s and the lane's dodge is not physically available.

**So the answer to "what margin can a participant's block buy" is: not arrivals.** Measured headroom from the
frozen checkpoint on a +0.08 m lane at the crawl band is −46 points, and it is monotone in iterations. The
levers that do move the number are (a) *course clearance* — the same duck, no training, returns 64.9% at
+0.19 m and 98.7% at +0.26 m — and (b) *training at the speed band that grants lateral authority*, which is
how this policy got its arcs in the first place and why it still plays well at crawl: the crawl-band 46% is a
transfer gift from fast-band training, and fine-tuning at crawl spends the gift without earning it back.

Three harness consequences. `corridor-train.sh` with no `CKPT` trains from scratch and says so only in a
banner line (`warm start : <none> [none -- training from scratch (explicit)]`); it should default to
`house-current.sh` or require an explicit opt-out, because three of the four cells above were accidental
from-scratch runs. The mount guard's catch-all printed "no ledger row for this checkpoint" on the healthy
path — the branch where the ledger had answered and agreed fell through to the warning text — now a separate
branch that says "matches the house ledger row". And the fine-tune agenda itself needs restating: if a block
is scored on arrivals, the block should not be 240 crawl-band iterations on a needle lane, because that is
now a measured way to get 0%.

## A 19-minute block that works: 45.9% -> 54.6% arrivals, warm from the frozen duck, trained fast and shipped crawl
The crawl-band fine-tune above collapsed to 0%. This is the same 18-minute budget spent the way the
measurements say to spend it — warm start from the frozen policy, `CORRIDOR_DEST_SPEED=0.40` so the duck has
lateral authority while it learns, the guided reward shape, `course_mix=0.25` (25% pool), 280 iterations at
2,048 envs in 1,108 s, `rc=0`, `model_877.pt`. Scored on `participant-demo.json`, 128 envs, knobless crawl —
the shipping condition — on two seeds, against the frozen policy on the same two seeds:

| | episodes | arrived | crashed | arrival median |
|---|---|---|---|---|
| frozen `20261130T145830Z_model_598` | 1,320 | 45.9% ±2.7 | 15.6% | 27.6 s |
| after the block (`model_877`) | 1,414 | **54.6% ±2.6** | **10.7%** | 24.3 s |

+8.7 points ±3.8, i.e. 2.3σ — the first training result in this project that clears its own error bars — and
it replicates rather than rides one seed: 55.3% (seed 7) and 53.9% (seed 11) against the frozen duck's 46.4%
and 45.4%. It also transfers *better*: on the unseen `medium-lane` (+0.19 m) it returns 72.2% ±3.1 against the
frozen duck's 64.9% ±3.5, and the crash rate at crawl went down rather than up.

The cost is instructive. Commanded at the band it was trained in, the same checkpoint *regresses*: 25.1% ±2.5
arrived, 62.9% crashed, median outcome 11.2 s (the frozen duck manages 46.9%/51.2% there). The mechanism is
the arrival credit, which was dead for every policy trained before the `time_out` fix and is now live at
+100 per finish: PPO has found the trade the reward actually offers — get to B, whatever the route — and at
0.13 m/s that instinct is safe while at 0.36 m/s it is fatal. Since the event ships crawl-only, the trade is
the one we wanted; it is worth knowing that this duck is *not* a fast duck, and that the shipping decision is
doing real work.

TensorBoard called this run worse. `Train/mean_reward` went +0.79 → −26.7, `horizon_survival_rate` 1.00 →
0.02, `obstacle_collision` terminations 42% — the return fell by 3,500% while the arrival rate rose by 8.7
points, because crashes cost 30 each and the policy bought finishing with a higher crash rate in training's
noisy rollouts. `read-tb.py` exists to answer "did it improve?" with numbers instead of by watching a duck, and
on this run those numbers are the wrong numbers: for this task the answer is the scorecard, not the RL return.
Training-time `Episode_Termination/arrived` did climb to 49%, which is the one curve that tracked the truth —
and it is only visible because arriving stopped being a failure.

## Rolling the grader back
Freezes were already append-only -- `freeze-house.sh` copies the checkpoint out of its run directory under a
timestamp prefix, never deletes anything, and writes a single-line `CURRENT` pointer -- but there was no way
back except hand-editing a file inside the pod, which is not something to work out mid-event. Added
`freeze-house.sh --use <timestamp|path>` (and `make house USE=<timestamp>`), which resolves the target in the
ledger, refuses a target that is missing, empty, or has no ledger row (its mount would be unknown), no-ops when
it is already current, re-points `CURRENT`, and appends a row reading `RE-POINTED as the grader (was ...)`.
The append is the load-bearing part: `corridor-train.sh` finds a checkpoint's ToF mount with
`grep -F <path> house.csv | tail -1 | cut -d, -f4`, so a rollback row has to carry the original mount in
column 4 or the next fine-tune quietly loses its sensor guard. Iters/mount/pool are copied from the original
row, not derived from the frozen filename -- `20261130T145830Z_model_598.pt` with `tr -dc 0-9` yields
20261130145830598 iterations, which is how the first draft read it until the drill caught it.

Everything downstream reads `CURRENT` (`house-current.sh`, `course-score.sh`, `gui-play.sh`, `make watch`, and
the mount guard), so one re-point moves the whole station. What rollback cannot undo: the scores taken while
the other duck was current. Those rows are still on `results.csv` naming the checkpoint they were measured
with, so they can be told apart and voided, but a card scored against one policy is not comparable to a card
scored against another -- which is the reason the freeze is a script and not a symlink.

## A second fast-band block: 54.6% -> 78.2%, and the clearance law flattened with it
Grader is now `20261130T184620Z_model_877.pt` (ledger row 5, note records the fast-band regression and
"crawl only"; the previous grader `20261130T145830Z_model_598` stays frozen and `--use` rolls back to it).
Then a second block warm from it, same recipe — 280 iterations at 2,048 envs in 1,151 s, 0.40 training band,
seed 43 this time — scored knobless at crawl against the grader's own two seeds:

| policy | episodes | arrived | crashed | arrival median / p95 |
|---|---|---|---|---|
| grader `model_877` | 1,414 | 54.6% ±2.6 | 10.7% | 24.3 / 37.3 s |
| block 2 `model_1156`, authored lane | 2,009 | **78.2% ±1.8** | 19.4% | 21.3 / 31.5 s |
| grader `model_877`, unseen +0.19 m lane | 828 | 72.2% ±3.1 | 13.0% | 23.5 / 35.3 s |
| block 2, unseen +0.19 m lane | 998 | **81.0% ±2.4** | 16.2% | 20.5 / 30.5 s |

+23.6 ±3.2 points on the authored lane, replicated across seeds (80.3% and 76.2% against the grader's 55.3%
and 53.9%), and transfer improved too. The cost is crashes: 10.7% → 19.4%, i.e. +8.7 ±3.3. The forensics say
the change is behavioural rather than pathological — median |y| went 0.13 m → 0.18 m, so the duck is using the
lateral room it previously hugged the centre to avoid, median arrival 21.3 s against a 5.86 m route is
~0.27 m/s mean inside a band that commands up to 0.35, and `no_contact` crashes fell from 23% to 9% of
crashes, so less of the crash rate is phantom. It is the same trade the first block started — commit to
reaching B — now taken much further, and it is still a crawl-band duck: commanded at 0.40 its predecessor
fell to 25.1%, so nobody should assume this one got better at speed as well.

**The participant guidance needs re-measuring before it is published.** The clearance law was measured on the
old policy family, and for this duck the curve has largely flattened: +0.08 m gives 78.2% and +0.19 m gives
81.0%, 2.8 points apart, where the same two margins were 46.9% and 62.4% for the fast-trained policy and
17.1%–98.7% across the original ladder. Telling participants "your arrival rate is a function of your
course's clearance" while grading them with a duck for which that is now nearly false would be exactly the
kind of stale card this project keeps finding. The four-lane ladder at crawl, 128 envs, on the new candidate
is ~32 minutes and should be run before the law goes on any card — if the slope really has flattened, the
design lesson changes from "leave clearance" to "the duck will find the gap anyway", and what participants
should be judged on becomes the needle end of the range, where it still bites.

## Rehearsal of the participant block: one block from the preloaded duck = 73-78% arrivals, and the last 20% of the iterations are worth ~2 points
Block 3 repeats block 2 exactly — warm start from the preloaded `20261130T184620Z_model_877`, mount `forward`,
`CORRIDOR_DEST_SPEED=0.40`, guided reward, `course_mix=0.25` — with a different training seed (44 instead of
43), scored knobless at crawl. `rc=0` in 1,146 s for 280 iterations.

| cell | episodes | arrived | crashed |
|---|---|---|---|
| grader `model_877` (where a participant starts) | 1,414 | 54.6% ±2.6 | 10.7% |
| block 2, seed 43, 280 it | 2,009 | 78.2% ±1.8 | 19.4% |
| block 3, seed 44, 280 it | 1,998 | **73.4% ±1.8** | 23.0% |
| block 3, seed 44, stopped at 223 it | 944 | 71.5% ±2.9 | 22.4% |

Two numbers the agenda needed. **Block-to-block spread is 4.8 ±2.5 points** (78.2 vs 73.4 at identical
settings, differing only in training seed), so the honest promise is 73–78% arrivals from a 54.6% start, not a
single number — pooled over both blocks and both scoring seeds, 75.8% ±1.3. Crash rate comes along for the
ride at 19–24% against the grader's 10.7%, which is about one duck in five hitting something on screen; worth
knowing before it plays in front of an audience, and it is the trade the reward now offers (finishing is worth
100, crashing 30). **The tail of the run is nearly free to drop**: the 223-iteration checkpoint sits 1.9 ±4.0
points below its own 280-iteration final, so the last 57 iterations buy nothing measurable, and a 240-iteration
block (~16.4 min of gradient + ~35 s boot) fits an agenda slot that 280 iterations (~19.2 min) does not.
Scoring stays outside the training window — the 128-env card takes 6–8 minutes and a rollout measured while a
run is live is not the same measurement.

Caveat kept on purpose: this is two training seeds, not five. 73–78% is what has been observed from the same
recipe, and a third rehearsal would either tighten the range or find the tail where a block lands lower.

## Grader/preload split, `make participant-block`, and five measured blocks that refuse to be one number
Grading is now `20261130T202117Z_model_1156.pt` (ledger row 6). Participants warm-start from
`20261130T184620Z_model_877.pt`, recorded in a new `house/WARM_START` pointer beside `CURRENT`, deliberately one
block behind the grader so a block still has ~20 points to earn — the roles are printed by `freeze-house.sh`
now, and `participant-block.sh` refuses if the two files name the same policy. The script pins the whole recipe
(band 0.40, mix 0.25, the five reward weights, entropy/LR/KL, warm start from the ledger row, mount read from
the ledger too), refuses when the GPU has any compute process attached, finds this block's checkpoint by "newer
than the marker I touched before training" rather than "newest file anywhere", and has no code path to the
freeze. Guards exercised live: it refused a running station with the offending PID and memory, and refused a
preload path before the pod-side existence check was fixed (a local `[ -s ]` on a pod path is false even when
the weights are fine).

**The clearance law, re-measured on the duck that will actually grade people (crawl, 128 envs, seed 7):**

| validator margin | old family, arrived | grader `model_1156`, arrived | crashed |
|---|---|---|---|
| +0.04 m | 17.1% | **73.9% ±2.8** | 20.9% |
| +0.08 m | 46.9% | 76.8% ±2.6 | 20.8% |
| +0.19 m | 62.4% | 81.8% ±2.4 | 14.8% |
| +0.26 m | 98.7% | 98.2% ±0.8 | 0.4% |

The curve did not move, it compressed: the old family spanned 17%→99% across those four lanes, this one spans
74%→98%, and the bottom is flat — a +0.04 m needle, which used to yield 17%, now yields 74%. So the participant
card's headline ("your arrival rate is a function of your course's tightest clearance") is only weakly true for
this grader, and a three-prop lane can no longer be made to bite. What still discriminates is the crash column:
20.9% at +0.04 m against 0.4% at +0.26 m, a 50-point span while arrival moves 24. Since the card weights
"held the duck back" 60/100 and "made it crash" 25/100, course scores will now compress toward the top and stop
separating designs — either re-weight the card toward crashes and finish time, or grade against a harder regime
(more props, margins under +0.02 m, longer detours) than the four lanes we have.

**Five blocks at the pinned recipe, and the spread is the finding** (all warm from the preload, scored knobless
at crawl; each row is a different training seed unless noted):

| gradient in the block | arrived | crashed | episodes |
|---|---|---|---|
| 20 iterations (~1.5 min) | 68.0% ±3.3 | 7.0% | 757 |
| 60 iterations (~4 min) | 58.0% ±3.5 | 17.6% | 795 |
| 223 iterations (~15 min) | 71.5% ±2.9 | 22.4% | 944 |
| 280 iterations, seed 43 | 78.2% ±1.8 | 19.4% | 2,009 |
| 280 iterations, seed 44 | 73.4% ±1.8 | 23.0% | 1,998 |

A 20-iteration block scored 68.0% with *lower* crashes than the preload, which flirted with a lovely story —
"the block is five minutes" — and then the 60-iteration block came in at 58.0% ±3.5, only 3.4 ±4.4 above where
it started. So there is no short-cut claim here, only a distribution: one block lands somewhere in 58–78%
(typically ~70%) from a 54.6% start, with crashes anywhere from 7% to 24%, and the two blocks that scored best
were the two longest. The script now prints that range instead of the rosy one I had put in it, because the tool
that briefs a participant must not promise a number the station has not earned twice.

## A scripted camera shot in the viewer, for video (`CAM_SWEEP`)
`gui-play.py` only ever framed `env_0`, because `frame_viewport_prims` fits everything it is handed and the
tile origins are 14 m apart -- asking it to frame 32 envs put the camera 28.8 m in the air. For a recording you
want both: the duck up close *and* the other 32 lanes running behind it. `CAM_SWEEP=1` adds a shot that loops
on `CAM_CYCLE_S` (default 42 s): follow env_0's duck down the lane, pull back to a wide view, truck along the
axis the tile grid actually runs on (read from `env_origins`, printed at start-up), then ease back to the duck.
`CAM_SWEEP_CYCLES=N` runs it N times and then **releases the camera** -- while a sweep is live it writes
viewport camera state every other step, so dragging the mouse is a fight nobody wins, and handing the camera
back is cheaper than restarting the viewer to pan by hand. Both knobs go through `ViewportCameraState` like the
overhead shot does (the viewport owns camera state and pushes it to USD; a raw camera-prim write is overwritten
next frame), and the log prints each shot as it starts, so a take that silently didn't happen is visible.
Measured live at 32 envs with the frozen grader: 42 s cycle, 32 tiles, span 70 m x 70 m, two cycles then
`SHOT done -- camera released`.

## State of play at the end of this session (resumable handoff)
Grading instrument: `house/CURRENT` -> `/data/lab/policies/house/20261130T202117Z_model_1156.pt`, mount
`forward`, crawl-only. Participant preload: `house/WARM_START` ->
`/data/lab/policies/house/20261130T184620Z_model_877.pt`, deliberately one block behind. Roll back with
`make house USE=<timestamp>`; `make house` shows CURRENT plus the ledger (6 rows). Both files were scored at
128 envs on two seeds before being chosen, and the roll-back path was drilled in a scratch house directory
before it was trusted.

What to tell a participant: `make participant-block` (240 iterations default, ~16.4 min of gradient + ~35 s
boot, then a 32-env card in ~6 min, scored outside the training window). Expectation to state out loud: starts
at 54.6% arrivals, one block lands in **58-78%** (typical ~70%) with crashes **7-24%**; the recipe is pinned in
the script because every mistyped variant measured 0.0%.

Numbers that are current and defensible: grader `1156` on `participant-demo` at crawl **76.8% ±2.6 arrived,
20.8% crashed** (n=1,010); the clearance ladder on this duck is 73.9 / 76.8 / 81.8 / 98.2% at margins
+0.04 / +0.08 / +0.19 / +0.26 m, i.e. compressed at the bottom compared with the old family's
17.1 / 46.9 / 62.4 / 98.7%.

Open, in the order I'd take them: (1) re-weight the course card or grade a harder regime -- progress-
suppression has lost its range (a needle lane now yields 74%) while crashes still span 20.9% -> 0.4%;
(2) a third rehearsal block to tighten the 58-78% band; (3) confirm the block's slot in the agenda at
~17 min of gradient plus the scoring cell, which is now the same length as the block at 128 envs;
(4) a `STATION=local` exec mode so the scripts run on a machine without microk8s (GB10, see the
deployment guide) -- every script today shells into `deploy/station`.

Closed during the doc audit that followed: the viewer's live `arrived` counter did reconcile once the sample
grew -- it converged to 77.6% arrived / 22.4% crashed over 85 episodes against the graded 76.8% +-2.6 /
20.8%, so the earlier 92% was a 39-episode artefact. Nothing quoted from a viewport needs a caveat beyond
the sample size, which the viewer prints.

No viewer session is running and the device is idle (`0 %, 72 MiB`). The sweep session named below
(`logs/viewer-sweep-20261130T213641Z.log`, `ENVS=36 CAM_SWEEP=1 CAM_CYCLE_S=42 CAM_SWEEP_CYCLES=20`) was
stopped after the recording. The kill pattern that works is `pkill -f gui-play.py` **inside the pod** --
killing the `isaaclab -p /tmp/gui-play.py` command line instead kills the wrappers and leaves Kit alive as
an orphan holding ~31 GiB, which is how that session actually ended. The GPU holds ~31 GiB while a viewer
runs, so no scoring or training cells are safe alongside it.

## Documentation audit, an export path for other machines, and two defaults that contradicted the runbook

The ask was "are the docs true, and what does a Dell Pro Max with GB10 need?". Answer: three documents were
materially wrong, the answer to "can we export the checkpoints" is yes with caveats worth writing down, and
the audit turned up two script defaults that quietly broke promises the runbook makes out loud.

**What was wrong and is now rewritten.** `microduck_event_guide.md` was still the pre-build plan: one GB10
per participant, SimReady ramps dragged into a starter `.usd`, validation through `isaaclab play`. None of
that is what got built (one station with a queue, four validated props in a corridor, `isaaclab -p` because
this image cannot import `pxr` before Kit). `microduck_gb10_deployment_guide.md` was generic scaffolding and
is now a real deployment document. `EVENT_RUNBOOK.md` carried four stale claims that would have been said
out loud to an audience: that arrival is ~1 in 8 (the grader arrives 76.8%), that 0% arrivals is "the
expected reading" (it is now a fault signature), that 100-iteration crawl blocks are the block (they
collapse), and that the shaped recipe peaks at 61.9 GiB (attribution artefact; 31.0 GiB quiet). Its grader
section described a two-policy world that no longer exists.

**Two defaults that were lies, found by reading instead of running.**
1. `course-score.sh` defaulted `CKPT` to `auto` -- the *newest checkpoint anywhere*. Every card printed
   without `--ckpt` was graded by whatever duck had most recently been saved, while §4b promises one frozen
   policy grades the board. Caught live: the audit's own verification run resolved to
   `2026-11-30_20-58-21/model_936.pt`, an unfrozen 20-iteration rehearsal checkpoint, and the pod was still
   rolling it out after the host script was killed. Default is now `house/CURRENT` (mount read from the
   ledger); `--ckpt auto` still works and now has to be typed; an empty `CURRENT` warns instead of
   silently grading with a stranger.
2. `course-score.sh` defaulted to **8 envs** -- a card that ranks courses moving in 12.5-point steps, while
   every published number is 128 envs. Now 128, and the reason it is free: the rollout is wall-capped
   (`timeout 330`), so 128 envs costs the same 332 s and closes 971 episodes instead of ~60.
   `participant-block.sh` moved 32 -> 128 for the same reason.

**Parity re-measure, same evening, same protocol.** Grader on `participant-demo`, seed 7, 128 envs, crawl,
no knobs: **78.1% arrived, 19.4% crashed, n=971, 332 s wall** against the published 76.8% +-2.6 / 20.8%.
That is the pass band a new machine has to land inside, so it is now written into the GB10 guide as the gate.

**Attribution fix worth keeping in mind:** the preload is **54.6% +-2.6 arrived, 10.7% crashed**
(`184620Z_model_877`). Several notes quoted 46.4% +-3.8 / 15.1% for it -- those belong to the *first*
generation freeze (`145830Z_model_598`), which is also the policy whose crawl-band collapse ladder
(46.4 -> 18.2 -> 2.4 -> 0.0%) is quoted elsewhere. Same numbers, different duck; the docs now agree with
`participant-block.sh`, which had it right all along.

**Export: `./scripts/export-for-portable-deploy.sh --out ~/microduck-bundle --verify`** (also `make bundle`).
79 MB, 132 files, digests re-checked after the tar is written. It carries every frozen policy *with its
agent cfg sidecar*, `house.csv`, both pointers, 75 courses, `tasks/`, `results.csv`, the operator scripts,
and a manifest of the environment variables that are behaviour rather than preference. Two findings from
building it: (a) `contrib/microduck_obstacle` is **not in this repo** -- it rides inside the station image,
and the grader's own agent cfg imports its distribution class, so the export refuses to finish without it
(364 KB, now bundled as `task-package/`); (b) the pre-11-30 freezes have no sidecar and their run
directories are gone, so `20261129T085034Z_model_299` is rollback-by-weights only and will not load in a
fresh viewer.

**What actually has to agree for a checkpoint to run anywhere:** actor obs width **1,343** (critic 1,363),
actor `[128,128]` tanh with the shipped obs normaliser, 6 actions, the `MicroDuckBrakingBetaDistribution`
class, and `mdp/actions.py` -- the gait decoder, the `(0.35, 0.12, 0.75)` caps and the `forward x 0.35`
lateral limit are environment code. rsl_rl's auto-exported `exported/policy.onnx` (~67 KB + 768 KB) is
actor + normaliser only; shipping it as "the duck" would run a different animal than the one scored.

**The GB10 answer, in three lines:** the artifacts transfer and the container does not (this image is
x86_64, GB10 is aarch64); every script shells into `deploy/station` so a bare workstation needs either
microk8s rebuilt on Arm64 or the in-pod layer run directly (a `STATION=local` exec shim plus a `LAB_ROOT`
override is about a day of work and is now the top open item here); and every throughput number -- 3.84-4.11
s/iter, 31.0 GiB, 240 iterations -- is a station number that has to be re-measured before anyone quotes an
agenda from it.
