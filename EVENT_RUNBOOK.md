# Event runbook — MicroDuck Gym station

Who this is for: the one person standing at the station while participants run a block. It assumes
nothing about the last six months of build history. Where a number is measured it says so; where it
is not measured it says that too, and you should not quote it on stage.

Related: `PROTOTYPE_SPEC.md` (decisions D1–D11, exclusions X1–X14), `notes/STATE.md` (chronology).

---

## 1. What a block looks like

One participant group, ~30 minutes wall clock, in three parts:

| Phase | Budget | What they do | What runs on the GPU |
|---|---|---|---|
| Course layout | 12 min | Drag props into a 5.0 × 1.2 m lane, A→B, in the Isaac Sim viewport; pick a prop per slot; Validate; Save | the editor session, 1 env, kinematic props |
| Fine-tune | 15–18 min | Watch TensorBoard climb; the corridor policy warm-starts from the shipped walker/field checkpoint | `corridor-train`, 2,048 envs |
| Watch it run | 3–5 min | Score the saved course and watch the duck take it in the viewport | `corridor-eval COURSE=…` then `gui-play` |

The lane is fixed by design (D10): 5.0 m long, 1.2 m wide. Walls cost reward as the duck encroaches on
them and end the episode if its shell crosses the line; props end it on contact. Both are rules, not
barriers — see the physics note in §7 — and success is one bit: the duck reached B. That is the number
on the leaderboard.

## 2. Timing arithmetic, so the training block is chosen and not hoped for

Measured on this station (DC-96Q vGPU slice, 2,048 envs, corridor task):

* **4.3–5.5 s per iteration.** The low end is early training; it rises as episodes get longer and
  more contacts exist. Use 5.5 s to plan, 4.5 s to explain afterwards.
* 15 min ⇒ **~160 iterations**. 18 min ⇒ **~200**. A full-block cell measured end to end: 240
  iterations in **996 s (16.6 min)**.
* The obstacle/velocity field task measured 4.0 s/iter at 2,048 and 2.02 s/iter at 4,096 — those
  numbers are *different tasks* and do not transfer. Don't reuse them for the corridor budget.
* Startup (Kit boot + scene build + newton compile) is **90–150 s** and is not part of the 15–18
  minutes. `train-warm.sh` reports s/iter against *completed* iterations for exactly this reason.

So: `ITERS=200` for an 18-minute block, `ITERS=160` for 15, and tell participants the curve will
move for the first minute before the iteration counter appears.

## 3. T-minus checklist (operator only)

**T-45 min**

```
make p5-dryrun            # PASS/FAIL on code identity, passability rule, course contract, assets, disk
make backup               # /data/lab snapshot; before the first block, not after a failure
```

`p5-dryrun` prints one verdict. Every FAIL is a thing that changes what a participant sees or what a
claimed number describes — there are no cosmetic ones in it.

**T-30 min**

```
make station              # pod up with the GPU
make svc-check            # TensorBoard reachable AND station gives the GPU back
```

`svc-check` **scales the station down and up** to prove GPU handback. It deletes any run in
progress. Never run it once participants have started.

**T-15 min**

```
make gui-course SAVE=/data/lab/courses/starter.json   # open the editor, leave a legal starter course
make gui-play                                          # confirm the viewport still draws, then close it
```

If the viewport is not drawing, stop and use §6 (degraded mode) rather than improvising fixes with
participants waiting.

**Between blocks**

```
make backup
microk8s kubectl -n microduck-gym exec deploy/station -- nvidia-smi --query-gpu=memory.used --format=csv,noheader
```

VRAM that never drops back toward zero between blocks means a session leaked; restart the pod
(§7), don't stack another run on top.

## 4. Participant script (facilitator wording)

1. "This is a 5-metre lane, 1.2 m wide, walls on both sides. Your duck starts at A and has to reach
   B. You place the props; you cannot move the walls."
2. "Nothing here pushes the duck. Touch a prop and the run ends; drift into a wall and it costs you,
   then the run ends. So the duck has to *route* through your course — the gap you leave is the line
   it has to hit. A wall of trash cans with no gap is not a barrier, it is a wall of dead ends."
3. "Green means passable: a duck that needs 30 cm of room can get from A to B. If it's red, the
   message tells you which prop is the problem and what to do about it — that message is produced by
   the same code the simulator uses, so it is not an opinion."
4. Note the pocket: **the first 0.8 m past the start line must stay clear.** The duck cannot back up
   or pivot in place, so a course that is technically passable and blocks the nose is not legal.
5. "Save when it's green. Then you train, and then we watch it."
6. During training: point at the TensorBoard curve, and say out loud what the axes are. Reward is
   metres progressed minus encroachment on the walls and the odd crash; the arrival term is the one
   that matters.
7. On the run: state the score before the video, not after — `arrived=%`, crashes, lane exits,
   median time.

## 5. Command card

```bash
# authoring
make gui-course OPEN=/data/lab/courses/jane.json SAVE=/data/lab/courses/jane.json MINUTES=12

# training, warm-started, one fixed course per env-pool re-roll (default: re-rolls during training)
ITERS=200 ./scripts/corridor-train.sh station-gui 200

# scoring: seed-derived lane (comparable across checkpoints)
./scripts/corridor-eval.sh auto 8 180 7
# scoring: the participant's own course
COURSE=/data/lab/courses/jane.json ./scripts/corridor-eval.sh auto 4 150

# watching it in the viewport
make gui-play COURSE=/data/lab/courses/jane.json ENVS=2 SECS=180

# score AND record the trio (course, checkpoint, seed) + the numbers, one CSV row
./scripts/log-result.sh jane --course /data/lab/courses/jane.json --block B3
make results                               # the whole table, on the PVC, survives pod restarts

# one-liners that save the evening
make task-sync            # is the pod running this code?
make duck-width           # measured duck collision envelope, if someone argues about clearance
make corridor             # the passability rule's own selftest, ~1 s
```

Course file format (what the editor writes and the run reads):

```json
{"version": 2, "slots": {
  "obstacle": {"prop": "trash_can", "x": -0.9, "y": 0.3, "yaw_deg": 0.0},
  "crate": null }}
```

`null` parks that slot's prop out of the lane. Prop names come from the validated set only:
`cardboard_box`, `bedside_table`, `trash_can`, `traffic_cone`.

## 6. Degraded modes (say which one you're in, out loud)

| Mode | Trigger | What participants still get |
|---|---|---|
| **Headless** | viewport won't draw / X dies | training + TensorBoard + a scored rollout printed as text; play back a pre-rendered mp4 from `/data/lab/videos` |
| **No-training** | GPU unavailable or scheduler stuck | authoring + validation + scoring a *shipped* checkpoint on their course; their layout still gets a pass/fail and a median time |
| **Cancelled** | station down entirely | the web of it: participants hand you a course JSON, you score it later and publish the table |

None of these are shameful; all of them are worse if discovered at minute 12 instead of minute 0,
which is what §3 is for.

## 7. Failure playbook

Each row is something that actually happened on this build, not a hypothesis.

| Symptom | What it really is | Do this |
|---|---|---|
| `Environment IsaacContrib-Corridor-MicroDuck doesn't exist` | the process didn't have `PYTHONPATH=/data/lab-tasks`, so the registration shim never ran | use the scripts, which set it; check `make task-sync` — if the mount is gone the pod is running the image's stale copy |
| ~89 `undefined symbol: pxrInternal_v0_25_11…`, exit 1 | something imported `pxr` before Kit started (the venv's USD 26.8 wins and Kit's 25.11 libraries can't load) | never launch a GUI through `isaaclab play` on this image; go through `isaaclab -p` (`make gui-play`, `make gui-course`) |
| Window opens, stage empty, clicks ignored | the cfg had no visualizer applied, so `sim.is_rendering` is False and Kit's event loop never pumps | `gui-play.py`/`gui-course.py` already call `validate_launch`; if you wrote a new entry point, copy that line |
| Run dies ~12 s in with `FileNotFoundError … default_ground_plane.usd` or similar | the offline mirror is **per task**; this task wants an asset nobody mirrored | add it to `scripts/fetch-mirror.sh`, `make mirror`, then `make offline-check` for that task |
| `exceeded MJWarp limit` warnings in a scored run | `nconmax` too low; the sim dropped collisions | raise `sim.physics.solver_cfg.nconmax` in `corridor_env.py` and **re-score** — that run's numbers describe different physics |
| Reward climbing, `goal_arrival` 0.00, episodes pinned at the cap | the duck can't cover 5 m inside the clock (or the start is blocked) | `CORRIDOR_EPISODE_S` (default 45 s) and `corridor-eval`'s median time; check the launch pocket before touching reward weights |
| `field_boundary` is nonzero at all | the duck's shell crossed `HALF_W − 0.0555` — the lane edge is a termination, so a nonzero rate means the policy has not learned to stay centred, not that geometry leaked | look at `wall_touch` on TensorBoard (it should be falling before `field_boundary` does); `./scripts/wall-collision-probe.py` decides whether anything is pushing the duck out |
| "But the walls are right there in the viewport" | **nothing in this scene resolves contact against the duck except the ground.** Measured three ways: placed inside the wall geom it moves 0.017 m in three steps; placed inside the cone it stays put; yet props end ~1/3 of rollouts. Props are lethal by detection, not solid by pushback — this is upstream's design (contact = termination), and the lane's edges are rules for the same reason | do not try to fix this with USD: `PhysicsCollisionAPI`, `PhysicsMeshCollisionAPI` and a convex-hull approximation all land a geom in `mj_model` and still produce no contact. Prove it with `./scripts/wall-collision-probe.py` and `./scripts/prop-collision-control.py` before believing any asset-level claim |
| Two different checkpoints reach the **same** `best_x` | policies do not converge on the same furthest point by coincidence; something physical is standing in the lane (this project's instance: a wall asset authored with pre-permuted axes, which lay a slab across the lane at x≈-2.15 and made every checkpoint look frozen) | compare `crashed` too — a slab was 84-91% crashes vs 16% normal — then check the wall authoring in `corridor_env.py` before believing anything about the policy |
| A `[corridor]` line appears only once in a `play` log, however long the run | prints from a reward term are executed at CUDA-graph capture time; only a post-capture call reaches the log, so an in-env trace cannot stream under `play` | read it as the final cumulative state (the arithmetic closes: episodes × mean-length ≈ steps × num_envs) and use `corridor-train` + TensorBoard if a trend is needed, not `play` |
| A prim already exists at `/World/envs/env_0/…` | two scene entries shared one spawn config object | `copy.deepcopy` on assign (fixed in `corridor_env.py`; copy the pattern) |
| Newest checkpoint looks like `model_900.pt` when you trained 2,400 | rsl_rl counts from 0 and `ls | tail` is lexical | `find … -printf '%T@ %p\n' \| sort -n \| tail -1`, which the scripts already use |
| Console `Mean reward` doesn't equal the sum of `Episode_Reward/*` | it doesn't; internally consistent, don't reconcile them | read `Episode_Reward/goal_arrival` and `corridor-eval` instead |
| GPU not released after a pod delete | scheduling/handback, proven separately by `svc-check` | `microk8s kubectl -n microduck-gym delete pod -l app=microduck-station`; confirm `make svc-check` passes before the next block |

## 8. Rollback ladder

Cheapest first, and stop at the first one that works:

1. Re-run the script. Most "failures" are a missing `PYTHONPATH` or a busy GPU.
2. `microk8s kubectl -n microduck-gym delete pod -l app=microduck-station` — 90 s to come back, no
   data loss (runs and checkpoints live on the PVC, and `tasks/` is a read-only bind of the repo).
   The app label is `microduck-station`, not `station`; there is no selector that matches the
   deployment name.
3. `make station && make svc-check`.
4. Restore `/data/lab` from the last snapshot. Snapshots are on the **host** at
   `/srv/microduck/backup` (not inside the pod), written by `make backup`.
5. Previous image tag. The image is hard-coded in `k8s/station/station-pod.yaml` (twice: init
   container and station), so rollback means editing those two lines to the last known-good tag and
   `make station` — `make station IMAGE=…` does nothing, that variable is only echoed.
   This costs 10–15 minutes and is the last resort.

## 9. Hard rules

* **No `svc-check` while anything is training.** It scales the station.
* **No timing claims with the GUI open.** Nothing about that is fatal, but the s/iter you measure is
  not the s/iter you ship.
* **Don't edit task code during the event.** `/data/lab-tasks` is a read-only bind of the repo, so
  you can't anyway — which is a feature: a participant's block is not the place to change physics.
* **`DUCK_CLEARANCE` stays 0.30 m.** The duck's collision envelope measures 0.111 m wide, so this is
  deliberately generous: it pays for stride splay and control wobble, both unmeasured.
* **One geometry chain, three consumers.** That same envelope gives the lane edge (`HALF_W − 0.0555 =
  0.5445`, where `lane_exit` fires), the start of the wall penalty (`HALF_W − 0.30 = 0.30`), and the
  validator's passability answer. Change one and you have changed the promise made in the editor; do
  all three or none.
* Every claim you make to the audience needs a command that reproduces it. That is what
  `corridor-eval`, `make corridor` and `make p5-dryrun` are for.

## 10. Log for the post-event report

Per block: course file (the JSON), checkpoint path, `corridor-eval` output line, iterations
completed, wall-clock, and any of §7's rows you hit. The JSON + checkpoint together mean every claim
from the day can be re-run the following week rather than remembered.
