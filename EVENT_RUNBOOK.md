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
| Fine-tune | 15–18 min | Watch TensorBoard climb; participants fine-tune the station's **house policy** on their own course | `CORRIDOR_COURSE_FILE=… CKPT=$(./scripts/house-current.sh) corridor-train.sh station-gui 100`, 2,048 envs — measured 2.97 s/iter in course mode, so 100 iters is ~5 min of GPU plus ~1 min start-up, and the block has slack or ~300 iterations in it; read §2 before changing the count, and note the 100-iteration rehearsal did not raise arrivals |
| Watch it run | 3–5 min | Score the saved course and watch the duck take it in the viewport | `corridor-eval COURSE=…` then `gui-play` |

The lane is fixed by design (D10): 5.0 m long, 1.2 m wide. Walls cost reward as the duck encroaches on
them and end the episode if its shell crosses the line; props end it on contact. Both are rules, not
barriers — see the physics note in §7.

**What participants compete on, and what not to promise.** Not arrival. On this chassis the duck's head
sensor does not report the props it collides with: measured median nearest return at spawn is 0.28 m while
the nearest prop is 0.90 m away, and 88% of returns land inside 0.6 m (`notes/TOF-MOUNT.md`, reproducible
in one command). A duck trained for a full block reaches B on roughly one episode in eight and ends about
half its episodes by hitting something. That is not a broken station — it is the measured behaviour of a
robot whose observation does not contain the thing it has to avoid, and the activity is built around it:
**a course's score is how badly it made that duck do, on a layout that still passes validation.** Say it
that way from the start. "Watch your duck learn to avoid your props" is a promise this station cannot keep,
and an audience notices inside thirty seconds.

## 2. Timing arithmetic, so the training block is chosen and not hoped for

**Read this section again if you learned the numbers before 2026-11-29.** The 4.3–5.5 s/iter figures that
used to sit here were real measurements of a lane that did not exist: props were being placed 1.4 m away
from where the validator approved them (`notes/STATE.md`), and unused props were parked six-deep on a
single point, so most of the contact load in those runs was a pile of trash cans outside the lane and the
solver was quietly dropping the collisions it did compute. Both are fixed. What follows is measured with
**zero** `exceeded MJWarp limit` warnings, which is the only kind of run worth quoting.

Measured on this station (DC-96Q vGPU slice, corridor task, fixed lane seed 7, forensics off):

| Config | s/iter | peak VRAM | 200 iters | 100 iters |
|---|---|---|---|---|
| 2,048 envs, `nconmax=400`, valid contacts | **10.70** | 31.0 GiB | 35.7 min ✗ | **17.8 min ✓** |
| 2,048 envs, **course mode** (`CORRIDOR_COURSE_FILE`, one authored lane) | **2.97** | 31.0 GiB | — | **5.0 min ✓** (measured 2026-11-29 20:26, fine-tune off the house policy, `rc=0`, zero dropped Newton contacts; 56 s start-up) |
| 1,024 envs, `nconmax=1024` | 25.60 | 28.9 GiB | ✗ | ✗ (buffer size itself is the cost) |
| 256 envs, `nconmax=400` | ~9 | — | — | — |

Two things follow, and neither is negotiable at the station. First: **in pool mode the block is 100
iterations at 2,048 envs, not 200** — course mode is a different budget, see the row above. Second: raising `nconmax` is not how you fix dropped contacts — doubling the buffer
halved the throughput (10.7 → 25.6 s/iter), because MJWarp pays for the buffer, not for the contacts. If a
run reports dropped contacts, the fix is to make the scene generate fewer of them, not to enlarge the
buffer.

**Read the third row before you plan a block, because it changes what the time buys.** The 10.70 figure is
*pipeline* mode — a fresh validated course re-rolled per env per reset. A participant's fine-tune is not
that: `CORRIDOR_COURSE_FILE` pins one authored lane for all 2,048 envs, and that run measured 2.97 s/iter
with no dropped contacts, i.e. roughly **300 iterations inside the 15–18 minute budget, not 100**. Why it is
3.3× faster is *not* established here — plausible candidates are the per-reset re-roll and the episode mix,
and the measurement stands regardless. What is also measured, and is the reason not to just raise the
number on faith: a 100-iteration fine-tune on `participant-demo.json` left `arrived` at 0.0% both before
and after, while crashes went 25.5% → 0.0% and the furthest point fell from +0.10 m to −0.33 m. It stopped
crashing by stopping. Longer blocks are the obvious lever and the one to test on stage-adjacent hardware
before promising them, not during the event.

Startup (Kit boot + scene build + newton compile) is **90–150 s** and is *not* inside the 15–18 minutes;
`train-warm.sh` reports s/iter against completed iterations and prints its own `num_envs` header, which is
how a "1,024-env probe" that was silently training 2,048 got caught.

**Never train with `CORRIDOR_FORENSICS=1`** — the monitor's diagnostic blocks run on every step of every
environment and cost roughly half again as much. `corridor-eval.sh` turns them on by default; training must
not, and `make knob-check` shows whether it is sitting exported in your shell.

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

While the editor is open, press **MicroDuck Gym → Validate course** and **MicroDuck Gym → Course summary**.
Two dialogs with readable text is the whole authoring path working; the app starting is not the check. If the
menu is missing, `AUTOTEST=1 ./scripts/gui-course.sh` will name the failure, and §6 (JSON authoring) is the
fallback rather than a fight with Kit in front of a queue.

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
   then the run ends. Here is the catch, and it is the interesting part: the duck's depth sensor sits 13 cm
   off the floor and its returns stop at about half a metre. It does not see your traffic cone until it is
   inside it. You are not designing a maze it can read — you are designing what it discovers by touch."
3. "Green means passable: a duck that needs 30 cm of room can get from A to B. If it's red, the
   message tells you which prop is the problem and what to do about it — that message is produced by
   the same code the simulator uses, so it is not an opinion."
4. Note the pocket: **the first 0.8 m past the start line must stay clear.** The duck cannot back up
   or pivot in place, so a course that is technically passable and blocks the nose is not legal.
5. "Save when it's green. Then you train, and then we watch it."
6. During training: point at the TensorBoard curve, and say out loud what the axes are. Reward is
   metres progressed minus encroachment on the walls and the odd crash; the arrival term is the one
   that matters. Open `http://<node-internal-ip>:<traefik-nodePort>/tensorboard/` — on this box
   `http://192.0.2.10:30093/tensorboard/`. The nodePort is a reinstall casualty, so re-derive it with
   `make svc-check` (line "GET <base>/ -> 200" prints the URL it probed) rather than trusting this one. Note the
   path: TensorBoard runs with `--path_prefix=/tensorboard`, so the bare root answers **404** — that is
   not an outage, and `make tb` prints the working localhost URL for the same reason.
7. On the run: run `./scripts/course-score.sh <name> <course> --block <Bn>` and read the card out —
   how far the duck got, how it died, and the score out of 100. State the score before the video.
8. When it crashes, which it will about half the time, that is the lesson rather than the failure. One
   line, no apologising: "it never saw that trash can — its sensor stops at half a metre, so no amount of
   training could teach it to avoid something it was never told about. Observation bounds policy."

### Where the buttons are, and the two things they will ask about

The editor's verbs are in the **menu bar** (`MicroDuck Gym`), not in a side panel — this image cannot paint a
floating omni.ui window at all, and the menu plus dialogs is the surface that works (`notes/STATE.md`). Say
where to look before they start hunting. It opens looking down the lane, which is the view to lay a course out
in; *View: overhead, whole lane* goes back there if the camera wanders.

- **"The drawers came apart when I moved them."** Nothing broke: they clicked a sub-mesh and the gizmo moved
  the cabinet away from its wheels. *MicroDuck Gym → Re-select last prop for the gizmo*, then drag again. The
  editor also re-selects the whole prop after every placement from the slot menus.
- **"There are objects outside the course."** There are not any more — the 21 prop variants the scene has to
  keep alive (deleting them changes the observation width and breaks checkpoint loading) are hidden, so what is
  on screen is the course.
- **Kerb height, if someone measures it.** The editor draws an 0.18 m wall; the simulator runs 0.30 m. Walls
  stop nothing in either case, but the wall is a ToF ray target, so the simulator keeps the height the frozen
  policies were trained behind. Authoring may look different from the run; the run may not differ from what its
  grader learned.

## 4b. What a course is scored on

Two numbers, because they answer two different questions, and conflating them is how a leaderboard ends up
ranking luck.

**Before training — the preview.** `course-score.sh` stage 1 runs the validator and reports the route
length, the tightest gap on the A→B line, and the margin over the duck's clearance, with a verdict
(needle / tight / open). It is computed by `tasks/microduck_gym/corridor.py`, the same code that decides
green-or-red and the same code the simulator refuses illegal courses with, so the preview can't disagree
with the light. It costs about a second and catches launch-pocket violations before anyone spends 17
minutes finding out.

**After training — the card.** Measured on a scored rollout of that course:

```
score = 100 × ( 0.60·(1 − progress) + 0.25·crashed + 0.10·lane_exit + 0.05·(1 − arrived) )
```

`progress` is how far the duck's nose got as a fraction of the lane; the three rates come from the same
rollout. Sixty percent on where it got to, because that is what a good course should control; twenty-five
on whether it hit something; ten on whether it left the lane; five on finishing at all, so a course that
lets the duck through still scores poorly even when it dies on the clock. Nothing is tuned per event and a
facilitator can explain it in one breath while the video plays.

**One reference policy for everybody.** Courses are graded by the same checkpoint. Grading each course with
its author's own trained policy would rank training runs, not courses, and two participants with identical
layouts would get different scores. Participants still train and watch their *own* duck; that's the fun
part. The board is the house policy.

The house policy is a frozen artifact, not a path somebody remembers:

```bash
make house                      # what is CURRENT, plus the provenance ledger
make house CKPT=<ckpt> ITERS=600 MOUNT=forward NOTE="why"   # freeze a new one (goes CURRENT)
```

`freeze-house.sh` refuses a policy that was trained on one fixed course — such a policy has rehearsed a
single layout and would grade every course against a duck that has seen that homework, which is why house
policies are trained on the random pool. The ledger keeps every frozen policy with its iteration count, ToF
mount and results, and `course-score.sh` reads the **mount** column from it: a policy is scored behind the
sensor it was trained behind, and an operator shell exporting a different `CORRIDOR_MOUNT` is refused rather
than silently grading a different robot. Two frozen policies are on the station today and swapping CURRENT
between them is one command — see §6b.

Every card also lands as a row in `/data/lab/results.csv` with the course file, the checkpoint and the
seed next to the numbers, so a score challenged at 8pm can be re-run at 9pm.

## 5. Command card

```bash
# authoring -- native viewport, verbs in the MicroDuck Gym menu bar (validated 2026-11-29: menu host
# installs, dialogs render and dismiss, drag reads back to 0.0 m, save refuses an illegal course, and the
# saved file reloads and validates). The floating panel that used to be here cannot paint on this image;
# do not go looking for it, and do not re-add it.
make gui-course OPEN=/data/lab/courses/jane.json SAVE=/data/lab/courses/jane.json MINUTES=12
AUTOTEST=1 ./scripts/gui-course.sh        # same path, driven and asserted, ~2 min, no eyes needed
# proven authoring path: edit the JSON, preview it against the validator, then score it
python3 scripts/course-score.py preview --course-file /data/lab/courses/jane.json

# One block of training. 100 iterations at 2,048 envs is ~17 min of training plus 90-150 s of startup.
# It is a FINE-TUNE: cold 100-iteration runs score mean_speed 0.01-0.03 m/s and arrived=0%, so starting
# from scratch on stage produces a duck that shuffles, and that looks like the station failing.
# Ask for the path; do not write one down. Frozen policies are timestamped, so a typed
# /data/lab/policies/house/model_599.pt is a file that has never existed, and train-warm.sh now refuses
# a warm-start path that isn't a file rather than dying two minutes into the run.
HOUSE=$(./scripts/house-current.sh)                     # CURRENT frozen policy (trained on the RANDOM pool)
# CORRIDOR_COURSE_FILE is the knob that makes "fine-tune on their own course" true. Leave it out and the
# block still runs, still prints plausible reward curves, and trains on the random pool instead -- 17 good
# minutes that are not the 17 minutes the agenda promised. It reaches the pod because corridor-train.sh
# forwards every CORRIDOR_* (see lib-corridor-env.sh), and that claim is checked, not assumed:
#   CORRIDOR_COURSE_FILE=/data/lab/courses/jane.json ./scripts/knob-forward-check.sh CORRIDOR_COURSE_FILE
# Shaped fine-tune -- the version that demonstrably improves a participant's own lane (measured 2026-11-29
# 22:31: furthest point 61% -> 98% of the lane and the first arrival on the course, 32 envs x 180 s, same
# mount both sides). Pay for new ground only, put reachable sub-goals on the lane, keep exploring, and do
# not train on 2,048 copies of one geometry. WARNING: this config peaked at 61.9 GiB, not the usual 31.0.
CORRIDOR_COURSE_FILE=/data/lab/courses/jane.json CKPT=$HOUSE \
CORRIDOR_REW_NEWGROUND=40 CORRIDOR_REW_WAYPOINT=25 CORRIDOR_REW_LIFE=-0.02 \
CORRIDOR_REW_ARRIVAL=100 CORRIDOR_REW_FAIL=-10 CORRIDOR_REW_RISK=-2 \
CORRIDOR_COURSE_MIX=0.25 CORRIDOR_PPO_ENTROPY=0.01 CORRIDOR_PPO_LR=1e-4 CORRIDOR_PPO_KL=0.02 \
  ./scripts/corridor-train.sh station-gui 200
# The old shape, left here so the difference is auditable. It made the duck go backwards: old shape, 300
# iterations, furthest point 42% of the lane and `goal_arrival` 0.0000 in every single iteration.
CORRIDOR_COURSE_FILE=/data/lab/courses/jane.json CKPT=$HOUSE ./scripts/corridor-train.sh station-gui 100
# Who grades what, because participants ask: the fine-tuned checkpoint is THEIR duck and it is what the
# viewport shows (gui-play / make watch with CKPT=<their run>). The leaderboard number is produced by the
# frozen house policy on their course, so a score ranks courses rather than training runs -- see §4b.

# Scoring always names its checkpoint. `auto` (newest checkpoint) is a development convenience and it bit
# once already: mid-run it resolves to model_0.pt, i.e. iteration zero of an untrained policy, which scores
# as a plausible arrival rate of nothing and reads like a result.
# seed-derived lane, comparable across courses:
./scripts/corridor-eval.sh $HOUSE 8 180 7
# the participant's own course:
COURSE=/data/lab/courses/jane.json ./scripts/corridor-eval.sh $HOUSE 4 150

# watching it in the viewport. `make watch` grades with the frozen house policy and resolves its ToF mount
# from the ledger, so what the audience sees is the policy the score came from. NUM_ENVS=1 or 2 only: env
# origins are ~14 m apart, so more tiles means a duck the size of a pixel. Close it with the window X -- the
# rollout pumps window events now, so it exits cleanly and says which of the two reasons it stopped.
make watch COURSE=/data/lab/courses/jane.json NUM_ENVS=2 RUNSECONDS=180
# a participant's own policy instead of the grader, same viewport:
CKPT=/workspace/isaaclab/logs/rsl_rl/<run>/model_99.pt COURSE=/data/lab/courses/jane.json ./scripts/gui-play.sh

# score AND record the trio (course, checkpoint, seed) + the numbers, one CSV row
./scripts/course-score.sh jane /data/lab/courses/jane.json --block B3          # preview, rollout, card
./scripts/log-result.sh jane --course /data/lab/courses/jane.json --block B3   # row only
make results                               # the whole table, on the PVC, survives pod restarts

# one-liners that save the evening
make task-sync            # is the pod running this code?
make knob-check           # are my CORRIDOR_* settings actually reaching the pod?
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

## 6b. Which grader is CURRENT, and how to change it without an argument

Two policies are frozen and both are defensible, so the choice is written down rather than remembered:

| | `20261129T085033Z_model_599.pt` | `20261129T085034Z_model_299.pt` (CURRENT) |
|---|---|---|
| ToF mount | shipping, i.e. what the real duck's head does | forward — a deliberate, labelled deviation |
| Reward | defaults | traversal-favouring (progress 12, arrival 80, risk −2, fail −10) |
| Trained | 600 iters, 2,048 envs, random pool | 300 iters, same |
| Reference lane | arrived 0%, crashed 50.0%, 0.05 m/s, best_x +1.49 | arrived 4.3%, crashed 66.0%, 0.08 m/s, best_x +2.40 |
| Same demo course | 28/100, duck reached 63%, crashed 2.5% | 37/100, duck reached 58%, crashed 25% |

The faithful one is honest and nearly inert: it cannot see props, so it stops in front of them, which makes
it a *blunt* instrument — most courses would score within a few points of each other. The forward one
engages, crashes informatively, and discriminates; the price is that the station is then describing a robot
whose head-mounted sensor is not the MicroDuck's. Whichever is CURRENT, say which one out loud before the
first block, because the number means a different thing under each.

## 7. Failure playbook

Each row is something that actually happened on this build, not a hypothesis.

| Symptom | What it really is | Do this |
|---|---|---|
| `Environment IsaacContrib-Corridor-MicroDuck doesn't exist` | the process didn't have `PYTHONPATH=/data/lab-tasks`, so the registration shim never ran | use the scripts, which set it; check `make task-sync` — if the mount is gone the pod is running the image's stale copy |
| ~89 `undefined symbol: pxrInternal_v0_25_11…`, exit 1 | something imported `pxr` before Kit started (the venv's USD 26.8 wins and Kit's 25.11 libraries can't load) | never launch a GUI through `isaaclab play` on this image; go through `isaaclab -p` (`make gui-play`, `make gui-course`) |
| Window opens, stage empty, clicks ignored | the cfg had no visualizer applied, so `sim.is_rendering` is False and Kit's event loop never pumps | `gui-play.py`/`gui-course.py` already call `validate_launch`; if you wrote a new entry point, copy that line |
| Run dies ~12 s in with `FileNotFoundError … default_ground_plane.usd` or similar | the offline mirror is **per task**; this task wants an asset nobody mirrored | add it to `scripts/fetch-mirror.sh`, `make mirror`, then `make offline-check` for that task |
| `exceeded MJWarp limit` warnings in a scored run | the scene is generating more simultaneous contacts than the buffer holds, so the sim dropped collisions | **do not just raise `nconmax`** — that buffer is paid for whether used or not (400→1024 took a 2,048-env run from 10.7 to 99 s/iter and 31 to 63 GiB). Find the contacts: this project's culprit was six *unused* props parked inside each other, producing 1,900 contacts/env in an empty lane. Then **re-score**: an overflowed run's numbers describe different physics |
| Reward climbing, `goal_arrival` 0.00, episodes pinned at the cap | check the launch pocket first, then whether the `arrived` termination is firing at all — upstream ships no arrival termination, which is how "all arrivals at 45.0 s" was read as a duck too slow for its own clock. finish time is measured, not inferred: runs that arrive do so at median 17–25 s inside a 45 s cap, and raising the cap to 120 s changed `arrived` from 0% to 0% | `corridor-eval` prints `finish_time:` separately from `median_finish_or_death`; only the first is a finish time. If nothing arrives at *any* clock, the duck is not slow, it is not going (`mean_speed`, `best_x`) |
| `crashed` sits at 40–60% and no retrain moves it | expected behind the shipping ToF mount: the sensor reports a disc of floor around the duck (nearest valid return ~0.3 m against a true nearest-prop gap ~0.9 m), so props are discovered by contact | measured, same 600 iterations and same lane: shipping mount 50.0% crashes, `CORRIDOR_MOUNT=forward` 15.4% and best_x 1.49→2.37 m. That is the observation, not the training. Score the course anyway — the crash is the participant's result |
| `crash_timing: instant=…` dominating | crashes inside the first second, with the duck still at the start line, are a reset-ordering transient: props land while the duck is still at its previous position. Not driving | quote `driven=`, not the raw crash rate, as a skill measure |
| Training takes ~25 min for 200 iterations instead of ~17 | `CORRIDOR_FORENSICS=1` leaked into the training shell; the monitor's diagnostic blocks cost ~50% per iteration at 2,048 envs | `make knob-check`, then unset it |
| A knob you set appears to do nothing | two experiments in this repo's history were run and interpreted on a baseline that silently dropped `CORRIDOR_DEST_SPEED` / `CORRIDOR_MOUNT`, because wrappers forwarded hand-picked names | `make knob-check`; forwarding now lives in one place (`lib-corridor-env.sh`), and a wrapper that bypasses it is the bug |
| `field_boundary` is nonzero at all | the duck's shell crossed `HALF_W − 0.0555` — the lane edge is a termination, so a nonzero rate means the policy has not learned to stay centred, not that geometry leaked | look at `wall_touch` on TensorBoard (it should be falling before `field_boundary` does); `./scripts/wall-collision-probe.py` decides whether anything is pushing the duck out |
| "But the walls are right there in the viewport" | **nothing in this scene resolves contact against the duck except the ground.** Measured three ways: placed inside the wall geom it moves 0.017 m in three steps; placed inside the cone it stays put; yet props end ~1/3 of rollouts. Props are lethal by detection, not solid by pushback — this is upstream's design (contact = termination), and the lane's edges are rules for the same reason | do not try to fix this with USD: `PhysicsCollisionAPI`, `PhysicsMeshCollisionAPI` and a convex-hull approximation all land a geom in `mj_model` and still produce no contact. Prove it with `./scripts/wall-collision-probe.py` and `./scripts/prop-collision-control.py` before believing any asset-level claim |
| Two different checkpoints reach the **same** `best_x` | policies do not converge on the same furthest point by coincidence; something physical is standing in the lane (this project's instance: a wall asset authored with pre-permuted axes, which lay a slab across the lane at x≈-2.15 and made every checkpoint look frozen) | compare `crashed` too — a slab was 84-91% crashes vs 16% normal — then check the wall authoring in `corridor_env.py` before believing anything about the policy |
| A `[corridor]` line appears only once in a `play` log, however long the run | prints from a reward term are executed at CUDA-graph capture time; only a post-capture call reaches the log, so an in-env trace cannot stream under `play` | read it as the final cumulative state (the arithmetic closes: episodes × mean-length ≈ steps × num_envs) and use `corridor-train` + TensorBoard if a trend is needed, not `play` |
| A prim already exists at `/World/envs/env_0/…` | two scene entries shared one spawn config object | `copy.deepcopy` on assign (fixed in `corridor_env.py`; copy the pattern) |
| `arrived` is 0% and the card looks like a broken station | at mean_speed 0.05–0.08 m/s the duck covers 58–63% of a 5 m lane before the clock, so **0% arrivals is the expected reading**, not a fault: three reference policies today all scored 0–4.3% | read the card as `best_x` + `crashed` (that is what it is weighted for). Quote `mean_speed` alongside any claim about why nothing arrived, or the claim will be about the clock and the clock is innocent |
| A course scores very differently under two graders | the grader's personality dominates: the same course scored 28/100 under the cautious blind policy and 37/100 under the bold forward-mount one | that is why exactly one frozen policy grades the board (`make house`), and why `course-score.sh` reads its ToF mount from the ledger and refuses a mismatch | rsl_rl counts from 0 and `ls | tail` is lexical | `find … -printf '%T@ %p\n' \| sort -n \| tail -1`, which the scripts already use |
| Newest checkpoint looks like `model_900.pt` when you trained 2,400 | rsl_rl counts from 0 and `ls | tail` is lexical | `find … -printf '%T@ %p\n' \| sort -n \| tail -1`, which the scripts already use |
| A pile of `[isaaclab] <defunct>` after a kill | zombies are what SIGKILL leaves when the parent `bash -lc` has already exited; they hold no GPU memory and do not trip the eval busy-guard, which matches the training command rather than the interpreter | decide from `nvidia-smi`, not `ps`. Ignore them, or restart the pod via `svc-check` — **destructive to in-flight runs** |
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
