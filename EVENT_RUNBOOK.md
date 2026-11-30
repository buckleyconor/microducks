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
| Fine-tune | ~20 min | Watch TensorBoard climb; participants fine-tune the station's **participant preload** on their own course | `make participant-block ITERS=240` — 2,048 envs, ~3.8–4.1 s/iter on the guided recipe, so ~16.4 min of gradient plus ~35 s boot, then the scorer runs. Read §2 before changing the count, and note that a 100-iteration crawl-band rehearsal did **not** raise arrivals while a 240-iteration fast band did (§5) |
| Watch it run | 3–5 min | Score the saved course and watch the duck take it in the viewport | `corridor-eval COURSE=…` then `gui-play` |

The lane is fixed by design (D10): 5.0 m long, 1.2 m wide. Walls cost reward as the duck encroaches on
them and end the episode if its shell crosses the line; props end it on contact. Both are rules, not
barriers — see the physics note in §7.

**What participants compete on, and what not to promise.** Arrival is now a real outcome, and it is the
number the participant card reports. The preload the participants start from finishes **54.6% ±2.6** of
episodes and crashes in **10.7%**; one pinned 240-iteration block lands **58–78% arrived,
7–24% crashed**; the grader the course is scored against finishes **76.8% ±2.6** and crashes in
**20.8%** (n = 1,010) — re-measured independently the same evening at 78.1% / 19.4% on n = 971, which is
what a parity check on another machine should land inside. All of that at crawl speed, which is the shipped
speed. Do not promise a duck that
*always* arrives, and do not promise it at a run: commanded at 0.32–0.40 m/s the same weights regress to
**25.1% arrived with 62.9% crashed**, which is why `CORRIDOR_DEST_SPEED` stays unset at the event (§5).

**A course's score is how badly it made the grader do** on a layout that still passes validation — the
card's own wording, not yours. Say it that way from the start, and say the sensor part too. The 2026-11-30
crash-frame instrumentation settled what the duck sees: the *ideal* ray on a crash frame returns a median
**0.06 m** — the ToF camera physically sees the prop it is about to hit — and `distance_to_image_plane`
answers with the **no-return sentinel on 100% of those frames**, because a return inside
`min_distance = 0.12 m` is discarded as a near-field artefact. The failure mode is not a blind sensor; it
is the one range that mattered being thrown away. On the *shipping* mount the median nearest return at
spawn is 0.28 m while the nearest prop is 0.90 m away, and 88% of returns land inside 0.6 m
(`notes/TOF-MOUNT.md`, reproducible in one command). The shipped policies are behind the **forward**
mount, where a prop enters and leaves the cone as the duck passes. Facilitator wording: *it has a
short-range rangefinder with a dead zone, and the dead zone is exactly where a collision happens.*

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
| 2,048 envs, course mode + the **guided fast-band recipe** (`DEST_SPEED=0.40`, `COURSE_MIX=0.25`, arrival-weighted) | **3.84–4.11** | 31.0 GiB | 280 iters = 19.2 min ✓ | **240 iters = 16.4 min ✓** (measured 2026-11-30 18:46 and 17:26, `rc=0`, zero dropped contacts; 40–64 s start-up; this is the participant block) |
| 1,024 envs, `nconmax=1024` | 25.60 | 28.9 GiB | ✗ | ✗ (buffer size itself is the cost) |
| 256 envs, `nconmax=400` | ~9 | — | — | — |

Two things follow, and neither is negotiable at the station. First: **in pool mode the block is 100
iterations at 2,048 envs, not 200** — course mode is a different budget, see the row above. Second: raising `nconmax` is not how you fix dropped contacts — doubling the buffer
halved the throughput (10.7 → 25.6 s/iter), because MJWarp pays for the buffer, not for the contacts. If a
run reports dropped contacts, the fix is to make the scene generate fewer of them, not to enlarge the
buffer.

**Read the third and fourth rows before you plan a block, because they change what the time buys.** The
10.70 figure is *pipeline* mode — a fresh validated course re-rolled per env per reset. A participant's
fine-tune is not that: `CORRIDOR_COURSE_FILE` pins one authored lane, and course mode runs at 2.97–4.11
s/iter depending on recipe, so a 240-iteration block fits the slot with room to spare.

What the extra iterations buy depends entirely on the commanded speed, and this is the single most
expensive measurement in the project. **Crawl band** (`CORRIDOR_DEST_SPEED` unset) fine-tuning regresses
with length: a 4-hour guided run went 46.4% → 18.2% → 2.4% → **0.0%** arrived across iterations 600–837,
with the mean reward falling 78 → 4 — it stopped crashing by stopping, and the episode-return histogram
showed every 45-second episode ending with the duck still walking. Four 240-iteration crawl-band blocks
(naïve seeds 42/43 from scratch, guided from scratch, guided warm from the then-grader) all scored
**0.0% arrived**. **Fast band** (`CORRIDOR_DEST_SPEED=0.40`) warm-started fine-tuning works: 240–280
iterations land 58–78% arrived, and the trained-at-0.40 duck still finishes 54–78% when scored at crawl,
which is why the event trains fast and ships crawl. Longer crawl blocks are not the lever; do not
schedule one.

Startup (Kit boot + scene build + newton compile) is **40–150 s** — 40–64 s on the 2026-11-30 blocks, up to
150 s on a cold image — and is *not* inside the ~17-minute block;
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
   then the run ends. Here is the catch, and it is the interesting part: the duck reads the world through
   an 8-by-8 time-of-flight rangefinder that refreshes fifteen times a second and **throws away anything
   closer than 12 cm** as near-field noise. We measured it — on the frame it crashes, the sensor really is
   returning 6 cm, and the reading is discarded before the policy ever sees it. You are not designing a
   maze it can read; you are designing what it discovers by touch."
3. "Green means passable: a duck that needs 30 cm of room can get from A to B. If it's red, the
   message tells you which prop is the problem and what to do about it — that message is produced by
   the same code the simulator uses, so it is not an opinion."
4. Note the pocket: **the first 0.8 m past the start line must stay clear.** The duck cannot back up
   or pivot in place, so a course that is technically passable and blocks the nose is not legal.
5. "Save when it's green. Then you train, and then we watch it."
6. During training: point at the TensorBoard curve, and say out loud what the axes are. Under the pinned
   participant recipe the duck is paid for **new ground** (+40 per 10 cm never reached before), for passing
   waypoints on the lane (+25), and for finishing (+100); it is charged a little for wall encroachment, a
   little for time, and 30 for crashing. Do not narrate `Mean reward` as progress — on 2026-11-30 the return
   fell from 78 to 4 while the duck got *worse*, and on the working blocks the return moves for reasons that
   have nothing to do with the course. `Episode_Reward/goal_arrival` and the scored arrival rate are the
   axes that mean what people think they mean. Open `http://<node-internal-ip>:<traefik-nodePort>/tensorboard/` — on this box
   `http://192.0.2.10:30093/tensorboard/`. The nodePort is a reinstall casualty, so re-derive it with
   `make svc-check` (line "GET <base>/ -> 200" prints the URL it probed) rather than trusting this one. Note the
   path: TensorBoard runs with `--path_prefix=/tensorboard`, so the bare root answers **404** — that is
   not an outage, and `make tb` prints the working localhost URL for the same reason.
7. On the run: run `./scripts/course-score.sh <name> <course> --block <Bn>` and read the card out —
   how far the duck got, how it died, and the score out of 100. State the score before the video.
8. When it crashes — roughly one block in five ends that way (7–24% across five measured blocks) — that is
   the lesson rather than the failure. One line, no apologising: "its rangefinder discards anything closer
   than 12 cm as noise, and 12 cm is exactly where a crash happens — we measured the sensor returning 6 cm
   on a crash frame and throwing the reading away. Observation bounds policy."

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

**Measured caveat, added 2026-11-30, before anyone defends the 60%.** The 60-on-progress term was written
when the graded duck arrived ~17% of the time on a 4 cm course and ~99% on a 26 cm course — a wide axis to
grade on. The second-generation grader compresses that axis: **73.9% ±2.8 arrived at 4 cm of clearance,
76.8% at 8 cm, 81.8% ±2.4 at 19 cm, 98.2% ±0.8 at 26 cm** (128 envs, crawl, seed 7; `./scripts/arrival-curve.py`
rebuilds it from `results.csv`). The flat bottom is real, not a scoring artefact — its crash rate spans
20.9% → 0.4% over the same four lanes, so the duck is still failing, just later and further down the lane.
Expect the card's 60-point term to discriminate less than it used to, and lean on the crash and arrival
figures when a team argues their course is hard. See §8 for the re-weighting decision this is waiting on.

**One reference policy for everybody.** Courses are graded by the same checkpoint. Grading each course with
its author's own trained policy would rank training runs, not courses, and two participants with identical
layouts would get different scores. Participants still train and watch their *own* duck; that's the fun
part. The board is the grader, and it is deliberately *not* the policy participants train from.

The grader is a frozen artifact, not a path somebody remembers:

```bash
make house                      # what is CURRENT (grader) and WARM_START (preload), plus the ledger
make house CKPT=<ckpt> ITERS=877 MOUNT=forward NOTE="why"   # freeze a new one (goes CURRENT)
make house USE=20261130T184620Z                            # re-point CURRENT at an earlier freeze
```

`freeze-house.sh` refuses a policy that was trained on one fixed course — such a policy has rehearsed a
single layout and would grade every course against a duck that has seen that homework. The ledger keeps
every frozen policy with its iteration count, ToF mount and note, and `course-score.sh` reads the **mount**
column from it: a policy is scored behind the sensor it was trained behind, and an operator shell exporting
a different `CORRIDOR_MOUNT` is refused rather than silently grading a different robot. Freezes are
append-only and never auto-promote: a new policy becomes the grader only by an explicit freeze, and
rollback is `make house USE=<timestamp>`, which re-points `CURRENT` and records the re-point (§6b).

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
GRADER=$(./scripts/house-current.sh)                    # CURRENT frozen policy = the grader
PRELOAD=$(./scripts/house-current.sh WARM_START)        # the policy participants train FROM (one block behind)
# CORRIDOR_COURSE_FILE is the knob that makes "fine-tune on their own course" true. Leave it out and the
# block still runs, still prints plausible reward curves, and trains on the random pool instead -- 17 good
# minutes that are not the 17 minutes the agenda promised. It reaches the pod because corridor-train.sh
# forwards every CORRIDOR_* (see lib-corridor-env.sh), and that claim is checked, not assumed:
#   CORRIDOR_COURSE_FILE=/data/lab/courses/jane.json ./scripts/knob-forward-check.sh CORRIDOR_COURSE_FILE

# THE PARTICIPANT BLOCK. Run the script; do not hand-type the recipe. Two blocks were lost on 2026-11-30
# to hand-typed invocations that dropped one knob and measured 0.0% arrived while looking completely
# healthy. `make participant-block` pins the warm start to WARM_START and its ledger mount, the fast band,
# the reward shape, the 75% authored-lane / 25% pool mix, scores the result at the shipped crawl speed on
# the authored lane at 128 envs, refuses to start if WARM_START == CURRENT (nobody should beat the grader
# with the grader), refuses a busy GPU, and prints what to expect. It has no code path to freezing.
make participant-block ITERS=240 COURSE=/data/lab/courses/jane.json

# Why this recipe and not the earlier ones, because participants ask and because it is the difference
# between a block that improves and one that quietly unlearns:
#   * DEST_SPEED=0.40 during training. The duck needs lateral authority to dodge, and the crawl band never
#     demands any: four crawl-band 240-iteration blocks scored 0.0% arrived (two from scratch, one guided,
#     one warm from the then-grader), and a 4-hour crawl run went 46.4% -> 18.2% -> 2.4% -> 0.0% across
#     iterations 600-837. Training fast and shipping crawl is the only working condition measured.
#   * REW_FAIL=-30 REW_RISK=-4. FAIL=-10 left arrival worth 1.6x a no-crash lifetime, and the C-shaped
#     fine-tune trained 300 iterations without scoring a single arrival (`goal_arrival` 0.0000 every
#     iteration) while crash-suppression grew unopposed.
#   * COURSE_MIX=0.25 — 75% the participant's lane, 25% the random pool, so 2,048 copies of one geometry
#     cannot memorise a lane. (The knob is the *pool* fraction; 0.25 is not "25% of your course".)
#   * VRAM: these blocks peak at **31.0 GiB**. The "61.9 GiB" warning that used to sit against this recipe
#     was an attribution artefact — the sampler reads device-wide usage and a viewer was sharing the slice.
#   * Checkpoint selection beats iteration count: the 11-30 fast run's model_598 froze against the start
#     wall (0.0% arrived, furthest +0.20 m) while model_400 from the same run arrived twice.

# Scoring always names its checkpoint. `auto` (newest checkpoint) is a development convenience and it bit
# once already: mid-run it resolves to model_0.pt, i.e. iteration zero of an untrained policy, which scores
# as a plausible arrival rate of nothing and reads like a result.
# seed-derived lane, comparable across courses:
./scripts/corridor-eval.sh $HOUSE 8 180 7
# the participant's own course:
COURSE=/data/lab/courses/jane.json ./scripts/corridor-eval.sh $HOUSE 4 150

# watching it in the viewport. `make watch` grades with the frozen grader and resolves its ToF mount
# from the ledger, so what the audience sees is the policy the score came from. For a small room, NUM_ENVS=1
# or 2 — env origins are ~14 m apart, so more tiles means a duck the size of a pixel. For a *recording*, a
# wider grid is the point: NUM_ENVS=36 with CAM_SWEEP=1 gives a scripted camera that follows the env-0 duck
# down the lane, pulls back, trucks along the tile row and eases back in, then releases the camera to the
# mouse after CAM_SWEEP_CYCLES passes. Manual panning while it runs loses to the script — it writes the
# viewport camera every other step.
make watch COURSE=/data/lab/courses/jane.json NUM_ENVS=2 RUNSECONDS=180
DISPLAY=:0 CKPT=$GRADER COURSE=/data/lab/courses/participant-demo.json \
ENVS=36 SECS=2700 CAM_SWEEP=1 CAM_CYCLE_S=42 CAM_SWEEP_CYCLES=20 make gui-play
# Close the viewer with `pkill -f gui-play.py` (inside the pod). Killing the `isaaclab -p` wrapper by its
# full command line leaves Kit alive as an orphan holding ~31 GiB, and the next participant's block OOMs.
# a participant's own policy instead of the grader, same viewport:
CKPT=/workspace/isaaclab/logs/rsl_rl/<run>/model_239.pt COURSE=/data/lab/courses/jane.json ./scripts/gui-play.sh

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

## 6b. Grader vs preload: which policy is which, and how to change it without an argument

**Two policies are frozen for the event, and the difference between them is what a participant is allowed
to touch.** `CURRENT` grades; `WARM_START` is what participants train from, and it is deliberately one
block *behind* the grader. Handing participants the grader as their init would mean their one block starts
at the ceiling and produces a 20-point-looking regression — the second-generation policy finishes 54.6%
as a preload, 78.2% after one block on the same recipe, and it beats the first-generation grader outright;
freezing it as both would have left the room starting near the ceiling and finishing below it.

| | `20261130T184620Z_model_877.pt` (**WARM_START**) | `20261130T202117Z_model_1156.pt` (**CURRENT**, the grader) |
|---|---|---|
| generation | 2nd — fast band, warm from the 1st-generation grader | 3rd — same recipe, next seed |
| ToF mount | `forward` (from the ledger) | `forward` (from the ledger) |
| `participant-demo`, crawl, 128 envs | **54.6% ±2.6 arrived, 10.7% crashed** (pooled, seeds 7/11) | **76.8% ±2.6 arrived, 20.8% crashed (n=1,010)**; independent re-run the same evening 78.1% / 19.4% (n=971) |
| unseen lane (`medium-lane`, +0.19 m) | 72.2% ±3.1 arrived, 13.0% crashed | 81.0% ±2.4 arrived, 16.2% crashed |
| commanded at 0.32–0.40 m/s | not measured on this weight; the family regresses hard | **25.1% ±2.5 arrived, 62.9% crashed — do not ship this speed** |

`scripts/participant-block.sh` refuses to run when the two pointers name the same file, and prints both
roles on every success. Freeze discipline: a candidate becomes `CURRENT` only after it beats the current
grader at 128 envs on two scoring seeds *and* transfers to an unseen lane (`make house CKPT=… ITERS=…
MOUNT=forward NOTE=…`). Freezes are append-only; nothing auto-promotes. Rollback is
**`make house USE=<timestamp>`**, which re-points `CURRENT`, carries the original mount out of the ledger,
and appends a `RE-POINTED` row rather than rewriting history. Hand-editing `CURRENT` is how a room ends up
grading one duck and calling it another.

**What the fine-tune actually initialises.** A participant block loads the *policy* weights only, and the
frozen policies are themselves fine-tunes whose actor/critic started from the upstream walker. The gait is
not re-learned during the block, and the reward-shape and speed knobs the event uses differ from the ones
the shipped walker was produced with — so quote the walker's headline numbers as pedigree, not as a target
for this task.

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
| `arrived` is ~0% on a **crawl-band** fine-tune that has run a while | the duck un-learned the lane: a 4-hour guided crawl run went 46.4% → 18.2% → 2.4% → 0.0% arrived across iterations 600–837, mean reward 78 → 4, and every 45-second episode ended with the duck still walking. It stopped crashing by stopping | treat a long crawl block as failed, not unfinished. Run the pinned fast-band block (`make participant-block`) and re-score the earlier checkpoints from the same run before drawing any conclusion |
| `arrived` reads ~1% for a duck that clearly reaches B on screen | the arrival threshold was 0.10 m while the navigation command parks the duck at its `destination_tolerance` of 0.20 m — arriving by command is *sufficiently close*, so finishing was reachable only by coasting. Fixed 2026-11-30 by deriving the threshold from the command (startup prints `arrival threshold: x >= 2.30 m (tolerance 0.20, = the command stop radius)`); an older checkout still defaults to 0.10 m and will under-report ~46% finishers as 0.9% | check the startup print, or pin it: `CORRIDOR_ARRIVE_TOL=0.20` (metric only) / `CORRIDOR_STOP_RADIUS=0.05` (make it walk to the line — moves the arrival line, so don't mix the two in one comparison) |
| `Episode_Reward/goal_arrival` is 0.0000 all run and `Episode_Termination/arrived` climbs | arriving was registered as a *termination*, so Isaac read it as a failure: no arrival bonus paid, and `terminated_penalty` (weight −30) charged every finish. Upstream has the same bug in `NavGoalReached` | fixed 2026-11-30 (`time_out=True`). Check `Episode_Reward/goal_arrival` is nonzero and reaching-B fraction matches the scorer; if you have an old fine-tune that "never scored an arrival", it never *could* have |
| A hand-typed fine-tune recipe scores 0.0% arrived while looking completely healthy | a dropped knob — most often `CORRIDOR_DEST_SPEED` (crawl band) or `CORRIDOR_MOUNT=forward` | run the block through `make participant-block`; it pins the recipe and refuses a missing preload, a mismatched mount and a busy GPU |
| A 32-env score makes one checkpoint look like the winner | at 32 envs × 180 s there were 374 closed episodes and *two* arrived policies; `model_400` looked strongest at 32 envs and came third of four when measured over 1,341 episodes. One arrival on a small n is noise, not a peak | score at 128 envs before believing it. `course-score.sh` prints the sample size and the percentage one arrival would be |
| `mean_reward` falls during a block that is clearly improving | the cheap reward was replaced by the expensive one: the crawl collapse was 48.50 → 6.38 mean reward while furthest went +1.87 → +0.10 m, and the opposite shape happened on the working block. RL return is not the improvement metric here | read `Episode_Reward/goal_arrival` and the scored arrival rate, not the return |
| A course scores very differently under two graders | the grader's personality dominates — the same course scored 28/100 under the cautious blind policy and 37/100 under the bold forward-mount one | that is why exactly one frozen policy grades the board (`make house`), and `course-score.sh` reads its ToF mount from the ledger and refuses a mismatch |
| Newest checkpoint looks like `model_900.pt` when you trained 2,400 | rsl_rl counts from 0 and `ls | tail` is lexical | `find … -printf '%T@ %p\n' \| sort -n \| tail -1`, which the scripts already use |
| A pile of `[isaaclab] <defunct>` after a kill | zombies are what SIGKILL leaves when the parent `bash -lc` has already exited; they hold no GPU memory and do not trip the eval busy-guard, which matches the training command rather than the interpreter | decide from `nvidia-smi`, not `ps`. Ignore them, or restart the pod via `svc-check` — **destructive to in-flight runs** |
| Console `Mean reward` doesn't equal the sum of `Episode_Reward/*` | it doesn't; internally consistent, don't reconcile them | read `Episode_Reward/goal_arrival` and `corridor-eval` instead |
| GPU not released after a pod delete | scheduling/handback, proven separately by `svc-check` | `microk8s kubectl -n microduck-gym delete pod -l app=microduck-station`; confirm `make svc-check` passes before the next block |
| A viewer session will not die, or the next run OOMs after one closed | killing the `isaaclab -p /tmp/gui-play.py` command line kills the wrappers and leaves **Kit alive as an orphan holding ~31 GiB**; `kubectl logs` then shows a live arrival counter that no process owns | stop viewers with `pkill -f gui-play.py` and confirm with `nvidia-smi --query-compute-apps`. `ps` is not the check |
| Peak VRAM reads 61.9 GiB for a config documented at 31.0 | the sampler reads device-wide usage and a GUI was sharing the time-sliced slice — not the recipe. The quiet-GPU peak for the guided block is 31.0 GiB | never score peak VRAM, or run a scoring cell, while a viewer holds the device. Read the `peak_vram_mib` column of `results/train-timing.tsv` only from blocks run alone |
| You cannot pan or orbit the viewport during a recording | `CAM_SWEEP=1` writes the viewport camera state every other step, so mouse drags lose | let it print `SHOT done -- camera released`, or run the viewer without `CAM_SWEEP` for interactive panning |

## 8. Rollback ladder

Cheapest first, and stop at the first one that works:

0. **The grading is what's wrong, not the station.** `make house USE=<timestamp>` re-points `CURRENT` at an
   earlier freeze, carries its mount out of the ledger and appends a `RE-POINTED` row. Drill it before the
   event, not during: the last rollback you rehearsed is the one that still works.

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

* **Crawl is the shipped speed.** `CORRIDOR_DEST_SPEED` stays unset for scoring and for the audience. Fast
  is a *training* condition: the same weights regress from 76.8% to 25.1% arrived when commanded to run.
* **The grader is not the preload.** `CURRENT` grades, `WARM_START` is what participants train from, and
  they are different files on purpose. `participant-block.sh` refuses to run if they match.
* **Run blocks through `make participant-block`.** Two blocks were lost to a hand-typed recipe that dropped
  one knob and measured 0.0% arrived while printing healthy-looking curves.
* **Decide at 128 envs.** At 32 envs one arrival is 0.3% of the sample; a checkpoint that looked like the
  winner at 32 came third of four at 1,341 episodes. This is not a cost: the rollout is capped by wall time,
  so 128 envs closes ~970 episodes in the same ~5.5 minutes a 32-env card takes (measured 2026-11-30,
  332 s wall for the grader's card, n = 971).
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
