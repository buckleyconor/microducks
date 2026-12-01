# MicroDuck Gym — event-day talk track

What to say, in what order, to whom, and what to do when the obvious questions arrive. This is the spoken
companion to `microduck_event_guide.md` (agenda and expectation setting) and `EVENT_RUNBOOK.md` (commands).
Every number quoted here is measured; `notes/STATE.md` and `/data/lab/results.csv` are where they come from.

Read §1 and §2 aloud more or less as written. Everything after that is a menu: use the segments the room
needs and skip the ones it does not.

---

## 1. The opening (2 minutes, verbatim-able)

> "You are going to build an obstacle course for a robot duck, fine-tune that duck on your course, and get a
> score out of 100 on the way out. Two things make this honest rather than a demo.
>
> First, the duck is not a video. It is a simulated robot with real physics — 2,048 copies of it run in
> parallel on one GPU, and every number you see comes from those runs, not from a slide.
>
> Second, the score is not produced by your duck. It is produced by a **grader** duck — a fixed policy that
> never changes during the day. Your duck is the fun part; the grader is the ruler. That is what makes two
> courses comparable, and it is also why a course that lets everything through scores badly."

Then the frame that stops the most common misunderstanding:

> "Nobody here teaches a duck to walk. The duck already walks — it took a serious amount of GPU time to teach
> it that. What you are doing is changing **what a competent duck can and cannot get through**, and measuring
> the difference. That is the actual job of a robotics person: not the gait, the world."

---

## 2. What has already been achieved (3 minutes, before they touch anything)

Say this as a list, because it is the answer to "so what took you so long?".

**The robot.** A MicroDuck chassis in simulation, with a frozen walking policy underneath — a pretrained
gait controller that turns velocity commands into joint positions. Participants never touch it. Their policy
only decides *where to go*.

**The world.** A 5.0 m × 1.2 m lane, walls on both sides, A to B. Four validated props — a traffic cone, a
cardboard box, a trash can, a bedside table — because those four have real collision geometry and authored
mass. Ramps and steps were in the original plan and were cut: they need assets nobody had authored, and a
prop with fake collision teaches the policy a lie.

**The sensor story, which is the whole lab.** The duck sees through an 8×8 time-of-flight rangefinder that
refreshes 15 times a second and **discards anything closer than 12 cm** as near-field noise. We measured the
frame it crashes: the sensor is returning 6 cm, which is true, and the reading is thrown away before the
policy ever sees it. So a duck cannot be taught to stop *at* the prop. It has to be taught to not need to.

**The judgement layer.** A validator (stdlib, no GPU) that refuses illegal layouts and predicts the tightest
gap in about a second — so the green/red light and the difficulty preview are the same code, not two
opinions. A scored rollout at 128 envs that produces a card in ~6 minutes. A results ledger that records, for
every frozen policy, which sensor mount it was trained behind, because mixing those silently grades a
different robot.

**Two frozen policies, and the gap between them is the point.**
The **preload** — the duck participants start from — finishes **54.6%** of runs and crashes in **10.7%**.
The **grader** — the ruler — finishes **76.8%**. That ~22-point gap is deliberate: it is the room a
participant has to improve in, and it is why we do not let them warm-start from the grader.

**The port to this hardware.** Everything above was built and measured on an RTX Pro 6000 station. This GB10
now reproduces the grader's number inside the band — **78.0% arrived / 19.4% crashed** over 3,072 episodes,
against 76.8% on the station — with the same task package, the same physics versions and zero dropped
contacts. What it does *not* have is the same speed: expect ~1.25× the clock time for the same training block.

If the room is technical, add one line: *"and the parts nobody sees — reward terms, arrival tolerance,
termination conditions — were each a bug that produced a plausible wrong number before it was fixed. The
ledger and the freeze/rollback exist because of that."*

---

## 3. Can participants load their model onto a physical MicroDuck and race it?

**No — and say so plainly, then explain why, because the "why" is the most interesting 90 seconds of the
day.**

Nothing is deployed to hardware at this event. There is no physical duck in the room and no download step at
the end. The race is a scored rollout on the same GPU: the room watches the duck attempt the course on a big
screen, and the card is the result.

Three honest reasons, in the order that lands:

1. **These weights are not the hardware duck's weights.** The published policies were trained behind a
   *forward*-facing ToF mount, which is not the configuration on the physical robot. That deviation was
   deliberate — it is what makes the corridor learnable — and it means the weights we ship describe a
   different sensor geometry from the one on the real chassis.
2. **A hardware-faithful duck does not even set off.** Mounted the way the real robot is, the policy finishes
   **0.0%** of runs — and it does not crash either (**5.1%**): mean speed **0.03 m/s**, median position
   **−0.81 m**, i.e. it stays in the launch pocket. The sensor returns nothing useful, so the learned behaviour
   is to stand still. Deploying that to a real robot would not be a demonstration, it would be eight ducks
   parked at the start line. The analysis is in `notes/TOF-MOUNT.md`; the deviation is a product decision, not
   a bug.
3. **The lab's value is the loop, not the chassis.** A physical race would need charging, calibration,
   a referee, floor space and luck. Here, a participant rewrites their layout and gets a *new, comparable
   number* six minutes later. That iteration speed is the thing you cannot do on a bench.

The forward-looking version, if someone is scoping a follow-on:

> "The pipeline does deploy — the same checkpoint format, the same command interface, the same scoring. What
> would have to change is the sensor story: a hardware-faithful mount, a retrain on it, and a near-field
> story that does not throw away the 12 cm where contact happens. That is a real project, and this lab is the
> part of it that de-risks everything except the last mile."

---

## 4. Run of show (60 minutes) — what to say in each segment

### 0–8 min — Orientation

Show the lane, the duck already running, and the sensor explanation from §1. Put these four lines on the
screen and leave them there:

- You start from a duck that finishes **55%** and crashes **11%**.
- After one block it very likely finishes **58–78%** and crashes **7–24%**. That is the result. A perfect duck
  is not.
- Nothing here makes the duck fast. Fast is a *training condition*: the same weights commanded to run drop to
  **25%** arrivals and **63%** crashes. Crawl is what ships.
- The rangefinder throws away anything closer than **12 cm**, and 12 cm is exactly where a crash happens. You
  are designing what it discovers by touch.

### 8–20 min — Course layout

Say where the buttons are before anyone hunts for them: the editor's verbs are in the **menu bar**
(`MicroDuck Gym`), not a floating panel — this image cannot paint one.

Three rules, in this order, because each one prevents a wasted block:

1. **Walls do not move.** 5 m by 1.2 m, A to B, three props from the four validated ones.
2. **The first 0.8 m past the start line stays clear.** The duck cannot back up or pivot in place. A course
   that is passable but blocks the nose is not legal.
3. **Green means passable** — a duck needing 30 cm of room can get through. Red tells you which prop is the
   problem, and that message comes from the same code the simulator uses. Save only on green.

Preview before training, always: it costs a second and reports the route length and the tightest gap. Say the
numbers out loud — "tightest gap 0.38 m, margin over the duck +0.08 m, verdict: tight" — because that
sentence is the lesson of the next 25 minutes.

### 20–45 min — Fine-tuning

Run the block from the script, never by hand:

```bash
./scripts/station-local.sh ./scripts/participant-block.sh 180     # GB10
./scripts/participant-block.sh 240                                # station (pod) — same block, timer's version
```

The wrapper is the only difference between the two machines: on a GB10 `station-local.sh` runs the pod-shaped
script against the host; on the station the script talks to the pod itself. 180 iterations here spends the
same 15–16 minutes the station's 240 does.

What to say while it runs:

> "It is being paid for new ground — 40 points per 10 cm it has never reached before, 25 for passing a
> waypoint, 100 for finishing. It is charged a little for wall encroachment, a little for time, and 30 for
> crashing. Watch `Episode_Reward/goal_arrival` and the arrival rate. Do **not** read the total reward as
> progress — we have watched the return fall from 78 to 4 while the duck got worse."

Also say the clock honestly: on this hardware the block is about **15.5 minutes of gradient plus ~30 s of
engine start-up**, then ~6 minutes to score. Do not promise 15 minutes of training in a 15-minute slot.

### 45–55 min — Score and watch

State the score **before** the video, and read the card in this order: how far it got, how it died, what it
scored out of 100. The formula is on the wall:

```
score = 100 × ( 0.60·(1 − progress) + 0.25·crashed + 0.10·lane_exit + 0.05·(1 − arrived) )
```

Then watch the grader attempt the participant's course, then watch the participant's own duck. The first is
the ruler, the second is the fun part.

### 55–60 min — Compare and land it

Line the cards up. Then ask the room the only question that matters:

> "Whose course held the grader back, and can you say why — in terms of clearance and the 12 cm the sensor
> throws away — rather than luck?"

A team that answers that question has done the lab.

---

## 5. What participants should watch out for (facilitator's list)

Hand these out as warnings, not as trivia. Each one cost a run to learn.

| Trap | What it looks like | What to do |
|---|---|---|
| Hand-typing the recipe | A block that trains happily, prints plausible curves, finishes at **0% arrived**. Two blocks were lost this way. | Always `participant-block.sh`. It pins the warm start, the command band, the reward shape and the lane mix. |
| Training at crawl speed | Four crawl-band blocks, including a four-hour one, scored **0.0% arrived**. | The script sets the fast band (0.32–0.40 m/s) for training. Grading is crawl. Do not "help" by removing it. |
| Reading total reward | Return moves for reasons unrelated to the course. | Read `goal_arrival` and the scored arrival rate. |
| Scoring while the viewer is open | Nothing fails; both numbers get quietly worse. | One GPU, one job. Close the viewer before a scored run. |
| Two blocks at once | Queue discipline breaks, both numbers are wrong. | One block at a time, one GPU. |
| Comparing cards across lanes or graders | Yesterday's number becomes today's mystery. | Cards are per-lane and per-grader. `house.csv` says which grader was current. |
| Expecting the duck to see the prop | It drives into things it cannot see, and it looks broken. | It is the design: near-field is discarded. This is the debrief, not a fault. |
| Ambitious course, never validated | Red light, no block, no card. | A legal simple course beats an illegal clever one. Move one prop, validate, train. |

---

## 6. What success looks like

**On the floor (say this at minute 8, check it at minute 55):**

- Every participant leaves with a **saved, validated course** and a **scored card**.
- Every participant has watched **their own duck** attempt **their own lane**.
- At least one team can explain their outcome — why their layout did or did not stop the grader — using
  clearance and the sensor's blind band, not luck.
- Scores sit in the measured band: **58–78% arrived, 7–24% crashed** for a warm block; the grader on a fair
  lane lands **~77–80%** with **~19%** crashes.

**A good day** looks like: cards that differ for reasons the room can articulate; one course that stops the
grader for a reason nobody predicted; a crash that a participant explains before the facilitator does.

**A bad day has these signatures** — recognise them fast, they are cheap to fix:

| Signature | Cause | Fix |
|---|---|---|
| Every card is 0% arrived | hand-typed recipe, or a crawl-band run | re-run `participant-block.sh`; score earlier checkpoints from the same run |
| The grader looks wrong / unbeatable | stale pointer or wrong mount | roll the grading policy back (`make house USE=<timestamp>`), check `house-current.sh` prints a path and the ledger mount |
| GUI will not start | this image's GUI path is fragile | author the JSON by hand, preview headless — the scoring path is unaffected |
| Running out of time | ambitious layouts | freeze one prop, validate, score: a legal card beats a beautiful course with no number |
| Two participants "training at once" | shared GPU | queue them; the second block is not slower, it is wrong |

---

## 7. Questions you will get, and short answers

**"Is the improvement real, or is it because you measured it kindly?"**
It is the same measurement before and after, by the same scorer, on the same lane and seed. The starting duck
is 54.6% ±2.6. Five separate warm blocks landed 58–78%. The grader came out of one of those blocks and scores
76.8% on the station, 78.0% here — independently reproduced.

**"Why not train from scratch? Isn't that more impressive?"**
Cold starts score 0.01–0.03 m/s and 0% arrivals. Teaching a walker to walk is a GPU-week job, and would eat
the entire event. The lab is honest about being a fine-tune, and the fine-tune is the part a customer can
actually reach in an afternoon.

**"Why only three props?"**
Because those four have authored collision geometry and mass. A prop with fake collision produces a duck that
looks like it should dodge and does not.

**"Why does my course score badly even though it looks easy?"**
Usually the opposite of what people expect: an easy course lets the grader through, and the card rewards
progress *denied*. Clearance and the 12 cm blind band decide it, not how busy the lane looks.

**"Can we run this on our own hardware?"**
The pipeline, yes — same checkpoint format, same scoring, and the deployment walkthrough is in
`microduck_gb10_deployment_guide.md`. The timings move: on a GB10 it is ~1.25× the station's clock time per
block, and the agenda should be re-planned from the measured s/iter, not copied.

**"What did it take to build?"**
A corridor task, a stdlib validator shared with the editor, a scorer with a public formula, two frozen
policies with a ledger, and about a dozen bugs — arrival tolerance, termination conditions, sensor mount — each
of which produced a plausible wrong number until it was caught. That is the honest answer, and it is the most
useful thing in the room for a customer who is about to build the same thing.

---

## 8. Facilitator cheat sheet (one card, tape it to the laptop)

```
ONE GPU, ONE JOB. Nothing scored while a viewer is open.

LAYOUT   3 props, walls fixed, first 0.8 m clear, save only on green
PREVIEW  route length + tightest gap + margin  (~1 s, always run it)
TRAIN    ./scripts/station-local.sh ./scripts/participant-block.sh 180
         GB10: 180 iters ≈ 15.5 min + ~30 s boot   (station 240 ≈ 16.4 min)
SCORE    128 envs, crawl, seed 7, ~6 min — state the score before the video
CARD     100 × (0.60·(1−progress) + 0.25·crashed + 0.10·lane_exit + 0.05·(1−arrived))
BAND     warm block 58–78% arrived, 7–24% crashed; grader ~77–80% / ~19%
SENSOR   8×8 ToF, 15 Hz, near-field clipped at 12 cm — that is where crashes happen
IF 0%    hand-typed recipe or crawl-band run → re-run the script
IF ODD   house-current.sh must print a path; house.csv must show the mount
```

One sentence to end the session on:

> "You did not teach a duck to walk. You built a piece of the world and found out what a competent robot
> cannot get through — which is the part of robotics that never makes it into the demo video."
