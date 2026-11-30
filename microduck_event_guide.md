# MicroDuck Obstacle Course RL Lab — 60-Minute Event Guide

Participants author an obstacle course in NVIDIA Isaac Sim, warm-start fine-tune the MicroDuck
corridor policy on it, and score the result — with a measured number and a video at the end.

**Core principle:** this is a warm-start fine-tuning lab on a fixed chassis. Nobody teaches a duck to
walk from zero in an hour; they change what a competent duck can and cannot get through, and they
measure the difference.

Run the blocks from `EVENT_RUNBOOK.md`; this file is the agenda and the expectation-setting, and it was
rewritten on 2026-11-30 after the runbook's numbers were re-measured. Anything here that looks like a
promise has a measurement behind it (`notes/STATE.md`, `/data/lab/results.csv`).

## What changed from the original plan

| Planned | Built instead | Why |
|---|---|---|
| One GB10 workstation per participant | **one GPU station, participants queued** | a block is 2,048 parallel copies of one lane; two participants cannot share it and time-slicing makes both worse |
| SimReady ramps, steps and gaps, drag-placed in a starter `.usd` | **four validated props in a 5.0 × 1.2 m corridor**, authored via a menu-driven editor or JSON | the four props are the ones with real collision geometry and authored physics; ramps/steps need authored assets (D11) |
| `isaaclab play` for validation | **`isaaclab -p scripts/gui-play.py`** (this image cannot import `pxr` before Kit) | `play` fails with ~89 `undefined symbol: pxrInternal…` |
| "expect improvement on the target skill" | **a course card graded by a fixed policy**, plus the participant's own arrival rate | grading each course with its author's duck ranks training runs, not courses |

## Feasibility summary (measured)

| Question | Answer |
|---|---|
| Fine-tune a pretrained checkpoint inside a 60-minute block? | **Yes.** 240 iterations warm from the preload = ~16.4 min of gradient at 2,048 envs + ~35 s boot, then ~6 min to score at 128 envs. |
| Does a short block actually improve the duck? | **Yes, in the fast band:** 54.6% ±2.6 arrived as a preload → **58–78% arrived, 7–24% crashed** after one block, and it transfers to an unseen lane (72–81%). |
| Does any short block improve it? | **No.** Four crawl-band blocks (incl. one 4-hour run) scored **0.0% arrived**. Speed during training is the condition that works. |
| Author a legal course in the time? | **Yes** — 12 min, with a validator that refuses illegal layouts and predicts the tightest gap in ~1 s. |
| Train locomotion from scratch? | No. Cold starts score 0.01–0.03 m/s and 0% arrived. |

## 60-minute agenda (station version)

| Time | Segment | Participants do | Pre-loaded / pre-built |
|---|---|---|---|
| 0–8 | Orientation | See the lane, the duck, and the sensor's dead zone explained with the measured numbers | grader duck already running in the viewer |
| 8–20 | Course layout | Place up to three props (trash can, cardboard box, traffic cone, bedside table), Validate (green = a duck with 0.30 m of clearance can pass), Save | `make gui-course`, editor app, `course-score.py preview` |
| 20–45 | Fine-tuning | `make participant-block ITERS=240`, watch `goal_arrival` rather than the return curve | pinned recipe, `WARM_START` preload, TensorBoard |
| 45–55 | Score and watch | Card out of 100 on *their* course; watch the grader attempt it, then watch their own duck | `course-score.sh`, `make watch`, `CAM_SWEEP` for the room-sized screen |
| 55–60 | Compare | Line up cards; discuss which layout held the grader back and why | results table on the PVC (`make results`) |

Queue discipline: one block at a time, and nothing scored while the viewer is open — the GPU is a
time-sliced slice, so both numbers get worse and neither fails loudly.

## Roles & facilities
- **Facilitator:** runs the clock, runs the block, reads the card. One person is enough for a queue.
- **Per station:** one GPU workstation with a display (the editor and the viewer are GUI sessions), a
  keyboard/mouse within the audience's reach, and a projector for the viewer.
- **Shared:** `make backup` between blocks; `make house` readable on the wall so the grading policy is
  public.

## Success criteria
- Every participant has a saved, validated course and a scored card.
- Every participant's own duck is watched on their own lane.
- At least one team can explain why their course did or didn't stop the grader — in terms of clearance
  and the sensor's blind band, not luck.

## Expectation setting (say this in the first 8 minutes)
- The duck you start from finishes **55%** of runs and crashes in **11%**. After your block it will very
  likely finish **58–78%** and crash **7–24%**. That improvement is the result; a perfect duck is not.
- Nothing here makes the duck fast on purpose. Fast is a training condition — the same weights, commanded
  to run, drop to **25%** arrivals with **63%** crashes. Crawl is what ships.
- The duck's 8×8 rangefinder discards anything closer than **12 cm**, and that is where collisions happen.
  You are designing what it discovers by touch.
- Your score is produced by the **grader** duck on your course, not by your duck, so two identical layouts
  get the same score. Your duck is the fun part; the grader is the ruler.

## Contingencies
- **Isaac Sim GUI won't start:** author the JSON by hand and run `python3 scripts/course-score.py
  preview --course-file …`; the scoring path is headless and unaffected.
- **A block lands 0% arrived:** suspect a hand-typed recipe or a crawl-band run. Re-run
  `make participant-block` and score the earlier checkpoints from the same run before concluding anything.
- **Grader looks wrong:** `make house USE=<timestamp>` rolls the grading policy back; rehearse it before
  the event.
- **Time overrun in layout:** leave props at their approved defaults and let the group move one prop, then
  score — a legal course beats an ambitious one that never validated.
- **GB10 deployment:** see `microduck_gb10_deployment_guide.md`. The artifacts transfer, the container
  image does not, and every timing number here must be re-measured on that hardware.
