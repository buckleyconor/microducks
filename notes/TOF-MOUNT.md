# The MicroDuck's head ToF does not see the corridor's props

Status: **finding, with a controlled confirmation.** Retraining under a corrected mount is in flight; if
its crash rate does not move, the interpretation below is wrong and this file gets corrected in place.

Reproduce with: `CORRIDOR_MOUNT=forward ./scripts/corridor-eval.sh <ckpt> 8 90` and the same with
`backward`; the numbers come from `[corridor] at_spawn_sensor:` / `rays_beyond_0.6m` in
`/data/lab/logs/corridor-eval.log`. Task code: `tasks/microduck_gym/corridor_env.py`.

**Scope correction added 02:55, after the numbers below were written.** A separate bug was found in
`reset_corridor_field`: prop placement *added* the course pose to the asset's authored default position
(x = −1.4, y ∈ {−1.4, 0, +1.4}) instead of setting it, so during **training** every placed prop sat 1.4 m
closer to the start and up to 1.4 m off in y — 14,616 of 15,018 resets had a prop inside the duck's
envelope, the `obstacle` slot nearly all of them, and `crash_timing` reported `instant=9250` crashes
inside the first second. Fixed by expressing placement in the validator's own frame. After the fix, with
the forward mount: `at_spawn_sensor: median_return=0.84m median_true_gap=0.79m`, `crash_timing:
instant=0 (0%) driven=418`, `spawn_overlap` gone entirely. The mount finding stands (the control separated
cleanly and the ray-range statistic does not depend on where props are), but the *absolute* return values
above were measured on a training lane that the validator never approved. Why eval appeared to place props
correctly through the same code path is **not yet explained**, and until it is, treat the pre-02:55
corridor checkpoints — including every scored row on `results.csv` — as history rather than baseline.

## What was measured

On the fixed lane (`CORRIDOR_FIXED=1 CORRIDOR_SEED=7`, 8 envs, checkpoint
`2026-11-28_23-31-41/model_199.pt`), reading the sensor the policy actually consumes
(`head_tof.observation`, validity rules from `tof_ranges_and_validity`):

| Quantity | Shipping mount |
| --- | --- |
| Nearest valid return at spawn | **0.28–0.31 m** |
| True distance to nearest prop at spawn | **0.90 m** (launch-pocket rule guarantees ≥ 0.8 m) |
| Spawns with no valid return at all | 20 / 60 |
| Valid rays reaching beyond 0.6 m | **157 / 1312 (12%)** |
| Correlation, nearest return vs true prop distance | **r = +0.21 … +0.40** (5,166 sampled steps) |
| Crashes where a prop genuinely overlaps the duck | 100% (median surface gap −0.07 m, median \|y\| 0.07 m) |

The launch pocket independently checks out: measured median true gap at spawn is 0.90 m against a rule
that forbids anything closer than 0.8 m. So the geometry the policy starts from is what we designed, and
the sensor still reports something around 0.3 m. That is not the prop.

## Why: the mount

`MicroDuckToFCameraCfg` in the upstream task:

- offset position `(-0.0176, 0, -0.083)` — 8.3 cm *below* its mount body; measured world height **0.13 m**
- offset rotation, wxyz `(0, 0.8192, 0, 0.5736)` — a 180° flip about the axis `(0.819, 0, 0.574)`
- that maps the camera's local forward `(0,0,-1)` to **(-0.94, 0, +0.34)** in the mount frame: backwards,
  and 20° up
- 8×8 rays, 15 Hz, `min_distance` 0.12 m, `max_distance` 4.0 m, ~47° square FOV

All four course props stand 0.46–0.89 m tall, well above a sensor at 0.13 m, so prop height is not the
explanation. The beam simply does not cover the lane ahead. The raycast *targets* are correct — verified
statically, they include the six prop slots, both walls and the terrain mesh — so this is aim, not a
missing target list.

## The control

Rotating the mount is a knob (`CORRIDOR_MOUNT`), not a default, and the experiment ran both directions so
the metric had to prove it could tell them apart:

| Mount | Optical axis (mount frame) | Median return at spawn | Rays beyond 0.6 m | r |
| --- | --- | --- | --- | --- |
| `backward` (θ=+100°, control) | (−0.98, 0, +0.17) | 0.38 m | **1 / 75 (1.3%)** | −0.23 |
| `forward` (θ=−80°) | (+0.98, 0, −0.17) | **3.23 m** | **14 / 14 (100%)** | +0.36 |

The control reproduces the shipping regime and the forward mount jumps to a 3 m information horizon.
Caveats kept on purpose: the spawn-sample counts in these two runs are tiny (n=6 and n=3) because episodes
rarely closed inside 90 s once the policy was handed an observation it was never trained on. The
ray-range statistic is the one carrying the conclusion; it is insensitive to that.

## What it invalidates

- **"Raising `destination_speed` to 0.40 m/s lowered mean speed from 0.11 to 0.09."** False — never
  measured. `corridor-eval.sh` forwarded a hand-picked list of env vars and silently dropped
  `CORRIDOR_DEST_SPEED`, so both runs were the baseline. Fixed in `scripts/lib-corridor-env.sh`, guarded
  by `make knob-check`. Whether the duck tracks a higher command remains untested.
- **The first mount comparison** (`forward` and `backward` returning identical numbers) was the same bug:
  `CORRIDOR_MOUNT` never reached the pod. Those numbers were not a result, they were two baseline runs.
- **"Crashes are real prop contacts, 0% false positives"** survives, but only for scored evals, where
  median episode lifetime is 11–19 s. In early *training* the monitor shows `crashed=99.1%` at
  `median_finish_or_death=0.5s` with the duck still at the start line — a crash the policy could not have
  caused. `crash_timing:` now separates `instant` from `driven` crashes for exactly this reason.

## What it means for the event

The station cannot honestly promise "the duck learns to avoid the props you placed", because on this
chassis the props are outside the sensor's view. What it can promise, and what is now the activity design,
is a measured contest: a participant authors a course, the 17-minute duck runs it, and the course's score
is how badly that duck did — progress, crashes, whether it arrived at all. The crash stops being a demo
failure and becomes the lesson: **observation bounds policy**, and no amount of training fixes an
observation that does not contain the thing being avoided. That is a better 15-minute lesson than a clean
scripted demo, and it is true.

## For the robot team

If the sim matches hardware, a VL53L5CX mounted this low and aimed this far backwards will never report a
0.46 m traffic cone or a 0.5 m trash can in front of the duck, and any policy trained against it will be
avoiding something it cannot see. Worth confirming against the real head mounting before the next
training push on the physical robot. Whether to deviate from hardware in the sim is a product call, not a
technical one — hence the knob and this note rather than a silent fix.

## At training scale, not probe scale: the mount moves the crash rate by 35 points

Two 600-iteration corridor runs, 2,048 envs, same random course pool, same seed, same 31 GiB, forensics off,
zero dropped contacts. They differ in one line of config: `CORRIDOR_MOUNT`. Scored on the same seed-7
reference lane, 8 envs, 150 s:

| | shipping mount (what the real head does) | `CORRIDOR_MOUNT=forward` |
|---|---|---|
| arrived | 0.0% | 0.0% |
| crashed | **50.0%** | **15.4%** |
| mean_speed | 0.05 m/s | 0.05 m/s |
| best_x | +1.49 m | **+2.37 m** |
| nearest valid ToF return at spawn | ~0.3 m | **0.94 m** (true nearest-prop gap 1.04 m) |
| valid returns beyond 0.6 m | rare | 307/351 |
| training cost | 8.90 s/iter | 9.06 s/iter |

Rotation of the sensor is free and it cuts crashes by more than a third. That is the observation, not the
training: nothing about the iterations, the reward, the env count or the seed changed.

What the mount does *not* fix is traversal. Neither policy arrives, and a third run with a bolder reward
(progress 12, arrival 80, risk −2, fail −10) reached arrived 4.3% at the cost of crashed 66% — so the duck
will run at the props or it will stop in front of them, and the arrival rate is not the axis this lane is
sensitive to. Reproduce with:

```bash
CORRIDOR_MOUNT=forward CORRIDOR_REW_PROGRESS=12 CORRIDOR_REW_ARRIVAL=80 \
  CORRIDOR_REW_RISK=-2 CORRIDOR_REW_RATE=-2 CORRIDOR_REW_FAIL=-10 \
  ./scripts/corridor-train.sh station-gui 300
CORRIDOR_MOUNT=forward ./scripts/corridor-eval.sh <ckpt> 8 150 7
```

Caveats that survive: this is still one lane family at one seed and 8 envs (~26–47 episodes, so ±10 points
of noise on a rate), and `forward` is not the MicroDuck's hardware. Treat the 35-point gap as the size of the
sensor effect, not as a target achievable on any course.

## The near field, measured (2026-11-30): what actually blanks a frame, and `crash_tof` was the wrong instrument

Question asked: the watch-session complaint was "the duck walks into a prop, so the sensor must not be
working". `CORRIDOR_FORENSICS=1` answered "68% of crashes deliver nothing within 0.30 m of the prop that is
touching the duck, and half deliver nothing at all", which reads as the corruption model eating the near
field. That answer was wrong, and the instrument was the reason.

The probe that settles it is `CORRIDOR_TOF_DEAD=1` in `corridor_env.py` (refused above 64 envs, so it can
never halve a training run the way forensics does; `CORRIDOR_TOF_DEAD_EVERY`, `_PRINT` and `_MAX` tune it).
It keeps the sensor's **ideal pre-corruption capture** beside the frame the policy is handed, banded by true
prop distance. First version of the probe also tried to separate *no ray hit anything* from *the ray hit
something beyond `max_distance`*; it could not, because this camera's data class exposes no `ray_hits_*`
buffers at all (attrs are `allocate / create_buffers / image_mesh_ids / image_shape / info /
intrinsic_matrices / output / pos_w / quat_w_*`) and `depth_clipping_behavior="zero"` folds both cases into
0.0. That column printed `beyond_range_only=0%` as a tautology and has been renamed `empty_frame`, which is
what it always measured. Read the table below with that correction.
Harsh shaped policy (`2026-11-29_21-59-13/model_598.pt`), participant lane, 6 envs, 150 s, 23 windows ×
~1,200 sampled steps:

| body–prop gap | eye–prop gap | median ideal | median delivered | empty frame | **discarded** | ~~beyond range~~ (vacuous) | **nearest prop outside the ±26.6° cone** | floor share of valid |
|---|---|---|---|---|---|---|---|---|
| <0.12 m | +0.06 | 0.16–0.53 | ≈ ideal | 0–2% | **2–12%** | **0%** | **31–45%** | 0% |
| 0.12–0.30 | +0.18 | 0.35 | 0.35 | 0–2% | **0%** | 0% | 22–36% | 0–1% |
| 0.30–0.60 | +0.39 | 0.51–0.99 | ≈ ideal | 0–19% | 0–2% | 0% | 20–34% | 1–2% |
| 0.60–1.00 | +0.75 | 0.80 | 0.81 | 2–13% | 0–2% | 0% | 21–44% | 1–9% |

What that says:

* **The corruption model is not the culprit.** `discarded` is 0–3% in almost every window and
  `beyond_range_only` is 0% everywhere; delivered tracks ideal to about a centimetre at every distance. The
  0.12 m `minimum_distance` dead zone is real but it is roughly the duck's own body length, and it is not
  what empties frames during an approach.
* **What empties frames is time and angle, not distance.** `empty_frame` runs 5–19% at mid range on a 15 Hz sensor
  driving a 50 Hz loop with 0–1 frames of latency and 2% packet loss, whose per-env frame history is cleared
  on reset — and the same mechanism makes 21 of 55 *spawn* frames empty (`at_spawn_sensor:
  returns_missing=21` alongside `rays_beyond_0.6m=634/635`, which only coexist if some envs have no delivered
  frame at all rather than a bad one). A policy at 0.13 m/s loses a 0.3 m decision window for up to ~67 ms at
  a time, and loses it at random.
* **A third to a half of near-field steps have the prop outside the cone.** The pattern is 8×8 at
  `focal_length=1.0`, `aperture=1.0` → ±26.6°, i.e. a 53° window on a duck that crashes with median |y| =
  0.12 m in a 1.2 m lane. Grazing crashes happen at the *side* of the head, where this sensor has no rays.
* **`floor_share_of_valid` is 0–9%**, so this is not the shipping-mount failure above. With `forward` the eye
  is looking at objects, not at the floor.
* **Therefore `crash_tof` (`blind=`, `no_return=`) is not to be trusted as an impact measurement.** Dense
  sampling of these same rollouts puts empty frames at 0–3% of near-field steps, which cannot square with 68%
  of crashes being blind: the crash sample is a *single* read taken inside a reward term at the control rate
  on a 15 Hz sensor, and its spawn-time sibling is already known to come back empty 38% of the time. Read it
  as "the instrument had no frame at that instant", not as "the duck could not see the prop". Fixing it means
  sampling ideal + delivered + `sample_age` together at the crash step, which is the next 4-minute run.

Reproduce: `COURSE=/data/lab/courses/participant-demo.json CORRIDOR_MOUNT=forward CORRIDOR_FORENSICS=1
CORRIDOR_TOF_DEAD=1 CORRIDOR_TOF_DEAD_EVERY=2 CORRIDOR_TOF_DEAD_PRINT=1200
./scripts/corridor-eval.sh <ckpt> 6 150`.

## The adjudication at the crash step (same day): the sensor does see it, and the 12 cm rule discards it

`crash_instrument` now samples, on the same step as the crash flag, the pre-corruption nearest return, the
delivered nearest return, and `sample_age`. Soft-dial policy (`2026-11-30_08-49-43/model_598.pt`), same lane,
6 envs, 120 s, 19 crashes:

```
crash_tof: median_nearest=0.14m blind=9 (47%) no_return=8
crash_instrument: median_ideal=0.06m ideal_missing=0 median_frame_age=60ms stale_over_67ms=7 (37%)
```

So the pre-corruption capture reports the prop at **0.06 m** — inside `minimum_distance = 0.12 m`, which is
exactly why the delivered nearest is 0.14 m or nothing. The vanishing return is not noise, not the
grazing-floor sigmoid, and not a missing target list: **the near rule converts "12 cm away" into "no
information" instead of "very close", and it fires in the last 12 cm of every head-on crash.** At the
measured 0.13–0.14 m/s those 12 cm are ~0.9 s of travel, and the frame carrying them is gone. Compounding
it, the delivered frame is 60 ms old by construction (15 Hz acquisition plus the modelled 0–1 frames of
transport delay), so 37% of crash reads are older than one full acquisition interval.

`blind=` therefore is not a lie after all, but it was the wrong *question*: it asks "did the frame describe
the thing it hit", and the answer is no by design at 12 cm. The question that matters for the policy is the
band table above, and there the answer is that the approach is informed — 0.35 m delivered at 0.12–0.30 m
true gap, ~0% discarded. The duck is not blind on the way in; it stops being told at the last step, and what
it does before that step is a policy question, not a sensor question.

Two structural facts that came out of the same reading, both worth knowing before blaming the model:
`commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)` — the navigation policy cannot sidestep at all, only
forward speed and ±0.75 rad/s yaw, so a 0.32 m lateral shift has to be flown as an arc started early — and
the soft-dial policy's crashes have moved to median **|y| = 0.36 m** with median gap −0.12 m (it now grinds
into props from the side near the wall, where there are no rays), versus 0.12 m head-on for the harsh one.
The failure changed shape when the dials changed; it did not disappear.

## What the avoidance reward is actually computed from

The `approach` term (`REW_RISK`, the dial the softening moves) is
`mdp.obstacle_approach_risk(safety_distance=0.15, time_horizon=2.0, robot_radius=0.12)`, whose own docstring
says: *"Ground is excluded: this uses only the task's obstacle geometry, not ToF."* So the penalty the policy
learns to dodge is computed from ground-truth prop distances while the observation it must act on is a 53°
cone with r = +0.55 correlation to those distances. Doubling `risk` therefore buys pressure without buying
information — which is the honest mechanism behind "it walks at the props": privileged critic-free shaping on
an observation that does not contain the dodge.
