# Sim-to-real plan — 8 MicroDucks, one lane, one afternoon

Requirement: a 60–90 minute event that teaches RL in simulation and then shows the same fine-tune acting on
physical MicroDucks, weeks from now. Participants start from a checkpoint that already works (~50% arrivals),
run one short training block, and watch their own weights drive a real duck down a real corridor.

Status of this document: the plan, not the result. Two of the four gates below are untested and one is the
reason the project can still fail. Everything that *is* measured comes from this repo's runs and is marked.

---

## 1. Where we actually stand

| Thing | State | Evidence |
|---|---|---|
| Policy contract matches the hardware harness | **confirmed** | `nav_pad.py` documents `obs[1343] → action[3]` at 50 Hz; our observation is the same 1343-field vector, our action the same 3-D residual, and the constants match exactly: `CMD_LIMITS=(0.35,0.12,0.75)`, `CMD_SLEW=(1,1,3)`, lateral ×0.35, ToF age 0.25 s vs `velocity_limits=(0.35,0.12,0.75)`, `acceleration_limits=(1,1,3)`, `max_lateral_ratio=0.35`, `maximum_sensor_age=0.25` |
| Weights reach the duck | **confirmed** | every training run writes `exported/policy.onnx` (+ `.data`); the walker's ONNX already exists at `.pretrained_checkpoints/.../exported/policy.onnx`; the harness takes `--model`, the duck takes `robotctl policy load walk` |
| The task is learnable and the gain is large | **measured in sim** | preload 54.6% ±2.6 arrived → 58–78% after one block; 180 iterations on the GB10 ≈ 15.5 min |
| Sensor range/FOV modelled correctly | **range confirmed** | hardware 0.12–4.0 m (confirmed by owner); sim `minimum_distance=0.12`, `TOF_MAX_RANGE=4.0`, 8×8 at 15 Hz. FOV 45° is "not independently calibrated" in the sim's own comment |
| Head can pitch ±10° | **exploited, not compensated** | the sim randomises `mount_pitch_degrees=(-10,+10)` per reset, so the policy has seen the whole envelope. At deployment the head must be *held* at one value, the same on all eight |
| Sim mount geometry matches the duck | **NOT YET — the critical gate** | measured 2026-12-01, §2. The nominal mount is broken; `forward` works; neither has been compared to the physical sensor |
| Physical ToF sees a prop where our lane puts it | **NOT YET** | needs the ducks in hand; §4.1 |

### The headline finding from 2026-12-01

`scripts/tof-calibrate.py` was built and run against the simulator. With a traffic cone on the lane centre
line and the duck at rest:

| Mount | Tape distance | Nearest centre return | Zones with a return | Returns near the prop |
|---|---|---|---|---|
| nominal (`shipping`) | 1.2 m | 0.29 m | 47/64 | none |
| nominal | 1.8 m | 0.28 m | 54/64 | none |
| nominal | 2.5 m | 0.27 m | 50/64 | none |
| `CORRIDOR_MOUNT_THETA=-80` | 1.2 m | 0.32 m | 31/64 | **0.77–0.79 m** |
| `-80` | 1.8 m | 0.42 m | 17/64 | 1.60–1.69 m |

The nominal's nearest return is **invariant with prop distance** (0.29 / 0.28 / 0.27 m at 1.2 / 1.8 / 2.5 m)
and its whole grid is 0.21–0.75 m: it is looking at the floor and itself. That is exactly the pathology
`notes/TOF-MOUNT.md` inferred, now reproduced with grids. `-80` (axis `(+0.98, 0, −0.17)`, 10° down) sees the
cone's near face at 0.77–0.79 m for a prop measured 0.87–0.89 m away.

So the sim's `forward` mount is the one that works, and the "we deliberately deviate from the hardware" story
in the notes is **not established**: the nominal quaternion is written and documented as XYZW while
`OffsetCfg` consumes WXYZ, and the composed result points backwards and up. That looks like a bug, not a
design choice. Settling it needs the duck (§4.1) — and it matters, because if the duck's sensor behaves like
`-80`, the existing frozen checkpoints are deployable as-is and the event needs no retraining.

Reference grid, `-80`, cone at 1.2 m (ranges in metres, `--` = no return). The full table for four
angles × three distances is committed as `notes/tof-calibrate-sim-20261201.json` — that file is what the duck's
capture gets fitted against:

```
       c0    c1    c2    c3    c4    c5    c6    c7
  r0  0.32  0.32  0.34  0.33  0.32  0.33  0.34  0.29     far wall / empty above the lane
  r1  0.41  0.41  0.40  0.43  0.43  0.44  0.42    --
  r2  0.45  0.45  0.47  0.56  0.57  0.56  0.49    --     floor ahead
  r3    --    --  0.65  0.71  0.71    --    --    --
  r4    --    --    --    --  0.79    --    --  1.69     <-- cone's near face
  r5  1.69    --    --    --  0.78    --    --  1.60
  r6    --    --    --  0.77    --    --    --    --
  r7    --    --    --    --    --    --    --    --
```

---

## 2. What is already built, and what still has to be built

**Built and reusable**

- The corridor task, the validator, the scorer, the two frozen policies and the ledger (see
  `microduck_event_guide.md`).
- The GB10 deployment: environment, path anchors, `station-local.sh` so the pod-shaped scripts run bare
  (`microduck_gb10_deployment_guide.md`).
- The hardware path, upstream: `scripts/deploy/microduck_tof_nav/` — `nav_pad.py` (laptop), `relay_on_duck.py`
  (read-only sensor stream), `padproxy_on_duck.py`. Gamepad-assisted, 0.15 m/s forward cap, a hand-written
  0.20 m brake on central rows because the policy cannot see near-field.
- `scripts/tof-calibrate.py` — sim table, duck table, and the fit between them (§4.1).
- The numeric mount override in `tasks/microduck_gym/corridor_env.py` (`CORRIDOR_MOUNT_THETA`,
  `CORRIDOR_MOUNT_FOV_DEG`, `CORRIDOR_MOUNT_DZ`), which makes calibration a number instead of a code edit.

**Not built**

- The physical lane and its jig (same 5.0 × 1.2 m footprint, shorter for the run — see §5).
- Per-duck head-pitch setting and a recorded datum.
- The onboarding for eight laptops (or four driving two ducks each).
- A dry run with two ducks.

---

## 3. Workstreams and gates

Each gate is a stop-or-go. Do not book the event until W2's gate is green.

### W1 — Harness up on one duck (2–3 days, needs the ducks)

1. Load the walker ONNX on one duck: `robotctl policy load walk` with
   `.pretrained_checkpoints/.../exported/policy.onnx`. Support the duck, check walking and stopping on the pad.
2. `nav_pad.py --dry-run` with **our** `exported/policy.onnx` from an event checkpoint. Dry run reads sensors
   and prints commands without moving the duck.
3. Drive it. Forward at 0.15 m/s with avoidance on.

**Gate W1:** the duck walks under the loaded walker, and our navigation ONNX produces commands that respond
to an obstacle placed ahead. If the ONNX refuses to load (shape, Beta head, normaliser), export the actor's
mean path explicitly — `torch.onnx.export` on the MLP + denormaliser, 10 lines — rather than debugging rsl_rl's
exporter.

### W2 — Measure the duck's sensor, fit the sim (2–3 days)

The procedure is §4.1. It produces one number: the `CORRIDOR_MOUNT_THETA` at which the simulator reproduces
the duck's frames.

**Gate W2 (the project's critical gate):** the fitted angle is within the head's ±10° trim of the trained
nominal, and the duck's frames show the prop at the tape distance in the same rows the sim does.
- **Inside ±10°** → the frozen checkpoints are deployable. No retraining. The event keeps its two frozen
  policies and a 15-minute fine-tune, which is what makes it fit in 60–90 minutes.
- **Outside** → retrain at the fitted angle (`corridor-train.sh`-equivalent on the GB10, ~25 min), re-run the
  parity gate in sim, re-freeze both checkpoints, and repeat §4.1. Adds ~a week; the event design survives.

### W3 — Make the *improvement* visible on hardware (3–4 days)

Take the two event checkpoints — preload (~55%) and the block's output (~75% in sim) — and run each on the
physical lane, several runs each, same prop layout, same head pitch.

**Gate W3:** the better sim checkpoint is better on the duck, with the difference larger than the run-to-run
scatter. If both look identical on the floor, the event still works but the *claim* changes to "you watched
your training change a policy" rather than "you watched your training change a robot".

### W4 — Event build (1 week)

Lane, jigs, per-duck datums, laptops (or four), batteries/charging, run-of-show, dry run with two ducks.

---

## 4. Procedures

### 4.1 Calibrating the sim's sensor against the duck

Four tape marks, one prop, one capture per mark. Do it on a bare floor with the same lighting the event will
have (ToF is IR: sunlight and dark props change returns).

```bash
# one mark, duck facing the cone, head held at its datum
ssh microduck@DUCK 'python3 relay_on_duck.py' > /tmp/duck-1.2m.jsonl    # ~5 s, then Ctrl-C
./scripts/tof-calibrate.py duck --distance 1.2 --frames /tmp/duck-1.2m.jsonl --out /tmp/duck.json
# repeat for 1.8, 2.5 m, merging into the same JSON (one key per distance)

# sim side: same prop, same tape distances, a few candidate angles
cd ~/projects/IsaacLab-802b8d5
PYTHONPATH=~/projects/microducks/tasks .venv/bin/isaaclab -p \
  ~/projects/microducks/scripts/tof-calibrate.py sim --visualizer none \
  --theta -90,-85,-80,-75,-70 --distances 1.2,1.8,2.5 --out /tmp/sim.json

# the answer
./scripts/tof-calibrate.py fit --sim /tmp/sim.json --duck /tmp/duck.json
```

`fit` reports, per tape distance, the sim angle whose grid reproduces the duck's, and the overall winner with
its residual. Read the winner, not the nearest single number: the fit is over 64 zones including the ones that
should have been *empty*.

Two practical notes the probe enforces: distances below ~0.9 m are refused by the launch-pocket rule (the duck
cannot back up, so the first 0.8 m must be clear), and the first ToF frame arrives a few steps after reset —
the probe warms up and only keeps fresh frames, because a zero-filled frame and an empty view are not the same
thing.

### 4.2 Setting up eight ducks so their numbers are comparable

1. Set the head pitch on each duck to the same value, within the fitted angle's ±10° trim, and record it.
2. Load the same walker ONNX on all eight (`robotctl policy load walk`).
3. One laptop per duck (the harness is SSH + gamepad per duck), or four laptops driving two each.
4. Charge all eight; a 3-run heat per duck is ~10 minutes of walking, so battery is not the constraint —
   pairing and cap-setting are.

---

## 5. Event design (60–90 min)

| Min | Segment | Notes |
|---|---|---|
| 0–10 | Frame it | The duck that starts at ~55%, the 12 cm dead band (hardware-confirmed), and why training changes what it can get through |
| 10–20 | Author + validate a course | Validator is stdlib and instant; preview prints route length and tightest gap |
| 20–40 | Fine-tune from the preload | GB10: 180 iterations ≈ 15.5 min + ~30 s start-up. Do not hand-type the recipe |
| 40–46 | Score in sim | 128 envs, ~6 min. This is where the *measured* claim lives — >1,000 episodes |
| 46–50 | Copy weights to the laptop | `exported/policy.onnx` → `--model`; one file per team |
| 50–75 | **Physical lane** | 8 ducks × 3 runs; the *demonstration*, not the measurement |
| 75–90 | Compare and debrief | "Which layout held the grader back, and why — clearance and the blind band, not luck" |

Design rules:

- **Physical lane 2.5–3 m, sim lane stays 5 m.** At 0.15 m/s a 5 m run is 33 s before resetting; 24 runs do not
  fit. A 3 m run is ~20 s and keeps the shape of the task.
- **Three runs per duck is a demonstration, not an arrival rate.** Say "watch the difference" on the floor and
  put the percentage on the sim card. If a hardware number is wanted, aggregate 8 × 4 runs and report it as a
  direction.
- **Same props, same layout, same order** for every duck, or the comparison is about the floor.
- **Match the requested speed**: hardware caps forward at 0.15 m/s; set `CORRIDOR_DEST_SPEED` to ~0.15 for the
  event's training so the sim's `requested` input matches what the stick does.

**Fallbacks, in order of preference**

1. If W2's fit lands outside the trim and retraining slips: run the event with the frozen checkpoints unchanged,
   fine-tune as planned, score in sim, and use the physical phase with the *stock* nav policy as a showcase.
2. If the duck's sensor cannot see props inside ~0.6 m and the fitted geometry is nowhere near the trim: keep
   the physical phase as "it is real, the blind band is real" and drop any claim of measured transfer.
3. If the harness will not run our ONNX at all: physical phase becomes a stock demo, event still ships.

---

## 6. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Fitted geometry outside the head's ±10° trim | medium | retrain at the fitted angle (W2); the sim knob already exists |
| Duck's ToF sees less than the sim at the same mount | medium | W2 measures it before the event; shorten distances, use taller props, or narrow the claim |
| Physical improvement indistinguishable in 3 runs | high | do not claim a rate; the sim card carries the number, hardware shows the behaviour |
| ONNX from a Beta-headed actor does not load in the harness | low-medium | export the mean path explicitly; W1 tests this first, with a dry run |
| Eight laptops / eight gamepads unavailable | medium | four laptops × two ducks, sequential heats |
| Per-duck sensor variance makes "winners" arbitrary | medium | fix the head pitch on every duck and record it; score the sim result, not the floor |
| Battery, floor, lighting differ from the calibration room | medium | calibrate in the event room; IR surface effects dominate |

---

## 7. What success looks like

- Every team fine-tuned a policy and has a sim card with a number from >1,000 episodes.
- Every team watched its own weights drive a physical duck, and the duck behaved recognisably like it did in
  sim (same hesitation, same prop-hugging, same blind-band contact).
- At least one team can explain a physical behaviour by pointing at the observation: "it hit that because the
  sensor discards 12 cm and that prop is inside the band".
- No one claims a hardware arrival rate from three runs.

---

## Appendix — commands added on 2026-12-01

| File | What it does |
|---|---|
| `scripts/tof-calibrate.py` | `sim` / `duck` / `fit`: the same 64-range + 64-valid table from the simulator and from a duck, and the angle that reconciles them |
| `tasks/microduck_gym/corridor_env.py` | numeric mount override: `CORRIDOR_MOUNT_THETA`, `CORRIDOR_MOUNT_FOV_DEG`, `CORRIDOR_MOUNT_DZ`; prints one auditable mount line per run |
| `scripts/gb10-bootstrap-paths.sh` | `/data/lab-tasks` now prefers the git checkout over the bundle copy, so patches under review are the ones that run |

Note: the bundle's `tasks/` and this repo's `tasks/` were byte-identical until the mount override. Run anything
involving the mount through `PYTHONPATH=~/projects/microducks/tasks`, or re-run the bootstrap script (it is
idempotent) so `/data/lab-tasks` points at the checkout.
