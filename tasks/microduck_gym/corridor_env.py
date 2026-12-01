"""Corridor task: a fixed 5.0 x 1.2 m lane, A to B, props re-rolled inside the validated space.

Registered as ``IsaacContrib-Corridor-MicroDuck``. Nothing here forks the upstream tree: the scene,
sensors, frozen walker, observations and the PPO runner all come from
``isaaclab_tasks.contrib.microduck_obstacle``. What changes is *where things sit* and *what counts as
finishing*, which is exactly the part the event was always going to be about.

Read the upstream config before changing anything here
(`source/isaaclab_tasks/isaaclab_tasks/contrib/microduck_obstacle/obstacle_avoidance_env_cfg.py`).
The parts that are load-bearing and easy to break:

* The scene has eight rigid objects named by ``OBSTACLE_CELLS`` (six props plus ``wall_left`` and
  ``wall_right``). The contact sensor, the ToF ray targets and the critic's clearance observation are
  all generated from those names, so the corridor keeps all eight and re-purposes them rather than
  adding or renaming any.
* ``reset_obstacle_field`` is replaced, not tuned: its layout families are origin-relative rings and
  rows, and a lane is neither. Positions here come from `corridor.validate`, so every reset the
  simulator builds is one the participant's designer would have approved.
"""

from __future__ import annotations

import dataclasses
import copy
import json
import math
import os
import pathlib
import random

import torch

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils import math as math_utils

from isaaclab_tasks.contrib.microduck_obstacle import mdp
from isaaclab_tasks.contrib.microduck_obstacle.mdp import geometry as navigation
from isaaclab_tasks.contrib.microduck_obstacle.mdp.commands import (
    MicroDuckNavigationCommand,
    MicroDuckNavigationCommandCfg,
)
from isaaclab_tasks.contrib.microduck_obstacle.mdp.events import OBSTACLE_CELLS
from isaaclab_tasks.contrib.microduck_obstacle.obstacle_avoidance_env_cfg import (
    MicroDuckObstacleAvoidanceEnvCfg,
    MicroDuckObstacleSceneCfg,
)

from microduck_gym import corridor
from microduck_gym.corridor import FINISH, HALF_L, HALF_W, LANE_LENGTH

WALL_Y = HALF_W + 0.06

# The lane edge as this pipeline can actually enforce it. Nothing here resolves contact against the
# duck except the ground: placed dead inside the wall geom — which the solver confirms sits at exactly
# (0.0, -0.66, 0.15) — it moves 0.017 m in three steps and the collision term never fires. The cone
# behaves the same way when the duck is placed inside it. Props are lethal by *detection* (they end
# 31% of rollouts) and not solid by *pushback*, and that is upstream's design, not a bug: the obstacle
# task terminates on contact and never needs a prop to be a barrier. My lane assumed hard inherited
# walls, and the afternoon that followed is written up in notes/STATE.md.
#
# So the wall is a rule, and this is its line. The duck's measured collision envelope is 0.111 m across
# (duck-width.py), so its shell may not pass the point where it would overlap the wall the validator
# told the participant was there.
DUCK_SHELL_HALF_Y = 0.0555
LANE_EDGE_Y = HALF_W - DUCK_SHELL_HALF_Y
# Where the wall penalty starts biting: the same envelope the validator uses to decide whether a
# course is passable. One number (DUCK_CLEARANCE) then governs what a participant may build, what the
# duck is nudged away from, and where the run ends — which is the only way the promise made in the
# editor is the promise kept by the simulator.
LANE_WARN_Y = HALF_W - corridor.DUCK_CLEARANCE
"""Centre of a lane wall [m]; the 0.12 m thick wall's inner face lands exactly on the lane edge."""

PROP_SLOTS = ("obstacle", "crate", "tall_box", "low_block", "cylinder", "thin_post")

# The ToF and camera are mounted on the head, and the sensor object does not expose its own world
# orientation, so the sensor frame is composed from that body plus the cfg offset — which is what the
# sensor does internally. The index is resolved by name at monitor init, not hard-coded: a duck model
# revision that reorders bodies would otherwise silently point the "eyes" at a leg.
"""The six interchangeable objects. Names are fixed by upstream; only their contents vary."""

PARK_X = -(HALF_L + 1.0)


def park_y(slot_index: int) -> float:
    """Where an unused prop waits: out of the lane, and *not on top of the other unused props*.

    Measured at 256 envs, same course, same solver settings: with props placed in the lane the run needed
    191,815 contacts (749/env); with every slot parked it needed 486,591 (1,900/env). Parking was a single
    point — (PARK_X, 0) for all six slots — so an empty lane stacked six rigid bodies inside each other and
    MJWarp dutifully generated contacts for every overlapping pair, tripling the contact load and exhausting
    the buffer. That is the actual origin of the "exceeded MJWarp limit" warnings this project repeatedly
    blamed on the walls, and a run whose buffer is full of contacts between six parked trash cans is not
    merely noisy, it is spending its solver budget on a pile of nothing.

    Lateral separation of 1.6 m is wider than any prop footprint (the widest is the 0.7 m box) and stays
    well inside the 14 m env spacing, so a parked prop cannot reach a neighbouring env's course.
    """
    return (slot_index - (len(PROP_SLOTS) - 1) / 2.0) * 1.6
"""Unused props go here, outside the lane behind the start line where the duck cannot reach them."""

# How much *slack* a sampled lane must leave, on top of what the duck needs. This is the answer to a
# measurement, not a tuning guess: `scripts/course-difficulty-study.py` draws the sampler's own courses
# and reports the width of the widest A->B route. At 3 props the median lane leaves 0.08 m of slack and
# one lane in ten has 0.00 m — not because `validate` is wrong, but because the cheap per-prop filter
# lets a prop hug a wall provided it leaves room on its other side, and four of those add up to a
# needle. A clean 200-iteration run crashed in 79% of episodes with a median lifetime of 2.5 s against
# exactly that distribution, which is not a scared policy, it is an undriveable lane set.
#
# So sampled courses are validated at DUCK_CLEARANCE + POOL_SLACK: the pool becomes lanes a duck can be
# *taught* to drive. What a participant is promised does not change — the editor still validates at
# DUCK_CLEARANCE and says so — this only stops the training pool being a set of impossible final exams.
POOL_SLACK = float(os.environ.get("CORRIDOR_POOL_SLACK", "0.10"))


def _num_props_range():
    """Props per sampled lane, from `CORRIDOR_NUM_PROPS` ("2" or "2-4"). Default 2-3.

    Moved off the original (3, 5) because of the same table: at 5 props the median widest-route margin
    is +0.04 m and the tenth percentile is +0.00 m, so most of what the sampler would hand a policy for
    15 minutes was a thread. Fewer props also keeps the lane legible on a projector, which is the other
    half of the event.
    """
    raw = os.environ.get("CORRIDOR_NUM_PROPS", "2-3")
    try:
        if "-" in raw:
            lo, hi = raw.split("-", 1)
            lo, hi = int(lo), int(hi)
        else:
            lo = hi = int(raw)
    except ValueError:
        lo, hi = 2, 3
    return max(1, lo), min(len(PROP_SLOTS), max(lo, hi))

# Which prop asset each slot actually spawns. Verified against the upstream scene cfg rather than
# guessed, because the first version of this table was wrong: `obstacle` is the scaled traffic cone,
# not a cardboard box, so the validator was reserving 0.70 x 0.52 m for a 0.23 m cone and calling
# legal courses illegal. `tall_box` is upstream's grey CuboidCfg, whose footprint is the trash can's
# to the millimetre, so it is named for the shape the validator should use.
SLOT_ASSET_FOOTPRINT = {
    "obstacle": ("traffic_cone", 0.0),
    "crate": ("cardboard_box", 0.0),
    "tall_box": ("trash_can", 0.06),
    "low_block": ("trash_can", 0.0),
    "cylinder": ("bedside_table", 0.0),
    "thin_post": ("traffic_cone", 0.0),
}


def _draw_course(rng: random.Random, num_props: int, clearance: float):
    """One participant-shaped course, validated the cheap way round.

    The first version ran the full flood fill on every candidate placement. That is correct and slow:
    a 250 x 60 grid walked in python, up to 400 candidates, per env, per reset -- which showed up as
    44.8 s/iteration at 64 envs where the same GPU does 4.0 s/iteration at 2,048. So candidates are
    filtered by the arithmetic (does this placement leave `clearance` on one side, without touching a
    wall) and the flood fill runs once per course, where it is actually being asked a question.
    """
    slots = list(PROP_SLOTS)
    rng.shuffle(slots)
    for _ in range(12):                       # whole-course retries, not per-prop ones
        placements = []
        for i in range(num_props):
            slot = slots[i % len(slots)]
            prop, _ = SLOT_ASSET_FOOTPRINT[slot]
            for _ in range(60):               # cheap filter, no grid
                cand = {
                    "prop": prop,
                    "x": rng.uniform(-HALF_L + 0.8, HALF_L - 0.6),
                    "y": rng.uniform(-HALF_W + 0.1, HALF_W - 0.1),
                    "yaw_deg": rng.choice((0.0, 45.0, 90.0, 135.0)),
                }
                left, right = corridor.side_gaps(cand)
                # The slack is applied here as well as in the final validate call: filtering at the
                # duck's own clearance and then asking the grid for more just wastes candidates.
                if max(left, right) >= clearance + POOL_SLACK and corridor.spans_x(cand)[0] >= corridor.POCKET_LIMIT - 1e-6:
                    placements.append(cand)
                    break
        if len(placements) == num_props and corridor.validate(placements, clearance + POOL_SLACK)["ok"]:
            break
    course = {}
    for i, cand in enumerate(placements):
        course[slots[i]] = cand
    for name in PROP_SLOTS:
        course.setdefault(
            name,
            {"prop": None, "x": PARK_X, "y": park_y(PROP_SLOTS.index(name)), "yaw_deg": 0.0},
        )
    return course


# Forensics are opt-in, and the reason is the event's own timing budget. Every block guarded by this flag
# runs inside `arrival_monitor`, which is a reward term and therefore runs *every step of training* at
# 2,048 envs. With them on, a 200-iteration run went from ~4.9 s/iter to ~7.3 s/iter — 16 minutes of
# training turned into 25, and 25 does not fit a 15-18 minute block. `corridor-eval.sh` sets this to 1
# because a scored rollout wants the diagnosis and has no agenda to keep; training leaves it off.
FORENSICS = os.environ.get("CORRIDOR_FORENSICS", "0") == "1"

# `CORRIDOR_ARRIVE_TOL=m`: how close to B counts as an arrival. Unset means "whatever the navigation command
# itself uses", which is the fix; the explicit knob stays for reproducing rows scored before it.
#
# The mismatch this closes was silent. The navigation command stops requesting motion once the duck is within
# `destination_tolerance` (upstream: 0.2 m; its own docstring says "request a stop for the rest of the episode
# after arrival"), while `reached_finish` and the monitor's sticky flag wanted x >= FINISH[0] - 0.10. B is at
# +2.50 m, so the command parked the duck at ~+2.30 m and the flag needed +2.40 m: a duck that obeys its
# destination can never be recorded as arriving, and the only `arrived` events a scoreboard could show were
# coast-overs of the last 10 cm. Measured, same rollouts, same policy: `arrived 0.9%` under the old pair of
# thresholds and 46.4% / 46.9% under the two ways of fixing it (raise the tolerance to the stop radius, or
# lower the stop radius with `CORRIDOR_STOP_RADIUS` so the duck has to walk to the line).
#
# So the arrival tolerance is now *derived* from the command rather than set beside it. That is the only
# arrangement in which the two cannot drift apart again, and it is why the number printed at start-up is
# worth reading: an `arrived` column that is quietly counting only coast-overs looks exactly like a duck
# that cannot finish a lane.
ARRIVE_TOL = float(os.environ["CORRIDOR_ARRIVE_TOL"]) if os.environ.get("CORRIDOR_ARRIVE_TOL") else None


def stop_radius(env) -> float:
    """How close to its destination the navigation command demands before it stops requesting motion."""
    try:
        return float(env.command_manager.get_term("base_velocity").cfg.destination_tolerance)
    except Exception:  # noqa: BLE001 -- a cfg field nobody can read must not stop a run
        return float("nan")


def arrive_tolerance(env) -> float:
    """How close to B counts as an arrival: the knob if set, else the command's own stop radius."""
    if ARRIVE_TOL is not None:
        return ARRIVE_TOL
    r = stop_radius(env)
    return r if r == r else 0.10  # nan check: fall back to the historical 0.10



# `CORRIDOR_TOF_DEAD=1`: the near-field probe. The crash forensics say most crashes deliver no return within
# 0.30 m of a prop that is physically touching the duck, and a third deliver *nothing at all*. Two unrelated
# faults print that identical line: the corruption model discarding returns it did receive (`minimum_distance`
# at 0.12 m, the grazing-floor sigmoid past 0.55 m), or the raycast producing no hit in the first place (rays
# starting inside the prop's collision hull, or a target mesh that is not where the collision geometry is).
# The fixes are opposite -- one is a sensor-model parameter, the other is USD geometry -- so they have to be
# told apart, which is done by keeping the sensor's *ideal* capture beside the frame the policy is handed,
# banded by true prop distance. Reads 64 rays per env per sampled step, so it is refused above 64 envs rather
# than silently halving a 2,048-env run the way `CORRIDOR_FORENSICS` does.
TOF_DEAD = os.environ.get("CORRIDOR_TOF_DEAD", "0") == "1"

TOF_DEAD_BANDS = ((0.0, 0.12), (0.12, 0.30), (0.30, 0.60), (0.60, 1.00), (1.00, 2.00), (2.00, 99.0))


# Reward weights, overridable. "The duck creeps and never arrives" is a claim about the reward shape, and
# testing it requires the shape to be movable rather than baked. Defaults are what every run before
# 2026-11-29 used -- including the two 600-iteration cells that came back at mean_speed 0.05 m/s with
# arrived 0%, which is the observation that made this movable. `failure` and `goal_arrival` sit at equal and
# opposite magnitudes (30 / -30) by default, which prices a suicidal dash at exactly the same value as
# finishing, so the pair is moved together rather than one at a time.
def _rew(name: str, default: float) -> float:
    try:
        return float(os.environ.get(f"CORRIDOR_REW_{name}", default))
    except (TypeError, ValueError):
        return float(default)


REW_PROGRESS = _rew("PROGRESS", 5.0)
REW_ARRIVAL = _rew("ARRIVAL", 30.0)
REW_RISK = _rew("RISK", -4.0)
REW_RATE = _rew("RATE", -5.0)
REW_FAIL = _rew("FAIL", -30.0)
REW_WALL = _rew("WALL", -2.0)


# The three shapes the 2026-11-29 fine-tune study forced into existence. Measured on the house policy's
# own run curves: over 300 iterations of fine-tuning on one participant lane, obstacle_collision went
# 15% -> 0.05%, time_out went 32% -> 99%, and goal_arrival was 0.0000 in every single one of those 300
# iterations. `progress` pays every step at *wherever the duck currently is*, so the cheapest maximum is
# advance slightly and survive -- which is exactly what PPO found, and why more iterations made the duck
# go backwards (-0.33 m -> -0.38 m). All three default to 0.0/off, so every run trained before tonight is
# still reproducible by default.
REW_NEWGROUND = _rew("NEWGROUND", 0.0)
"""Reward only metres never covered before (weight is per metre of new ground). Turns `be forward` into
`get forward`, so sitting at 20% of the lane stops being an income."""

REW_WAYPOINT = _rew("WAYPOINT", 0.0)
"""Bonus per waypoint crossed for the first time in an episode. The arrival term is ~1 reachable event in
7,000 episodes; three sub-goals at 25/50/75% put a signal inside the credit-assignment horizon."""

REW_LIFE = _rew("LIFE", 0.0)
"""Per-step living cost (negative weight). Off by default because `new_ground` already removes the
income; this is the second lever if the duck still dawdles."""

WAY_FRACTIONS = (0.25, 0.50, 0.75)

COURSE_MIX = float(os.environ.get("CORRIDOR_COURSE_MIX", "0.0"))
"""Fraction of envs that get a fresh *pool* course instead of the authored lane. Course mode puts all
2,048 envs on one identical geometry, which leaves a fine-tune with almost no batch diversity: the policy
std fell 0.30 -> 0.22 with entropy_coef at 0.0, and progress peaked mid-run then decayed. Mixed envs are
legal by construction (pool courses are flood-filled, the authored lane is validated), which is why this
is a mix rather than jitter on validated prop poses."""

POOL_SIZE = 256
"""Pre-validated courses kept per env-pool. See `reset_corridor_field` for why this exists."""

COURSE_FILE_VERSION = 2

PROP_SWAP_TEMPLATES = {
    "cardboard_box": "crate",
    "trash_can": "low_block",
    "bedside_table": "cylinder",
    "traffic_cone": "obstacle",
}
"""Which existing scene entry already spawns each validated prop; the template for its variants."""


def _course_spec(path: str) -> dict:
    """The participant course as ``{slot: entry or None}``, shape-checked but not yet flood-filled."""
    spec = json.loads(pathlib.Path(path).read_text())
    version = spec.get("version")
    if version != COURSE_FILE_VERSION:
        raise ValueError(f"{path}: course version {version!r}, this build reads {COURSE_FILE_VERSION}")
    slots = spec.get("slots", {})
    unknown = sorted(set(slots) - set(PROP_SLOTS))
    if unknown:
        raise ValueError(f"{path}: unknown slot(s) {unknown}; known slots are {list(PROP_SLOTS)}")
    for slot, entry in slots.items():
        if entry is None:
            continue
        prop = entry.get("prop") or SLOT_ASSET_FOOTPRINT[slot][0]
        if prop not in corridor.PROPS:
            raise ValueError(
                f"{path}: slot {slot} asks for {prop!r}, not a validated prop ({sorted(corridor.PROPS)})"
            )
    return slots


def _course_poses_by_name(path: str) -> dict:
    """Load one participant course as ``{slot: [x, y, yaw_rad]}``, null slots parked.

    v2 format, slot-keyed with a free prop per slot -- prop swapping is the point, see
    :meth:`MicroDuckCorridorEnvCfg._apply_course_meshes`:

        {"version": 2, "slots": {"obstacle": {"prop": "trash_can", "x": 0.4, "y": -0.2,
         "yaw_deg": 90.0}, ..., "thin_post": null}}

    A null slot parks its prop out of the lane. The same ``corridor.validate`` the editor calls
    gates the file here, so a course approved in the viewport cannot fail in the run, or vice
    versa (D11: one implementation, no second opinion).
    """
    slots = _course_spec(path)

    placements, poses = [], {}
    for slot in PROP_SLOTS:
        entry = slots.get(slot)
        if entry is None:
            poses[slot] = [PARK_X, park_y(PROP_SLOTS.index(slot)), 0.0]
            continue
        prop = entry.get("prop") or SLOT_ASSET_FOOTPRINT[slot][0]
        placement = {
            "prop": prop,
            "x": float(entry["x"]),
            "y": float(entry["y"]),
            "yaw_deg": float(entry.get("yaw_deg", 0.0)),
        }
        placements.append(placement)
        poses[slot] = [placement["x"], placement["y"], math.radians(placement["yaw_deg"])]

    verdict = corridor.validate(placements, corridor.DUCK_CLEARANCE)
    if not verdict["ok"]:
        raise ValueError(f"{path}: course refused -- " + "; ".join(verdict["problems"]))
    print(f"[corridor] loaded course {path} ({len(placements)} props, validated)", flush=True)
    return poses


def _course_poses_cached(env, path: str) -> dict:
    """`_course_poses_by_name` once per file version -- a reset fires for many envs, not once."""
    mtime = pathlib.Path(path).stat().st_mtime
    if getattr(env, "_corridor_course", None) != (path, mtime):
        env._corridor_course = (path, mtime)
        env._corridor_course_poses = _course_poses_by_name(path)
    return env._corridor_course_poses


def _prop_prims(env) -> list:
    """Prop prims this env moves on reset. Prop *meshes* change; the six slots do not (see
    `_apply_course_meshes`), so the set of names is the same as the field task's."""
    return list(OBSTACLE_CELLS)


def _build_course_pool(env, num_props: tuple[int, int], clearance: float, seed: int):
    """Draw POOL_SIZE courses once, as a [P, name, 3] tensor on the GPU.

    A course costs about 20 ms to sample and validate, and a reset fires for every env that ends an
    episode. Measured, not theorised: sampling per env per reset put this task at 17.8 s/iteration at
    2,048 envs where the same GPU runs the obstacle task at 4.0. A reset is not rare -- at 2,048
    envs with short early episodes it is nearly every env, every iteration.

    The pool bounds layout diversity to 256 distinct courses per run, which is a real trade and not
    a free win: it is also roughly what a participant's designer can produce in twelve minutes, and
    the diversity that matters for robustness is which prop is where, not the 4th decimal of its x.
    """
    rows = []
    rng = random.Random(seed * 7_919 + len(num_props))
    for _ in range(POOL_SIZE):
        course = _draw_course(rng, rng.randint(*num_props), clearance)
        rows.append([[course[name]["x"], course[name]["y"], math.radians(course[name]["yaw_deg"])]
                     for name in PROP_SLOTS])
    return torch.tensor(rows, device=env.device, dtype=torch.float32)   # [P, 6, 3]


def reset_corridor_field(
    env,
    env_ids,
    num_props: tuple[int, int] = (3, 5),
    clearance: float = corridor.DUCK_CLEARANCE,
    fixed: bool = False,
    seed: int = 0,
    course_file: str | None = None,
):
    """Re-roll the lane on every reset, or replay one fixed course.

    ``fixed=False`` (training, per D10/D11): a fresh validated course per env per reset, so the
    policy cannot memorise a layout. ``fixed=True`` (evaluation): every env's course is a pure
    function of ``seed`` and the env index, so a leaderboard run is repeatable to the metre and two
    checkpoints can be scored on literally the same lane.
    """
    ids = env_ids if torch.is_tensor(env_ids) else torch.arange(env.num_envs, device=env.device)
    device = env.device

    # Upstream's command term reads these two per-env tensors when it picks a destination, and the
    # term that used to create them is the one this replaces. Creation is lazy upstream too, so
    # mirror that: layout stays -1 ("unknown"), which is the honest value and matches no layout
    # branch -- every redirect in _sample_destinations then leaves the direction forward, and the
    # corridor override overwrites the point with B anyway.
    if not hasattr(env, "microduck_obstacle_layout"):
        env.microduck_obstacle_layout = torch.full((env.num_envs,), -1, device=device, dtype=torch.long)
    if not hasattr(env, "microduck_front_obstacle_index"):
        env.microduck_front_obstacle_index = torch.full(
            (env.num_envs,), 0, device=device, dtype=torch.long
        )

    poses: dict = {}
    if course_file:
        # Course mode: one authored lane, parked slots and all. Cheap because there is nothing to
        # sample -- the flood fill already ran once when the file was read.
        poses_by_name = _course_poses_cached(env, course_file)
        prims = _prop_prims(env)
        for name in prims:
            row = poses_by_name.get(name, [PARK_X, park_y(prims.index(name)), 0.0])
            poses[name] = torch.tensor([row] * len(ids), device=device)
        if COURSE_MIX > 0.0:
            # A slice of envs run a flood-filled pool course instead. Both sources are validated, so no
            # geometry here is one the validator did not approve -- that is why the diversity comes as a
            # mix and not as jitter on the participant's own prop poses, where a 0.05 m shove can close a
            # gap the designer was told had only 0.08 m of margin.
            key = (num_props, clearance, fixed, seed)
            if getattr(env, "_corridor_pool_key", None) != key:
                env._corridor_pool = _build_course_pool(env, num_props, clearance, seed)
                env._corridor_pool_key = key
            pool = env._corridor_pool
            picked = torch.randint(POOL_SIZE, (len(ids),), device=device)
            on_course = torch.rand(len(ids), device=device) >= COURSE_MIX
            for slot_index, name in enumerate(PROP_SLOTS):
                if name not in poses:
                    continue
                poses[name] = torch.where(on_course.unsqueeze(1), poses[name], pool[picked, slot_index])
            if not getattr(env, "_corridor_mix_printed", False):
                env._corridor_mix_printed = True
                print(f"[corridor] course mix on: {int(on_course.sum())} of {len(ids)} envs on the "
                      f"authored lane this reset, the rest on pool courses (re-drawn every reset)", flush=True)
    else:
        key = (num_props, clearance, fixed, seed)
        if getattr(env, "_corridor_pool_key", None) != key:
            env._corridor_pool = _build_course_pool(env, num_props, clearance, seed)
            env._corridor_pool_key = key
        pool = env._corridor_pool

        # Which course each env gets: a pure function of its index when scoring, uniform when
        # training.
        picked = (ids % POOL_SIZE) if fixed else torch.randint(POOL_SIZE, (len(ids),), device=device)
        for slot_index, name in enumerate(PROP_SLOTS):
            poses[name] = pool[picked, slot_index]

    # Walls are the lane. They are the same primitives upstream already spawns, so the contact
    # sensor and the ToF ray targets pick them up for free -- which is the point: the duck has to
    # treat a wall as an obstacle, and the only way to teach that is to not exempt them.
    for name, sign in (("wall_left", -1.0), ("wall_right", 1.0)):
        poses[name] = torch.tensor([[0.0, sign * WALL_Y, 0.0]] * len(ids), device=device)

    for name in poses:
        asset = env.scene[name]
        root_state = asset.data.default_root_state.torch[ids].clone()
        origin = env.scene.env_origins[ids]
        yaw = poses[name][:, 2]
        # SET, not add. Every prop asset in this scene is authored at x = −1.4 with y offsets of −1.4 / 0 /
        # +1.4, and adding the course pose on top of that default slid every placed prop by the authored
        # offset: a prop legally authored at x = −0.70 ended up at −2.10, which is exactly what the spawn
        # overlap forensics measured (duck at −2.23, nearest prop at −2.10, 14,616 of 15,018 resets with a
        # prop inside the duck's envelope, the `obstacle` slot nearly all of them). So the lane a policy
        # trained on was not the lane the validator approved: props sat 1.4 m closer to the start and up to
        # 1.4 m off in y. That is a plausible mechanism for every "reward climbs but arrivals never do" run
        # in this project's history, and for a crash rate near 100% inside one second of spawn.
        # Placement is expressed in the frame `corridor.py` validates in -- absolute and lane-local. Where
        # an artist happened to park an asset is not part of the task definition.
        root_state[:, 0] = origin[:, 0] + poses[name][:, 0]
        root_state[:, 1] = origin[:, 1] + poses[name][:, 1]
        root_state[:, 2] = origin[:, 2] + root_state[:, 2]   # keep the authored height; they sit on floor
        root_state[:, 3:7] = math_utils.quat_from_euler_xyz(
            torch.zeros_like(yaw), torch.zeros_like(yaw), yaw
        )
        root_state[:, 7:] = 0.0
        asset.write_root_pose_to_sim_index(root_pose=root_state[:, :7], env_ids=ids)
        asset.write_root_velocity_to_sim_index(root_velocity=root_state[:, 7:], env_ids=ids)


def lane_exit(env, edge_y: float = LANE_EDGE_Y, end_margin: float = 0.25) -> torch.Tensor:
    """Episode ends when the duck's shell crosses the lane edge, or it walks past the far end.

    This term *is* the wall. It used to be documented as an assertion that the physical walls were
    present — "with hard walls this should be unreachable" — and that sentence was wrong for weeks:
    the walls never collided, so what looked like a leak was the lane's only boundary working
    correctly, just set 0.3 m outside the wall it was supposed to be guarding.

    `edge_y` is derived, not tuned: `HALF_W` minus the duck's measured half-width, so the duck is
    terminated exactly where it would start to overlap the wall a participant can see. Setting it any
    wider would let the duck occupy the clearance the validator promised the course needs.
    """
    relative = env.scene["robot"].data.root_link_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    # One expression, as it has always been. Factoring this into two predicate helpers briefly produced
    # `bitwise_or_cuda not implemented for Float` from this line with nothing in the source explaining it,
    # which is a bad reason to lose a working termination; the helpers below exist for the monitor, which
    # needs the branches separately, and they return explicitly-typed bools.
    return (relative[:, 1].abs() > edge_y) | (relative[:, 0].abs() > HALF_L + end_margin)


def lane_exit_side(env, edge_y: float = LANE_EDGE_Y):
    """Leaving sideways past the lane edge. Split out of `lane_exit` because the two ways out mean
    different things: this one is a driving failure, the other is a duck that has already finished."""
    y = env.scene["robot"].data.root_link_pos_w.torch[:, 1] - env.scene.env_origins[:, 1]
    return torch.as_tensor(y.abs() > edge_y, dtype=torch.bool, device=y.device), y


def lane_exit_end(env, end_margin: float = 0.25):
    """Walking past the far end. Unreachable now that `reached_finish` ends the episode at B, and kept
    as the assertion that claim is."""
    x = env.scene["robot"].data.root_link_pos_w.torch[:, 0] - env.scene.env_origins[:, 0]
    return torch.as_tensor(x.abs() > HALF_L + end_margin, dtype=torch.bool, device=x.device), x


def wall_proximity(env, warn_y: float = LANE_WARN_Y, edge_y: float = LANE_EDGE_Y) -> torch.Tensor:
    """0 at the centre line, 1 at the lane edge: how far the duck has encroached on a wall.

    Replaces a contact-based penalty that could never fire. The old term read a `wall_contacts` sensor
    filtered to the two wall prims; no contact was ever reported, across every run, while `lane_exit`
    was ending the majority of episodes — the two facts sat next to each other unnoticed until someone
    put them side by side. The sensor has been deleted from the scene: it reported 20-46 N with the
    duck dead centre (so its filter was matching something other than the walls) and 0 N when the duck
    was inside the wall, which is the worst possible combination of answers.

    The replacement is geometric and continuous: encroachment past `warn_y` costs proportionally, and
    `warn_y` is the validator's own clearance envelope. It gives the policy something to steer with
    *before* the termination that would otherwise end the episode with no warning at all — which is the
    actual reason to have walls in a lane: not to stop the duck, but to tell it where the middle is.
    """
    relative = env.scene["robot"].data.root_link_pos_w.torch[:, 1] - env.scene.env_origins[:, 1]
    span = max(edge_y - warn_y, 1e-6)
    return ((relative.abs() - warn_y) / span).clamp(0.0, 1.0)


def _lane_wall_usd(size: tuple[float, float, float]) -> str:
    """Author a collision-bearing box USD and return its path. Idempotent; generated once per size.

    Why this function exists at all, stated plainly because it is the load-bearing fact of the whole
    corridor task: `sim_utils.CuboidCfg` — which is what upstream spawns `wall_left`/`wall_right`
    from (`wall_left = tall_box.replace(...)`) — produces a prim subtree in this image with **no
    collision API anywhere in it**, so the walls were decoration. Measured, not inferred: the duck was
    teleported to y = +0.68 and +0.80, inside and past the wall's own volume (the wall spans
    |y| 0.59–0.71), released, and the solver left it at 0.692 and 0.803. Nothing pushed it out. The
    59% `field_boundary` termination rate was the duck walking through a painted line, and the
    `wall_contact` penalty was a term attached to a sensor watching geometry that cannot be touched.

    The traffic cone, by contrast, spawns from `UsdFileCfg` and carries `PhysicsCollisionAPI` +
    `PhysicsMeshCollisionAPI` on its Mesh — and it *does* collide (31% of episodes end on prop
    contact). So the pipeline honours those two APIs and the fix is to hand the walls geometry that
    already has them, rather than to keep fighting a shape spawner that silently drops them.

    Authored at final size on purpose: the cone proves anisotropic `scale=` works, but a lane whose
    collider is a scaled unit cube is a lane whose collider depends on how the converter handles
    non-uniform scale. One box, one size, one file named after its dimensions.

    Z-up, meters, 8 vertices / 6 quads, centred on the origin so the prim's own position is the
    wall's centre exactly as `init_state.pos` sets it.
    """
    from pxr import Usd, UsdGeom, UsdPhysics  # after Kit, like everything else here

    out_dir = pathlib.Path(os.environ.get("CORRIDOR_ASSET_DIR", "/data/lab/assets"))
    out_dir.mkdir(parents=True, exist_ok=True)
    # v2 in the name is not decoration: the first version of this asset had no defaultPrim, and a
    # generated asset that loads as an unresolved reference is exactly the kind of half-fixed file a
    # size-only cache would keep serving forever. Content revisions belong in the filename.
    name = "lane_wall_v7_{}x{}x{}".format(*(f"{s:.3f}" for s in size))
    path = out_dir / f"{name}.usd"
    # Recipe sidecar, not a size check. A generated asset that is merely *present* is how this task
    # nearly shipped a wall with no articulation root: the filename encoded only the dimensions, so
    # the second version of the recipe reused the first version's file and the failure looked like a
    # physics mystery. If the recipe string changes, the file is rewritten.
    sidecar = path.with_suffix(".recipe")
    if path.is_file() and path.stat().st_size > 0 and sidecar.is_file():
        if sidecar.read_text().strip() == name:
            return str(path)

    # Authored in lane order, and the compensation that used to be here is the story of why.
    # `mj_model` reported geom_size [0.06, 0.15, 2.56] for an authored (5.12, 0.12, 0.30) box, which
    # looked like the Z-up->Y-up converter permuting the mesh axes, so the authoring was "fixed" by
    # pre-permuting the size tuple. That put a 5.12 m slab across the lane near the start line: two
    # different policies then both stopped at best_x = -2.15 and -2.17, which is not a behavioural
    # similarity, it is a wall in the wrong place, and it made every checkpoint look collapsed.
    # Lesson kept: a geom_size from the solver is a claim about a *hull*, not a licence to rewrite the
    # authoring. The wall is authored as it looks and is, as before, not a barrier — see D12.
    hx, hy, hz = (v / 2.0 for v in size)

    points = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
    ]
    # Outward-facing quads (right-hand rule), so the hull is not inside-out for whichever
    # collision approximation the converter picks.
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    # Shape copied off the working asset, not invented: the cone's defaultPrim is an Xform and the
    # colliding Mesh is its CHILD. Authoring the defaultPrim as the Mesh itself (the obvious choice)
    # produces a stage that imports cleanly, reports no errors, and yields no articulation for the
    # Newton rigid-object view — "No articulations matching pattern .../wall_left". The wrapper is
    # where Isaac Lab puts the rigid body, so the wrapper has to exist.
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/Root/lane_wall")
    # Plain python lists: pxr coerces them, and this image's Vt bindings have already cost
    # enough time (GetTypeName yes, GetType().typeName no). Let the attributes coerce.
    mesh.CreatePointsAttr(list(points))
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([i for quad in faces for i in quad])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    # Exactly the cone's two APIs and nothing more — no ArticulationRootAPI, because the cone has none
    # and it demonstrably collides. Every schema added "just in case" here is a schema whose absence
    # from the working asset would have to be explained later.
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    collision = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
    # The step that actually makes it collide. Without an approximation the geom reaches MJWarp as a
    # raw triangle soup — the geom exists (`/World/envs/env_0/wall_left/lane_wall_102` is in mj_model's
    # geom list, verified), it simply never produces a contact against the duck's spheres. The cone
    # gets a hull from its exporter, which is the only reason props stop the duck and walls did not.
    collision.GetApproximationAttr().Set("convexHull")
    if not stage.GetRootLayer().Save():
        raise RuntimeError(f"could not write the lane wall asset to {path}")
    sidecar.write_text(name + "\n")
    return str(path)


def tof_axis_report(quat_wxyz) -> tuple[tuple[float, float, float], float]:
    """Optical axis and pitch below horizontal for a WXYZ camera quaternion looking down its local -Z.

    The same number both sides of the calibration need: `tof-calibrate.py` prints it for the sim, and the
    hardware frames are reduced to the row the target lands in, which is the same information.
    """
    w, x, y, z = (float(v) for v in quat_wxyz)
    axis = (
        -2.0 * (x * z + w * y),
        -2.0 * (y * z - w * x),
        -(1.0 - 2.0 * (x * x + y * y)),
    )
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -axis[2]))))
    return axis, pitch


def tof_fov_hint(sensor_cfg) -> float:
    """Field of view implied by the pinhole aperture, so the log line reports what the sensor will do."""
    hor = getattr(sensor_cfg.pattern_cfg, "horizontal_aperture", 0.0) or 0.0
    focal = getattr(sensor_cfg.pattern_cfg, "focal_length", 1.0) or 1.0
    return math.degrees(2.0 * math.atan(hor / (2.0 * focal))) if hor > 0.0 else float("nan")


def _wall_spawn_cfg(usd_path: str):
    """Spawn cfg for one wall: a kinematic rigid body whose own USD carries the collider.

    Deliberately mirrors the traffic cone's cfg (`UsdFileCfg` + kinematic rigid body, no explicit
    `collision_props` because the APIs live in the asset). `make_uninstanceable` matters: the two
    walls in an env share the same asset, and an instanced collider is one shared shape — which is
    precisely the kind of sharing that already bit this task once (`A prim already exists at path:
    /World/envs/env_0/cylinder`, from a spawn object assigned to two scene entries).
    """
    import copy

    import isaaclab.sim as sim_utils

    template = sim_utils.UsdFileCfg(
        usd_path=usd_path,
        # Exactly how the cone asks for it: a kinematic rigid body, no explicit collision_props,
        # because the collider APIs are inside the asset. Copying the cone's proven shape is the
        # point — this task has already been fooled once by a spawner that asked for collision
        # (CuboidCfg's collision_enabled=True) and quietly delivered none.
        rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
        make_uninstanceable=True,
    )
    return copy.deepcopy(template)


def _lane_x(env) -> torch.Tensor:
    """Lane-local x, 0 at the start line. Same expression `corridor_progress` uses, factored so the
    new-ground and waypoint terms cannot drift from it."""
    return (env.scene["robot"].data.root_link_pos_w.torch[:, 0] - env.scene.env_origins[:, 0]) + HALF_L


def corridor_new_ground(env) -> torch.Tensor:
    """Metres of lane this env has never covered before, this step.

    Stateful, and deliberately so: the whole point is a term whose value depends on history. The
    persistent-tensor pattern is copied from `arrival_monitor`, which has run this way in production for
    days, including re-anchoring on reset (`episode_length_buf <= 1`) so a new episode starts at its own
    start line rather than inheriting the previous episode's furthest point.
    """
    seen = getattr(env, "_corridor_max_seen", None)
    if seen is None or seen.shape[0] != env.num_envs:
        seen = torch.full((env.num_envs,), -1.0, device=env.device)
    x = _lane_x(env)
    seen = torch.where(env.episode_length_buf <= 1, x, seen)
    gain = (x - seen).clamp(0.0, 1.0)
    env._corridor_max_seen = torch.maximum(seen, x)
    return gain


def corridor_waypoints(env) -> torch.Tensor:
    """How many waypoints this env crossed *for the first time* this episode (0, 1, 2 or 3)."""
    frac = torch.tensor(WAY_FRACTIONS, device=env.device)
    flags = getattr(env, "_corridor_way_flags", None)
    if flags is None or flags.shape[0] != env.num_envs:
        flags = torch.zeros(env.num_envs, len(WAY_FRACTIONS), dtype=torch.bool, device=env.device)
    at = (_lane_x(env) / LANE_LENGTH).unsqueeze(1)
    flags = torch.where((env.episode_length_buf <= 1).unsqueeze(1), torch.zeros_like(flags), flags)
    newly = (at >= frac) & ~flags
    env._corridor_way_flags = flags | (at >= frac)
    return newly.sum(dim=1).to(at.dtype)


def corridor_living_cost(env) -> torch.Tensor:
    """One per step. A negative weight makes time itself cost something."""
    return torch.ones(env.num_envs, device=env.device)


def corridor_progress(env) -> torch.Tensor:
    """Metres travelled down the lane, normalised.

    Upstream's `navigation_progress` rewards closing distance on a destination it samples from a
    layout convention. In a lane the thing being earned is metres along +X, and the number shown on
    stage has to be the one the duck is actually chasing.
    """
    robot_x = _lane_x(env)
    # Side effect, and deliberately driven from here: see arrival_monitor's note on why the
    # instrumentation rides on a term that demonstrably runs instead of its own zero-weight term.
    arrival_monitor(env)
    return robot_x.clamp(0.0, LANE_LENGTH) / LANE_LENGTH


def arrival_monitor(env, print_every: int = 64) -> torch.Tensor:
    """Log how often the duck actually finishes the lane. Returns zeros; called for its side effect
    from `corridor_progress` rather than as its own term.

    A dedicated zero-weight `arrival_monitor` reward term was tried first and printed nothing across
    two complete runs, on both the 32-env and 2,048-env settings -- so whatever the term manager does
    with weightless terms, it is not "compute it every step" as advertised. Instrumentation belongs on
    a code path that is observed to run: `progress` shows up in TensorBoard changing, so it runs, and
    it now drives this.

    Mean reward cannot answer the only question the event asks. The 250-iteration lane run sat at
    "reward 24" while its arrival term was 0.09 -- it was walking forward, not finishing. This keeps
    sticky per-episode flags and prints arrivals / crashes / median finish time when an episode
    closes, so the number is in the log and on screen without anyone reading TensorBoard tags live.

    It rides as a zero-weight reward term on purpose: observation terms would change the observation
    dimensions and break checkpoint loading, and zero-weight reward terms are still computed and
    logged (upstream's `clearance` and `ungated_progress` prove that -- they appear as TensorBoard
    tags while contributing nothing).
    """
    st = getattr(env, "_corridor_stats", None)
    if st is None:
        st = {
            "reached": torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
            "crashed": torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
            # Left the lane. `lane_exit` is documented as the assertion that the walls are real, and
            # for weeks that assertion was unfalsifiable from the log: the run's termination breakdown
            # only appeared in TensorBoard, which the eval does not write. Counting it here is what
            # makes "the walls are decoration" a number you can read out of a 3-minute eval.
            "exited": torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
            # Crash forensics. The launch pocket guarantees 0.80 m of clear lane in front of the duck,
            # yet the median episode in one run closed after 0.1 s at 0.3 m of travel — a duck cannot
            # reach a prop in five physics steps. Either the duck is dying on something that is not a
            # prop, or `obstacle_collision` is reporting contacts that are not there. These two lists
            # decide it: for every crash, the |y| it happened at and the surface-to-surface distance to
            # the nearest placed prop. A crash with no prop within touching distance is a false positive.
            "speed_sum": 0.0,
            "speed_n": 0,
            "crash_fast": 0, "crash_slow": 0, "crash_fast_x": 0,
            "reset_ret": [], "reset_gap": [], "reset_far": [], "reset_tot": [],
            "reset_slot_bad": 0, "reset_n_bad": 0, "reset_slot_x": [], "reset_duck_x": [],
            "reset_slot_counts": torch.zeros(len(PROP_SLOTS), device=env.device, dtype=torch.long),
            "corr_n": 0, "corr_sx": 0.0, "corr_sy": 0.0,
            "corr_sxx": 0.0, "corr_syy": 0.0, "corr_sxy": 0.0,
            "seen_rate_sum": 0.0, "seen_rate_n": 0,
            "sensor_h_sum": 0.0, "sensor_h_n": 0,
            # No `tof_axis` metric here any more. Two versions of it produced confident, opposite answers —
            # first composed from `trunk_base` because the articulation has no body named head, then from
            # `quat_w_world` with a camera-frame convention that could not be verified without hit
            # positions (which upstream's data_types deliberately omits). The spawn-return measurement
            # below replaced it: same question, no convention to get wrong. See notes/TOF-MOUNT.md.
            "crash_y": [],
            "crash_tof_nearest": [],
            "crash_tof_rays": [],
            # Same instant, three questions, because `blind=` and dense band sampling disagreed (68% versus
            # 0-3%): what is physically in front of the eye (unclipped ray distance), what the policy was
            # handed (delivered frame), and how stale that frame was. A sensor acquired at 15 Hz read at the
            # 50 Hz control rate can legitimately have nothing to say.
            "crash_tof_ideal": [],
            "crash_tof_age": [],
            "finish_t": [],
            "exit_y_n": 0,
            "exit_x_n": 0,
            "crash_gap": [],
            "steps": torch.zeros(env.num_envs, device=env.device),
            "max_x": torch.full((env.num_envs,), -LANE_LENGTH, device=env.device),
            "prev_len": torch.zeros(env.num_envs, device=env.device),
            "episodes": 0,
            "arrived": 0,
            "crashes": 0,
            "exits": 0,
            "times": [],
            "arrival_times": [],
            "distances": [],
            "step": 0,
        }
        # Surface-to-surface needs a radius, not a centre distance: a 0.5 m centre gap to a bedside table
        # is contact, and quoting centre distances would hide exactly the false positives being hunted.
        st["radii"] = torch.tensor(
            [math.hypot(corridor.PROPS[SLOT_ASSET_FOOTPRINT[s][0]]["x"] / 2.0, corridor.PROPS[SLOT_ASSET_FOOTPRINT[s][0]]["y"] / 2.0) for s in PROP_SLOTS],
            device=env.device,
        )
        # The articulation has no body named "head" — it has neck, neck_pitch_1 and jaw_soft — which is how
        # an earlier attempt to compose the sensor frame from a body name silently fell back to
        # `trunk_base` and reported the ToF at 0.02 m. The frame is taken from the sensor itself now
        # (`pos_w`), and no orientation is composed by hand. See notes/TOF-MOUNT.md.
        if FORENSICS and not st.get("tof_announced"):
            print(f"[corridor] head_tof data attrs="
                  f"{[a for a in dir(env.scene['head_tof'].data) if not a.startswith('_')]}")
            st["tof_announced"] = True

        if st.get("step", 0) <= 1:
            # Stated outside the gate, because the gate is the thing being checked. CORRIDOR_FORENSICS halves
            # training cost when off, so it is off for training and on for scoring -- and when it failed to
            # reach the pod, the scoring run printed episodes and mean_speed and none of the crash/spawn/sensor
            # columns, which reads as "this policy never crashes" rather than "the measurement stopped".
            # Two consecutive evals differed that way before it was caught by noticing which words were absent.
            print(f"[corridor] rewards: progress={REW_PROGRESS} arrival={REW_ARRIVAL} "
                  f"risk={REW_RISK} rate={REW_RATE} fail={REW_FAIL} wall={REW_WALL}", flush=True)
            print(f"[corridor] forensics={'on' if FORENSICS else 'off'} "
                  f"(CORRIDOR_FORENSICS={os.environ.get('CORRIDOR_FORENSICS', '<unset>')})", flush=True)
        env._corridor_stats = st

    x = env.scene["robot"].data.root_link_pos_w.torch[:, 0] - env.scene.env_origins[:, 0]
    tol = arrive_tolerance(env)
    if not st.get("arrive_tol_printed"):
        # Say what the run counted, and say so loudly when someone has overridden the tolerance below the
        # radius the command stops at. The failure this guards is silent: the column stays plausible and the
        # conclusion "the duck cannot finish this lane" is flat wrong.
        stop_r = stop_radius(env)
        print(f"[corridor] arrival threshold: x >= {FINISH[0] - tol:.2f} m (tolerance {tol:.2f}"
              f"{'' if ARRIVE_TOL is not None else ', = the command stop radius'}); "
              f"navigation command stops the duck within {stop_r:.2f} m of B "
              f"(x >= {FINISH[0] - stop_r:.2f} m)"
              + ("  <-- WARNING: the command parks the duck short of the arrival threshold, so `arrived` "
                 "can only count coast-overs" if stop_r == stop_r and stop_r > tol + 1e-9 else ""), flush=True)
        st["arrive_tol_printed"] = True
    st["reached"] |= x >= FINISH[0] - tol
    st["crashed"] |= prop_collision_after_grace(env, float(os.environ.get("CORRIDOR_CRASH_GRACE_S", "0.5")))
    ey_hit, _ = lane_exit_side(env)
    ex_hit, _ = lane_exit_end(env)
    st["exited"] |= ey_hit | ex_hit
    st["exit_y_seen"] = st.get("exit_y_seen", torch.zeros_like(st["exited"])) | ey_hit
    st["exit_x_seen"] = st.get("exit_x_seen", torch.zeros_like(st["exited"])) | ex_hit

    fresh_reach = st["reached"] & ~st.get("reach_seen", torch.zeros_like(st["reached"]))
    if bool(fresh_reach.any()):
        rows = fresh_reach.nonzero().flatten()
        # The only honest finish time: the step the duck first crossed B, not the step its episode
        # happened to close. See reached_finish — the old number was the clock, always.
        st["finish_t"] += (st["steps"][rows] * env.step_dt).tolist()
        st["reach_seen"] = st.get("reach_seen", torch.zeros_like(st["reached"])).clone()
        st["reach_seen"] |= fresh_reach

    # ---- forensics (opt-in: `CORRIDOR_FORENSICS=1`, which `corridor-eval.sh` sets) ------------------
    # Everything in this block runs inside a reward term, so it runs on *every step of training*. With it
    # on, a 200-iteration run at 2,048 envs went from ~4.9 s/iter to ~7.3 s/iter — 16 minutes became 25 —
    # and 25 minutes does not fit a 15-18 minute event block. The cheap sticky counters above stay always
    # on; the per-step sensor reads and the prop-distance raster do not.
    duck_pos = env.scene["robot"].data.root_link_pos_w.torch[:, :2]
    surface_gap = None
    if FORENSICS:
        # Distance to the nearest placed prop, surface to surface. Slots are the six obstacle assets; the
        # walls are excluded on purpose, because lane_exit already counts those and mixing them in would
        # turn a wall graze into a "prop crash". A radius is subtracted rather than comparing centre
        # distances: a 0.5 m centre gap to a bedside table *is* contact, and centre distances would hide
        # exactly the false positives this was written to hunt.
        prop_pos = torch.stack(
            [env.scene[name].data.root_link_pos_w.torch[:, :2] for name in PROP_SLOTS], dim=1
        )
        surface_gap = (
            (duck_pos[:, None, :] - prop_pos).norm(dim=-1) - st["radii"].unsqueeze(0)
        ).min(dim=1).values

        # Does the sensor report props at all? Two earlier attempts to answer that by reasoning about the
        # mount quaternion produced opposite confident answers, so this measures instead. Sampling the
        # sensor's nearest valid return against the true nearest-prop distance needs no camera convention;
        # only steps with at least one valid return count, because a step with no return carries no
        # information rather than information about free space.
        try:
            tof = env.scene["head_tof"]
            rng = tof.observation
            ok = (
                torch.isfinite(rng)
                & (rng >= tof.cfg.randomization.minimum_distance)
                & (rng <= tof.cfg.max_distance)
            )
            seen_any = ok.flatten(1).any(dim=1)
            near_valid = torch.where(ok, rng, torch.full_like(rng, float("inf"))).flatten(1).amin(dim=1)
            # Sensor height straight from the sensor's own world position — no quaternion, no convention.
            # It matters because "the nearest return is 0.3 m" reads very differently when the eye doing
            # the looking sits 0.13 m off the floor.
            st["sensor_h_sum"] += float(tof.data.pos_w[:, 2].mean())
            st["sensor_h_n"] += 1
            st["seen_rate_sum"] += float(seen_any.float().mean())
            st["seen_rate_n"] += 1
            if int(st["steps"][0]) % 8 == 0:
                sel = seen_any & (near_valid < float("inf"))
                if bool(sel.any()) and surface_gap is not None:
                    # Named `gaps`/`rets`, not x/y. A previous version used x, which shadowed the lane-local
                    # x this function had already computed, and eight lines later
                    # `torch.maximum(st["max_x"], x)` died with "size of tensor a (8) must match tensor
                    # b (5)". The error named the victim line, not the culprit — the standard reward-term
                    # hazard, since every term in here shares one function namespace.
                    gaps = surface_gap[sel]
                    rets = near_valid[sel]
                    st["corr_n"] += int(sel.sum())
                    st["corr_sx"] += float(gaps.sum())
                    st["corr_sy"] += float(rets.sum())
                    st["corr_sxx"] += float((gaps * gaps).sum())
                    st["corr_syy"] += float((rets * rets).sum())
                    st["corr_sxy"] += float((gaps * rets).sum())
            # The convention-free version, and the one the ToF-mount finding rests on: what the sensor reads
            # on the first step after a reset, a moment whose geometry the launch-pocket rule guarantees
            # (no prop nearer than 0.8 m to the start line). If the nearest return is around the sensor's
            # own height above the floor instead of around the distance to the nearest prop, the
            # observation is describing the ground, not the course. `rays_beyond_0.6m` is the information
            # horizon: a sensor that only ever reports the floor cannot inform an avoidance policy, and no
            # amount of training fixes an observation that does not contain the thing being avoided.
            # Spawn overlap. `median_true_gap` of −0.10 m during training said something was standing on
            # the duck at the start line even with a 0.5 s grace on the collision term — and a grace that
            # long rules out stale contact history, since a one-step artifact cannot survive 25 steps.
            # So: count the resets where a prop is inside the duck's envelope, name the slot, and record
            # where that prop was. This is the difference between "the crash rate is high" and "slot X is
            # not being moved out of the lane on reset", and only the second one is fixable.
            fr = st.get("fresh_reset", torch.zeros_like(duck_pos[:, 0], dtype=torch.bool))
            if bool(fr.any()):
                rows0 = fr.nonzero().flatten()
                dmat = (duck_pos[:, None, :] - prop_pos).norm(dim=-1) - st["radii"].unsqueeze(0)
                dmin = dmat.min(dim=1).indices
                st["reset_slot_counts"] += torch.bincount(dmin[rows0], minlength=len(PROP_SLOTS)).to(
                    st["reset_slot_counts"].dtype
                )
                st["reset_slot_x"] += (prop_pos[rows0, dmin[rows0], 0] - env.scene.env_origins[rows0, 0]).tolist()
                # The duck's own lane-local x at the same instant. Both have to be reported: "a prop is
                # inside the duck" is only diagnosable once you know whether the prop is at the start line
                # or the duck is somewhere it shouldn't be. Earlier this recorded *world* x across 2,048
                # envs spaced 14 m apart, which produced a confident median of nothing at all.
                st["reset_duck_x"] += (duck_pos[rows0, 0] - env.scene.env_origins[rows0, 0]).tolist()
                st["reset_slot_bad"] += int((dmat[rows0, dmin[rows0]] < 0.0).sum())
                st["reset_n_bad"] += int(len(rows0))

            if bool(st.get("fresh_reset", torch.zeros_like(seen_any)).any()) and surface_gap is not None:
                rows0 = st["fresh_reset"].nonzero().flatten()
                st["reset_far"] += ((ok & (rng > 0.6)).flatten(1).sum(dim=1))[rows0].tolist()
                st["reset_tot"] += (ok.flatten(1).sum(dim=1))[rows0].tolist()
                st["reset_ret"] += near_valid[rows0].tolist()
                st["reset_gap"] += surface_gap[rows0].tolist()
                st["fresh_reset"] = torch.zeros_like(st["fresh_reset"])
        except Exception:  # noqa: BLE001 — forensics must never be able to kill a run being scored
            pass

    if TOF_DEAD and env.num_envs <= 64 and int(st["step"]) % int(os.environ.get("CORRIDOR_TOF_DEAD_EVERY", "5")) == 0:
        # `no_hit` = not one of the 64 zones hit anything in the ideal capture. `discarded` = the ideal capture
        # hit something but the delivered frame carries no valid return, i.e. the corruption model threw it
        # away. Those two words are the whole point of the block.
        try:
            tof = env.scene["head_tof"]
            delivered = tof.observation
            raw = tof.data.output["distance_to_image_plane"].torch.reshape(delivered.shape)
            # What is reported before corruption, same optical-axis convention as `delivered` so the two
            # medians are comparable. There is no unclipped ray distance on this data class (no `ray_hits_*`
            # buffers), so "hit nothing" and "hit past max_distance" both read 0.0 and the honest column name
            # below is `empty_frame`.
            hits = raw > 0.0
            ok = (
                torch.isfinite(delivered)
                & (delivered >= tof.cfg.randomization.minimum_distance)
                & (delivered <= tof.cfg.max_distance)
            )
            # Same floor test the corruption model itself uses (flat floor at world z = 0), so "is this
            # return the ground?" is answered with the sensor's own rule and not a second opinion.
            floor_hit = tof.ray_hits_w.torch[:, :, 2].reshape_as(delivered).abs() < 1e-3
            prop_pos = torch.stack(
                [env.scene[name].data.root_link_pos_w.torch[:, :2] for name in PROP_SLOTS], dim=1
            )
            gap = ((duck_pos[:, None, :] - prop_pos).norm(dim=-1) - st["radii"].unsqueeze(0)).min(dim=1).values
            # The sensor's own standoff, not the body's. `minimum_distance` invalidates a *sensor-to-surface*
            # distance, and the eye sits forward of the root, so the body can be touching a prop while the
            # sensor is a different distance away — which is the quantity the dead zone is defined on.
            pos_w = tof.data.pos_w
            sensor_pos = (pos_w.torch if hasattr(pos_w, "torch") else pos_w)[:, :2]
            sensor_gap = (
                (sensor_pos[:, None, :] - prop_pos).norm(dim=-1) - st["radii"].unsqueeze(0)
            ).min(dim=1).values
            # Is the nearest prop even inside the cone? The half-angle is atan(aperture/2 / focal) = 26.6 deg
            # for this pattern, so a prop outside it cannot be reported no matter how good the sensor is.
            # "Heading" here is the head's own motion over the last sample, not a quaternion: two quaternion
            # conventions have already produced two confident wrong answers about this sensor's aim
            # (notes/TOF-MOUNT.md), and a walked-straight duck's motion is the heading without the guessing.
            prev = st.get("tof_dead_prev")
            if prev is not None:
                mv = sensor_pos - prev["pos"]
                moving = mv.norm(dim=-1) > 0.01
                to_prop = prop_pos - sensor_pos
                dprop = to_prop.norm(dim=-1)
                nearest = dprop.argmin(dim=1)
                vec = to_prop[torch.arange(len(sensor_pos), device=sensor_pos.device), nearest]
                cosang = (
                    (mv * vec).sum(dim=-1)
                    / mv.norm(dim=-1).clamp(min=1e-6)
                    / vec.norm(dim=-1).clamp(min=1e-6)
                )
                out_of_cone = moving & (cosang < math.cos(math.radians(26.6)))
            else:
                out_of_cone = torch.zeros(len(sensor_pos), dtype=torch.bool, device=sensor_pos.device)
            st["tof_dead_prev"] = {"pos": sensor_pos.clone()}
            near_raw = torch.where(hits, raw, torch.full_like(raw, float("inf"))).flatten(1).amin(dim=1)
            near_ok = torch.where(ok, delivered, torch.full_like(delivered, float("inf"))).flatten(1).amin(dim=1)
            any_hit = hits.flatten(1).any(dim=1)
            any_ok = ok.flatten(1).any(dim=1)
            n_valid = ok.flatten(1).sum(dim=1).to(delivered.dtype)
            floor_share = torch.where(
                ok, floor_hit.to(delivered.dtype), torch.zeros_like(delivered)
            ).flatten(1).sum(dim=1) / n_valid.clamp(min=1.0)
            if "tof_dead" not in st:
                st["tof_dead"] = {
                    f"{lo:.2f}": {
                        "n": 0, "no_hit": 0, "discarded": 0, "out_cone": 0,
                        "ideal": [], "valid": [], "floor": [], "eye": [],
                    }
                    for lo, _ in TOF_DEAD_BANDS
                }
                st["tof_dead_n"] = 0
            cap = int(os.environ.get("CORRIDOR_TOF_DEAD_MAX", "20000"))
            if st["tof_dead_n"] < cap:
                for lo, hi in TOF_DEAD_BANDS:
                    m = (gap >= lo) & (gap < hi)
                    if not bool(m.any()):
                        continue
                    b = st["tof_dead"][f"{lo:.2f}"]
                    b["n"] += int(m.sum())
                    b["no_hit"] += int((m & ~any_hit).sum())
                    b["discarded"] += int((m & any_hit & ~any_ok).sum())
                    b["out_cone"] += int((m & out_of_cone).sum())
                    b["ideal"] += near_raw[m].tolist()
                    b["valid"] += near_ok[m].tolist()
                    b["floor"] += floor_share[m].tolist()
                    b["eye"] += sensor_gap[m].tolist()
                st["tof_dead_n"] += int(((gap >= 0.0) & (gap < TOF_DEAD_BANDS[-1][1])).sum())
            st["tof_dead_envs"] = int(env.num_envs)
        except Exception as exc:  # noqa: BLE001 -- but say so once: a probe that fails silently is a probe that lies
            if not st.get("tof_dead_warned"):
                print(f"[corridor] tof_near_field probe unavailable: {type(exc).__name__}: {exc}", flush=True)
                st["tof_dead_warned"] = True

    fresh_crash = st["crashed"] & ~st.get("crash_seen", torch.zeros_like(st["crashed"]))
    if bool(fresh_crash.any()):
        rows = fresh_crash.nonzero().flatten()
        st["crash_y"] += ((duck_pos[rows, 1] - env.scene.env_origins[rows, 1]).abs()).tolist()
        if FORENSICS and surface_gap is not None:
            st["crash_gap"] += surface_gap[rows].tolist()
            # And what the policy could see at that instant, using its own sensor and its own validity
            # rule (`tof_ranges_and_validity`). Paired with the true gap above, this is the difference
            # between "the duck drove into something" and "the duck drove into something its observation
            # did not contain" — the second is not fixable by training.
            try:
                tof = env.scene["head_tof"]
                rng = tof.observation
                ok = (
                    torch.isfinite(rng)
                    & (rng >= tof.cfg.randomization.minimum_distance)
                    & (rng <= tof.cfg.max_distance)
                )
                near = torch.where(ok, rng, torch.full_like(rng, float("inf"))).flatten(1).min(dim=1).values
                st["crash_tof_nearest"] += near[rows].tolist()
                st["crash_tof_rays"] += ok.flatten(1).sum(dim=1)[rows].tolist()
                try:
                    # Pre-corruption capture, same convention as `near` (optical-axis depth). The camera's data
                    # class carries no `ray_hits_*` buffers at all — its attrs are allocate/create_buffers/
                    # image_mesh_ids/image_shape/info/intrinsic_matrices/output/pos_w/quat_w_* — so this is as
                    # close to "what is physically in front of the eye" as this sensor will tell anyone, and
                    # `ideal_missing` below means "reported nothing", not "no ray hit anything": a hit past
                    # max_distance is clipped to the same 0.0.
                    pre = tof.data.output["distance_to_image_plane"].torch.reshape(rng.shape)
                    ideal = (
                        torch.where(pre > 0.0, pre, torch.full_like(pre, float("inf")))
                        .flatten(1)
                        .amin(dim=1)
                    )
                    aget = getattr(tof.sample_age, "torch", tof.sample_age)
                    st["crash_tof_ideal"] += ideal[rows].tolist()
                    st["crash_tof_age"] += aget.reshape(len(near))[rows].tolist()
                except Exception as exc2:  # noqa: BLE001
                    if not st.get("crash_tof_ideal_warned"):
                        print(f"[corridor] crash-step ideal/age unavailable: {type(exc2).__name__}: {exc2}",
                              flush=True)
                        st["crash_tof_ideal_warned"] = True
            except Exception as exc:  # noqa: BLE001
                if not st.get("tof_warned"):
                    print(f"[corridor] head_tof forensics unavailable: {exc}")
                    st["tof_warned"] = True
        st["crash_seen"] = st.get("crash_seen", torch.zeros_like(st["crashed"])).clone()
        st["crash_seen"] |= fresh_crash

    # Shape-checked, and the check earned its keep: this line raised `size of tensor a (8) must match
    # tensor b (5)` when a later block in this same function shadowed `x` with a filtered subset. The
    # message named *this* line, not the offending one eight lines above it, which is what sharing one
    # function namespace between eight stats blocks looks like. Kept as a guard after the rename because a
    # monitor that silently keeps a stale buffer reports a plausible wrong best_x forever.
    mx = st.get("max_x")
    if mx is not None and mx.shape != x.shape:
        if not st.get("shape_warned"):
            print(f"[corridor] max_x buffer {tuple(mx.shape)} vs positions {tuple(x.shape)} "
                  f"(env.num_envs={env.num_envs}); reallocating")
            st["shape_warned"] = True
        mx = None
    st["max_x"] = torch.maximum(mx if mx is not None else torch.zeros_like(x), x)
    try:
        st["speed_sum"] += float(env.scene["robot"].data.root_lin_vel_w.torch[:, :2].norm(dim=-1).mean())
        st["speed_n"] += 1
    except Exception:  # noqa: BLE001
        pass
    st["steps"] += 1.0
    st["step"] += 1

    # Trace inside the term, not in a standalone script. That is not a style preference: on this image
    # a hand-rolled process that builds ManagerBasedRLEnv directly gets a duck whose joints never move
    # (it accepts saturated velocity commands and stands still), because the actuators are driven by the
    # `isaaclab play` pipeline — see notes/STATE.md. A reward term runs in whatever harness the caller
    # uses, which is the same reason arrival_monitor exists instead of its own script.
    if os.environ.get("CORRIDOR_TRACE") == "1" and st["step"] % int(os.environ.get("CORRIDOR_TRACE_EVERY", "25")) == 0:
        e = int(os.environ.get("CORRIDOR_TRACE_ENV", "0"))
        y_local = float(env.scene["robot"].data.root_link_pos_w.torch[e, 1] - env.scene.env_origins[e, 1])
        try:
            jvel = float(env.scene["robot"].data.joint_vel.torch[e].abs().mean())
        except Exception:  # noqa: BLE001
            jvel = float("nan")
        act = getattr(env.action_manager, "action", None)
        amax = float(act[e].abs().max()) if act is not None else float("nan")
        print(
            f"[trace] iter={st['step']} x={float(x[e]):+.2f} y={y_local:+.2f} "
            f"prox={float(wall_proximity(env)[e]):.2f} |act|={amax:.3f} |jvel|={jvel:.2f} "
            f"len={int(env.episode_length_buf[e])} crashed={int(st['crashed'][e])} "
            f"exit={int(st['exited'][e])}",
            flush=True,
        )

    # Detect the reset by the episode counter going DOWN, not by it reading zero. The first version
    # looked for `episode_length_buf == 0`, which never fires: reward terms run after the reset has
    # already been applied and the counter re-initialised, so an env that has just started a fresh
    # episode is never observed at 0 and the monitor silently recorded nothing for 100+ iterations.
    length = env.episode_length_buf.float()
    closed = length < st["prev_len"]
    st["prev_len"] = length.clone()
    closed &= st["steps"] > 1.0
    if bool(closed.any()):
        rows = closed.nonzero().flatten()
        st["episodes"] += int(len(rows))
        st["arrived"] += int(st["reached"][rows].sum())
        # Crash timing, split. A crash inside the first second of an episode is not a duck that drove into
        # a prop: the launch-pocket rule forbids any prop within 0.8 m of the start line, and the duck
        # covers ~0.12 m/s, so it cannot reach one that fast. Those are almost certainly the reset event
        # putting props down while the duck is still at its previous position, which makes the contact
        # sensor fire for one step and kills the episode before the policy has acted. It matters twice over:
        # it inflates the crash rate that participants see, and it hands the value function a failure
        # signal no action caused. Forensics alone could not tell these apart — both show a prop
        # overlapping the duck, because during that transient one genuinely is.
        life = st["steps"][rows] * env.step_dt
        crashed_rows = rows[st["crashed"][rows]]
        if len(crashed_rows):
            lt = st["steps"][crashed_rows] * env.step_dt
            st["crash_fast"] += int((lt < 1.0).sum())
            st["crash_slow"] += int((lt >= 1.0).sum())
            st["crash_fast_x"] += int(
                ((lt < 1.0) & (st["max_x"][crashed_rows] < corridor.START[0] + corridor.LAUNCH_POCKET + 0.35)).sum()
            )
            del lt
        del life
        st["crashes"] += int(st["crashed"][rows].sum())
        st["exits"] += int(st["exited"][rows].sum())
        # Split the two ways an episode can leave the lane. Sideways is a driving failure; past-the-end
        # was, until `reached_finish` existed, mostly ducks that had already arrived.
        # Sticky per-episode branch flags. The first version read the position at the moment the episode
        # was noticed as closed, which is *after* the reset, so it reported zero exits of both kinds while
        # lane_exit was closing a fifth of episodes — an instrument that agrees with nothing is worse than
        # none, because it looks like an answer.
        st["exit_x_n"] += int(st.get("exit_x_seen", torch.zeros(len(rows), dtype=torch.bool, device=env.device))[rows].sum())
        st["exit_y_n"] += int(st.get("exit_y_seen", torch.zeros(len(rows), dtype=torch.bool, device=env.device))[rows].sum())
        st["times"] += [v for v in (st["steps"][rows] * env.step_dt).tolist()]
        # Split out the episodes that actually arrived. Median over ALL episodes answers "how long
        # until something ended", which is dominated by the clock cap and says nothing about whether
        # the clock is long enough -- that question belongs to the arrivals only.
        arrived_rows = st["reached"][rows].tolist()
        st["arrival_times"] += [t for t, hit in zip(st["times"][-len(rows):], arrived_rows) if hit]
        st["distances"] += st["max_x"][rows].tolist()
        st["max_x"][rows] = -LANE_LENGTH
        st["reached"][rows] = False
        st["crashed"][rows] = False
        st["exited"][rows] = False
        if "crash_seen" in st:
            st["crash_seen"][rows] = False
        st.setdefault("fresh_reset", torch.zeros_like(st["exited"]))[rows] = True
        if "reach_seen" in st:
            st["reach_seen"][rows] = False
        st["exit_y_seen"][rows] = False
        st["exit_x_seen"][rows] = False
        st["steps"][rows] = 0.0

    if st["step"] % print_every == 0 and st["episodes"]:
        def pct(values, q):
            ordered = sorted(values)
            return ordered[min(len(ordered) - 1, int(q * len(ordered)))]

        times = sorted(st["times"])
        median = times[len(times) // 2]
        # How far down the lane episodes actually get. This is the diagnostic that says *where* the
        # policy fails: dying at 1.0 m is a steering problem, reaching 2.3 m and not finishing is a
        # tolerance/arrival problem, and those need completely different fixes.
        distance = sorted(st["distances"])
        median_x = distance[len(distance) // 2]
        best_x = distance[-1]
        line = (
            f"[corridor] episodes={st['episodes']}  arrived={100.0 * st['arrived'] / st['episodes']:.1f}%  "
            f"crashed={100.0 * st['crashes'] / st['episodes']:.1f}%  "
            f"lane_exit={100.0 * st['exits'] / st['episodes']:.1f}%  "
            f"median_finish_or_death={median:.1f}s  p95={pct(times, 0.95):.1f}s  "
            f"median_x={median_x:.2f}m  best_x={best_x:.2f}m  step={st['step']}"
        )
        if st["speed_n"]:
            line = line + f"  mean_speed={st['speed_sum'] / st['speed_n']:.2f}m/s"
        if st["finish_t"]:
            ft = sorted(st["finish_t"])
            line = line + (
                f"  finish_time: n={len(ft)} median={ft[len(ft) // 2]:.1f}s "
                f"p95={ft[min(len(ft) - 1, int(0.95 * len(ft)))]:.1f}s"
            )
        if st["exits"]:
            line = line + (
                f"  exits: sideways={st['exit_y_n']} past_end={st['exit_x_n']}"
            )
        if st["crash_gap"]:
            # Reported as a count rather than a mean, because the mean hides the bimodality that matters:
            # real prop crashes sit at gap ~= 0, and a false-positive population sits wherever the lane
            # geometry happens to be. "n crashes with no prop within 5 cm" is the number that indicts the
            # collision term, if it exists at all.
            gaps = sorted(st["crash_gap"])
            far = sum(1 for g in gaps if g > 0.05)
            ys = sorted(st["crash_y"])
            line += (
                f"  crash_forensics: n={len(gaps)} median_gap={gaps[len(gaps) // 2]:+.2f}m "
                f"no_contact={far} ({100.0 * far / len(gaps):.0f}%) median_|y|={ys[len(ys) // 2]:.2f}m"
            )
            if st["reset_ret"]:
                rr = sorted(r for r in st["reset_ret"] if r < float("inf"))
                gg = sorted(st["reset_gap"])
                line += (
                    f"  at_spawn_sensor: n={len(st['reset_ret'])}"
                    f" median_return={rr[len(rr) // 2] if rr else float('inf'):.2f}m"
                    f" median_true_gap={gg[len(gg) // 2]:.2f}m"
                    f" returns_missing={sum(1 for r in st['reset_ret'] if r == float('inf'))}"
                    f" rays_beyond_0.6m={sum(st['reset_far'])}/{max(1, sum(st['reset_tot']))}"
                )
            if st["corr_n"] > 2:
                # Pearson r between true prop gap and the sensor's nearest valid return, over sampled
                # steps. ~0 means the observation says nothing about where the props are.
                n = st["corr_n"]
                cov = st["corr_sxy"] / n - (st["corr_sx"] / n) * (st["corr_sy"] / n)
                vx = st["corr_sxx"] / n - (st["corr_sx"] / n) ** 2
                vy = st["corr_syy"] / n - (st["corr_sy"] / n) ** 2
                r = cov / (vx * vy) ** 0.5 if vx > 1e-9 and vy > 1e-9 else float("nan")
                line += (
                    f"  sensor_prop_corr: r={r:+.2f} (n={n})"
                    f" frames_with_any_return={100.0 * st['seen_rate_sum'] / max(1, st['seen_rate_n']):.0f}%"
                )
            if st["crash_fast"] + st["crash_slow"]:
                tot = st["crash_fast"] + st["crash_slow"]
                line += (
                    f"  crash_timing: instant={st['crash_fast']} ({100.0 * st['crash_fast'] / tot:.0f}%)"
                    f" in_pocket={st['crash_fast_x']} driven={st['crash_slow']}"
                )
            if st["reset_slot_bad"]:
                counts = st["reset_slot_counts"].tolist()
                order = sorted(zip(PROP_SLOTS, counts), key=lambda kv: -kv[1])
                xs = sorted(st["reset_slot_x"])
                dx = sorted(st["reset_duck_x"])
                line += (
                    f"  spawn_overlap: {st['reset_slot_bad']}/{st['reset_n_bad']} resets with a prop inside"
                    f" the duck; slots " + ",".join(f"{n}={c}" for n, c in order[:3])
                    + f"; prop_x={xs[len(xs) // 2]:+.2f}m duck_x={dx[len(dx) // 2]:+.2f}m"
                    " (lane-local)"
                )
            if st["sensor_h_n"]:
                line += f"  sensor_height={st['sensor_h_sum'] / st['sensor_h_n']:.2f}m"
            if st["crash_tof_nearest"]:
                # A `blind` crash is one where the sensor's nearest valid return was more than 0.3 m away
                # while a prop was physically touching the duck — the duck drove into something its own
                # observation did not report. `no_return` counts crashes with zero valid rays at all.
                seen = st["crash_tof_nearest"]
                blind = sum(1 for s, g in zip(seen, gaps) if s > 0.30 or s != s)
                no_return = sum(1 for s, v in zip(seen, st["crash_tof_rays"]) if v == 0)
                finite = sorted(s for s in seen if s < float("inf"))
                med = finite[len(finite) // 2] if finite else float("nan")
                line += (
                    f"  crash_tof: median_nearest={med:.2f}m blind={blind} ({100.0 * blind / len(gaps):.0f}%)"
                    f" no_return={no_return}"
                )
                if st["crash_tof_ideal"] and len(st["crash_tof_ideal"]) == len(st["crash_tof_nearest"]):
                    # The adjudication. `ideal` near while `delivered` is empty => the corruption/delivery path
                    # had no frame at that instant, which is a harness-and-sensor-timing artifact rather than a
                    # statement about the prop. `ideal` far too => the prop genuinely was not in front of the
                    # eye (outside the cone, or the duck is abreast of it).
                    ideal_s = sorted(x for x in st["crash_tof_ideal"] if x < float("inf"))
                    ages = sorted(st["crash_tof_age"])
                    stale = sum(1 for a in ages if a > 1.0 / 15.0)
                    line += (
                        f"  crash_instrument: median_ideal={ideal_s[len(ideal_s) // 2] if ideal_s else float('nan'):.2f}m"
                        f" ideal_missing={sum(1 for x in st['crash_tof_ideal'] if x == float('inf'))}"
                        f" median_frame_age={ages[len(ages) // 2] * 1000:.0f}ms"
                        f" stale_over_67ms={stale} ({100.0 * stale / len(ages):.0f}%)"
                    )
        if st["arrival_times"]:
            # The episode-length decision is made from these two numbers and nothing else: if p95
            # arrival is near episode_length_s, the clock is clipping finished runs and the arrival
            # rate is a lie about the policy rather than a measurement of it.
            line += (
                f"  arrivals: n={len(st['arrival_times'])} "
                f"median={pct(st['arrival_times'], 0.5):.1f}s p95={pct(st['arrival_times'], 0.95):.1f}s"
            )
        print(line)
    if TOF_DEAD and st.get("tof_dead") and st["tof_dead_n"] >= int(os.environ.get("CORRIDOR_TOF_DEAD_PRINT", "1500")):
        # One line per band. Read it as: at this true distance from the nearest prop, does the duck's own
        # sensor see it, and if not, did the raycast miss or did the corruption model throw the answer away?
        # Counts reset per print, so the table describes the interval rather than drifting into a mean of
        # the whole run.
        def _med(xs):
            finite = sorted(x for x in xs if x < float("inf"))
            return finite[len(finite) // 2] if finite else float("nan")

        rows = []
        for lo, hi in TOF_DEAD_BANDS:
            b = st["tof_dead"][f"{lo:.2f}"]
            if not b["n"]:
                continue
            rows.append(
                f"  [{lo:.2f},{hi:.2f})m n={b['n']} eye_gap={_med(b['eye']):+.2f}m "
                f"median_ideal={_med(b['ideal']):.2f}m median_delivered={_med(b['valid']):.2f}m "
                f"empty_frame={100.0 * b['no_hit'] / b['n']:.0f}% discarded={100.0 * b['discarded'] / b['n']:.0f}% "
                f"prop_outside_cone={100.0 * b['out_cone'] / b['n']:.0f}% "
                f"floor_share_of_valid={100.0 * sum(b['floor']) / len(b['floor']):.0f}%"
            )
        print(
            f"[corridor] tof_near_field: n={st['tof_dead_n']} envs={st.get('tof_dead_envs')} "
            f"ideal=pre-corruption capture, delivered=what the policy is handed\n" + "\n".join(rows),
            flush=True,
        )
        st["tof_dead"] = {
            f"{lo:.2f}": {
                "n": 0, "no_hit": 0, "discarded": 0, "out_cone": 0,
                "ideal": [], "valid": [], "floor": [], "eye": [],
            }
            for lo, _ in TOF_DEAD_BANDS
        }
        st["tof_dead_n"] = 0
    return torch.zeros(env.num_envs, device=env.device)


class CorridorNavigationCommand(MicroDuckNavigationCommand):
    """Destination is the finish line, not a point sampled from a layout family.

    Upstream picks goals forward of the robot and then redirects them by layout (ring aims at the
    `obstacle` prop, barrier/blocked/corner aim at the front obstacle, slalom sidesteps the last
    one). Left alone, a corridor episode would be rewarded for arriving wherever that machinery
    happened to point -- and with `microduck_obstacle_layout` left at zero, "wherever" is the ring
    branch aiming at a prop. So the superclass runs (it owns `destination_speed` and the
    reached-flag bookkeeping) and its chosen point is overwritten with B.
    """

    def _sample_destinations(self, fresh: torch.Tensor) -> None:
        super()._sample_destinations(fresh)
        origin = self._env.scene.env_origins[fresh]
        self.destination_w[fresh, 0] = origin[:, 0] + FINISH[0]
        self.destination_w[fresh, 1] = origin[:, 1] + FINISH[1]
        self.destination_w[fresh, 2] = 0.0


@configclass
class CorridorNavigationCommandCfg(MicroDuckNavigationCommandCfg):
    class_type: type = CorridorNavigationCommand


@configclass
class CorridorSceneCfg(MicroDuckObstacleSceneCfg):
    """Adds the wall-only contact sensor's prim expressions.

    The sensor itself was removed (see `wall_proximity`: it could not see the walls it was filtered to,
    and the walls could not be touched anyway), but the *split* stays: `obstacle_contacts` is the
    upstream sensor that feeds the prop-collision termination, and it filters all eight obstacle names
    including the two walls. Walls must not count as prop crashes — a graze of the lane edge is not the
    same event as hitting a participant's trash can, and merging them would put the lane boundary into
    the crash rate on the results sheet.
    """


def prop_collision_after_grace(env, grace_s: float = 0.5) -> torch.Tensor:
    """Prop contact, but only once the episode has genuinely been running.

    One run logged `crashed=97.3%` with `median_finish_or_death=0.7s` and the duck's furthest point at
    −1.75 m — still inside the launch pocket, whose rule forbids any prop within 0.8 m of the start line.
    At the duck's ~0.12 m/s that distance is unreachable in a second, so these are not collisions the
    policy caused. What fires is the collision term's view of the instant *before* the reset: the duck died
    somewhere against a prop, the reset teleports it back to the start, and for the first step or so the
    term still reports the pose it died in.

    Not cosmetic. A policy whose every episode ends 0.7 s after the start line receives almost no
    experience of walking, so the first thousand iterations are spent learning to be dead on arrival, and
    any conclusion drawn from that run's crash rate is about the harness rather than the duck.

    Grace is a *gate on the report*, not a change to physics: a duck that really does hurl itself into a
    cone within 0.5 s is still caught, just 25 steps later, which costs nothing at 2,048 envs. The monitor
    uses the same call so the crash rate in the log and the termination that produced it cannot disagree.
    """
    steps = int(round(grace_s / env.step_dt))
    return mdp.obstacle_collision(env) & (env.episode_length_buf >= steps)


def reached_finish(env, tolerance: float | None = None) -> torch.Tensor:
    """The duck's nose is at B. Ends the episode.

    Upstream has exactly two terminations — `obstacle_collision` and `field_boundary` — and no arrival
    term, because the open-field task is happy to let a duck walk on past its destination and read the
    sticky `reached` flag later. In a 5 m lane with a hard far end, that choice silently cost two
    measurements: episodes always closed on the clock or on `lane_exit`, so every "arrival time" anyone
    read was really the episode cap (which is how "all arrivals at 45.0 s" got mistaken for a duck that
    was too slow), and a duck that reached B and kept going tripped the |x| > 2.75 branch and was
    counted as having *left the lane* — a success tallied as a failure.

    `time_out=False` deliberately: reaching the goal is a real terminal event, not a truncation, so the
    value function should not bootstrap off whatever follows it.
    """
    x = env.scene["robot"].data.root_link_pos_w.torch[:, 0] - env.scene.env_origins[:, 0]
    return x >= FINISH[0] - (tolerance if tolerance is not None else arrive_tolerance(env))


def probe_place_duck(env, env_ids, offset_y: float = 0.70, height: float = 0.06) -> None:
    """Reset event that puts the duck *inside* a wall, for `CORRIDOR_TELEPORT_Y`.

    A push test belongs inside the env for the same reason the trace does: the standalone versions were
    run against a duck whose actuators never started, so "it did not get pushed out" measured nothing.
    Here the harness is the one that works — `isaaclab play` — and the question is asked the only way it
    can be answered: place the duck so its shell overlaps the wall, release it, and read out whether the
    solver ejects it (position relaxing back inside the lane) or leaves it parked inside the geometry.
    """
    asset = env.scene["robot"]
    ids = env_ids if torch.is_tensor(env_ids) else torch.arange(len(env_ids), device=env.device)
    root = asset.data.default_root_state[ids].clone()
    root[:, :3] += env.scene.env_origins[ids]
    root[:, 1] = env.scene.env_origins[ids, 1] + offset_y
    root[:, 2] = height
    asset.write_root_pose_to_sim_index(root_pose=root[:, :7], env_ids=ids)
    asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(ids), 6, device=env.device), env_ids=ids)


@configclass
class MicroDuckCorridorEnvCfg(MicroDuckObstacleAvoidanceEnvCfg):
    """The event's environment: same duck, same sensors, a lane instead of a field."""

    def __post_init__(self):
        super().__post_init__()

        # Re-class the scene rather than replacing it: copy every field the parents already tuned
        # (robot cfg, terrain, contacts) into the subclass below it. Constructing
        # a fresh scene here would silently undo whatever the upstream __post_init__ did to it.
        scene_fields = {f.name: getattr(self.scene, f.name) for f in dataclasses.fields(self.scene)}
        self.scene = CorridorSceneCfg(**scene_fields)

        # 1. The lane. Two boxes that actually collide: the wall geometry upstream reuses (a resized
        #    CuboidCfg inherited from `tall_box`) carries no collider in this image at all, which is
        #    what let the duck walk out of the lane in 59% of episodes. Sizes come from corridor.py so
        #    the designer and the simulator draw — and now block — the same wall.
        wall_usd = _lane_wall_usd((LANE_LENGTH + 0.12, 0.12, corridor.WALL_HEIGHT))
        for name, sign in (("wall_left", -1.0), ("wall_right", 1.0)):
            wall = getattr(self.scene, name)
            wall.spawn = _wall_spawn_cfg(wall_usd)
            # The asset's own prim is the collider, the rigid body and the articulation root, and it
            # lands as a CHILD of the path the scene declared (UsdFileCfg imports under the prim). The
            # Newton rigid-object view looks for an articulation AT the declared path, so declare the
            # child. Everything that finds the walls by prefix (ToF ray targets, the contact sensor's
            # `wall_left(/.*)?` expressions) still matches, and the scene key stays `wall_left`.
            # Declared at the wrapper (like the cone's `{ENV_REGEX_NS}/Obstacle`), because that is the
            # prim Isaac Lab turns into a rigid body now that the asset has a wrapper of its own.
            wall.prim_path = f"{{ENV_REGEX_NS}}/{name}"
            wall.init_state.pos = (0.0, sign * WALL_Y, corridor.WALL_HEIGHT / 2.0)
            self.obstacle_footprints[name] = navigation.ObstacleFootprintCfg(
                size=(LANE_LENGTH + 0.12, 0.12)
            )

        # 2. Props sit in the lane, and only where the validator says a duck still gets through.
        # 1b. Prop swapping, but only for a run that was handed a participant course.
        self.course_file = os.environ.get("CORRIDOR_COURSE_FILE") or None
        if self.course_file:
            self._apply_course_meshes(self.course_file)

        # Diagnostic only, and off unless asked for: teleport the duck inside a wall on every reset so
        # the push test runs through `play`, where the duck can actually walk.
        if os.environ.get("CORRIDOR_TELEPORT_Y"):
            self.events.probe_place = EventTerm(
                func=probe_place_duck,
                mode="reset",
                params={"offset_y": float(os.environ["CORRIDOR_TELEPORT_Y"])},
            )

        self.events.obstacle_field = EventTerm(
            func=reset_corridor_field,
            mode="reset",
            params={
                "num_props": _num_props_range(),
                "clearance": corridor.DUCK_CLEARANCE,
                # Side channel on purpose: the train CLI has no route to an event term's params that
                # is not `presets=`, and a scored run must be able to replay one exact course.
                "fixed": os.environ.get("CORRIDOR_FIXED", "0") == "1",
                "seed": int(os.environ.get("CORRIDOR_SEED", "0")),
                # A course authored in the GUI overrides the sampler entirely; see
                # `_pool_from_course_file` for the format and why it is slot-keyed.
                "course_file": self.course_file,
            },
        )

        # 3. Start on the line, facing down the lane. Upstream's reset scatters yaw over +-pi, which
        #    in a 1.2 m lane means half the episodes start by spending five seconds turning around.
        self.events.reset_base.params["pose_range"] = {
            "x": (-HALF_L + 0.20, -HALF_L + 0.35),
            "y": (-0.10, 0.10),
            "z": (-0.005, 0.005),
            "yaw": (-0.15, 0.15),
        }

        # 4a. Every env runs the lane. Upstream keeps 10% standing envs and 15% turning-in-place
        #     envs, which is sensible in an open field and pure waste in a corridor.
        old = self.commands.base_velocity
        fields = {f.name: getattr(old, f.name) for f in dataclasses.fields(old)}
        fields.update(
            {
                "class_type": CorridorNavigationCommand,
                "destination_distance": LANE_LENGTH,
                "rel_standing_envs": 0.0,
                "rel_turn_in_place_envs": 0.0,
                "rel_forward_envs": 1.0,
                "rel_destination_envs": 1.0,
            }
        )
        self.commands.base_velocity = CorridorNavigationCommandCfg(**fields)

        # 4. Finish at the far line. 5.0 m at the walker's ~0.2 m/s is ~25 s, so upstream's 20 s
        #    episode could not be finished by a correct policy. At T+290 the 30 s cap was still the
        #    binding constraint: mean episode length ~600 steps = 30 s, with no terminations and no
        #    arrivals -- a duck that walks correctly and simply runs out of clock. 45 s is ~1.8x the
        #    theoretical minimum, which is the slack a staggered layout needs (a slalom is more than
        #    5.0 m of path) plus time to get moving. Arrival still ends the episode early, so the cap
        #    only penalises dawdling and the leaderboard's median time still means something.
        #    CORRIDOR_EPISODE_S is here because the right number is a measurement, not a taste: check
        #    it against the 95th-percentile finish time on the scored course (corridor-eval reports
        #    the median). If that ever needs more than ~40 s, raise the commanded speed instead of
        #    the clock -- a 60-second duck is a bored audience.
        self.episode_length_s = float(os.environ.get("CORRIDOR_EPISODE_S", "45.0"))

        # 5. Reward: metres along the lane, arrival, and the cost of touching anything.
        self.rewards.progress = RewTerm(func=corridor_progress, weight=REW_PROGRESS)
        self.rewards.ungated_progress = None
        self.rewards.command_tracking = RewTerm(func=mdp.navigation_velocity_tracking, weight=1.0)
        self.rewards.yaw_tracking = RewTerm(func=mdp.navigation_yaw_tracking, weight=0.0)
        # Upstream's bypass term credits getting around *the layout's front obstacle*; the lane has
        # no such thing, so it is switched off rather than repurposed into something undefined.
        self.rewards.barrier_bypass = None
        self.rewards.approach = RewTerm(
            func=mdp.obstacle_approach_risk,
            weight=REW_RISK,
            params={"safety_distance": 0.15, "time_horizon": 2.0, "commanded_risk_weight": 1.0},
        )

        # Upstream terms, retuned on request (see REW_* above). Only touched when actually moved, so a
        # default run is bit-identical to every run trained before this knob existed.
        if REW_ARRIVAL != 30.0:
            self.rewards.goal_arrival.weight = REW_ARRIVAL
        if REW_FAIL != -30.0:
            self.rewards.failure.weight = REW_FAIL
        _rate = getattr(self.rewards, "command_rate", None)
        if REW_RATE != -5.0 and _rate is not None:
            _rate.weight = REW_RATE

        # --- the fine-tune shapes (see REW_NEWGROUND / REW_WAYPOINT / REW_LIFE) ------------------
        # Enabling new_ground silences the state reward rather than adding to it. Leaving `progress`
        # live alongside it would pay the duck twice and keep the survive-where-you-are income, which is
        # the thing being removed. `progress`'s *function* still runs: it drives arrival_monitor.
        if REW_NEWGROUND != 0.0:
            self.rewards.progress.weight = 0.0
            self.rewards.new_ground = RewTerm(func=corridor_new_ground, weight=REW_NEWGROUND)
        if REW_WAYPOINT != 0.0:
            self.rewards.waypoints = RewTerm(func=corridor_waypoints, weight=REW_WAYPOINT)
        if REW_LIFE != 0.0:
            self.rewards.living_cost = RewTerm(func=corridor_living_cost, weight=REW_LIFE)
        if REW_NEWGROUND or REW_WAYPOINT or REW_LIFE or COURSE_MIX:
            print(f"[corridor] fine-tune shape: new_ground={REW_NEWGROUND}/m "
                  f"waypoint={REW_WAYPOINT}@{WAY_FRACTIONS} life={REW_LIFE}/step "
                  f"progress_weight={self.rewards.progress.weight} "
                  f"course_mix={COURSE_MIX} (0.0 means every env runs the authored lane)", flush=True)

        # 6. Ends: arrived (upstream's goal arrival term keeps the credit), collided with a PROP,
        #    fell over, or leaked out of a lane that is supposed to have walls.
        #
        #    Walls are a PENALTY, not a termination -- agreed after the first 250-iteration lane run
        #    came back with goal_arrival at 0.09 (the field policy sat at 1.25) and failure at -0.51.
        #    The upstream collision sensor filters all eight names, so the walls come out of it and
        #    into their own sensor; the termination keeps the obstacle-only view. A lane where any
        #    graze ends the episode teaches fear, and a scared duck never arrives.
        wall_exprs = [e for e in self.scene.obstacle_contacts.filter_prim_paths_expr if "wall" in e]
        self.scene.obstacle_contacts.filter_prim_paths_expr = [
            e for e in self.scene.obstacle_contacts.filter_prim_paths_expr if "wall" not in e
        ]
        del wall_exprs  # kept only to make the split above explicit

        # Speed of the destination command, when asked for. Every arriving duck in the scored runs
        # finished at exactly the 45 s clock cap, which is the pre-agreed trigger for raising speed
        # instead of lengthening the episode. The upstream term samples
        # uniform_(forward_min_speed, ranges.lin_vel_x[1]), so both ends move together; leaving the
        # floor alone would mean half the episodes still get commanded at the old crawl.
        if os.environ.get("CORRIDOR_DEST_SPEED"):
            hi = float(os.environ["CORRIDOR_DEST_SPEED"])
            cmd = self.commands.base_velocity
            lo_old, hi_old = cmd.ranges.lin_vel_x
            cmd.ranges.lin_vel_x = (lo_old, hi)
            cmd.forward_min_speed = 0.8 * hi
            print(f"[corridor] destination speed raised to {0.8 * hi:.2f}-{hi:.2f} m/s "
                  f"(was {lo_old}-{hi_old})")

        # `CORRIDOR_STOP_RADIUS=m`: how close to B the *command* demands before it stops requesting motion.
        # Upstream is 0.20 m. The arrival threshold now follows this number (see `arrive_tolerance`), so the
        # usual reason to lower it is to make the duck walk all the way to the line rather than park 20 cm
        # short and be credited with finishing -- a behaviour question, not a bookkeeping one, since it moves
        # the command the walker was trained against. Overrun past B risks the far-end `lane_exit` branch,
        # which is one of the things the cell measures.
        if os.environ.get("CORRIDOR_STOP_RADIUS"):
            cmd = self.commands.base_velocity
            old = cmd.destination_tolerance
            cmd.destination_tolerance = float(os.environ["CORRIDOR_STOP_RADIUS"])
            print(f"[corridor] destination stop radius set to {cmd.destination_tolerance:.2f} m "
                  f"(was {old:.2f} m)")

        self.terminations.field_boundary = DoneTerm(func=lane_exit, time_out=True)
        # `arrived` must be filed under time_out, not terminated. Isaac gives an episode only two ways to
        # end -- `terminated` (the duck failed) and `time_out` (the episode stopped for a reason that is not
        # the duck's fault) -- and two reward terms read the failure bucket: `failure`
        # (mdp.terminated_penalty, weight -30) charges exactly once when `terminated` is set, and
        # `goal_arrival` (NavigationGoalArrival) gates its payout on `~termination_manager.terminated`, so a
        # success filed as a termination pays *nothing* and then bills 30 for it. With the historical 0.10 m
        # arrival tolerance that bug was unreachable -- reaching B was a ~1-in-150 event, so the inverted
        # incentive fired about as often as it could be noticed. Aligning the tolerance to the command's own
        # stop radius (see `arrive_tolerance`) made arrivals ~46% of episodes, and the first fine-tune from
        # the resulting policy ran its training return from +0.79 to -12.35 in 240 iterations, with
        # blocked_fraction 0.18 -> 0.93 and time_out terminations 0.4% -> 88.6%: the duck was being paid not
        # to finish, and learned it.
        self.terminations.arrived = DoneTerm(func=reached_finish, time_out=True)
        self.terminations.obstacle_collision = DoneTerm(
            func=prop_collision_after_grace,
            params={"grace_s": float(os.environ.get("CORRIDOR_CRASH_GRACE_S", "0.5"))},
        )
        # Bounded by construction (0..1) and geometric, so it cannot do what raw newtons did: mean
        # reward fell from +24 to -274 within 82 iterations when this term was a force. -2.0 at full
        # encroachment against a reward that ends up around +30 is firm discouragement, not a wall of
        # pain. And unlike the termination it replaces, it warns before it kills: a duck that is only
        # ever terminated for touching an edge learns to stop, and a stopped duck never arrives.
        self.rewards.wall_touch = RewTerm(func=wall_proximity, weight=REW_WALL)

        # 7. The lane is 1.2 m wide, so 14 m of env spacing is generous; keep it, because the props
        #    parked outside the lane still belong to an env and envs must not share geometry.
        # --- sensor mount experiment (`CORRIDOR_MOUNT`) -------------------------------------------
        # Measured on the shipping mount, convention-free: at spawn the nearest valid return is 0.28 m
        # while the nearest prop is 0.90 m away, 88% of all returns land inside 0.6 m, and the sensor's
        # nearest return correlates with the true prop distance at r=+0.26 over 5,166 samples. The reason
        # is in the offset quaternion: a 180-degree flip about (0.819, 0, 0.574), which sends the optical
        # axis to (-0.94, 0, +0.34) in the mount frame — backwards and up. Rotating the mount is not a
        # fidelity tweak: it makes the sim disagree with the real duck's hardware, so this is an opt-in
        # experiment and never the default. `backward` is a deliberate control that should reproduce
        # today's numbers; if the metric cannot separate `forward` from `backward`, the metric is broken
        # rather than the mount, and that is the cheaper thing to learn first.
        # 2026-12-01: the nominal is now in doubt, and that is a bigger problem than the experiment. The
        # nominal quaternion is written and documented as XYZW while the OffsetCfg consumes WXYZ, and the
        # composed axis it produces is (-0.94, 0, +0.34) -- backwards and up -- against its own docstring's
        # "optical axis 20 degrees down". A 0.12-4.0 m sensor on a 0.22 m head cannot report the nearest prop
        # at 0.28 m while the prop stands 0.90 m away unless it is aimed at its own feet. So `forward` is a
        # workaround, not a fidelity claim, and calibration is a *number*: CORRIDOR_MOUNT_THETA (degrees about
        # +Y), CORRIDOR_MOUNT_FOV_DEG, CORRIDOR_MOUNT_DZ (m). scripts/tof-calibrate.py measures what the duck
        # sees; notes/SIM2REAL-EVENT-PLAN.md is the procedure.
        self._apply_tof_mount()
        print(f"[corridor] ToF mount: {self._tof_mount_line}")

        self.scene.env_spacing = 14.0

        # 8. Contact buffers. Upstream sizes nconmax for eight small objects in an open field; a 5 m
        #    wall alongside every env generates many more pairs. (The wall blame was wrong -- see
        #    `park_y`: the load was six unused props parked inside each other. Kept because the reasoning
        #    about dropped contacts being dropped physics is the part that mattered.) The last 600-iteration
        #    lane run
        #    logged 57,600 "exceeded MJWarp limit" warnings -- 425,553 contacts against a 409,600 cap,
        #    i.e. 200 per env -- and the open-field pre-train logged zero. Dropped contacts are dropped
        #    physics, and both the collision termination and the wall penalty read them, so every
        #    conclusion about the lane being "too punishing" from that run is unverified until this is
        #    clean. corridor-eval.sh fails if a single warning appears.
        # Measured after placement was fixed (see the SET-not-add note in `reset_corridor_field`): with
        # props actually standing in the lane where the validator put them, a 2,048-env corridor run logged
        # 1,537,719 Newton contacts against an 819,200 cap — "exceeded MJWarp limit", which means the
        # solver silently dropped collisions and every number the run printed was fiction. 400 per env was
        # sized for the upstream open field with eight props scattered far away; the earlier runs looked
        # *quiet* precisely because the props were 1.4 m off in y and touching nothing. 1,024 per env gives
        # 2,097,152 slots, ~36% headroom over what was measured, and is overridable because VRAM on a
        # 96Q slice is not infinite: `CORRIDOR_NCONMAX=768` if a run goes out of memory.
        self.sim.physics.solver_cfg.nconmax = int(os.environ.get("CORRIDOR_NCONMAX", "1024"))
        self.sim.physics.solver_cfg.njmax = 2048

    def _apply_tof_mount(self):
        """Resolve CORRIDOR_MOUNT / _THETA / _FOV_DEG / _DZ into one sensor geometry, and describe it.

        Presets still work (`forward`, `backward`) so the measurements in notes/TOF-MOUNT.md stay
        reproducible; a number works because that is what calibration produces. Whatever changes the
        observation is reported in one line, because the failure this prevents is a run whose numbers
        describe a sensor nobody can name afterwards.
        """
        sensor = self.scene.head_tof
        mount = os.environ.get("CORRIDOR_MOUNT", "shipping").strip()

        theta = None
        if os.environ.get("CORRIDOR_MOUNT_THETA", "").strip():
            theta = float(os.environ["CORRIDOR_MOUNT_THETA"])
            label = f"theta={theta:+.1f} deg (CORRIDOR_MOUNT_THETA)"
        elif mount in ("shipping", "nominal", ""):
            label = "nominal (shipping)"
        else:
            presets = {"forward": -80.0, "backward": 100.0}
            if mount in presets:
                theta = presets[mount]
                label = f"theta={theta:+.1f} deg (preset '{mount}')"
            else:
                try:
                    theta = float(mount)
                except ValueError:
                    raise ValueError(
                        f"CORRIDOR_MOUNT={mount!r} is neither a preset ({', '.join(presets)}) nor a number "
                        "of degrees; use CORRIDOR_MOUNT_THETA for calibrated values"
                    ) from None
                label = f"theta={theta:+.1f} deg (CORRIDOR_MOUNT={mount})"

        fov = float(os.environ.get("CORRIDOR_MOUNT_FOV_DEG", "") or 0.0)
        dz = float(os.environ.get("CORRIDOR_MOUNT_DZ", "") or 0.0)

        if theta is not None:
            half = math.radians(theta) / 2.0
            sensor.offset.rot = (math.cos(half), 0.0, math.sin(half), 0.0)
        if fov > 0.0:
            aperture = 2.0 * math.tan(math.radians(fov) / 2.0)
            sensor.pattern_cfg.horizontal_aperture = aperture
            sensor.pattern_cfg.vertical_aperture = aperture
        if dz != 0.0:
            pos = sensor.offset.pos
            sensor.offset.pos = (pos[0], pos[1], pos[2] + dz)

        axis, pitch = tof_axis_report(sensor.offset.rot)
        effective_fov = fov if fov > 0.0 else tof_fov_hint(sensor)
        self._tof_mount_line = (
            f"{label} fov={effective_fov:.0f} deg dz={dz:+.2f} m -> "
            f"axis ({axis[0]:+.2f}, {axis[1]:+.2f}, {axis[2]:+.2f}), {pitch:+.1f} deg down"
        )

    def _apply_course_meshes(self, path):
        """Make each of the six slot prims spawn the prop the participant chose for it.

        There is no runtime mesh swap to be had -- MJWarp bakes geometry when the scene is built --
        but none is needed: the course file is known before the scene exists, so the scene is simply
        authored to match it. Six prims in, six prims out.

        That is also why the prop *slot* stays the unit of a course rather than 24 variants. Spawning
        every prop in every slot and parking the losers looked equivalent and is not: the navigation
        observations carry one clearance value per configured obstacle, so growing that set changes
        the observation width and every trained checkpoint stops loading
        (`RuntimeError: Error(s) in loading state_dict for MLPModel`). Swapping meshes in place keeps
        observation width, contact filters and footprints at six props, and costs nothing at 2,048
        envs. The price is that changing a course means restarting the run, which is what the editor
        does anyway.
        """
        changed = 0
        for slot, entry in _course_spec(path).items():
            if entry is None:
                continue
            prop = entry.get("prop") or SLOT_ASSET_FOOTPRINT[slot][0]
            if prop == SLOT_ASSET_FOOTPRINT[slot][0]:
                continue
            # deepcopy, not assignment: two scene entries must not share one spawn cfg. The shared
            # object gets stamped with the first slot's prim path during scene build, and the second
            # slot then fails with "A prim already exists at path: '/World/envs/env_0/cylinder'".
            getattr(self.scene, slot).spawn = copy.deepcopy(
                getattr(self.scene, PROP_SWAP_TEMPLATES[prop]).spawn
            )
            self.obstacle_footprints[slot] = navigation.ObstacleFootprintCfg(
                size=(corridor.PROPS[prop]["x"], corridor.PROPS[prop]["y"])
            )
            changed += 1
        print(f"[corridor] course meshes applied: {changed} of {len(PROP_SLOTS)} slots swapped", flush=True)

    def play_mode(self):
        """One fixed course, so what you watch is what the leaderboard scored.

        Upstream's play_mode re-tunes `obstacle_field` with layout parameters (`layout`,
        `layout_weights`) that belong to the reset term this task replaced, and the term manager
        validates parameters by name -- so calling it unchanged kills every `play` run with
        "expects mandatory parameters: [] and optional parameters: [num_props, clearance, fixed,
        seed], but received: [..., layout, layout_weights]". Training never hit it because
        play_mode is only invoked by the play CLI. The rest of what it does -- camera framing, goal
        debug visuals, no yaw jitter -- is worth keeping, so the foreign keys are dropped rather
        than the whole call skipped.
        """
        super().play_mode()
        params = self.events.obstacle_field.params
        params.pop("layout", None)
        params.pop("layout_weights", None)
        params.update(fixed=True, num_props=(4, 4))


def register():
    """Add the corridor to the gym registry. Idempotent, because the CLI may import twice."""
    import gymnasium as gym

    if "IsaacContrib-Corridor-MicroDuck" not in gym.registry:
        gym.register(
            id="IsaacContrib-Corridor-MicroDuck",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}:MicroDuckCorridorEnvCfg",
                "rsl_rl_cfg_entry_point": (
                    "isaaclab_tasks.contrib.microduck_obstacle.agents.rsl_rl_ppo_cfg:"
                    "MicroDuckObstacleAvoidancePPORunnerCfg"
                ),
            },
        )


register()
