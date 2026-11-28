#!/usr/bin/env python3
# Copyright (c) MicroDuck Gym. SPDX-License-Identifier: CC-BY-NC-SA-4.0
# WARNING (verified 2026-11-28): on this image a process that builds ManagerBasedRLEnv directly gets a
# duck whose joints never move — it accepts saturated velocity commands and stands still, because the
# actuators are driven by the `isaaclab play` pipeline. So anything THIS script says about what the duck
# *does* (pushed out, stayed put, moved N metres) is a measurement of a frozen duck and means nothing.
# What stays valid is the static introspection: USD prim structure, schemas, and mj_model/mj_data records
# (geoms, sizes, positions, contype/conaffinity) — those do not require a walking duck.
# Behavioural questions go through the env instead: CORRIDOR_TRACE / CORRIDOR_TELEPORT_Y in
# tasks/microduck_gym/corridor_env.py, run under scripts/corridor-eval.sh.
"""Does the side wall actually collide with the duck?

The observation that prompted this: in the corridor task, `Episode_Termination/field_boundary`
(which is this task's `lane_exit`, firing at |y| > 0.85 or |x| > 2.75) ended **59% of episodes**,
while `Episode_Reward/wall_contact` read exactly 0.0000 in every run ever trained. Those cannot both
be true unless one of them is measuring nothing. Either

  * the duck walks out of the far end (|x| branch) — benign, but then arrivals should be high and
    they were 1.9%; or
  * the duck leaves through a *side* wall that is not colliding with it — in which case the lane has
    no lateral containment, the wall penalty that was supposed to keep the duck centred is a dead
    term, and no amount of reward tuning produces arrivals.

Why it is done this way: not by walking a policy into the wall. A policy rollout confounds two
things (steering quality and collision presence), and a random policy mostly falls over before
reaching anything. Instead the duck is **teleported** to a ladder of lateral offsets and held there
for a few steps. Overlapping the wall volume must produce sensor newtons; sitting in the middle of
the lane must not. That is a direct assertion about the physics scene and it does not care whether
the duck can walk.

    microk8s kubectl -n microduck-gym exec deploy/station -- bash -lc \\
      'cp /data/lab-scripts/wall-collision-probe.py /tmp/ && \\
       export PYTHONPATH=/data/lab-tasks CORRIDOR_FIXED=1 CORRIDOR_SEED=7 && cd /workspace/isaaclab && \\
       uv run --project /workspace/isaaclab --no-sync isaaclab -p /tmp/wall-collision-probe.py \\
         --task IsaacContrib-Corridor-MicroDuck --headless --num_envs 4'
"""

import argparse
import sys

assert "pxr" not in sys.modules, (
    "wall-collision-probe.py must be first in the process; something imported pxr before it"
)

from isaaclab.app import AppLauncher  # noqa: E402  (must follow the guard)

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--task", required=True)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--hold_steps", type=int, default=12, help="sim steps to hold each offset")
parser.add_argument("--walk_steps", type=int, default=300, help="steps of open-loop forward drive")
args, _ = parser.parse_known_args()

AppLauncher(args)
print("[probe] KIT_UP", flush=True)

import isaaclab_tasks  # noqa: E402,F401
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from pxr import Sdf, Usd  # noqa: E402

print(f"[probe] POST_KIT_PXR {Usd.GetVersion()}", flush=True)

import microduck_gym.corridor_env as ce  # noqa: E402
from isaaclab_tasks.contrib.microduck_obstacle import mdp  # noqa: E402  (obstacle_collision lives here)

cfg = parse_env_cfg(args.task, device="cuda", num_envs=args.num_envs)
env = ManagerBasedRLEnv(cfg=cfg)
n = env.num_envs
LANE_HALF_W = ce.HALF_W
LANE_HALF_L = ce.HALF_L
print(
    f"[probe] env={type(env).__name__} num_envs={n} lane half_w={LANE_HALF_W} half_l={LANE_HALF_L} "
    f"episode={cfg.episode_length_s}s walls at y=±{LANE_HALF_W + 0.05}",
    flush=True,
)

# ---- 1. are the wall prims there, and do they carry a collider? -----------------
import omni.usd  # noqa: E402

stage = omni.usd.get_context().get_stage()
# This image's pxr is picky about which introspection methods exist (GetTypeName yes,
# GetVisibility / GetVisibilityAttr no -- same family of surprise as duck-width.py hit), so the prim
# block is defensive: the physics ladder below is the actual test and must not be hostage to a
# diagnostic.
for path in ("/World/envs/env_0/wall_left", "/World/envs/env_0/wall_right"):
    try:
        prim = stage.GetPrimAtPath(Sdf.Path(path))
        if not prim.IsValid():
            print(f"[probe] WALL PRIM MISSING: {path}", flush=True)
            continue
        # The wall is an Xform wrapping the exported cuboid, so the collider (if any) is on a
        # descendant -- walk the whole subtree and report what each level carries.
        for sub in prim.GetAllChildren() + [prim]:
            schemas = [x for x in sub.GetAppliedSchemas() if "Physx" in x]
            print(
                f"[probe]   {sub.GetPath()}: type={sub.GetTypeName()} physx_schemas={schemas or 'NONE'}",
                flush=True,
            )
    except Exception as exc:  # noqa: BLE001
        print(f"[probe] {path}: introspection failed ({type(exc).__name__}: {exc})", flush=True)

# ---- 1b. CONTROL: the props end episodes on contact and the duck stands on the ground, so those
# prims are colliding by definition. Whatever schema the collider pipeline uses, it must show up on
# them and not on the walls if the walls are decorative. This is the comparison that makes the wall
# reading mean something; on its own "no Physx schema on the wall" is just a guess about a pipeline.
print("[probe] CONTROL — schemas on prims known to collide:", flush=True)
env0 = stage.GetPrimAtPath(Sdf.Path("/World/envs/env_0"))
if env0.IsValid():
    for child in env0.GetChildren():
        subs = [child] + list(child.GetChildren())
        tags = {str(x.GetPath()).split("/")[-1]: (x.GetTypeName(), [y for y in x.GetAppliedSchemas() if "Physx" in y or "Collision" in y]) for x in subs}
        print(f"[probe]   {child.GetPath()}: {tags}", flush=True)
world = stage.GetPrimAtPath(Sdf.Path("/World"))
if world.IsValid():
    print(f"[probe]   /World children: {[c.GetName() for c in world.GetChildren()]}", flush=True)

# ---- 2. did the wall contact sensor resolve its filter to real prims? ----------
sensor = env.scene.sensors.get("wall_contacts")
if sensor is None:
    print("[probe] NO wall_contacts SENSOR — wall_contact term is reading a name that does not exist")
else:
    for attr in ("body_prim_paths", "found_prim_paths", "filter_paths", "_filter_prim_paths"):
        v = getattr(sensor.data, attr, None) or getattr(sensor, attr, None)
        if v:
            print(f"[probe] sensor.{attr}: {len(v)} paths, e.g. {list(v)[:2]}", flush=True)
            break
    else:
        print("[probe] sensor exposes no resolved-path attribute (not fatal, but unverifiable)")


def sensor_force():
    if sensor is None:
        return torch.zeros(n, device=env.device)
    f = sensor.data.net_normal_forces_w_history.torch
    return f.norm(dim=-1).flatten(start_dim=1).amax(dim=1)


def lane_local():
    return env.scene["robot"].data.root_link_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]


# ---- 3. teleport ladder: hold the duck at a ladder of lateral offsets ----------
print("[probe] teleport ladder (zero actions, held pose):", flush=True)
# The sensor cannot settle this (it reports 20-30 N even with the duck dead centre, so its filter is
# not doing what the name says), and neither can the USD schemas: this pipeline is Newton/MJWarp,
# which may build geometry from meshes regardless of what Physx/Physics APIs are applied. What does
# settle it is a push test. The duck is teleported to a ladder of lateral offsets ONCE and then left
# alone for `hold_steps`. If a wall is real, the solver ejects it back inside the lane and y_end
# comes back well below the offset. If the wall is decoration, y_end stays where it was put.
print("   y_put    y_end(mean)   y_end(max)   pushed_back?   sensor_N   prop_hit", flush=True)
# The command term's per-env tensors are created lazily by the task's reset hook; a probe that
# teleports before any reset would trip over their absence, and that is a probe bug, not a finding.
env.reset()
for attr, fill in (("microduck_obstacle_layout", -1), ("microduck_front_obstacle_index", 0)):
    if not hasattr(env, attr):
        print(f"[probe] NOTE: {attr} absent after reset; probe created it (task internals)")
        setattr(env, attr, torch.full((n,), fill, device=env.device, dtype=torch.long))

base = env.scene["robot"].data.root_state_w.torch.clone()
for y in (0.0, 0.30, 0.50, 0.60, 0.68, 0.80):
    st = base.clone()
    st[:, 1] = env.scene.env_origins[:, 1] + y
    st[:, 6:9] = 0.0  # kill velocity: this is a pose assertion, not a throw
    env.scene["robot"].write_root_state_to_sim(st)
    env.scene.write_data_to_sim()
    peak = torch.zeros(n, device=env.device)
    exited = torch.zeros(n, dtype=torch.bool, device=env.device)
    props = torch.zeros(n, dtype=torch.bool, device=env.device)
    for _ in range(args.hold_steps):
        env.step(torch.zeros(n, 3, device=env.device))
        peak = torch.maximum(peak, sensor_force())
        rel = lane_local()
        exited |= (rel[:, 1].abs() > LANE_HALF_W + 0.25) | (rel[:, 0].abs() > LANE_HALF_L + 0.25)
        props |= mdp.obstacle_collision(env)
    end = lane_local()[:, 1]
    # "pushed back" means the solver moved the duck back toward the lane by more than 5 cm from where
    # it was put. 5 cm is well above the settling jitter of a standing duck and well below the 10-20 cm
    # of penetration being tested.
    pushed = (end.abs() < abs(y) - 0.05) & (end.abs() < LANE_HALF_W)
    print(
        f"   {y:+.2f}     {end.abs().mean():8.3f}    {end.abs().max():8.3f}      "
        f"{'YES' if bool(pushed.any()) else 'no ':3}          {peak.max():6.1f}     "
        f"{'YES' if bool(props.any()) else 'no'}",
        flush=True,
    )
print(
    "[probe] read it: pushed_back=YES at the offsets past ~0.60 (wall inner face) means the wall "
    "really ejects the duck, so the lane contains it and the whole wall-contact/wall-penalty design "
    "stands. pushed_back=no everywhere means the walls are decoration and the 59% field_boundary rate "
    "is the duck walking out through them.",
    flush=True,
)

# ---- 3b. CONTROL: teleport the duck *onto a prop that is known to stop it*.
# Without this row, "the wall does not push back" cannot be attributed to the wall. If the duck also
# stands inside the traffic cone untouched, then nothing but the ground collides in this scene and the
# conclusion is about how kinematic colliders are placed by the reset path, not about my asset — which
# would also mean a participant's props do not physically stop the duck, a far more serious finding.
print("[probe] CONTROL — duck teleported onto the cone's own spawn position:", flush=True)
try:
    cone = env.scene["obstacle"]
    cone_pos = cone.data.root_state_w.torch[0, :3].clone()
    print(f"[probe]   cone at world {cone_pos.tolist()}", flush=True)
    st = base.clone()
    st[:, 0] = cone_pos[0]
    st[:, 1] = cone_pos[1]
    st[:, 2] = 0.06
    st[:, 6:9] = 0.0
    env.scene["robot"].write_root_state_to_sim(st)
    env.scene.write_data_to_sim()
    start = lane_local().clone()
    peak = torch.zeros(n, device=env.device)
    props = torch.zeros(n, dtype=torch.bool, device=env.device)
    for _ in range(args.hold_steps):
        env.step(torch.zeros(n, 3, device=env.device))
        peak = torch.maximum(peak, sensor_force())
        props |= mdp.obstacle_collision(env)
    end = lane_local()
    moved = (end - start).norm(dim=-1)
    print(
        f"[probe]   moved {moved.max():.3f} m off the cone, sensor peak {peak.max():.1f} N, "
        f"obstacle_collision={'YES' if bool(props.any()) else 'no'}",
        flush=True,
    )
    print(
        "[probe]   if this says 'moved 0.0xx m' with obstacle_collision=no, the props are not blocking "
        "either and the wall is not the special case.",
        flush=True,
    )
except Exception as exc:  # noqa: BLE001
    print(f"[probe] control skipped: {type(exc).__name__}: {exc}", flush=True)

# ---- 4. open-loop drive: does it leave the lane, and does anything stop it? -----
env.reset()
max_abs_y = torch.zeros(n, device=env.device)
max_x = torch.full((n,), -99.0, device=env.device)
peak_force = torch.zeros(n, device=env.device)
ever_prop = torch.zeros(n, dtype=torch.bool, device=env.device)
exited_y = torch.zeros(n, dtype=torch.bool, device=env.device)
exited_x = torch.zeros(n, dtype=torch.bool, device=env.device)
action = torch.zeros(n, 3, device=env.device)
action[:, 0] = 1.0  # full forward on the x component of the velocity command
for _ in range(args.walk_steps):
    env.step(action)
    rel = lane_local()
    max_abs_y = torch.maximum(max_abs_y, rel[:, 1].abs())
    max_x = torch.maximum(max_x, rel[:, 0])
    peak_force = torch.maximum(peak_force, sensor_force())
    exited_y |= rel[:, 1].abs() > LANE_HALF_W + 0.25
    exited_x |= rel[:, 0].abs() > LANE_HALF_L + 0.25
    ever_prop |= mdp.obstacle_collision(env)

print("[probe] open-loop forward drive (no policy, action x = 1.0):", flush=True)
print("   env   max_x   max|y|   exit_y   exit_x   wall_newtons   prop_hit", flush=True)
for i in range(n):
    print(
        f"   {i:3d}  {max_x[i]:6.2f}  {max_abs_y[i]:6.2f}   "
        f"{'YES' if exited_y[i] else 'no ':3}    {'YES' if exited_x[i] else 'no ':3}   "
        f"{peak_force[i]:10.2f}      {'YES' if ever_prop[i] else 'no'}",
        flush=True,
    )
print(
    "[probe] verdict guide: exit_x only, wall_newtons 0 — fine (duck walked off the far end). "
    "exit_y YES with wall_newtons 0.00 — the side wall is not colliding. exit_y YES with "
    "wall_newtons > 0 — the sensor sees it but the collider is leaking (or the duck is climbing).",
    flush=True,
)
env.close()
