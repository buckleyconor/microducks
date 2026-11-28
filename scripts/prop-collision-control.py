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
"""One teleport, one question: does a prop the solver actually has block the duck?

Why this exists: the previous control read `env.scene["obstacle"].data.root_state_w` and teleported
the duck onto x=+4.9 — the scene view's stale/default cell, a spot outside the lane entirely — and so
answered nothing while looking like it had. The lesson is that in this pipeline there are three
notions of "where the prop is" (the USD prim, Isaac Lab's asset view, and the solver's geom table) and
only the last one is what the duck collides with. So everything here is read out of `mj_model`.

One teleport per process, no resets in between, because a reset in the middle is what made the last
attempt's numbers unreadable: the duck is placed on the cone's own solver position, held, and the
question asked is simply whether it moves and whether the collision term fires.

    microk8s kubectl -n microduck-gym exec deploy/station -- bash -lc \\
      'cp /data/lab-scripts/prop-collision-control.py /tmp/ && export PYTHONPATH=/data/lab-tasks \\
        CORRIDOR_FIXED=1 CORRIDOR_SEED=7 && cd /workspace/isaaclab && \\
        uv run --project /workspace/isaaclab --no-sync isaaclab -p /tmp/prop-collision-control.py \\
          --task IsaacContrib-Corridor-MicroDuck --headless --num_envs 2 --hold_steps 40'
"""

import argparse
import sys

assert "pxr" not in sys.modules, "must be first in the process"

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--task", required=True)
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--hold_steps", type=int, default=40)
parser.add_argument("--target", default="TrafficCone", help="substring of the geom to stand on")
args, _ = parser.parse_known_args()

AppLauncher(args)

import isaaclab_tasks  # noqa: E402,F401
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.contrib.microduck_obstacle import mdp  # noqa: E402

env = ManagerBasedRLEnv(cfg=parse_env_cfg(args.task, device="cuda", num_envs=args.num_envs))
n = env.num_envs
# The upstream command term creates these lazily from the task's reset hook; a probe that steps before
# the hook has run trips over their absence. Same guard the wall probe carries.
for attr, fill in (("microduck_obstacle_layout", -1), ("microduck_front_obstacle_index", 0)):
    if not hasattr(env, attr):
        setattr(env, attr, torch.full((n,), fill, device=env.device, dtype=torch.long))
solver = env.sim.physics_manager.backend.solver
model = solver.mj_model
# geom_xpos is a DATA field, not a model field (MjModel knows shapes; MjData knows where things are).
# MJWarp keeps its own copy on the warp model. Take whichever exists — and print what was found, so a
# future reader does not have to rediscover this by AttributeError.
data = None
for attr in dir(solver):
    if "data" in attr.lower():
        cand = getattr(solver, attr, None)
        if cand is not None and hasattr(cand, "geom_xpos"):
            data = cand
            print(f"[ctl] world positions from solver.{attr}", flush=True)
            break
if data is None and hasattr(solver, "mjw_model"):
    data = solver.mjw_model
    print("[ctl] world positions from solver.mjw_model (warp arrays)", flush=True)


def world_pos(index):
    v = getattr(data, "geom_xpos", None) if data is not None else None
    if v is None:
        return None
    row = v[index]
    if hasattr(row, "numpy"):
        row = row.numpy()
    return [round(float(x), 3) for x in row]


def names(kind):
    try:
        import mujoco

        ncount = model.nbody if kind == "body" else model.ngeom
        obj = mujoco.mjtObj.mjOBJ_BODY if kind == "body" else mujoco.mjtObj.mjOBJ_GEOM
        return [mujoco.mj_id2name(model, obj, i) or f"?{i}" for i in range(ncount)]
    except Exception:  # noqa: BLE001
        blob = bytes(model.names.tobytes())
        adrs = model.name_bodyadr if kind == "body" else model.name_geomadr
        out = []
        for a in adrs:
            a = int(a)
            out.append(blob[a : blob.index(b"\x00", a)].decode("utf8", "replace") if a > 0 else "?")
        return out


geom_names = names("geom")
def xpos_row(i):
    return world_pos(i) or [None, None, None]


def rows(match):
    out = []
    for i, nm in enumerate(geom_names):
        if match.lower() in nm.lower():
            out.append((i, nm, xpos_row(i)))
    return out


print("[ctl] solver geom positions (env_0 shown):", flush=True)
for match in ("TrafficCone", "lane_wall", "cardboard", "CollisionPlane"):
    for i, nm, pos in rows(match)[:4]:
        print(f"[ctl]   #{i:3d} {nm}  @ {pos}", flush=True)
    if not rows(match):
        print(f"[ctl]   {match}: NO GEOM IN THE SOLVER MODEL", flush=True)

targets = rows(args.target)
if not targets:
    print(f"[ctl] nothing matching {args.target!r} in the solver; nothing to test", flush=True)
    raise SystemExit(0)

i_cone, nm_cone, pos_cone = targets[0]
print(f"[ctl] teleporting every env's duck onto {nm_cone} @ {pos_cone}", flush=True)

st = env.scene["robot"].data.root_state_w.torch.clone()
# The geom position is world-frame; env_1's copy of the prop sits one env_spacing away, so the offset
# is relative to each env's own origin, not an absolute coordinate (the mistake that made the last
# control meaningless).
origin0 = env.scene.env_origins[0]
rel = torch.tensor([pos_cone[0] - float(origin0[0]), pos_cone[1] - float(origin0[1]), 0.06], device=env.device)
st[:, 0] = env.scene.env_origins[:, 0] + rel[0]
st[:, 1] = env.scene.env_origins[:, 1] + rel[1]
st[:, 2] = 0.06
st[:, 6:] = 0.0
env.scene["robot"].write_root_state_to_sim(st)
env.scene.write_data_to_sim()

# Read out over the first few steps, not after 40. With no actions applied the duck topples in well
# under a second, the env resets, and the "displacement" measured afterwards is the distance back to
# the start line (that is what the last two attempts were reporting). Interpenetration ejection
# happens in the first two or three steps, so that is the window, and any env that resets during the
# window is reported as such instead of being averaged in.
start = env.scene["robot"].data.root_link_pos_w.torch[:, :2].clone()
prev_len = env.episode_length_buf.float().clone()
props = torch.zeros(n, dtype=torch.bool, device=env.device)
reset = torch.zeros(n, dtype=torch.bool, device=env.device)
checkpoints = {1: None, 3: None, 10: None, 30: None}
for step in range(1, 31):
    env.step(torch.zeros(n, 3, device=env.device))
    props |= mdp.obstacle_collision(env)
    length = env.episode_length_buf.float()
    reset |= length < prev_len
    prev_len = length.clone()
    if step in checkpoints:
        now = env.scene["robot"].data.root_link_pos_w.torch[:, :2]
        checkpoints[step] = (now - start).norm(dim=-1).clone()

print("[ctl] result (env_0 is the one placed on the prop):", flush=True)
for i in range(n):
    parts = " ".join(
        f"step{k}={float(v[i]):.3f}m" for k, v in checkpoints.items() if v is not None
    )
    print(
        f"[ctl]   env{i}: {parts}  reset={'YES' if reset[i] else 'no'}  "
        f"obstacle_collision={'YES' if props[i] else 'no'}",
        flush=True,
    )
print(f"[ctl]   prop geom position after: {xpos_row(i_cone)} (was {pos_cone})", flush=True)
print(
    "[ctl] reading it: displacement in the first 1-3 steps is the ejection. ~0.0 m with no reset and "
    "collision=no means the duck sits inside the prop untouched. collision=YES or a few cm of ejection "
    "means props do block, and the wall is the odd one out.",
    flush=True,
)
env.close()
