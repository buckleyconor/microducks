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
"""Is the wall in the *physics* model, or only in the USD?

That question is the whole remaining mystery. `Read 1 mesh prims under .../wall_left with 8 vertices
and 12 faces` proves the geometry is in the stage with `PhysicsCollisionAPI` on it, and the duck still
walks out of the lane in 77.5% of episodes. Between the stage and the solver sits a converter, and
this pipeline is Newton/MJWarp rather than PhysX — so "the USD asks for collision" is a claim about
input, not about output.

Prints whatever the world object exposes about bodies, geoms and collisions, with the names it can
find, and then greps those names for the walls and the props. The props are the control: they end 31%
of episodes, so if a prop geom shows up and no wall geom does, the answer is the asset; if both show
up, the answer is collision filtering and the wall needs a different mechanism entirely.

    microk8s kubectl -n microduck-gym exec deploy/station -- bash -lc \\
      'cp /data/lab-scripts/newton-model-dump.py /tmp/ && export PYTHONPATH=/data/lab-tasks \\
        CORRIDOR_FIXED=1 CORRIDOR_SEED=7 && cd /workspace/isaaclab && \\
        uv run --project /workspace/isaaclab --no-sync isaaclab -p /tmp/newton-model-dump.py \\
          --task IsaacContrib-Corridor-MicroDuck --headless --num_envs 2'
"""

import argparse
import sys

assert "pxr" not in sys.modules, "must be first in the process"

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--task", required=True)
parser.add_argument("--num_envs", type=int, default=2)
args, _ = parser.parse_known_args()

AppLauncher(args)

import isaaclab_tasks  # noqa: E402,F401
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

env = ManagerBasedRLEnv(cfg=parse_env_cfg(args.task, device="cuda", num_envs=args.num_envs))
# BFS the physics manager's object graph looking for anything that looks like a solver model
# (mujoco-ish: ngeom/nbody/geom_*). Guessing the accessor name has already cost two Kit boots, so
# instead of a third guess, walk the graph and report every object that smells like geometry, then
# answer the actual question: is there a wall in it, and is there a cone?
MARKERS = ("ngeom", "nbody", "geom_names", "body_names", "geom_bodyid", "npair", "Mgeom", "geom_type")


def smells_like_model(obj):
    try:
        d = dir(obj)
    except Exception:  # noqa: BLE001
        return False
    return any(m in d for m in MARKERS)


seen = set()
queue = [("physics_manager", env.sim.physics_manager, 0)]
models = []
while queue:
    label, obj, depth = queue.pop(0)
    if id(obj) in seen or depth > 3:
        continue
    seen.add(id(obj))
    if isinstance(obj, (str, bytes, int, float, bool, list, tuple, dict, set)):
        continue
    if smells_like_model(obj):
        models.append((label, obj))
        continue  # do not descend into the model itself, its attribute surface is huge
    for attr in dir(obj):
        if attr.startswith("__"):
            continue
        try:
            value = getattr(obj, attr)
        except Exception:  # noqa: BLE001
            continue
        if callable(value) or isinstance(value, (str, bytes, int, float, bool)):
            continue
        if isinstance(value, (list, tuple)) and len(value) == 1:
            value = value[0]
        if isinstance(value, (list, tuple, dict, set)):
            continue
        queue.append((f"{label}.{attr}", value, depth + 1))

def mujoco_names(model, kind):
    """Body/geom names out of a MjModel.

    Tried the obvious thing first and it does not exist: mj_model has no `geom_names` list, the names
    are one packed bytes blob (`names`) indexed by `name_bodyadr` / `name_geomadr`. Decode it by hand
    so the answer does not depend on the `mujoco` python bindings being importable in this container.
    """
    try:
        import mujoco

        n = model.nbody if kind == "body" else model.ngeom
        obj = mujoco.mjtObj.mjOBJ_BODY if kind == "body" else mujoco.mjtObj.mjOBJ_GEOM
        return [mujoco.mj_id2name(model, obj, i) or f"?{i}" for i in range(n)]
    except Exception:  # noqa: BLE001
        pass
    try:
        blob = bytes(model.names.tobytes()) if hasattr(model.names, "tobytes") else bytes(model.names)
        adrs = model.name_bodyadr if kind == "body" else model.name_geomadr
        out = []
        for a in adrs:
            a = int(a)
            if a <= 0:
                out.append(f"?{len(out)}")
                continue
            end = blob.index(b"\x00", a)
            out.append(blob[a:end].decode("utf-8", "replace"))
        return out
    except Exception as exc:  # noqa: BLE001
        return [f"<unreadable {type(exc).__name__}: {exc}>"]


def val(x):
    """Scalar or list out of a numpy or warp array; the warp model and the mujoco model store the same
    records in two different array types and neither is worth branching over twice."""
    for _ in range(2):
        if hasattr(x, "numpy"):
            x = x.numpy()
        else:
            break
    try:
        return [round(float(v), 4) for v in x]
    except TypeError:
        return x


def geom_records(model, names, label):
    """Per-geom collision records for the prims that matter, side by side.

    The question being answered is not "is the wall there" (it is) but "what shape did it become and
    is it allowed to collide". A mesh geom that converted with zero faces, a contype/conaffinity of 0,
    or a geom group outside the robot's mask each produce exactly the observed symptom: the wall is
    present, visible, listed in the model, and generates no contact. The cone is the control because
    it demonstrably stops the duck.
    """
    if not hasattr(model, "geom_type"):
        return
    for i, nm in enumerate(names):
        if not any(k in nm.lower() for k in ("wall", "trafficcone", "collisionplane", "trunk_base", "crate", "cardboard")):
            continue
        rec = {
            "type": int(val(model.geom_type[i])),
            "contype": int(val(model.geom_contype[i])),
            "conaffinity": int(val(model.geom_conaffinity[i])),
            "group": int(val(model.geom_group[i])),
            "priority": int(val(model.geom_priority[i])),
            "dataid": int(val(model.geom_dataid[i])),
            "size": val(model.geom_size[i]),
        }
        if rec["dataid"] >= 0 and hasattr(model, "mesh_face_num"):
            try:
                rec["faces"] = int(val(model.mesh_face_num[rec["dataid"]]))
                rec["verts"] = int(val(model.mesh_vert_num[rec["dataid"]]))
            except Exception as exc:  # noqa: BLE001
                rec["faces"] = f"unreadable {type(exc).__name__}"
        print(f"[geom] {label} #{i} {nm}", flush=True)
        print(f"[geom]      {rec}", flush=True)


print(f"[dump] model-shaped objects found: {[l for l, _ in models]}", flush=True)
for label, model in models:
    if not hasattr(model, "ngeom"):
        continue
    for kind in ("body", "geom"):
        names = mujoco_names(model, kind)
        print(f"[dump] {label} {kind} names ({len(names)}):", flush=True)
        for probe in ("wall", "lane_wall", "Obstacle", "cone", "crate", "table", "can", "ground", "floor"):
            found = [i for i in names if probe.lower() in i.lower()]
            print(f"[dump]   {probe}: {len(found)}" + (f" e.g. {found[:6]}" if found else ""), flush=True)
        if len(names) <= 40:
            print(f"[dump]   all: {names}", flush=True)
        if kind == "geom":
            geom_records(model, names, label.split(".")[-1])

for label, model in models:
    print(f"[dump] == {label} ({type(model).__module__}.{type(model).__name__})", flush=True)
    for name in MARKERS + ("geom_priority", "pair_geom1", "pair_geom2"):
        value = getattr(model, name, None)
        if value is None:
            continue
        try:
            n = len(value)
        except TypeError:
            n = value
        print(f"[dump]   {name}: {type(value).__name__} {n}", flush=True)
        if n and isinstance(n, int) and n <= 5000 and not isinstance(value, (int, float)):
            try:
                items = [v.decode() if isinstance(v, bytes) else str(v) for v in value]
            except Exception:  # noqa: BLE001
                continue
            for probe in ("wall", "lane_wall", "Obstacle", "cone", "crate", "Robot", "ground"):
                found = [i for i in items if probe.lower() in i.lower()]
                print(f"[dump]     {probe}: {len(found)} match(es)" + (f" e.g. {found[:5]}" if found else ""), flush=True)

env.close()
