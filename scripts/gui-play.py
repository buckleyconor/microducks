#!/usr/bin/env python3
# Copyright (c) MicroDuck Gym. SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Roll out a policy in a live Kit viewport -- with import order that actually works.

Why this file exists
--------------------
The station image contains two USD builds:

* the venv's ``usd-exchange`` 3.0.1, whose ``pxr`` is USD 0.26.8;
* Kit's own ``pxr`` 0.25.11, which is what ``/isaac-sim/extscache/omni.usd.libs-1.0.3``
  was compiled against.

Whichever ``pxr`` lands in the process first wins.  ``isaaclab play`` resolves the
env cfg *before* it starts Kit, so importing a task config drags in the 26.8
libraries, and Kit's USD libraries then fail to load with ~89

    undefined symbol: _ZTIN35pxrInternal_v0_25_11__pxrReserved__...

errors -- no viewport, no window, exit 1.  Measured, not theorised: see
``logs`` for the spy run that traces the first ``import pxr`` to
``obstacle_avoidance_env_cfg.py``.

Here Kit comes up first (only ``isaaclab.app`` is imported before it, and that
does not touch pxr), and everything USD-bearing is imported afterwards.  That is
the whole trick.  It also means the loop is driven by ``env.step()``, which pumps
Kit's event loop, so the window responds to input -- unlike a bare
``while True: app.update()`` spin, which paints and starves the UI.
"""

import argparse
import os
import sys
import time

assert "pxr" not in sys.modules, (
    "gui-play.py must be the first thing in the process; something imported pxr "
    "before this script ran"
)

from isaaclab.app import AppLauncher  # noqa: E402  (must follow the guard)

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", default="", help="rsl_rl .pt; omit for a random policy")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--seconds", type=float, default=180.0, help="wall-clock rollout length")
args, _ = parser.parse_known_args()

# ---- Kit boots here, against its own USD 0.25.11 -------------------------------
AppLauncher(args)
print("[gui-play] KIT_UP", flush=True)

# ---- Everything that imports pxr happens after ----------------------------------
import isaaclab_tasks  # noqa: E402,F401  (registers the tasks)
import torch  # noqa: E402
import omni.kit.app  # noqa: E402  (window events: without pumping, the close button is dead)
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from pxr import Usd  # noqa: E402

print(f"[gui-play] POST_KIT_PXR {Usd.GetVersion()}", flush=True)

cfg = parse_env_cfg(args.task, device="cuda", num_envs=args.num_envs)
# The play CLI normally does this step; skipping it leaves the cfg with no visualizer
# backend, so sim.is_rendering is False, Kit's app loop is never pumped (frozen window,
# empty stage) even though --viz kit was asked for on the command line.
from isaaclab.app.sim_launcher import validate_launch  # noqa: E402

validate_launch(cfg, args)
viz = getattr(getattr(cfg, "sim", None), "visualizer_cfgs", None) or []
print(
    "[gui-play] VISUALIZERS "
    + ", ".join(f"{type(v).__name__}(headless={getattr(v, 'headless', '?')})" for v in viz) or "none",
    flush=True,
)
env = ManagerBasedRLEnv(cfg)
unwrapped = env
print(
    f"[gui-play] ENV_BUILT {type(unwrapped).__name__} num_envs={unwrapped.num_envs} "
    f"is_rendering={env.sim.is_rendering} has_gui={env.sim.has_gui} "
    f"render_enabled={env.render_enabled}",
    flush=True,
)

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

env = RslRlVecEnvWrapper(env)
train_cfg = None
if args.checkpoint:
    import pathlib  # noqa: E402

    import yaml  # noqa: E402

    run_dir = pathlib.Path(args.checkpoint).parent
    # rsl_rl 5.x writes params/agent.yaml; older layouts used params.yaml at run root; freeze-house.sh puts a
    # `<checkpoint stem>_agent.yaml` beside a frozen copy, because a frozen policy deliberately has no params/
    # directory -- it was copied out of the run directory so the artifact the station grades with cannot be
    # overwritten by the next run.
    stem = pathlib.Path(args.checkpoint).stem
    for cand in (run_dir / "params" / "agent.yaml", run_dir / "params.yaml",
                 run_dir / f"{stem}_agent.yaml",
                 # a frozen copy named 20261129T085034Z_model_299.pt also has the freeze stamp alone as prefix
                 run_dir / (stem.split("_model_")[0] + "_agent.yaml")):
        if cand.is_file():
            train_cfg = yaml.safe_load(cand.read_text())
            print(f"[gui-play] TRAIN_CFG {cand}", flush=True)
            break
    if train_cfg is None:
        # Fall back to the task's registered rsl_rl cfg, which is the source `isaaclab play` uses -- and
        # `isaaclab play` is how scoring runs. A viewer that disagreed with the grader about the network would
        # be showing a different duck from the one on the score card. Rewards, ToF mount and the course live in
        # the env cfg and come from the same CORRIDOR_* knobs either way; this file is only the network.
        try:
            from isaaclab_tasks.utils import get_rl_cfg  # noqa: E402
            train_cfg = get_rl_cfg(args.task, "rsl_rl")
        except Exception as exc:  # noqa: BLE001
            print(f"[gui-play] registered-cfg lookup unavailable: {type(exc).__name__}: {exc}", flush=True)
        if train_cfg is not None:
            print(f"[gui-play] TRAIN_CFG {args.task} registered cfg (no params/ beside {args.checkpoint}); "
                  f"same source scoring uses", flush=True)
    if train_cfg is None:
        raise FileNotFoundError(
            f"no rsl_rl train config near {run_dir} and no registered cfg for {args.task}. Either point CKPT "
            f"at the run directory's model_*.pt, or freeze with a sidecar: "
            f"{run_dir / (stem + '_agent.yaml')}")
runner = OnPolicyRunner(env, train_cfg, log_dir=None, device=unwrapped.device)
if args.checkpoint:
    runner.load(args.checkpoint)
    print(f"[gui-play] CHECKPOINT_LOADED {args.checkpoint}", flush=True)
else:
    print("[gui-play] NO_CHECKPOINT random policy", flush=True)

def overhead_camera(num_envs: int):
    """Point the viewport at the lane, near-top-down, everything in frame.

    Without this the viewer opens on wherever Isaac Sim's startup camera happens to look, which for a corridor
    task is not near the duck: the reported symptom was "the UI loads but no scene loads, no props", with the
    rollout provably stepping in the log beside it. `scripts/gui-course.py` documents why the write goes
    through `ViewportCameraState` and not the camera prim -- the viewport owns camera state and pushes *it* to
    USD, so a raw `xformOp:translate` is overwritten next frame -- and why the view is tilted off pure
    top-down (a straight-down look makes `SetLookAt`'s up vector degenerate). Duplicated rather than shared
    because these scripts are copied into the pod one file at a time, and a stale shared module is a bug we
    have already had.

    Distance scales with the tile count: env origins are ~14 m apart, so four envs spread the scene wide and the
    duck shrinks to nothing. Watching on stage wants `NUM_ENVS=1` or `2` for that reason, not because the
    physics cares.
    """
    try:
        from omni.kit.viewport.utility import frame_viewport_prims, get_active_viewport  # noqa: E402
        from omni.kit.viewport.utility.camera_state import ViewportCameraState  # noqa: E402
        from pxr import Gf  # noqa: E402
        vp = get_active_viewport()
        state = ViewportCameraState(viewport=vp)
        state.set_position_world(Gf.Vec3d(0.0, -1.4, 6.2 + 5.0 * max(0, num_envs - 1)), rotate=False)
        state.set_target_world(Gf.Vec3d(0.0, 0.0, 0.0), rotate=True)
        # Frame one env, not the tile grid. `frame_viewport_prims` fits everything it is handed, and the env
        # origins are ~14 m apart, so asking for two envs put the camera 28.8 m in the air -- technically "the
        # whole scene", and practically a speck. With CORRIDOR_FIXED=1 every env is running the same course, so
        # env_0 is the demo; the other tiles are for the physics, not the audience.
        framed = frame_viewport_prims(viewport_api=vp, prims=["/World/envs/env_0"])
        pos = tuple(round(float(v), 2) for v in state.position_world)
        print(f"[gui-play] CAMERA overhead pos={pos} framed_envs={num_envs} framed={framed}", flush=True)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[gui-play] CAMERA unavailable ({type(exc).__name__}: {exc}) -- the viewport may show an "
              f"empty scene even though the rollout is running", flush=True)
        return False


overhead_camera(args.num_envs)

# `CAM_SWEEP=1`: a scripted camera move, for video. Three shots on a loop -- follow the duck down the lane,
# pull back, then truck sideways across the tile grid so the other envs are on screen -- then back to the
# follow pose and round again. Phases are scheduled in wall-clock seconds, not steps, because a recording is
# measured in seconds and the step rate depends on how many envs are live.
#
# It goes through the same `ViewportCameraState` the overhead shot uses: the viewport owns camera state and
# pushes it to USD, so anything written to the camera prim directly is overwritten next frame.
SWEEP = os.environ.get("CAM_SWEEP", "0") == "1"
SWEEP_CYCLE = float(os.environ.get("CAM_CYCLE_S", "42"))
# `CAM_SWEEP_CYCLES=N`: run the shot N times, then hand the camera back. Recording the scripted move once and
# then panning by hand for B-roll is the normal way this gets used, and holding the mouse still while a script
# writes the viewport camera every other step is a fight nobody wins -- so give the operator the camera back
# rather than making them restart the viewer (40 s of Kit boot) to get it.
SWEEP_CYCLES = int(os.environ.get("CAM_SWEEP_CYCLES", "0"))   # 0 = loop forever
_sw = {}


def sweep_setup():
    """Cache the viewport handle and the tile-grid layout, and say what the shot will cover."""
    if not SWEEP:
        return False
    try:
        from omni.kit.viewport.utility import get_active_viewport  # noqa: E402
        from omni.kit.viewport.utility.camera_state import ViewportCameraState  # noqa: E402

        vp = get_active_viewport()
        o = unwrapped.scene.env_origins
        lo = [float(v) for v in o.min(dim=0).values]
        hi = [float(v) for v in o.max(dim=0).values]
        span = [hi[i] - lo[i] for i in range(3)]
        axis = 1 if span[1] >= span[0] else 0          # which way the tiles run
        _sw.update(state=ViewportCameraState(viewport=vp), lo=lo, hi=hi, axis=axis, phase=-1,
                   gz=(lo[2] + hi[2]) / 2.0)
        print(f"[gui-play] CAMERA sweep on: {o.shape[0]} tiles, span={tuple(round(v,1) for v in span)} "
              f"along {'y' if axis else 'x'}, cycle={SWEEP_CYCLE:.0f}s "
              f"(follow -> pull back -> truck across the grid)", flush=True)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[gui-play] SWEEP unavailable ({type(exc).__name__}: {exc}) -- staying on the overhead shot",
              flush=True)
        return False


def sweep_to(elapsed):
    """Pose the camera for `elapsed` seconds into the cycle. Cheap: two viewport writes every few steps."""
    from pxr import Gf  # noqa: E402

    st = _sw["state"]
    axis, lo, hi = _sw["axis"], _sw["lo"], _sw["hi"]
    try:
        robot = unwrapped.scene["robot"]
        pos = robot.data.root_pos_w
        pos = getattr(pos, "torch", pos)      # ProxyArray warns when used as a tensor; .torch is explicit
        d = [float(v) for v in pos[0]]
        if any(v != v for v in d):                     # NaN between resets: hold the last pose
            return
    except Exception:  # noqa: BLE001
        return
    if SWEEP_CYCLES and elapsed // SWEEP_CYCLE >= SWEEP_CYCLES:
        raise StopIteration          # caught by the caller, which reports the hand-back once
    u = (elapsed % SWEEP_CYCLE) / SWEEP_CYCLE
    fwd = 0.9                                          # look a little ahead of the duck
    follow_eye = [d[0] - 1.1, d[1] - 1.0, d[2] + 0.62]
    follow_tgt = [d[0] + fwd, d[1], d[2] + 0.10]
    wide = 2.2 + 0.42 * max(hi[0] - lo[0], hi[1] - lo[1])
    overview_eye = [d[0], lo[1] - wide if axis == 1 else lo[0] - wide, 1.05 * wide]
    centre = [d[0], (lo[1] + hi[1]) / 2.0 if axis == 1 else d[1], 0.0]

    def lerp(a, b, f):
        f = f * f * (3.0 - 2.0 * f)                    # smoothstep, so the shot has no hard start
        return [a[i] + (b[i] - a[i]) * f for i in range(3)]

    if u < 0.34:
        eye, tgt, name = follow_eye, follow_tgt, "follow the duck"
    elif u < 0.46:
        f = (u - 0.34) / 0.12
        eye, tgt, name = lerp(follow_eye, overview_eye, f), lerp(follow_tgt, centre, f), "pull back"
    elif u < 0.92:
        f = (u - 0.46) / 0.46
        eye = list(overview_eye)
        tgt = list(centre)
        travel = (hi[axis] - lo[axis]) * f + lo[axis]
        eye[axis] = travel
        tgt[axis] = travel
        name = "truck across the other envs"
    else:
        f = (u - 0.92) / 0.08
        eye, tgt, name = lerp(overview_eye, follow_eye, f), lerp(centre, follow_tgt, f), "back to the duck"

    if name != _sw.get("phase_name"):
        _sw["phase_name"] = name
        print(f"[gui-play] SHOT {name} (t={elapsed % SWEEP_CYCLE:4.1f}s of {SWEEP_CYCLE:.0f}s cycle)",
              flush=True)
    st.set_position_world(Gf.Vec3d(*[round(v, 3) for v in eye]), rotate=False)
    st.set_target_world(Gf.Vec3d(*[round(v, 3) for v in tgt]), rotate=True)


sweep_on = sweep_setup()

policy = runner.get_inference_policy(device=unwrapped.device)
obs, _ = env.reset()
print("[gui-play] ROLLOUT_START", flush=True)


def duck_x():
    """Mean x of the ducks, or None.

    Every env dead between resets makes the mean NaN, and `mean_x=nan` on the operator's terminal during a
    demo looks like the simulation fell over rather than like a one-frame bookkeeping gap. Report it as a gap.
    """
    try:
        robot = unwrapped.scene["robot"]
        # `root_pos` read NaN on every frame while the task's own monitor printed real metres, so the
        # world-frame attribute is the one to trust here; the ordered fallback keeps it working if this build
        # names them the other way round.
        for attr in ("root_pos_w", "root_pos"):
            data = getattr(robot.data, attr, None)
            if data is None:
                continue
            value = float(data[:, 0].mean())
            if value == value:
                return value
        return None
    except Exception:  # noqa: BLE001
        return None
    return value if value == value else None


# Servicing the window is the operator's only way out. env.step() renders, but it does not run the window
# event loop, so the title-bar X did nothing and the only escape was killing the pod -- on event day that is a
# five-minute recovery in front of a queue. `app.is_running()` goes false when the window is closed or the app
# is quit, so the loop ends politely and `env.close()` runs.
try:
    kit_app = omni.kit.app.get_app()
except Exception:  # noqa: BLE001
    kit_app = None

deadline = time.time() + args.seconds
rollout_t0 = time.time()
steps = 0
while time.time() < deadline and (kit_app is None or kit_app.is_running()):
    with torch.no_grad():
        actions = policy(obs)
    obs, *_ = env.step(actions)
    steps += 1
    if kit_app is not None and steps % 2 == 0:
        kit_app.update()      # pumps window events; without it the close button is dead
    if sweep_on and steps % 2 == 0:
        try:
            sweep_to(time.time() - rollout_t0)
        except StopIteration:
            print("[gui-play] SHOT done -- camera released; drag with the mouse to pan/orbit freely", flush=True)
            sweep_on = False
        except Exception as exc:  # noqa: BLE001 -- a bad camera must never take the rollout with it
            print(f"[gui-play] SWEEP stopped ({type(exc).__name__}: {exc}) -- holding the current view",
                  flush=True)
            sweep_on = False
    if steps % 200 == 0:
        x_now = duck_x()
        where = (f"mean_x={x_now:.2f}" if x_now is not None
                 else "mean_x=-- (no live env this frame: every duck has reset or died)")
        print(f"[gui-play] ALIVE steps={steps} {where}", flush=True)

stopped = "operator closed the window" if (kit_app is not None and not kit_app.is_running()) else "time limit"
print(f"[gui-play] DONE steps={steps} ({stopped})", flush=True)
env.close()
