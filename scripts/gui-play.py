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

policy = runner.get_inference_policy(device=unwrapped.device)
obs, _ = env.reset()
print("[gui-play] ROLLOUT_START", flush=True)


def duck_x():
    """Mean x of the ducks, or nan if this env names its robot differently."""
    try:
        return float(unwrapped.scene["robot"].data.root_pos[:, 0].mean())
    except Exception:
        return float("nan")


deadline = time.time() + args.seconds
steps = 0
while time.time() < deadline:
    with torch.no_grad():
        actions = policy(obs)
    obs, *_ = env.step(actions)
    steps += 1
    if steps % 200 == 0:
        print(f"[gui-play] ALIVE steps={steps} mean_x={duck_x():.2f}", flush=True)

print(f"[gui-play] DONE steps={steps}", flush=True)
env.close()
