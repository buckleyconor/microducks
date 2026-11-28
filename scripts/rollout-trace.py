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
"""What is the duck actually doing? Print the trajectory and stop guessing.

Why: the first eval of the rule-based lane came back `arrived=0.0%`, `median_x=-2.17 m` (the duck
starts at -2.5, so half the episodes travelled 33 cm in a 45-second clock) and
`median_finish_or_death=45.0 s` (the clock, not a termination). TensorBoard said the terms were all
sane — `progress` last 0.83, `wall_touch` last -0.01, so neither reward nor penalty explained a duck
that does not go. Aggregate numbers cannot distinguish "frozen", "pressing a wall", "circling", "stuck
behind a prop in the launch pocket" and "walking 0.01 m/s", and those need completely different fixes.
This prints one duck's lane-local position every N steps, with the wall penalty and the collision flag
beside it, so the failure mode is visible instead of inferred.

    microk8s kubectl -n microduck-gym exec deploy/station -- bash -lc \\
      'cp /data/lab-scripts/rollout-trace.py /tmp/ && export PYTHONPATH=/data/lab-tasks \\
        CORRIDOR_FIXED=1 CORRIDOR_SEED=7 && cd /workspace/isaaclab && \\
        uv run --project /workspace/isaaclab --no-sync isaaclab -p /tmp/rollout-trace.py \\
          --task IsaacContrib-Corridor-MicroDuck --headless --num_envs 2 \\
          --checkpoint <run>/model_199.pt --steps 900'
"""

import argparse
import sys

assert "pxr" not in sys.modules, "must be first in the process"

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--steps", type=int, default=900)
parser.add_argument("--every", type=int, default=25)
parser.add_argument("--env", type=int, default=0, help="which env to narrate")
args, _ = parser.parse_known_args()

AppLauncher(args)

import isaaclab_tasks  # noqa: E402,F401
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import yaml  # noqa: E402
import pathlib  # noqa: E402

import microduck_gym.corridor_env as ce  # noqa: E402
from isaaclab_tasks.contrib.microduck_obstacle import mdp  # noqa: E402

cfg = parse_env_cfg(args.task, device="cuda", num_envs=args.num_envs)
# This is the line that was missing, and it is the same lesson gui-play.py already paid for: without
# validate_launch the cfg gets no visualizer backends, sim.is_rendering is False, and Kit's steady loop
# — which is what drives the actuators in this pipeline — never runs. The symptom here is not a blank
# window but a duck that accepts saturated velocity commands and does not move, which reads exactly
# like a collapsed policy. Print it rather than assume it: if is_rendering is False hereafter, every
# conclusion drawn in this process about collisions is suspect, because the world was not being driven.
from isaaclab.app.sim_launcher import validate_launch  # noqa: E402

validate_launch(cfg, args)
env = ManagerBasedRLEnv(cfg=cfg)
print(
    f"[trace] SIM is_rendering={env.sim.is_rendering} has_gui={env.sim.has_gui} "
    f"render_enabled={env.render_enabled}",
    flush=True,
)
unwrapped = env
n = env.num_envs
for attr, fill in (("microduck_obstacle_layout", -1), ("microduck_front_obstacle_index", 0)):
    if not hasattr(env, attr):
        setattr(env, attr, torch.full((n,), fill, device=env.device, dtype=torch.long))

run_dir = pathlib.Path(args.checkpoint).parent
train_cfg = yaml.safe_load((run_dir / "params" / "agent.yaml").read_text())
wrapped = RslRlVecEnvWrapper(env)
runner = OnPolicyRunner(wrapped, train_cfg, log_dir=None, device=env.device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=env.device)
print(f"[trace] loaded {args.checkpoint}  num_envs={n}  episode={cfg.episode_length_s}s", flush=True)

# The course is fixed by CORRIDOR_SEED, so this narrates exactly the lane the eval scored.
props = torch.zeros(n, dtype=torch.bool, device=env.device)
obs, _ = wrapped.reset()
# Print the action magnitude, not just the position. "The duck never moves" has two completely
# different causes — the policy emitting ~0, or the joints not being driven at all in this code path —
# and the fix for each is unrelated to the other. The commanded velocity printed as nan on the first
# run because the attribute lookup failed and the except swallowed the reason, which is the lesson
# about catching broadly in a diagnostic.
print("[trace] step   x_local   y_local   wall_prox   |act|  act_vx  |dof_vel| crashed reset", flush=True)
# |dof_vel| separates the two remaining explanations. Legs moving while the base stands still is a
# traction/ground problem; legs still while the command is saturated is actuation never reaching the
# joints, which would mean this corridor env has been evaluating a duck that cannot walk at all.

prev_len = env.episode_length_buf.float().clone()
for step in range(1, args.steps + 1):
    with torch.no_grad():
        actions = policy(obs)
    obs, *_ = wrapped.step(actions)
    props |= mdp.obstacle_collision(env)
    length = env.episode_length_buf.float()
    reset = bool((length < prev_len)[args.env])
    prev_len = length.clone()
    if step % args.every or step > args.steps:
        continue
    rel = unwrapped.scene["robot"].data.root_link_pos_w.torch[:, :2] - unwrapped.scene.env_origins[:, :2]
    prox = float(ce.wall_proximity(env)[args.env])
    e = args.env
    try:
        dofv = float(unwrapped.scene["robot"].data.joint_vel.torch[e].abs().mean())
    except Exception as exc:  # noqa: BLE001
        dofv = float("nan")
        if step == args.every:
            print(f"[trace] dof_vel unreadable: {type(exc).__name__}: {exc}", flush=True)
    amag = float(actions[e].abs().max())
    avx = float(actions[e][0])
    print(
        f"[trace] {step:5d}   {float(rel[e, 0]):+7.2f}   {float(rel[e, 1]):+7.2f}   "
        f"{prox:7.2f}   {amag:6.3f}  {avx:+6.3f}  {dofv:7.2f}    {'Y' if props[e] else '.'}      "
        f"{'Y' if reset else '.'}",
        flush=True,
    )
    if reset:
        print("[trace]   ^ episode closed here (collision or exit); position resets to the start line", flush=True)
        props = torch.zeros(n, dtype=torch.bool, device=env.device)
env.close()
