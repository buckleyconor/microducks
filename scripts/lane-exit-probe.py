#!/usr/bin/env python3
"""Where does the duck actually go, and do the walls exist to it?

`Episode_Termination/field_boundary` (which is this task's `lane_exit`) was terminating 59% of
episodes while `Episode_Reward/wall_contact` sat at exactly 0.0000 across every run. Those two facts
together are the whole story or they are a measurement bug, and the difference decides whether the
lane has any lateral containment at all:

  * if the walls collide, |y| cannot pass 0.6 minus the duck's half-width, so lane_exit at |y| > 0.85
    should be unreachable and the 59% must be the |x| > 2.75 branch (duck walks past B and out);
  * if the walls do NOT collide, the duck strolls out of the lane, `wall_contact` is dead (so the
    penalty term that was supposed to keep it centred never fires), and no amount of reward tuning
    will produce arrivals.

So this prints, per env: which branch fired, the y at the moment it fired, whether the wall contact
sensor ever saw a single newton, and what the sensor's resolved filter paths actually are.

Run inside the station (headless, no Kit):

    microk8s kubectl -n microduck-gym exec -i deploy/station -- env \\
      PYTHONPATH=/data/lab-tasks CORRIDOR_FIXED=1 CORRIDOR_SEED=7 \\
      bash -lc 'cd /workspace/isaaclab && \\
        uv run --project /workspace/isaaclab --no-sync isaaclab -p /data/lab-scripts/lane-exit-probe.py \\
          --task IsaacContrib-Corridor-MicroDuck --headless --num_envs 4 --seconds 20'
"""

if __name__ == "__main__":
    import argparse

    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--num_envs", type=int, default=4)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--video", default=None)
    p.add_argument("--video_length", type=int, default=200)
    p.add_argument("--video_interval", type=int, default=100000)
    p.add_argument("--mp4", default="")
    args, _ = p.parse_known_args()

    import isaaclab.sim as sim_utils
    from isaaclab.envs import ManagerBasedRLEnv, manager_term_cfg, mdp
    from isaaclab.tasks import train_arbitrary_envs
    from isaaclab.utils import configclass
    import isaaclab.envs.mdp as mdp_module

    @configclass
    class ProbeCfg(ManagerBasedRLEnvCfg):
        @configclass
        class PlayCfg:
            load_run: str = ""
            experiment_name: str = ""
            max_iterations: int = 0
            load_checkpoint: str = ""

        play: PlayCfg = PlayCfg()

    cfg, args = train_arbitrary_envs(ProbeCfg())
    args.headless = True if args.video is None else args.headless
    args.mp4 = args.mp4 or (args.video or "").replace(".mp4", "")
    args.enable_cameras = args.video is not None or args.mp4
    args.experience = "/workspace/isaaclab/isaaclab/source/isaaclab/isaaclab/app/isaaclab.python.kit"
    args.kit_args = "--/log/level=error --/log/fileLogLevel=warning --/renderer/multiGpu/maxGpuCount=1"
    args.distributed = False
    args.task = args.task or "IsaacContrib-Corridor-MicroDuck"
    args.num_envs = args.num_envs
    args.seed = 7
    for attr, value in (
        ("disable_contact_processor", False),
        ("render_frame_is_ui", False),
        ("hide_ui", True),
        ("create_new_stage", False),
        ("override_app_experience", False),
        ("enable_hydra", False),
    ):
        if not hasattr(args, attr):
            setattr(args, attr, value)

    app = AppLauncher(args).app
    import isaaclab

    import microduck_gym.corridor_env as ce

    cfg = ce.parse_env_cfg(ce.MicroDuckCorridorEnvCfg(), args)
    env_cfg: ManagerBasedRLEnvCfg = cfg.env
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.observations.policy.enable_corruption = False
    # no policy: the probe must not depend on any checkpoint. The duck will mostly fall over, which
    # is fine -- the question is whether the walls stop it, and that is testable even while it tips.
    env = ManagerBasedRLEnv(cfg=env_cfg)

    import torch  # after AppLauncher, like everything else that touches the sim
    from pxr import Sdf  # noqa: E402  (after Kit)

    print(f"[probe] num_envs={env.num_envs} dt={env.step_dt}s episode={env_cfg.episode_length_s}s")

    # ---- 1. do the wall prims exist, and where are they?
    stage = sim_utils.get_current_stage()
    import omni.usd

    for path in ("/World/envs/env_0/wall_left", "/World/envs/env_0/wall_right"):
        prim = stage.GetPrimAtPath(Sdf.Path(path))
        if not prim.IsValid():
            print(f"[probe] WALL MISSING: {path}")
            continue
        schema = prim.GetAppliedSchemas()
        has_col = any(s.startswith("PhysxColl") or s.startswith("PhysxCollider") for s in schema)
        print(
            f"[probe] {path}: valid=True collision_schemas={[s for s in schema if 'Physx' in s]} "
            f"visibility={prim.GetVisibility()} type={prim.GetTypeName()}"
        )

    # ---- 2. did the contact sensor resolve its filter to anything at all?
    sensor = env.scene.sensors.get("wall_contacts")
    if sensor is None:
        print("[probe] no wall_contacts sensor on the scene")
    else:
        found = []
        for attr in ("body_prim_paths", "found_prim_paths", "_filter_prim_paths", "filter_paths"):
            v = getattr(sensor.data, attr, None) or getattr(sensor, attr, None)
            if v:
                found.append((attr, len(v), list(v)[:2]))
        print(f"[probe] sensor attributes with paths: {found or 'NONE FOUND'}")

    # ---- 3. drive it and watch
    max_abs_y = env.scene["robot"].data.root_link_pos_w.torch[:, 1].sub(env.scene.env_origins[:, 1]).abs().clone()
    max_x = max_abs_y.clone() * 0.0 - 99.0
    ever_wall_contact = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    ever_prop_contact = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    exited_y = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    exited_x = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    ever_near_wall = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    for i in range(int(args.seconds / env.step_dt)):
        env.step(torch.zeros(env.num_envs, 3, device=env.device))  # straight ahead, no policy
        rel = env.scene["robot"].data.root_link_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
        ay = rel[:, 1].abs()
        ax = rel[:, 0]
        max_abs_y = torch.maximum(max_abs_y, ay)
        max_x = torch.maximum(max_x, ax)
        exited_y |= ay > 0.6 + 0.25
        exited_x |= (ax.abs() > 2.5 + 0.25)
        ever_near_wall |= ay > 0.5
        if sensor is not None:
            f = sensor.data.net_normal_forces_w_history.torch.norm(dim=-1).amax(dim=(0, 2))
            ever_wall_contact |= f > 1.0
        ever_prop_contact |= mdp.obstacle_collision(env)

    print(f"[probe] after {i + 1} steps ({(i + 1) * env.step_dt:.1f}s), per env:")
    hdr = "  env  max_x   max|y|  |y|>0.5  exit_y  exit_x  wall_newtons  prop_hit"
    print(hdr)
    for i in range(env.num_envs):
        print(
            f"  {i:3d}  {max_x[i]:6.2f}  {max_abs_y[i]:6.2f}   "
            f"{'yes' if ever_near_wall[i] else 'no ':3}    "
            f"{'YES' if exited_y[i] else 'no ':3}   {'YES' if exited_x[i] else 'no ':3}   "
            f"{'YES' if ever_wall_contact[i] else 'no ':3}        {'YES' if ever_prop_contact[i] else 'no'}"
        )
    print(
        "[probe] reading it: exit_x=YES with wall_newtons=no is a duck that walked off the end (fine)."
        " exit_y=YES with wall_newtons=no means the side wall is not stopping the duck — the lane has"
        " no lateral containment and wall_contact is a dead term."
    )
    app.update()
    env.close()
