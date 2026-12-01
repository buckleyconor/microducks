#!/usr/bin/env python3
"""Measure what the ToF actually sees — in the simulator and on a duck — and fit the sim mount to the duck.

    # 1. sim: one prop at each tape distance, one row of the table per mount angle
    .venv/bin/python scripts/tof-calibrate.py sim --theta -80,-85,-90 --distances 0.8,1.2,2.0 --out /tmp/sim.json

    # 2. duck: capture frames with the upstream relay, then reduce them here
    ssh microduck@ROBOT_HOST 'python3 relay_on_duck.py' > /tmp/duck-1m.jsonl   # 5 s while it faces the cone
    ./scripts/tof-calibrate.py duck --distance 1.0 --frames /tmp/duck-1m.jsonl --out /tmp/duck.json

    # 3. fit: which sim angle reproduces the duck's frames
    ./scripts/tof-calibrate.py fit --sim /tmp/sim.json --duck /tmp/duck.json

Why this exists: the lab's whole claim is that the shipped policies behave the way they were scored, and that
claim rests on the simulated sensor matching the physical one. On 2026-12-01 the simulated *nominal* mount was
found to be self-contradictory (docstring says "20 degrees down", the composed quaternion points backwards and
up), so "the sim differs from the hardware" was never actually established — it may be that the sim's
`shipping` mount is a bug and `CORRIDOR_MOUNT=forward` is the accidental correction. This script is how that is
settled with numbers instead of argument: same prop, same tape distances, both sides reduced to 64 ranges plus
64 validity flags, which is exactly what the policy consumes (`tof_ranges_and_validity`).

`fit` answers one question: at which `CORRIDOR_MOUNT_THETA` does the simulator reproduce the duck? If the answer
is within the head's ±10 degrees of the trained nominal, the frozen checkpoints are deployable as they are and
the event needs no retraining. If it is not, retrain at the fitted angle before freezing anything.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys

TOF_MIN_M, TOF_MAX_M = 0.12, 4.0          # the duck's sensor, confirmed: 0.12-4 m range
TOF_VALID_STATUS = {5, 9}                  # VL53L5CX target status codes (same set the deploy harness uses)
PROP = "traffic_cone"                      # 0.46 m: tall enough to land across several rows at 1-2 m
START_X = -2.5                             # lane A; the duck spawns here
CORRIDOR = "IsaacContrib-Corridor-MicroDuck"


# --------------------------------------------------------------------------------------------- hardware side
def frames_from_jsonl(path: str) -> list[tuple[list[float], list[float]]]:
    """relay_on_duck.py emits one JSON object per line; keep the ToF ones as (ranges_m, valid)."""
    out = []
    stream = sys.stdin if path == "-" else open(path, "r")
    for line in stream:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("k") != "tof":
            continue
        mm, status = msg.get("mm"), msg.get("status")
        if not mm or not status or len(mm) != 64 or len(status) != 64:
            continue
        metres = [m / 1000.0 for m in mm]
        valid = [
            1.0 if (st in TOF_VALID_STATUS and TOF_MIN_M <= r <= TOF_MAX_M) else 0.0
            for r, st in zip(metres, status)
        ]
        ranges = [r if v else 0.0 for r, v in zip(metres, valid)]
        out.append((ranges, valid))
    return out


def reduce_frames(frames):
    """Median over frames, per zone, over the frames where that zone was valid."""
    if not frames:
        return [0.0] * 64, [0.0] * 64
    ranges = [0.0] * 64
    valid = [0.0] * 64
    n_valid = [0] * 64
    for r, v in frames:
        for i in range(64):
            if v[i]:
                ranges[i] += r[i]
                n_valid[i] += 1
    for i in range(64):
        if n_valid[i]:
            ranges[i] /= n_valid[i]
            valid[i] = 1.0 if n_valid[i] * 2 > len(frames) else 0.0
        if not valid[i]:
            ranges[i] = 0.0
    return [round(x, 3) for x in ranges], valid


# ------------------------------------------------------------------------------------------------- sim side
def make_course(distance: float, path: str) -> None:
    """One prop, dead ahead of the spawn point, everything else empty.

    `distance` is measured from the duck's nose at spawn, which is where the tape goes on the floor. The
    validator's launch pocket is 0.8 m, so the shortest usable distance is 0.8 -- below that the course is
    illegal and the env refuses it, correctly.
    """
    spec = {
        "version": 2,
        "slots": {
            "obstacle": {"prop": PROP, "x": START_X + distance, "y": 0.0, "yaw_deg": 0.0},
            "crate": None,
            "tall_box": None,
            "low_block": None,
            "cylinder": None,
            "thin_post": None,
        },
    }
    pathlib.Path(path).write_text(json.dumps(spec, indent=2) + "\n")


def run_sim(theta_list, distances, frames_n, out_path, device="cuda:0", preset="backlash", warmup=8,
            course_dir="/tmp/tof-calibrate"):
    import gymnasium as gym
    import torch

    from isaaclab.app import AppLauncher  # noqa: F401  (import-time only)

    # Respect an already-importable copy first: inserting /data/lab-tasks unconditionally shadowed a
    # checkout under test, and the probe then measured the bundle while reporting on the working tree.
    try:
        from microduck_gym import corridor_env
    except ModuleNotFoundError:
        sys.path.insert(0, os.environ.get("CORRIDOR_TASKS_PATH", "/data/lab-tasks"))
        from microduck_gym import corridor_env
    from microduck_gym.corridor_env import MicroDuckCorridorEnvCfg
    from isaaclab_tasks.utils.hydra import resolve_presets
    from isaaclab_tasks.contrib.microduck_obstacle.mdp.observations import tof_ranges_and_validity

    corridor_env.register()
    results: dict[str, dict] = {}
    course = os.path.join(course_dir, "calibrate.json")
    os.makedirs(course_dir, exist_ok=True)

    for theta in theta_list:
        key = "nominal" if theta is None else f"{theta:+.1f}"
        results[key] = {}
        for distance in distances:
            make_course(distance, course)
            os.environ.update(
                {
                    "CORRIDOR_COURSE_FILE": course,
                    "CORRIDOR_COURSE_MIX": "0",
                    "CORRIDOR_FIXED": "1",
                    "CORRIDOR_SEED": "7",
                    "CORRIDOR_NUM_ENVS": "1",
                    "CORRIDOR_MOUNT": "shipping" if theta is None else "calibrate",
                }
            )
            if theta is None:
                os.environ.pop("CORRIDOR_MOUNT_THETA", None)
            else:
                os.environ["CORRIDOR_MOUNT_THETA"] = f"{theta:g}"

            # `env_cfg_entry_point` is resolved by the Isaac Lab CLI, not by gym.make, so the cfg is built
            # here -- after the env vars are set, because the corridor reads all of them in __post_init__.
            # The scene holds PresetCfg objects (the duck's variant), which the CLI resolves from
            # `presets=backlash` on the command line. gym.make does not, so resolve them here or the
            # scene builder meets a raw preset and dies on its first attribute access.
            cfg = resolve_presets(MicroDuckCorridorEnvCfg(), selected=(preset,))
            cfg.scene.num_envs = 1
            cfg.sim.device = device
            env = gym.make(CORRIDOR, cfg=cfg).unwrapped
            try:
                env.reset()
            except ValueError as exc:  # the validator refusing the layout is an answer, not a crash
                print(f"  {key:>7s} d={distance:4.1f} m  [refused] {exc}".replace("\n", " ")[:180])
                env.close()
                continue
            samples, robot_x = [], []
            act_dim = int(env.action_space.shape[-1])
            zero = torch.zeros(1, act_dim, device=env.device)
            sensor = env.scene["head_tof"]
            period = float(getattr(sensor.cfg, "update_period", 1.0 / 15.0))
            # The first frame does not exist until the sensor has been stepped a few times: before that
            # `sample_age` climbs past a second and every zone reads zero, which is not "nothing in view" but
            # "nothing sampled yet". Warm up, then keep only genuinely fresh frames.
            for _ in range(warmup):
                env.step(zero)
            tries = 0
            while len(samples) < frames_n and tries < 60:
                env.step(zero)
                tries += 1
                if float(sensor.sample_age) > period * 1.5:
                    continue
                env.step(zero)
                vec = tof_ranges_and_validity(env)[0].tolist()
                samples.append((vec[:64], vec[64:]))
                robot_x.append(float(env.scene["robot"].data.root_pos_w[0][0]))
                if os.environ.get("TOF_CALIBRATE_DEBUG"):
                    obs = sensor.observation
                    nz = int(((obs > 0) & torch.isfinite(obs)).sum()) if obs is not None else -1
                    prop = env.scene["obstacle"] if "obstacle" in env.scene.keys() else None
                    px = float(prop.data.root_pos_w[0][0]) if prop is not None else float("nan")
                    print(f"    [dbg] obs_nonzero={nz} age={float(sensor.sample_age):.3f} "
                          f"robot_x={robot_x[-1]:.2f} prop_x={px:.2f} valid={int(sum(vec[64:]))}/64 "
                          f"nearest={min([r for r, v in zip(vec[:64], vec[64:]) if v], default=0.0):.2f}",
                          flush=True)
            env.close()

            ranges, valid = reduce_frames(samples)
            centre = nearest_centre(ranges, valid)
            results[key][f"{distance:g}"] = {
                "tape_distance_m": distance,
                "measured_distance_m": round(distance - (sum(robot_x) / len(robot_x) - START_X), 3),
                "ranges": ranges,
                "valid": valid,
                "nearest_centre_m": centre,
                "rows_with_return": rows_with_return(ranges, valid),
            }
            print_row(f"sim theta {key}", distance, ranges, valid)
    pathlib.Path(out_path).write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nsim table written to {out_path}")


# ----------------------------------------------------------------------------------------------- reductions
def nearest_centre(ranges, valid) -> float:
    """Nearest valid return in the centre four columns, floor rows excluded -- the harness's brake metric."""
    best = float("inf")
    for r in range(6):
        for c in range(2, 6):
            i = r * 8 + c
            if valid[i] and ranges[i] > 0:
                best = min(best, ranges[i])
    return round(best, 3) if math.isfinite(best) else 0.0


def rows_with_return(ranges, valid) -> list[int]:
    return [r for r in range(8) if any(valid[r * 8 + c] and ranges[r * 8 + c] > 0 for c in range(8))]


def print_row(label, distance, ranges, valid) -> None:
    near = nearest_centre(ranges, valid)
    rows = rows_with_return(ranges, valid)
    n_valid = int(sum(1 for v in valid if v))
    print(f"  {label:18s} d={distance:4.1f} m  nearest_centre={near:5.2f} m  valid={n_valid:2d}/64  rows={rows}")


def grid(ranges, valid) -> str:
    lines = ["      c0    c1    c2    c3    c4    c5    c6    c7"]
    for r in range(8):
        cells = []
        for c in range(8):
            i = r * 8 + c
            cells.append(f"{ranges[i]:5.2f}" if valid[i] else "  -- ")
        lines.append(f"  r{r} " + " ".join(cells))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------- fitter
def fit(sim: dict, duck: dict) -> int:
    """Pick the sim angle whose frames reproduce the duck's, per tape distance, then overall."""
    if not duck:
        print("no duck captures to fit against", file=sys.stderr)
        return 1
    print("== per distance: which sim angle reproduces the duck")
    scores: dict[str, float] = {}
    for dkey, capture in duck.items():
        dr, dv = capture["ranges"], capture["valid"]
        line = [f"  d={dkey} m  duck: nearest_centre={nearest_centre(dr, dv):5.2f} rows={rows_with_return(dr, dv)}"]
        best = None
        for theta, per_distance in sim.items():
            s = per_distance.get(dkey)
            if not s:
                continue
            resid = zone_residual(s["ranges"], s["valid"], dr, dv)
            line.append(f"      theta {theta:>7s}: residual {resid:5.2f} m  nearest_centre={s['nearest_centre_m']:5.2f} rows={s['rows_with_return']}")
            if best is None or resid < best[1]:
                best = (theta, resid)
            scores[theta] = scores.get(theta, 0.0) + resid
        if best:
            line.insert(1, f"  -> best {best[0]} (residual {best[1]:.2f} m)")
        print("\n".join(line))
    if scores:
        winner = min(scores, key=scores.get)
        print(f"\n== overall: theta {winner} reproduces the duck best (summed residual {scores[winner]:.2f} m)")
        print("   inside +/-10 deg of the trained nominal -> frozen checkpoints deployable, no retrain")
        print("   outside -> retrain at this angle before freezing; the head's trim cannot cover it")
    return 0


def zone_residual(a_ranges, a_valid, b_ranges, b_valid) -> float:
    """L1 over zones, with a validity disagreement charged as half the sensor's range.

    Being wrong about *whether* there is a return is a geometry error, not a ranging error, so it cannot be
    scored as a small difference the way two close distances can.
    """
    total = 0.0
    for i in range(64):
        av, bv = a_valid[i] > 0, b_valid[i] > 0
        if av and bv:
            total += abs(a_ranges[i] - b_ranges[i])
        elif av != bv:
            total += (TOF_MAX_M - TOF_MIN_M) / 2.0
    return total


# ------------------------------------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    p_sim = sub.add_parser("sim", help="tabulate the simulated sensor at tape distances")
    p_sim.add_argument("--theta", default="nominal", help="comma list of mount angles (deg about +Y), or 'nominal'")
    p_sim.add_argument("--fov", type=float, default=0.0, help="override the 45 deg nominal field of view")
    p_sim.add_argument("--dz", type=float, default=0.0, help="mount height offset [m]")
    p_sim.add_argument("--distances", default="0.9,1.5,2.5",
                       help="tape distances [m]; below ~0.9 the launch-pocket rule refuses the course")
    p_sim.add_argument("--frames", type=int, default=5, help="sensor frames to average per distance")
    p_sim.add_argument("--preset", default="backlash", help="duck variant preset (same one the lab trains with)")
    p_sim.add_argument("--warmup", type=int, default=8, help="steps to run before sampling (the first frame is late)")
    p_sim.add_argument("--out", default="/tmp/tof-sim.json")

    p_duck = sub.add_parser("duck", help="reduce a relay_on_duck.py capture to the same table")
    p_duck.add_argument("--distance", required=True, help="tape distance for this capture [m]")
    p_duck.add_argument("--frames", required=True, help="JSON-lines file from relay_on_duck.py, or - for stdin")
    p_duck.add_argument("--out", default="/tmp/tof-duck.json")

    p_fit = sub.add_parser("fit", help="which sim angle reproduces the duck")
    p_fit.add_argument("--sim", default="/tmp/tof-sim.json")
    p_fit.add_argument("--duck", default="/tmp/tof-duck.json")

    # AppLauncher args only matter for `sim`; adding them keeps `--headless` working there and is harmless
    # elsewhere because the other modes exit before any app starts.
    try:
        from isaaclab.app import AppLauncher

        # On both parsers: `--visualizer none` is typed after the subcommand in every example anyone will
        # copy, so refusing it there and demanding it first is a papercut with no upside.
        AppLauncher.add_app_launcher_args(ap)
        AppLauncher.add_app_launcher_args(p_sim)
    except Exception:  # noqa: BLE001 -- duck/fit modes run outside the sim environment on purpose
        AppLauncher = None
    args = ap.parse_args()

    if args.mode == "duck":
        frames = frames_from_jsonl(args.frames)
        ranges, valid = reduce_frames(frames)
        if not frames:
            print("no ToF frames in the capture -- did relay_on_duck.py see /run/tofd/tof.sock?", file=sys.stderr)
            return 1
        print(f"== duck capture: {len(frames)} frames at tape distance {args.distance} m")
        print(grid(ranges, valid))
        print_row("duck", float(args.distance), ranges, valid)
        pathlib.Path(args.out).write_text(
            json.dumps({f"{float(args.distance):g}": {
                "ranges": ranges, "valid": valid,
                "nearest_centre_m": nearest_centre(ranges, valid),
                "rows_with_return": rows_with_return(ranges, valid),
                "frames": len(frames),
            }}, indent=2) + "\n"
        )
        print(f"written to {args.out}")
        return 0

    if args.mode == "fit":
        sim = json.loads(pathlib.Path(args.sim).read_text())
        duck = json.loads(pathlib.Path(args.duck).read_text())
        return fit(sim, duck)

    # sim mode: needs the app
    thetas = [None if t.strip() == "nominal" else float(t) for t in args.theta.split(",") if t.strip()]
    if args.fov > 0:
        os.environ["CORRIDOR_MOUNT_FOV_DEG"] = f"{args.fov:g}"
    if args.dz != 0:
        os.environ["CORRIDOR_MOUNT_DZ"] = f"{args.dz:g}"
    distances = [float(d) for d in args.distances.split(",") if d.strip()]

    print("== booting the simulator", flush=True)
    app = AppLauncher(args).app
    print("== app up, building the corridor", flush=True)
    try:
        run_sim(thetas, distances, args.frames, args.out,
                device=getattr(args, "device", "cuda:0") or "cuda:0", preset=args.preset, warmup=args.warmup)
    except Exception:  # noqa: BLE001 -- a calibration tool must print why it failed, not exit quietly
        import traceback

        traceback.print_exc()
        return 1
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
