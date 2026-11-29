#!/usr/bin/env python3
"""Turn a scored rollout into a number a participant can compete on, and a difficulty preview they can
get while they are still laying the course out.

Two modes:

    course-score.py preview      --course-file <path> [--duck-width 0.30]
    course-score.py card         --who jane --block B3 --best-x -0.24 --arrived 7.8 ...

Why a score is needed at all: the honest headline number for this station is that the duck arrives on
roughly one episode in eight, and it cannot see the props it hits (see notes/TOF-MOUNT.md). A demo framed
as "watch your duck learn to avoid your course" would therefore fail in front of an audience. Framed as
"how badly can you make a 17-minute duck fail, on a course that is still legal", the same behaviour is
the point of the activity, and every number on the card is measured rather than narrated.

Why the preview is the validator's own output: the difficulty preview must be computed by the same code
that decides passability, or it disagrees with the green/red light and participants reasonably stop
trusting both. It imports `microduck_gym.corridor`, which is stdlib-only on purpose, so it runs in a bare
python3 inside the station without Isaac.

The score itself is deliberately simple and additive, because a facilitator has to be able to explain it
in one breath while the rollout plays:

    100 * ( 0.60*(1 - progress) + 0.25*crashed + 0.10*lane_exit + 0.05*(1 - arrived) )

progress is how far the duck's nose got, as a fraction of the lane; the three rates come from the scored
rollout. Nothing hidden, nothing tuned per event, and a course that lets the duck through gets a low
score for exactly the reason participants expect.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.environ.get("CORRIDOR_TASKS_PATH", "/data/lab-tasks"))

LANE_LEN = 5.0
START_X = -2.5
FINISH_X = 2.5

WEIGHTS = {"progress": 0.60, "crashed": 0.25, "lane_exit": 0.10, "arrived": 0.05}


def _poses_from_course(spec: dict) -> list[dict]:
    """Course JSON (version 2, slot-keyed) -> the dicts `corridor.validate` expects.

    Duplicated from the env rather than imported, because the env module pulls in Isaac and this has to
    run in a bare interpreter, and `corridor.py` is stdlib-only precisely so that it can. Slots set to
    null are parked outside the lane and are not obstacles.
    """
    if spec.get("version") != 2:
        raise SystemExit(f"course version {spec.get('version')!r}: this tool speaks version 2 only")
    out = []
    for _slot, entry in (spec.get("slots") or {}).items():
        if not entry:
            continue
        out.append({"prop": entry["prop"], "x": float(entry["x"]), "y": float(entry["y"]),
                    "yaw_deg": float(entry.get("yaw_deg", 0.0))})
    return out


def preview(course_file: str) -> int:
    # The package __init__ is deliberately import-free, so this stays a stdlib-only path and does not
    # drag in Isaac — which is the whole reason the validator lives in its own module.
    from microduck_gym import corridor

    with open(course_file) as fh:
        spec = json.load(fh)
    props = _poses_from_course(spec)
    # NB: validate() returns {"ok":..., "problems":[...]}, not a tuple. Writing `ok, reason = validate(...)`
    # unpacks the two *keys*, so ok becomes the string "ok" — truthy — and an illegal course reports
    # "passable: yes" with a straight face. Caught here on a course built to be illegal; if this had shipped
    # the preview would have green-lit launch-pocket violations that the simulator then refuses to load.
    res = corridor.validate(props)
    ok, problems = bool(res["ok"]), list(res.get("problems") or [])
    diff = corridor.difficulty(props) if ok else None

    print(f"props: {len(props)}")
    print(f"passable: {'yes' if ok else 'NO'}")
    if not ok:
        # Verbatim, because this text is the same text the simulator raises on and the same text the
        # viewport editor shows; a paraphrase here is a third opinion nobody asked for.
        for msg in problems:
            print(f"  - {msg}")
        return 1
    # `detour` is a ratio of route length to lane length, not metres — printed as a multiplier because a
    # facilitator reading "detour +0.12" off this line to a room would be describing something else.
    route = diff.get("route_m") or float("nan")
    detour = diff.get("detour") or float("nan")
    bottleneck = diff.get("bottleneck_m") or float("nan")
    margin = diff.get("margin_m") if diff.get("margin_m") is not None else float("nan")
    print(f"route: {route:.2f} m against a {LANE_LEN:.2f} m straight line (detour x{detour:.2f})")
    print(f"tightest gap on the line: {bottleneck:.2f} m   margin over duck+stride: {margin:+.2f} m")
    # A preview the participant can act on: the validator accepts anything with >= DUCK_CLEARANCE of
    # slack, but measured lane-slack numbers say threads near zero margin are where ducks die, so say so
    # instead of letting a legal course look like a good one.
    if margin <= 0.05:
        print("verdict: legal but a needle — the duck has to hit one line with no room for stride splay")
    elif margin <= 0.15:
        print("verdict: tight — good course, expect crashes")
    else:
        print("verdict: open — the duck will probably find the gap")
    return 0


def card(args) -> int:
    progress = (args.best_x - START_X) / (FINISH_X - START_X)
    progress = min(1.0, max(0.0, progress))
    crashed = args.crashed / 100.0
    lane_exit = args.lane_exit / 100.0
    arrived = args.arrived / 100.0
    parts = {
        "progress": WEIGHTS["progress"] * (1.0 - progress),
        "crashed": WEIGHTS["crashed"] * crashed,
        "lane_exit": WEIGHTS["lane_exit"] * lane_exit,
        "arrived": WEIGHTS["arrived"] * (1.0 - arrived),
    }
    score = 100.0 * sum(parts.values())
    print(f"--- course card: {args.who}" + (f"  (block {args.block})" if args.block != "-" else ""))
    print(f"duck furthest point: {args.best_x:+.2f} m  ({100 * progress:.0f}% of the lane)")
    print(f"arrived {args.arrived:.1f}%   crashed {args.crashed:.1f}%   left lane {args.lane_exit:.1f}%")
    if args.median_s is not None:
        print(f"median outcome time: {args.median_s:.1f} s")
    # Labelled as what the COURSE earns, not what the duck did. The component computed from `arrived` is
    # 0.05*(1-arrived): the participant is awarded points for the duck *not* finishing, because the number
    # ranks courses by how badly they defeat a fixed policy. Printed under its metric name it reads as the
    # duck earning credit for arriving, which is the exact opposite of the row it sits next to.
    print("score breakdown (of 100) - points are what the course earned:")
    labels = {
        "progress": ("held the duck back", WEIGHTS["progress"]),
        "crashed": ("made it crash", WEIGHTS["crashed"]),
        "lane_exit": ("made it leave the lane", WEIGHTS["lane_exit"]),
        "arrived": ("kept it from finishing", WEIGHTS["arrived"]),
    }
    for k in ("progress", "crashed", "lane_exit", "arrived"):
        print(f"   {labels[k][0]:<24} {parts[k] * 100:5.1f} / {labels[k][1] * 100:3.0f}")
    print(f"TOTAL: {score:.0f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="course-score.py")
    sub = ap.add_subparsers(dest="mode", required=True)

    p = sub.add_parser("preview", help="validator-backed difficulty preview, before any training")
    p.add_argument("--course-file", required=True)
    p.set_defaults(func=lambda a: preview(a.course_file))

    c = sub.add_parser("card", help="participant-facing score from a scored rollout")
    c.add_argument("--who", default="anonymous")
    c.add_argument("--block", default="-")
    c.add_argument("--best-x", type=float, required=True)
    c.add_argument("--arrived", type=float, required=True)
    c.add_argument("--crashed", type=float, required=True)
    c.add_argument("--lane-exit", type=float, required=True)
    c.add_argument("--median-s", type=float, default=None)
    c.set_defaults(func=card)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
