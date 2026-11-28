#!/usr/bin/env python3
# Copyright (c) MicroDuck Gym. SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""How many props can a 5 x 1.2 m lane hold before the lane stops being driveable?

Why this exists: a clean 200-iteration run crashed into props in ~79% of episodes with a median
lifetime of 2.5 s, and `validate()` was returning "passable" for every course in the pool. Both can be
true at once — a course can be passable for a disc robot and still require the duck to thread a hairline
for five metres, which is a skill and not something 200 iterations buys. The event has to decide how many
props go in a lane, and "3 to 5" was picked to look interesting rather than from a measurement.

So this measures it, on the host, with no GPU and no Kit: the validator's own rule for passability plus
`corridor.difficulty`, which reports the width of the *widest* A->B route. The number that matters is
`margin` — widest route minus the 0.30 m the duck needs. A margin near zero means every accepted course
is a thread.

The sampler's constants are read out of `corridor_env.py` with `ast`, not copied: that module imports
Isaac Lab and cannot be loaded here, and a hand-copied table is exactly how the validator ended up
reserving 0.70 x 0.52 m for a 0.23 m traffic cone.

    ./scripts/course-difficulty-study.py [courses_per_count]
"""

import ast
import pathlib
import random
import os
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tasks"))

from microduck_gym import corridor  # noqa: E402

SRC = pathlib.Path(__file__).resolve().parent.parent / "tasks/microduck_gym/corridor_env.py"


def literal_from_source(name):
    """Pull one module-level literal out of a file that cannot be imported here."""
    for node in ast.parse(SRC.read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise KeyError(f"{name} not found at module level in {SRC}")


PROP_SLOTS = literal_from_source("PROP_SLOTS")
SLOT_ASSET_FOOTPRINT = literal_from_source("SLOT_ASSET_FOOTPRINT")

HALF_L, HALF_W = corridor.HALF_L, corridor.HALF_W
CLEAR = corridor.DUCK_CLEARANCE
# Same env var the env reads, so this table can be produced for the sampler's actual configuration
# rather than a hand-simplified version of it. It is applied the same way: sampled lanes are validated
# at CLEAR + SLACK, while a participant's course is still judged at CLEAR.
SLACK = float(os.environ.get("CORRIDOR_POOL_SLACK", "0.10"))


def draw_course(rng, num_props):
    """Mirror of `_draw_course` in the env: same filter, same retry budget, same validator call."""
    slots = list(PROP_SLOTS)
    rng.shuffle(slots)
    placements = []
    for _ in range(12):
        placements = []
        for i in range(num_props):
            slot = slots[i % len(slots)]
            prop, _ = SLOT_ASSET_FOOTPRINT[slot]
            for _ in range(60):
                cand = {
                    "prop": prop,
                    "x": rng.uniform(-HALF_L + 0.8, HALF_L - 0.6),
                    "y": rng.uniform(-HALF_W + 0.1, HALF_W - 0.1),
                    "yaw_deg": rng.choice((0.0, 45.0, 90.0, 135.0)),
                }
                left, right = corridor.side_gaps(cand)
                if (
                    max(left, right) >= CLEAR + SLACK
                    and corridor.spans_x(cand)[0] >= corridor.POCKET_LIMIT - 1e-6
                ):
                    placements.append(cand)
                    break
        if len(placements) == num_props and corridor.validate(placements, CLEAR + SLACK)["ok"]:
            break
    return placements


def main():
    per_count = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    rng = random.Random(42)
    print(
        f"lane {corridor.LANE_LENGTH} x {corridor.LANE_WIDTH} m, duck needs {CLEAR} m,"
        f" sampler slack {SLACK} m (sampled lanes judged at {CLEAR + SLACK:.2f} m), {per_count} courses/row"
    )
    print(" props  accepted  median_bottleneck  median_margin  p10_margin  median_detour")
    for num_props in range(1, len(PROP_SLOTS) + 1):
        margins, bottles, detours, accepted = [], [], [], 0
        for _ in range(per_count):
            pl = draw_course(rng, num_props)
            if len(pl) != num_props:
                continue
            accepted += 1
            d = corridor.difficulty(pl, CLEAR)
            if not d["passable"]:
                continue
            margins.append(d["margin_m"])
            bottles.append(d["bottleneck_m"])
            detours.append(d["detour"])
        if not margins:
            print(f"  {num_props:4d}  {accepted:5d}/{per_count}   no accepted course was driveable")
            continue
        margins.sort()
        print(
            f"  {num_props:4d}  {accepted:5d}/{per_count}"
            f"        {statistics.median(bottles):.2f} m"
            f"         {statistics.median(margins):+.2f} m"
            f"      {margins[max(0, len(margins) // 10)]:+.2f} m"
            f"        {statistics.median(detours):.2f}"
        )
    print(
        "\nreading it: margin is slack on the widest route. A row with margin near 0 is a lane where"
        "\nevery legal course is a thread the policy has to drive perfectly, which is a different event"
        "\nfrom the one where a participant can drop props anywhere and the duck still gets through."
    )


if __name__ == "__main__":
    main()
