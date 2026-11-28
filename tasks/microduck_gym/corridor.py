"""The corridor: geometry, prop footprints, and the one rule that decides a course.

Pure stdlib on purpose. The web designer and the simulator both need this exact answer -- "can the
duck get from A to B given these placements?" -- and two implementations of a rule is how you get a
designer that approves courses the simulator then refuses to train on. Import it from Python, or
`python3 -m microduck_gym.corridor selftest`.

Geometry (world frame, duck starts on +X and runs the lane):

    +Y  +------------------------------------------+  <- wall
        |  A(-2.5, 0)                    B(+2.5, 0) |
    0   |   start                          finish   |     X is the running direction
        |                                           |
    -Y  +------------------------------------------+  <- wall

Lane is 5.0 m long, 1.2 m wide, hard walls on both sides. Walls are obstacles too: the duck has to
stay inside without touching them, which is what makes a 1.2 m lane a real task instead of a
hallway.
"""

from __future__ import annotations

import json
import math
import sys
from collections import deque

# --- lane -------------------------------------------------------------------
LANE_LENGTH = 5.0                  # m, along X
LANE_WIDTH = 1.2                   # m, along Y; user-settled width
HALF_L = LANE_LENGTH / 2.0
HALF_W = LANE_WIDTH / 2.0
WALL_THICKNESS = 0.05              # m, visual + collider thickness
WALL_HEIGHT = 0.30                 # m, tall enough that the duck cannot hop out, short enough to see over
START = (-HALF_L, 0.0)             # A
FINISH = (HALF_L, 0.0)             # B
LAUNCH_POCKET = 0.8                # m from the start line that must be free of props
POCKET_LIMIT = START[0] + LAUNCH_POCKET
"""No prop may intrude forward of this x. The duck starts at about x=-2.2 with a walker policy that
cannot back up or pivot in place, so a course the flood fill calls passable is still a wall if the
first prop sits within a stride of its nose -- measured, not guessed: with props allowed from
x=-1.7 the lane policy spent its episodes at median_x -0.4 m and never arrived."""

# --- the duck ---------------------------------------------------------------
# Measured with scripts/duck-width.py against microduck_allcollisions_backlash.usd: the eight
# collision primitives (seven spheres + one mesh) span X 0.128 x Y 0.111 x Z 0.246 m in the default
# pose, and the duck spawns unscaled, so those are metres as simulated. The visual shell is 0.14 m
# wide, i.e. wider than what can actually be touched -- which is why the body width below keeps the
# conservative 0.14 rather than the collision 0.111. What is NOT measured is leg splay: this is a
# static pose, and a duck mid-stride may be wider than a duck standing. So 0.30 remains
# "collision envelope plus room for stride and control wobble", now with the envelope part known.
# (The earlier note here claimed the collision geometry answered no bbox query. It does; the API
# names just differ between the two pxr builds in this image -- GetTypeName, TransformAffine -- and
# both failures looked like missing geometry.)
DUCK_WIDTH = 0.14              # m, visual shell; collision envelope measures 0.111 m
DUCK_CLEARANCE = 0.30              # m, narrowest gap the duck may be asked to thread

# --- placement grid used by the validator -----------------------------------
GRID = 0.02                        # m, cell size; 250 x 60 cells for this lane

# Footprints measured from the staged assets with a USD bbox cache (see notes/spec T+275). The two
# SimReady boxes and the can are the participant's kit; the cone is upstream's own obstacle prop.
PROPS = {
    "cardboard_box": {"x": 0.70, "y": 0.52, "z": 0.51,
                      "usd": "assets/simready/box_cardboard_a01/simready_usd/sm_box_cardboard_a01_01.usd"},
    "bedside_table": {"x": 0.46, "y": 0.58, "z": 0.89,
                      "usd": "assets/simready/table_bedside_b01/simready_usd/sm_table_bedside_b01_01.usd"},
    "trash_can":     {"x": 0.40, "y": 0.30, "z": 0.50,
                      "usd": "assets/simready/trashCan_office_black_a03/simready_usd/sm_trashCan_office_black_a03_01.usd"},
    "traffic_cone":  {"x": 0.34, "y": 0.33, "z": 0.46,
                      "usd": "/data/lab/asset-mirror/Isaac/Environments/Simple_Warehouse/Props/S_TrafficCone.usd"},
}


def corners(p):
    """Corners of a rotated rectangular footprint, in metres."""
    hx = PROPS[p["prop"]]["x"] / 2.0
    hy = PROPS[p["prop"]]["y"] / 2.0
    a = math.radians(p.get("yaw_deg", 0.0))
    ca, sa = math.cos(a), math.sin(a)
    out = []
    for sx in (-hx, hx):
        for sy in (-hy, hy):
            out.append((p["x"] + sx * ca - sy * sa, p["y"] + sx * sa + sy * ca))
    return out


def spans_x(p):
    c = corners(p)
    return min(x for x, _ in c), max(x for x, _ in c)


def side_gaps(p):
    """Clearance the placement leaves on each side of the lane, in metres.

    Negative means the prop pokes through the wall. The duck only needs ONE side, not both, which
    is what makes a staggered layout a slalom instead of a wall.
    """
    c = corners(p)
    ymin = min(y for _, y in c)
    ymax = max(y for _, y in c)
    return (ymin + HALF_W, HALF_W - ymax)          # (toward -Y wall, toward +Y wall)


def _raster(placements, inflate=0.0):
    """Occupancy grid of the lane with every prop inflated by `inflate` metres."""
    ny, nx = round(LANE_WIDTH / GRID), round(LANE_LENGTH / GRID)
    grid = [bytearray(nx) for _ in range(ny)]
    for p in placements:
        hx = PROPS[p["prop"]]["x"] / 2.0 + inflate
        hy = PROPS[p["prop"]]["y"] / 2.0 + inflate
        a = math.radians(p.get("yaw_deg", 0.0))
        ca, sa = abs(math.cos(a)), abs(math.sin(a))
        ex = hx * ca + hy * sa          # AABB of the rotated rect; conservative by up to sqrt(2)
        ey = hx * sa + hy * ca
        x0 = max(0, int((p["x"] - ex + HALF_L) / GRID))
        x1 = min(nx - 1, int((p["x"] + ex + HALF_L) / GRID))
        y0 = max(0, int((p["y"] - ey + HALF_W) / GRID))
        y1 = min(ny - 1, int((p["y"] + ey + HALF_W) / GRID))
        for gy in range(y0, y1 + 1):
            row = grid[gy]
            for gx in range(x0, x1 + 1):
                row[gx] = 1
    return grid, ny, nx


def path_exists(placements, clearance=DUCK_CLEARANCE):
    """Is there a continuous A->B route for a duck that needs `clearance` of room?

    Inflate every obstacle by half the clearance and flood the lane. That is the standard disc-robot
    reduction, and it is stricter than a per-row gap check: it catches the case where every row is
    individually passable but the duck cannot weave between them.

    The walls get the same treatment as the props. Forgetting that is not hypothetical -- the first
    version only inflated the props, and "box dead centre in a 1.2 m lane" validated as passable with
    0.25 m to spare on each side, because the duck's centre was allowed to sit 0.25 m from a wall it
    would have been touching.
    """
    grid, ny, nx = _raster(placements, inflate=clearance / 2.0)
    band = HALF_W - clearance / 2.0        # the duck's centre line may not approach a wall
    for gy in range(ny):
        if abs((gy + 0.5) * GRID - HALF_W) > band:
            grid[gy] = bytearray(b"\x01" * nx)
    start_col = 0
    finish_col = nx - 1
    if grid[ny // 2][start_col] or grid[ny // 2][finish_col]:
        return False
    seen = [bytearray(nx) for _ in range(ny)]
    q = deque()
    for gy in range(ny):
        if not grid[gy][start_col]:
            seen[gy][start_col] = 1
            q.append((gy, start_col))
    while q:
        gy, gx = q.popleft()
        if gx == finish_col:
            return True
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny2, nx2 = gy + dy, gx + dx
            if 0 <= ny2 < ny and 0 <= nx2 < nx and not seen[ny2][nx2] and not grid[ny2][nx2]:
                seen[ny2][nx2] = 1
                q.append((ny2, nx2))
    return False


def validate(placements, clearance=DUCK_CLEARANCE):
    """Yes/no plus a human reason. The designer shows `problems` verbatim; the simulator refuses
    the course on the same call, so nobody can train on a course that cannot be run."""
    problems = []
    for i, p in enumerate(placements):
        name = p.get("prop", f"#{i}")
        if p["prop"] not in PROPS:
            problems.append(f"{name}: not in the prop set")
            continue
        gx, gy = side_gaps(p)
        if gx < 0 or gy < 0:
            problems.append(f"{name} at ({p['x']:+.2f}, {p['y']:+.2f}) pokes through the lane wall")
        x0, _ = spans_x(p)
        if x0 < POCKET_LIMIT - 1e-6:
            problems.append(
                f"{name} at ({p['x']:+.2f}, {p['y']:+.2f}) sits in the launch pocket: the duck needs "
                f"{LAUNCH_POCKET:.2f} m clear in front of the start line, so its near edge must be at "
                f"x >= {POCKET_LIMIT:+.2f} (it is at {x0:+.2f}). Move it down the lane.")
    if not path_exists(placements, clearance):
        # Name the narrowest row so the message is actionable rather than "unreachable".
        rows = {}
        for p in placements:
            if p["prop"] not in PROPS:
                continue
            x0, x1 = spans_x(p)
            key = round((x0 + x1) / 2 / PROPS[p["prop"]]["x"])
            rows.setdefault(key, []).append(p)
        worst = None
        for _, group in rows.items():
            left = min((side_gaps(q)[0] for q in group), default=HALF_W)
            right = min((side_gaps(q)[1] for q in group), default=HALF_W)
            best = max(min(left, HALF_W), min(right, HALF_W))
            if worst is None or best < worst[0]:
                worst = (best, group)
        if worst:
            best, group = worst
            names = ", ".join(q["prop"] for q in group)
            problems.append(
                f"{names} leave {max(best, 0.0):.2f} m at the tightest point; the duck needs "
                f"{clearance:.2f} m. Slide something toward a wall or move it along the lane.")
        else:
            problems.append("no route from start to finish")
    return {"ok": not problems, "problems": problems}


def to_json():
    """The contract the web designer consumes: lane, clearance, and footprints."""
    return json.dumps({
        "lane": {"length": LANE_LENGTH, "width": LANE_WIDTH,
                 "wall_thickness": WALL_THICKNESS, "wall_height": WALL_HEIGHT},
        "start": list(START), "finish": list(FINISH),
        "duck": {"width": DUCK_WIDTH, "clearance": DUCK_CLEARANCE},
        "props": {k: v for k, v in PROPS.items()},
    }, indent=2)


def selftest():
    ok = True

    def check(label, placements, expect_pass):
        nonlocal ok
        got = validate(placements)
        good = got["ok"] == expect_pass
        ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {label} -> ok={got['ok']} (want {expect_pass})")
        for m in got["problems"]:
            print(f"         {m}")

    box, table, can, cone = "cardboard_box", "bedside_table", "trash_can", "traffic_cone"
    check("empty lane is passable", [], True)
    check("cone dead centre", [{"prop": cone, "x": 0.0, "y": 0.0}], True)
    check("box dead centre, long side across the lane",
          [{"prop": box, "x": 0.0, "y": 0.0, "yaw_deg": 90}], False)
    check("box same size, shoved against the -Y wall",
          [{"prop": box, "x": 0.0, "y": -0.6 + 0.35, "yaw_deg": 90}], True)
    check("table and can stacked across the middle of the lane",
          [{"prop": table, "x": 0.0, "y": +0.25}, {"prop": can, "x": 0.0, "y": -0.25}], False)
    check("same two, staggered along the lane so the duck can weave",
          [{"prop": table, "x": -0.6, "y": +0.25}, {"prop": can, "x": +0.6, "y": -0.25}], True)
    check("prop clipping the wall", [{"prop": box, "x": 0.0, "y": 0.55}], False)
    check("prop inside the launch pocket",
          [{"prop": box, "x": -1.5, "y": 0.0}], False)
    check("same prop, just clear of the pocket",
          [{"prop": box, "x": -1.3, "y": 0.0}], True)

    # Speed, because the designer calls this on every drag and the simulator calls it on every
    # reset. A rule this answers in 200 ms would feel wrong to a participant even if it were right.
    import time
    busy = [{"prop": box, "x": -1.2, "y": 0.18}, {"prop": table, "x": 0.0, "y": -0.2},
            {"prop": can, "x": 0.9, "y": 0.12}, {"prop": cone, "x": 1.8, "y": -0.1}]
    t0 = time.perf_counter()
    for _ in range(200):
        validate(busy)
    ms = (time.perf_counter() - t0) / 200 * 1000
    print(f"  [info] validate() on a 4-prop course: {ms:.2f} ms "
          f"({0.2 / max(ms, 1e-9) * 1000:.0f} calls/s on one core)")
    print("== selftest", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(selftest())
    print(to_json())
