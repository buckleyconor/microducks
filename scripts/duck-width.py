"""How wide is the duck, really? Measure the collision geometry, not the shell.

`corridor.DUCK_CLEARANCE` (0.30 m) and every "move it toward the wall" message quote it, and it is
currently 0.14 m of *visual* body plus a guess. This walks the collision prims of the shipped
asset in its default pose and reports the extents, so the number can be a measurement.
"""
import sys
from pxr import Usd, UsdGeom, Gf

path = sys.argv[1]
stage = Usd.Stage.Open(path)
assert stage, f"could not open {path}"
cache = UsdGeom.XformCache(Usd.TimeCode.Default())
GEOM = {"Mesh", "Cube", "Sphere", "Capsule", "Cylinder"}


def local_points(prim):
    t = prim.GetTypeName()
    if t == "Mesh":
        return list(UsdGeom.Mesh(prim).GetPointsAttr().Get() or [])
    if t == "Cube":
        s = (UsdGeom.Cube(prim).GetSizeAttr().Get() or 1.0) / 2.0
        return [Gf.Vec3d(x * s, y * s, z * s) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    if t == "Sphere":
        r = UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 0.0
        return [Gf.Vec3d(x * r, y * r, z * r) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    if t in ("Capsule", "Cylinder"):
        r = ((UsdGeom.Capsule(prim).GetRadiusAttr().Get() if t == "Capsule"
              else UsdGeom.Cylinder(prim).GetRadiusAttr().Get()) or 0.0)
        h = ((UsdGeom.Capsule(prim).GetHeightAttr().Get() if t == "Capsule"
              else UsdGeom.Cylinder(prim).GetHeightAttr().Get()) or 0.0) / 2.0
        axis = ((UsdGeom.Capsule(prim).GetAxisAttr().Get() if t == "Capsule"
                 else UsdGeom.Cylinder(prim).GetAxisAttr().Get()) or "Z")
        out = []
        for c in (-1, 1):
            for b in (-1, 1):
                for d in (-1, 1):
                    if axis == "X":
                        out.append(Gf.Vec3d(c * h, b * r, d * r))
                    elif axis == "Y":
                        out.append(Gf.Vec3d(b * r, c * h, d * r))
                    else:
                        out.append(Gf.Vec3d(b * r, d * r, c * h))
        return out
    return []


def extents(pred):
    lo = [1e9] * 3
    hi = [-1e9] * 3
    n = 0
    widest = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if not prim.IsValid() or prim.GetTypeName() not in GEOM:
            continue
        if not pred(str(prim.GetPath())):
            continue
        pts = local_points(prim)
        if not pts:
            continue
        m = cache.GetLocalToWorldTransform(prim)
        p_lo = [1e9] * 3
        p_hi = [-1e9] * 3
        for p in pts:
            w = m.TransformAffine(Gf.Vec3d(p[0], p[1], p[2]))
            for i in range(3):
                p_lo[i] = min(p_lo[i], w[i])
                p_hi[i] = max(p_hi[i], w[i])
        n += 1
        for i in range(3):
            lo[i] = min(lo[i], p_lo[i])
            hi[i] = max(hi[i], p_hi[i])
        widest.append((p_hi[1] - p_lo[1], str(prim.GetPath())))
    widest.sort(reverse=True)
    return n, lo, hi, widest[:5]


SAMPLE = []


def note(prim):
    if len(SAMPLE) < 12:
        SAMPLE.append(f"{prim.GetTypeName():9s} {prim.GetPath()}")


for prim in Usd.PrimRange(stage.GetPseudoRoot()):
    if prim.IsValid() and prim.GetTypeName() in GEOM:
        note(prim)
print("first geometry prims in the asset:")
for line in SAMPLE:
    print("   ", line)

for label, pred in (("collision-named prims", lambda p: "collision" in p.lower()),
                    ("hull/hullconvex prims", lambda p: "hull" in p.lower() or "approx" in p.lower()),
                    ("all geometry", lambda p: True)):
    n, lo, hi, widest = extents(pred)
    if not n:
        print(f"{label}: none found")
        continue
    size = [hi[i] - lo[i] for i in range(3)]
    print(f"{label}: {n} prims, extent X {size[0]:.3f}  Y {size[1]:.3f}  Z {size[2]:.3f} m")
    print(f"   Y range {lo[1]:+.3f} .. {hi[1]:+.3f}   X range {lo[0]:+.3f} .. {hi[0]:+.3f}")
    for w, p in widest:
        print(f"   widest Y {w:.3f} m  {p}")
