#!/usr/bin/env python3
# Copyright (c) MicroDuck Gym. SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Author a course in the Isaac Sim viewport and save it as the JSON the run reads.

The participant flow this exists for: open it, drag the props with the translate gizmo, pick a
different prop for a slot from the dropdown, press Validate, press Save. `corridor.validate` --
the same function the simulator calls when it loads the file -- decides pass/fail here, so a
course that shows green in the editor cannot fail at run time, and one it refuses says why in
the same words in both places (D11).

Two things worth knowing before you touch this file.

**Import order.** Nothing that pulls in `pxr` may run before `AppLauncher`, or the venv's USD
26.8 lands in the process first and Kit's own 25.11 libraries fail to load. That is why this
script duplicates the Kit-first preamble from gui-play.py instead of importing the env at the
top, and why `isaaclab play` cannot show a GUI on this image at all.

**Why every prop exists in every slot here.** MJWarp bakes geometry when the scene is built, so
a live mesh swap is not a thing. The run gets around that by authoring the scene from the course
file before physics exists (`_apply_course_meshes`). An editor cannot do that -- the choice
happens after the window is open -- so the editor stage spawns all four props in all six slots
(24 prims), parks the ones it is not showing, and swaps by parking one and un-parking another.
The cost is 24 kinematic prims in a session that never trains, which is nothing; the reason the
run does not do the same is that its navigation observations carry one clearance value per
configured obstacle, so growing that set changes the observation width and no trained
checkpoint loads any more.
"""

import argparse
import json
import os
import pathlib
import sys
import time

assert "pxr" not in sys.modules, "gui-course.py must be first in the process; something imported pxr"

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--open", default="", help="course JSON to load instead of the flat template")
parser.add_argument("--save-to", default="/data/lab/courses/untitled.json", help="where Save writes")
parser.add_argument("--autotest", action="store_true", help="drive the panel's own buttons and exit")
parser.add_argument("--minutes", type=float, default=30.0, help="hard cap, so a forgotten session is not a leak")
args, _ = parser.parse_known_args()

AppLauncher(args)
print("[editor] KIT_UP", flush=True)

import isaaclab_tasks  # noqa: E402,F401
# Authoring-only deviation, and it has to be set before the task package imports: the editor's lane wall is
# 0.18 m because 0.30 m is taller than the duck (0.246 m measured envelope) and hid the course behind itself.
# Walls are `head_tof` ray targets, so this is an observation change and belongs where no policy runs -- see
# corridor.WALL_HEIGHT for why training and scoring stay at 0.30.
os.environ.setdefault("CORRIDOR_WALL_H", "0.18")

import omni.kit.app  # noqa: E402
import copy  # noqa: E402
import omni.ui as ui  # noqa: E402,F401  (importing it initialises the UI system the menu host needs)
from isaaclab.app.sim_launcher import validate_launch  # noqa: E402
from isaaclab.assets import RigidObjectCfg  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from pxr import Gf, Usd, UsdGeom  # noqa: E402

from microduck_gym import corridor  # noqa: E402
from microduck_gym.corridor_env import (  # noqa: E402
    PARK_X,
    PROP_SLOTS,
    SLOT_ASSET_FOOTPRINT,
    MicroDuckCorridorEnvCfg,
)

PROPS = list(corridor.PROPS)
def walk_prims(prim):
    """Every prim under `prim`, depth first, without `Prim.Traverse`.

    `Prim.Traverse` is not in Kit's pxr build (neither is `TraverseAllPrims`), and the first version of the
    sub-part drag fix called it inside a `try/except`, so it yielded nothing and the fix did nothing at all --
    which is how a participant ended up reporting "the drawers came apart" twice while the autotest said
    `subpart_drag=UNTESTED`. `GetChildren` is present and recursion is not a compromise here: these subtrees
    are a few dozen prims deep at most.
    """
    try:
        kids = list(prim.GetChildren())
    except Exception:  # noqa: BLE001
        kids = []
    for kid in kids:
        yield kid
        yield from walk_prims(kid)


def park_y(prop: str) -> float:
    """Where a parked variant goes: out of the lane, and out of each other's way.

    Putting every parked prop on y=0 (the old behaviour) stacked four variants of a slot on one point beside
    the lane. With no simulation in the editor that is not a contact problem, it is a legibility problem --
    but invisibility is the real fix for that (see CourseEditor._visible); this is the belt, because a hidden prop
    coincident with another prop is a trap for whoever un-hides it later.
    """
    i = PROPS.index(prop) if prop in PROPS else 0
    return -(1.8 + 0.8 * i)


# A legal starting layout, so "open editor" is never an empty stage -- and note that it fills three of the
# six slots. It used to fill all six, and the autotest's Validate step refused it: `traffic_cone at (-1.55,
# -0.30) sits in the launch pocket`, i.e. every participant was inheriting a lane the station's own rule
# rejects, and the first thing they would have seen from the Validate button was a refusal for something they
# did not do. Six props also simply do not fit: an exhaustive search over placements in a 1.2 m lane at
# 0.30 m clearance finds legal four-prop layouts and none at six. This one is a mild alternating weave --
# margin +0.11 m, tightest gap 0.41 m, detour x1.14 -- so participants start somewhere passable and tighten
# it themselves.
TEMPLATE = {
    "low_block": ("traffic_cone",    -1.10,  0.18),
    "obstacle":  ("trash_can",       -0.15, -0.18),
    "crate":     ("cardboard_box",    0.85,  0.18),
    "tall_box":  None,
    "cylinder":  None,
    "thin_post": None,
}


# Each slot's own asset spawns under a prim name that is *not* always the slot name -- the `obstacle` slot's
# cone lives at `{ENV_REGEX_NS}/Obstacle`, capital O, because that is what the upstream scene entry says.
# Deriving it from the cfg rather than assuming slot == leaf is what makes the footprint prop readable: with
# the assumption in place the panel pointed at `/World/envs/env_0/obstacle`, found nothing, moved nothing, and
# the readback reported the pose the prop already had. The autotest caught it as a 0.7 m "readback error" on
# exactly that slot.
PRIM_LEAF = {}


def variant_name(slot: str, prop: str) -> str:
    """Scene entry that shows `prop` in `slot`; the slot's own name when it already spawns that prop."""
    return PRIM_LEAF.get(slot, slot) if prop == SLOT_ASSET_FOOTPRINT[slot][0] else f"{slot}__{prop}"


def apply_editor_mods(cfg):
    """Turn the registered corridor cfg into an authoring stage: one env, every prop variant present.

    This mutates the cfg that `parse_env_cfg` returned instead of subclassing the cfg class, and that choice
    is the whole story of why this panel never opened. `MicroDuckCorridorEnvCfg` is not self-sufficient: the
    task registration injects the articulation and several observation terms into it, so a direct subclass
    carries isaaclab's MISSING sentinel (`_Preset`) in `scene.robot` and in `observations.joint_pos`, and env
    construction dies with `_Preset object has no attribute 'prim_path'` or `Configuration for the term
    'joint_pos' is not of type ObservationTermCfg`. Both read like a broken task registration; both are the
    opposite. The cfg was built *outside* the registration path, and the only supported way to get a complete
    corridor cfg is the one `isaaclab play` and gui-play.py already use.
    """
    cfg.scene.num_envs = 1
    for slot in PROP_SLOTS:
        PRIM_LEAF[slot] = getattr(cfg.scene, slot).prim_path.rstrip("/").split("/")[-1]
    # The 24 variants, spawned from the scene entries that already know how to spawn each prop.
    template = {prop: getattr(cfg.scene, entry) for prop, entry in {
        "cardboard_box": "crate", "trash_can": "low_block",
        "bedside_table": "cylinder", "traffic_cone": "obstacle",
    }.items()}
    for slot in PROP_SLOTS:
        base = getattr(cfg.scene, slot)
        for prop, src in template.items():
            if prop == SLOT_ASSET_FOOTPRINT[slot][0]:
                continue
            spawn = copy.deepcopy(src.spawn)
            # The spawn carries its own prim_path, and it is the one that actually creates the prim. Rewriting
            # only the RigidObjectCfg's prim_path leaves every variant instantiating at the *source* asset's
            # path, so `obstacle__trash_can` never appears in the stage: `_prim()` returns nothing, the editor
            # silently moves nothing, and the readback reports the pose the prop already had -- which is how a
            # 5-slot editor can appear to swap props while writing a course that never changes.
            if getattr(spawn, "prim_path", None):
                spawn.prim_path = f"{{ENV_REGEX_NS}}/{slot}__{prop}"
            variant = base.replace(
                prim_path=f"{{ENV_REGEX_NS}}/{slot}__{prop}",
                spawn=spawn,
                init_state=RigidObjectCfg.InitialStateCfg(pos=(PARK_X, 0.0, 0.0)),
            )
            setattr(cfg.scene, f"{slot}__{prop}", variant)
    # The duck stays on its start line. This block used to teleport it to (0, 3) "out of the view" by writing
    # `scene.robot.init_state.pos`, which is the line that raised the _Preset AttributeError above. It stays
    # because the launch pocket and the lane-edge rule are both defined relative to where the duck actually
    # starts, so a facilitator should be pointing at that duck, not at an empty start line."""
    return cfg



CAMERA_BACK_Y = 1.4
"""m, how far behind the lane centre the camera sits. With CAMERA_Z this is a ~77 degree look-down: near
enough to a plan view that laying a 2D course out is easy, tilted enough that `SetLookAt` has a stable up
vector and the props still cast something you can judge floor contact by."""

CAMERA_Z = 6.2
"""m, overhead camera height. The lane is 5.0 x 1.2 m; at this height a ~60-70 degree horizontal field of view
frames the whole lane with room for the parked gutter, and the duck is still ~50 px tall on a 720p display.
Anything lower clips the ends of the lane, which is the complaint this exists to answer."""


class CourseEditor:
    """Read the prims the participant moved, ask `corridor.validate`, write the JSON."""

    def __init__(self, env):
        self.env = env
        self.stage = omni.usd.get_context().get_stage()
        self.active = {slot: (TEMPLATE[slot][0] if TEMPLATE[slot] else None) for slot in PROP_SLOTS}
        # Empty slots still carry a pose, which is where the prop lands when a participant cycles one in.
        self.pose = {slot: (*(TEMPLATE[slot][1:3] if TEMPLATE[slot] else (0.6, 0.0)), 0.0)
                     for slot in PROP_SLOTS}
        self.selected = {slot: slot for slot in PROP_SLOTS}
        self.status = "drag props with the translate gizmo, then Validate"
        self._dialogs = []      # PopupDialog.__del__ destroys a dialog; a shown one must stay referenced
        self.camera_path = None
        self.camera_tries = 0
        self.gizmo_target = None
        self.snap = {}          # slot -> {"root": path, "parts": {path: (x, y, z)}}; see _absorb_subpart_drags
        self.env = env
        for slot in PROP_SLOTS:
            self._show(slot, self.active[slot])
        self._hide_unused()
        for slot in PROP_SLOTS:
            self._snapshot(slot)
        self._build_menu()
        self._overhead_view()   # first attempt; see maybe_overhead for why it may need another
        self.save_path = args.save_to

    # -- scene ---------------------------------------------------------------
    def _prim(self, name: str):
        return self.stage.GetPrimAtPath(f"/World/envs/env_0/{name}")

    def _put(self, name: str, x: float, y: float, yaw_deg: float):
        prim = self._prim(name)
        if not prim:
            return
        xf = UsdGeom.Xformable(prim)
        # `GetOps()` does not exist on Xformable in this USD build (25.11 in Kit); the ordered-ops accessor
        # does. Same family of surprise as `Prim.GetVisibility` and `TraverseAllPrims` being absent -- this
        # is the pxr that Kit ships, not the one the venv resolves, so API guesses have to be checked here.
        ops = xf.GetOrderedXformOps()
        if not ops:
            xf.AddTranslateOp()
            xf.AddRotateXYZOp()
            ops = xf.GetOrderedXformOps()
        # z = 0, the height the simulator uses. The sim's reset writes lane x/y and leaves z alone
        # (`root_state[:, 2]` untouched, so a prop rests at its own centred base), and the prop spawner centres
        # each asset's bounds on that base. The 0.02 that used to be here was two centimetres of editor-only
        # float, and a participant noticed it as "some of the obstacles don't look like they are making contact
        # with the floor" -- right, and worse than cosmetic in one respect: an authoring view that disagrees
        # with the run is the placement bug all over again, just small enough to argue about.
        # The autotest now measures every placed prop's world extent and names any whose base is off the floor.
        ops[0].Set(Gf.Vec3d(x, y, 0.0))
        if len(ops) > 1:
            # Yaw is best-effort but expected to work: setting `ops[1]` blindly raised a UsdStage
            # SetValueImpl exception on every prim (the second op is not necessarily a rotate op, and the
            # value type has to match), so the attempt goes through _set_yaw and a failure is reported rather
            # than fatal -- position is what the passability verdict depends on.
            how = self._set_yaw(name, xf, yaw_deg)
            if how is None:
                print(f"[editor] yaw write refused on {name} (position only; the prop stays "
                      f"unrotated)", flush=True)
            elif not getattr(self, "_yaw_how_shown", False):
                print(f"[editor] yaw written via {how}", flush=True)
                self._yaw_how_shown = True

    def _set_yaw(self, name: str, xf, yaw_deg: float):
        """Rotate a prop, by whatever op this asset actually exposes, and report which path worked.

        The first attempt here set `ops[1]` blindly and raised a UsdStage SetValueImpl exception on every
        prop in the scene: the second ordered op is not necessarily a rotate op, and the value type has to
        match the op's base type. So try the rotate-named op that exists with each plausible value type, and
        only then add an op of our own.
        """
        for op in xf.GetOrderedXformOps():
            if "rotate" not in op.GetOpName().lower():
                continue
            for value in (Gf.Vec3f(0.0, 0.0, yaw_deg), Gf.Vec3d(0.0, 0.0, yaw_deg), float(yaw_deg)):
                try:
                    op.Set(value)
                    return f"existing op {op.GetOpName()} <- {type(value).__name__}"
                except Exception:  # noqa: BLE001
                    continue
        for factory, value, label in ((xf.AddRotateZOp, float(yaw_deg), "AddRotateZOp+float"),
                                      (xf.AddRotateXYZOp, Gf.Vec3f(0.0, 0.0, yaw_deg), "AddRotateXYZOp+Vec3f")):
            try:
                factory().Set(value)
                return label
            except Exception:  # noqa: BLE001
                continue
        return None

    def _hide_unused(self):
        """Put every variant that is not in play out of sight, wherever the spawner left it.

        `_show` hides the prop it swaps *out*, which is not the same as hiding the ones never swapped in: the
        three unused variants per slot arrive from the spawn config already parked at PARK_X and never pass
        through `_show`, so the first version of the invisibility fix left twenty-one prims in the shot and the
        autotest said so (`still_visible=21`). The sweep is the fix; `_show`'s hide is just maintenance.
        """
        hidden = 0
        for slot in PROP_SLOTS:
            for prop in PROPS:
                name = variant_name(slot, prop)
                if name == self.selected[slot]:
                    continue
                self._put(name, PARK_X, park_y(prop), 0.0)
                self._visible(name, False)
                hidden += 1
        print(f"[editor] hid {hidden} unused prop variants outside the lane "
              f"({len(PROP_SLOTS) * len(PROPS)} variants across {len(PROP_SLOTS)} slots)", flush=True)

    def _visible(self, name: str, flag: bool):
        """Hide parked variants instead of merely relocating them.

        Asked for by a participant, in these words: *there are objects outside the course also, which is a
        little confusing.* They were right -- four variants per slot, twenty-four prims, sitting beside the
        lane like furniture someone forgot to delete. They cannot be deleted: the task's observation width
        depends on how many obstacle assets exist, and growing it breaks checkpoint loading (`RuntimeError:
        Error(s) in loading state_dict for MLPModel`). So the ones not in play go out of sight, and the
        viewport becomes an honest picture of the course.
        """
        prim = self._prim(name)
        if not prim:
            return
        try:
            img = UsdGeom.Imageable(prim)
            (img.MakeVisible() if flag else img.MakeInvisible())
        except Exception as exc:  # noqa: BLE001
            print(f"[editor] cannot set visibility on {name} ({type(exc).__name__}: {exc})", flush=True)

    def _floor_gap(self, prim):
        """z of an asset's lowest geometry, in metres. 0.0 means it is resting on the floor.

        Three accessors, tried in order, because Kit's pxr has two of them and the venv's has the third:
        Every bounds API refused: `Prim.GetWorldExtent` is absent, `Imageable.ComputeWorldBound` raised a pxr
        ErrorException, and `BBoxCache(time, paths)` raised TypeError. So it is composed by hand from the
        meshes, which is also the more honest question -- an extent hint is authored metadata that can claim
        "floor" while the geometry floats, and the complaint was about what the eye sees.
        """
        time = Usd.TimeCode.Default()
        worst = None
        meshes = 0
        for node in [prim] + list(walk_prims(prim)):
            attr = node.GetAttribute("points")
            if not attr or not attr.IsValid():
                continue
            pts = attr.Get()
            if not pts:
                continue
            try:
                # `ComputeLocalToWorldTransform` is the accessor Kit's own ViewportCameraState uses, so it is
                # present; the bound APIs above are not.
                m = UsdGeom.Xformable(node).ComputeLocalToWorldTransform(time)
            except Exception:  # noqa: BLE001
                continue
            meshes += 1
            try:
                for pt in pts:
                    # `Gf.Vec3d` has no GetZ(); index it. (`Vt.Vec3fArray` points index the same way.)
                    z = m.Transform(Gf.Vec3d(pt[0], pt[1], pt[2]))[2]
                    worst = z if worst is None else min(worst, z)
            except Exception as exc:  # noqa: BLE001
                return f"unmeasurable({type(exc).__name__})"
        if worst is None:
            return f"no-mesh-geometry({meshes})"
        return round(float(worst), 4)

    def _select(self, name: str) -> bool:
        """Give the viewport's translate gizmo the asset root, not whatever was last clicked.

        Also asked for by a participant: *the office drawers unit came apart when I moved it, the wheels
        separated from it.* Nothing came apart -- clicking in the viewport selects a sub-mesh, and the gizmo
        moved the cabinet body away from its wheels. The prim the validator measures is the asset root, so the
        editor selects the root on every placement and the drag the participant already knows how to do moves
        the whole prop. When selection is unavailable, the message has to carry the workaround too, because
        "the prop fell apart again" is otherwise exactly what gets reported.
        """
        path = f"/World/envs/env_0/{name}"
        try:
            sel = omni.usd.get_context().get_selection()
        except Exception as exc:  # noqa: BLE001
            print(f"[editor] no selection service ({type(exc).__name__}: {exc}); click the prop itself "
                  f"before dragging", flush=True)
            return False
        for attempt in (lambda: sel.select_prim_path(path),
                        lambda: sel.set_selected_prim_paths([path], True)):
            try:
                attempt()
                self.gizmo_target = path
                return True
            except Exception:  # noqa: BLE001
                continue
        print(f"[editor] could not select {path} for the gizmo; click the prop itself before dragging",
              flush=True)
        return False

    def _overhead_view(self) -> bool:
        """Look straight down the lane, whole course in frame.

        The Kit default camera is a perspective view low at one end of the lane, described by that same
        participant exactly right: *the default view is perspective and zoomed in a bit too close to be able
        to see the course; I found the top-down view easier to move items around in.* A course is a 2D layout
        problem -- the validator is literally a 2D raster -- so the view that matches the question is the one
        looking down its axis. A camera looks down its own -Z with +Y up, so an identity rotation is already
        top-down with the lane running left to right; only height and clip range need writing.

        Written as USD ops on the camera prim rather than through a viewport helper because the helper's
        module and method names have churned across Kit versions and the ops have not.
        """
        # The first version of this wrote `xformOp:translate` on `/OmniverseKit_Persp`, logged success, and
        # changed nothing on screen -- the viewport owns its camera state and pushes *it* to USD, so a raw
        # attribute write is overwritten on the next frame. `ViewportCameraState` goes through
        # `omni.kit.commands` (TransformPrimCommand), which is the channel the viewport is listening on. The
        # raw-op path is kept as a fallback, but it is no longer the primary because "the write did not raise"
        # is not evidence that the view changed.
        try:
            from omni.kit.viewport.utility import frame_viewport_prims, get_active_viewport  # noqa: E402
            from omni.kit.viewport.utility.camera_state import ViewportCameraState  # noqa: E402
            vp = get_active_viewport()
            state = ViewportCameraState(viewport=vp)
            # A slight tilt rather than a pure plan view: straight down makes the up vector degenerate for
            # SetLookAt and flattens the shadows that tell you a prop is on the floor at all.
            state.set_position_world(Gf.Vec3d(0.0, -CAMERA_BACK_Y, CAMERA_Z), rotate=False)
            state.set_target_world(Gf.Vec3d(0.0, 0.0, 0.0), rotate=True)
            walls = [f"/World/envs/env_0/{n}" for n in ("wall_left", "wall_right")
                     if self.stage.GetPrimAtPath(f"/World/envs/env_0/{n}").IsValid()]
            framed = frame_viewport_prims(viewport_api=vp, prims=walls) if walls else False
            # properties, not methods. Calling them raised inside the try block, which dropped the whole
            # camera-state path back to the raw-op fallback -- and the fallback is the one that does not change
            # the rendered view, so a TypeError here looks like "the API is unavailable".
            pos = tuple(round(float(v), 2) for v in state.position_world)
            tgt = tuple(round(float(v), 2) for v in state.target_world)
            self.camera_path = str(getattr(vp, "camera_path", "active viewport camera"))
            self.camera_report = {"position": pos, "target": tgt, "framed_walls": framed}
            print(f"[editor] overhead view on {self.camera_path}: pos={pos} target={tgt} "
                  f"framed_lane={framed}", flush=True)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"[editor] camera-state API unavailable ({type(exc).__name__}: {exc}); "
                  f"falling back to writing the camera prim directly", flush=True)

        path = None
        try:
            import omni.kit.viewport.utility as vpu  # noqa: E402
            vpt = vpu.get_active_viewport()
            cam = getattr(vpt, "camera_path", None) or getattr(vpt, "camera_prim", None)
            if hasattr(cam, "GetPath"):
                cam = str(cam.GetPath())
            path = cam
        except Exception as exc:  # noqa: BLE001
            print(f"[editor] no active viewport handle ({type(exc).__name__}: {exc})", flush=True)
        if not path:
            for guess in ("/OmniverseKit_Persp", "/World/MainCamera"):
                if self.stage.GetPrimAtPath(guess).IsValid():
                    path = guess
                    break
        if not path:
            print("[editor] no camera prim found; the view stays wherever Kit left it", flush=True)
            return False

        prim = self.stage.GetPrimAtPath(path)
        xf = UsdGeom.Xformable(prim)
        ops = xf.GetOrderedXformOps()
        names = [op.GetOpName().lower() for op in ops]
        tz = next((ops[i] for i, n in enumerate(names) if "translate" in n), None)
        if tz is None:
            tz = xf.AddTranslateOp()
        try:
            tz.Set(Gf.Vec3d(0.0, 0.0, CAMERA_Z))
        except Exception as exc:  # noqa: BLE001
            print(f"[editor] camera translate refused ({type(exc).__name__}: {exc})", flush=True)
            return False
        rot = next((ops[i] for i, n in enumerate(names) if "rotate" in n), None)
        for value in (Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3d(0.0, 0.0, 0.0)):
            if rot is None:
                break
            try:
                rot.Set(value)
                break
            except Exception:  # noqa: BLE001
                continue
        try:
            UsdGeom.Camera(prim).CreateClippingRangeAttr(Gf.Vec2f(0.01, 2000.0))
        except Exception as exc:  # noqa: BLE001
            print(f"[editor] clip range untouched ({type(exc).__name__}: {exc})", flush=True)
        self.camera_path = path
        self.camera_report = {"position": None, "target": None, "framed_walls": False,
                              "how": "raw ops (viewport may ignore this)"}
        print(f"[editor] overhead view on {path} at z={CAMERA_Z} m (raw ops -- unverified against the "
              f"rendered view)", flush=True)
        return True

    def _show(self, slot: str, prop: str):
        """Park the variant this slot was showing, un-park the one it should show, keeping the pose."""
        x, y, yaw = self.pose[slot]
        previous = self.active.get(slot) or prop
        if previous:
            parked = variant_name(slot, previous)
            self._put(parked, PARK_X, park_y(previous), 0.0)
            self._visible(parked, False)
        self.active[slot] = prop
        if prop is None:
            # Nothing in this slot. The prims are never deleted -- the observation width of the task depends
            # on how many obstacle assets exist, and growing it breaks checkpoint loading -- so an empty slot
            # is a prop parked outside the lane, the same trick the training sampler uses.
            self.selected[slot] = None
            return
        self.selected[slot] = variant_name(slot, prop)
        self._visible(self.selected[slot], True)
        self._put(self.selected[slot], x, y, yaw)
        self._select(self.selected[slot])
        self._snapshot(slot)   # a swap invalidates the old variant's part paths; record the new ones now

    # -- sub-part drags ------------------------------------------------------
    def _slot_paths(self, slot: str):
        """(root path, [descendant paths with a translate op]) for the prop currently in this slot."""
        name = self.selected[slot]
        if not name:
            return None, []
        root = self._prim(name)
        if not root:
            return None, []
        root_path = str(root.GetPath())
        parts = []
        try:
            for desc in walk_prims(root):
                if "translate" in " ".join(op.GetOpName().lower()
                                           for op in UsdGeom.Xformable(desc).GetOrderedXformOps()):
                    parts.append(str(desc.GetPath()))
        except Exception:  # noqa: BLE001
            pass
        return root_path, parts

    def _snapshot(self, slot: str):
        """Record every translate in the slot's subtree, so a later sub-part drag can be undone by part."""
        root_path, parts = self._slot_paths(slot)
        if root_path is None:
            self.snap.pop(slot, None)
            return
        values = {}
        for path in parts:
            prim = self.stage.GetPrimAtPath(path)
            if not prim:
                continue
            for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                if "translate" in op.GetOpName().lower():
                    v = op.Get()
                    if v is not None:
                        values[path] = (float(v[0]), float(v[1]), float(v[2]))
        self.snap[slot] = {"root": root_path, "parts": values}

    def _absorb_subpart_drags(self, slot: str):
        """Turn a drag on a drawer, a leg or a wheel into a drag of the whole prop.

        Selecting the asset root after a menu placement only helps while nobody clicks the viewport -- and of
        course they click the viewport, which selects the sub-mesh under the cursor, and then W moves a
        bedside table's body away from its wheels. That produced the same report twice from the same
        participant ("it separated from its wheels"), so the fix cannot be "select the right thing first"; it
        has to be that whatever they dragged, the prop moves as one. The delta that part moved goes onto the
        root, the part is put back where it belongs, and the participant gets told what happened.

        This is also why the editor must never trust a single prim's transform as "the prop's position": the
        asset is a subtree, and the subtree is what the validator's point represents.
        """
        # Re-snapshot whenever the recorded root is not the prop in this slot now. A snapshot belongs to a
        # variant, and `_show` swaps variants, so after any swap the recorded paths point at the prop that
        # *used to* be here -- and the comparison silently finds nothing to absorb. That is why the first
        # passing-looking version of this still let a sub-part drag separate a prop: the autotest caught it as
        # `root_moved_by=(0.0, 0.0)` against an asked-for (+0.13, +0.07).
        root_now, _parts = self._slot_paths(slot)
        snap = self.snap.get(slot)
        if not snap or snap.get("root") != root_now:
            self._snapshot(slot)
            snap = self.snap.get(slot)
        if not snap:
            return 0.0, 0.0
        dx = dy = 0.0
        restored = 0
        for path, prev in snap["parts"].items():
            if path == snap["root"]:
                continue
            prim = self.stage.GetPrimAtPath(path)
            if not prim:
                continue
            for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                if "translate" not in op.GetOpName().lower():
                    continue
                v = op.Get()
                if v is None:
                    continue
                cur = (float(v[0]), float(v[1]), float(v[2]))
                if (round(cur[0], 5), round(cur[1], 5)) == (round(prev[0], 5), round(prev[1], 5)):
                    continue
                dx += cur[0] - prev[0]
                dy += cur[1] - prev[1]
                try:
                    op.Set(Gf.Vec3d(*prev))
                    restored += 1
                except Exception:  # noqa: BLE001
                    pass
        if restored:
            print(f"[editor] {restored} sub-part(s) of {slot} were dragged; moved the whole prop instead "
                  f"(dx={dx:+.2f}, dy={dy:+.2f} m)", flush=True)
        return dx, dy

    def _read_moved(self):
        """Pick up whatever the gizmo moved, in lane coordinates. Returns the slots that actually moved."""
        changed = []
        for slot in PROP_SLOTS:
            if not self.selected[slot]:
                continue
            prim = self._prim(self.selected[slot])
            if not prim:
                continue
            # `ComputeLocalTransformation` is not in this USD build (the suggestion it raises is
            # `GetLocalTransformation`). Reading the translate op directly is both available and a better
            # match for what the gizmo writes -- the gizmo moves `xformOp:translate`, and that is the number
            # the participant aimed. The matrix path is kept as a fallback for assets whose transform is a
            # bare matrix op, because those have no translate op to read.
            xf = UsdGeom.Xformable(prim)
            xy = None
            for op in xf.GetOrderedXformOps():
                if "translate" in op.GetOpName().lower():
                    v = op.Get()
                    if v is not None:
                        xy = (float(v[0]), float(v[1]))
            if xy is None:
                try:
                    m = xf.GetLocalTransformation(Gf.Matrix4d())
                    xy = (float(m[0][3]), float(m[1][3]))
                except Exception:  # noqa: BLE001
                    print(f"[editor] cannot read back {self.selected[slot]}; keeping its last known pose",
                          flush=True)
                    continue
            # A drag that landed on a sub-mesh did not move the root at all; fold its delta in and put the
            # part back, so the whole prop follows the cursor whichever prim the click happened to hit.
            sdx, sdy = self._absorb_subpart_drags(slot)
            xy = (xy[0] + sdx, xy[1] + sdy)
            if sdx or sdy:
                self._put(self.selected[slot], xy[0], xy[1], self.pose[slot][2])
            if (round(xy[0], 4), round(xy[1], 4)) != (round(self.pose[slot][0], 4),
                                                      round(self.pose[slot][1], 4)):
                changed.append(slot)
            self.pose[slot] = (xy[0], xy[1], self.pose[slot][2])
            self._snapshot(slot)
        return changed

    # -- floor check ---------------------------------------------------------
    def floor_errors(self):
        """How far each placed prop's base sits off the floor, in metres.

        Asked for by a participant ("some of the obstacles don't look like they are making contact with the
        floor") and cheap to answer exactly, so it gets measured instead of argued: the world extent's minimum
        z is where the asset's lowest geometry actually is, and 0.0 is the floor. A nonzero answer names the
        asset whose authored centring disagrees with the spawner's, which is the only version of this that is
        fixable rather than cosmetic.
        """
        out = {}
        for slot in PROP_SLOTS:
            name = self.selected[slot]
            prim = self._prim(name) if name else None
            if not prim:
                continue
            out[slot] = self._floor_gap(prim)
        return out

    # -- validate / save -----------------------------------------------------
    def placements(self):
        out = []
        for slot in PROP_SLOTS:
            if not self.active[slot]:
                continue
            x, y, yaw = self.pose[slot]
            out.append({"prop": self.active[slot], "x": x, "y": y, "yaw_deg": yaw})
        return out

    def validate(self):
        verdict = corridor.validate(self.placements(), corridor.DUCK_CLEARANCE)
        self.status = "PASSABLE" if verdict["ok"] else " || ".join(verdict["problems"])
        print(f"[editor] validate: {self.status}", flush=True)
        self._refresh()
        # Returned, not just printed: `save()` gates on `verdict["ok"]`, and the version of this that only
        # set self.status made Save throw `TypeError: 'NoneType' object is not subscriptable` -- which is to
        # say the participant presses Save at the end of their 12 minutes and the panel dies. Found by
        # reading, because nothing had ever pressed that button.
        return verdict
        return verdict

    def save(self):
        verdict = self.validate()
        if not verdict["ok"]:
            print("[editor] save refused: course is not passable", flush=True)
            return False
        slots = {}
        for slot in PROP_SLOTS:
            if not self.active[slot]:
                # JSON null, the same shape `--open` reads and the training sampler writes. Writing
                # {"prop": null, ...} here round-tripped as a prop *named* None and crashed the validator
                # inside its raster, two steps after Save said it had succeeded.
                slots[slot] = None
                continue
            x, y, yaw = self.pose[slot]
            slots[slot] = {"prop": self.active[slot], "x": round(x, 3), "y": round(y, 3),
                           "yaw_deg": round(yaw, 1)}
        path = pathlib.Path(self.save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"version": 2, "slots": slots}, indent=1))
        self.status = f"saved {path}"
        print(f"[editor] saved {path}", flush=True)
        self._refresh()
        return True

    # -- ui ------------------------------------------------------------------
    def _build_menu(self):
        """Verbs in the main window's menu bar, verdicts in dialogs, placement left to the viewport gizmo.

        This replaced a floating omni.ui panel, which cannot be painted in this image. A `ui.Window` created
        by a script gets a window-manager frame whose client area is never composited -- measured with
        `build_fn` (a keyword `Window.__init__` accepts and then ignores), with `parent=`, with
        `Stack.add_child`, and with a non-disabled `dockPreference` -- while Isaac Sim's own menus, tool strip
        and content browser, which are omni.ui content, render normally right next to it. Four probes and a
        human observer to establish that the surface has to be one Kit owns: notes/STATE.md, and
        scripts/uiprobe{2,8,10,11}.py.

        Nothing real is lost. Placement was always dragging a prop with the translate gizmo, which is Kit's
        own UI and is measured correct down to the prim name (`Obstacle`, capital O). What the panel existed
        for was verbs and a verdict, and a dialog shows the whole validator sentence instead of one clipped
        label. The genuine loss is at-a-glance state -- which prop is in which slot -- so the summary and
        validate dialogs print the course, and the parked prims mean the viewport itself is the truth.
        """
        import omni.kit.window.popup_dialog as popup  # noqa: E402  (post-Kit)
        from omni.kit.menu.utils import MenuItemDescription, add_menu_items  # noqa: E402

        self._popup = popup

        slot_menus = []
        for slot in PROP_SLOTS:
            items = [MenuItemDescription(name=prop,
                                         onclick_fn=lambda _s=slot, _p=prop: self._set_prop(_s, _p))
                     for prop in PROPS]
            items.append(MenuItemDescription(name="empty",
                                            onclick_fn=lambda _s=slot: self._set_prop(_s, None)))
            slot_menus.append(MenuItemDescription(name=slot, sub_menu=items))

        verbs = [
            MenuItemDescription(name="Validate course", onclick_fn=self.validate_and_report),
            MenuItemDescription(name="Course summary", onclick_fn=self.summary),
            MenuItemDescription(name="Save course", onclick_fn=self.save_and_report),
            MenuItemDescription(name="View: overhead, whole lane", onclick_fn=self._overhead_view),
            MenuItemDescription(name="Re-select last prop for the gizmo", onclick_fn=self.reselect),
            MenuItemDescription(name="the duck always starts at A; it is not a prop and cannot be moved",
                                enabled=False),
            MenuItemDescription(name=f"saves to {args.save_to}", enabled=False),
        ]
        menu = [MenuItemDescription(name="MicroDuck Gym",
                                    sub_menu=slot_menus + [MenuItemDescription(name="")] + verbs)]
        try:
            add_menu_items(menu, "MicroDuck Gym", 3)
        except Exception as exc:  # noqa: BLE001
            # Without the menu there is no way to commit a course, so fail loudly instead of opening a
            # viewport that looks like a working editor.
            raise RuntimeError(f"menu bar host failed ({type(exc).__name__}: {exc})") from exc
        self.menu_installed = True
        print("[editor] menu 'MicroDuck Gym' added to the main window", flush=True)

    # -- dialogs -------------------------------------------------------------
    def _dialog(self, text: str, title: str = "MicroDuck Gym"):
        """A dialog that appears and can be dismissed.

        Two things the class name does not tell you: `MessageDialog` does not show itself, and its `__del__`
        destroys it, so a dialog that is not kept referenced dies while the participant is still reading it.
        And `width` is the first positional argument -- passing ("title", "text") sets the width to a string,
        the constructor dies before `_widget` exists, and the shell left on screen has a dead OK button.
        """
        def on_ok(dialog):
            try:
                dialog.destroy()
            except Exception:  # noqa: BLE001
                pass
            self._dialogs = [d for d in self._dialogs if d is not dialog]

        print(f"[editor] dialog [{title}]: {text[:140]}".replace("\n", " | "), flush=True)
        try:
            box = self._popup.MessageDialog(width=640, message=text, title=title, ok_handler=on_ok)
            box.show()
            self._dialogs.append(box)
        except Exception as exc:  # noqa: BLE001
            print(f"[editor] dialog failed ({type(exc).__name__}: {exc}); message above", flush=True)

    def course_summary(self) -> str:
        pl = self.placements()
        if not pl:
            return "empty course -- no props placed"
        return "\n".join(f"{i + 1}. {p['prop']} at ({p['x']:+.2f}, {p['y']:+.2f})"
                         for i, p in enumerate(pl))

    def summary(self):
        self._dialog(self.course_summary(), "Course summary")

    def maybe_overhead(self):
        """Keep trying the overhead camera until the viewport has a prim to point.

        At construction time the viewport can still be settling and the camera prim may not exist yet, and the
        view a participant lands in is the whole first impression of the editor -- the complaint this answers
        was "too close to see the course". Bounded, because a camera that never shows up should not cost
        frames for the rest of the session.
        """
        if self.camera_path or self.camera_tries >= 30:
            return
        self.camera_tries += 1
        self._overhead_view()

    def reselect(self):
        """Re-attach the gizmo to a prop root, for when a click in the viewport grabbed a sub-mesh."""
        slot = next((s for s in PROP_SLOTS if self.selected[s]), None)
        if slot is None:
            self._dialog("No prop is placed yet. Pick one from the slot menus first.", "Re-select prop")
            return
        ok = self._select(self.selected[slot])
        self._dialog(("The gizmo is on " + self.gizmo_target + ".\n"
                      "Press W and drag; the whole prop moves together.")
                     if ok else "Could not select the prop root. Click the prop in the viewport, then drag.",
                     "Re-select prop")

    def validate_and_report(self):
        """The verb participants actually press. Reads the gizmo first, so a drag they just made counts."""
        moved = self._read_moved()
        verdict = self.validate()
        if verdict["ok"]:
            d = corridor.difficulty(self.placements(), corridor.DUCK_CLEARANCE)
            hint = "" if moved else ("\n\nnothing moved since the last check -- if you dragged a drawer "
                                     "or a leg you grabbed a sub-part, not the prop. Use "
                                     "Re-select last prop for the gizmo, then drag again.")
            self._dialog("PASSABLE\n\n" + self.course_summary()
                         + f"\n\ntightest gap {d['bottleneck_m']:.2f} m, margin over duck+stride "
                           f"{d['margin_m']:+.2f} m, route length x{d['detour']:.2f}" + hint, "Validate")
        else:
            self._dialog("\n".join(verdict["problems"]), "Validate -- refused")
        return verdict

    def save_and_report(self):
        if self.save():
            self._dialog(f"Saved to {self.save_path}\n\n{self.course_summary()}", "Save")
        else:
            self._dialog(f"Save refused.\n\n{self.status}", "Save -- refused")

    # -- slot state ----------------------------------------------------------
    def _set_prop(self, slot: str, prop):
        """Put a named prop, or nothing, in a slot -- keeping the position it was left at."""
        self._read_moved()
        self._show(slot, prop)
        self._refresh()
        print(f"[editor] slot {slot} -> {prop or 'empty'}", flush=True)

    def _cycle(self, slot):
        """Next prop in the validated set for this slot; the last stop on the cycle is an empty slot."""
        order = PROPS + [None]
        self._set_prop(slot, order[(order.index(self.active[slot]) + 1) % len(order)])

    def _refresh(self):
        """No panel to repaint any more; the status string is what the dialogs quote."""
        print(f"[editor] status: {self.status}", flush=True)



# Built through the registration path, then modified -- see apply_editor_mods.
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402  (post-Kit: this imports pxr)

cfg = parse_env_cfg("IsaacContrib-Corridor-MicroDuck", device="cuda", num_envs=1)
apply_editor_mods(cfg)
print(f"[editor] cfg built from the registered task: robot={type(cfg.scene.robot).__name__}", flush=True)

validate_launch(cfg, args)
env = ManagerBasedRLEnv(cfg)
print(f"[editor] STAGE_READY props per slot={len(PROPS)} slots={len(PROP_SLOTS)} "
      f"wall_h={corridor.WALL_HEIGHT} (authoring height; training and scoring run "
      f"{0.30} unless CORRIDOR_WALL_H says otherwise)", flush=True)

# Reset once, so the editor opens on the frame the simulator opens on. Without this the duck sits at the env
# origin, which for a lane centred on the origin means *the middle of the course*, and the first thing a
# participant sees is a duck in the middle of someone else's lane with no start line to argue about -- their
# words were "start position of the duck should always be on one end of the course; right now it's in the
# middle and I don't seem to be able to drag and drop it". Correct on both counts: it is in the middle, and it
# should not be dragged. The start is a rule, not a prop: A is where the duck is put, and the launch pocket is
# the space in front of it. Reset runs the task's own placement, so this is the same x the run will start from
# rather than a number the editor invented.
try:
    env.reset()
    _root = env.scene["robot"].data.root_pos_w[0].tolist()
    print(f"[editor] duck placed by env.reset() at ({_root[0]:+.2f}, {_root[1]:+.2f}) "
          f"-- A is ({corridor.START[0]:+.2f}, {corridor.START[1]:+.2f}), "
          f"pocket limit x={corridor.POCKET_LIMIT:+.2f}", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"[editor] env.reset() failed ({type(exc).__name__}: {exc}); the duck will be sitting at the env "
          f"origin, i.e. mid-lane, and the start line is not visible to participants", flush=True)

editor = CourseEditor(env)
app = omni.kit.app.get_app()


def autotest():
    """Press every button the participant will press, and check what came back.

    The editor has three parts that can only fail together — the transform readback that turns a gizmo drag
    into lane coordinates, the validator that judges them, and the writer that saves them — and each one's
    failure looks like the others. So: move two props through the same `_put` the gizmo drives, read them
    back the way the button does, and compare against what was asked for. A nonzero error means env origins
    or authored asset offsets are leaking into the readback, which is the exact defect that dislocated every
    corridor run before 2026-11-29 by 1.4 m, this time caught in the editor instead of in a scored rollout.
    """
    targets = {"obstacle": (-0.85, 0.32), "crate": (0.30, -0.16)}
    for _ in range(60):
        app.update()
    # `_prim` above ran before the app had pumped a single frame, which is before Kit has composited the
    # stage and resolved prims -- it reported every variant as missing. Existence checks go after pumping.
    # Things a participant asked for, asserted rather than eyeballed. (1) The props they are not using are
    # not lying around outside the lane: parked variants must be invisible. (2) The gizmo is on the asset root
    # after a placement, so a drag cannot separate a cabinet from its wheels. (3) The view is overhead, so the
    # lane they laid out is the lane they can see.
    parked = [n for slot in PROP_SLOTS for n in [variant_name(slot, p) for p in PROPS]
              if n != editor.selected[slot]]
    # `UsdGeom.Imageable.GetVisibility()` is the accessor; `Prim.GetVisibility` bit me once already for
    # existing in the venv's pxr and not in Kit's.
    def vis(name):
        """`Imageable.GetVisibility()` does not exist in Kit's pxr (it suggests `GetVisibilityAttr`), and
        `Prim.GetVisibility` is one I have already been bitten by for existing in the venv's pxr and not in
        Kit's. Read the attribute."""
        prim = editor._prim(name)
        if not prim.IsValid():
            return "missing"
        tok = UsdGeom.Imageable(prim).GetVisibilityAttr().Get()
        return str(tok) if tok is not None else "inherited"
    still_visible = [n for n in parked if vis(n) != "invisible"]
    shown_visible = [s for s in PROP_SLOTS if editor.selected[s] and vis(editor.selected[s]) == "invisible"]
    print(f"[autotest] parked_prims={len(parked)} still_visible={len(still_visible)} first={still_visible[:2]}"
          f" active_invisible={shown_visible}", flush=True)
    print(f"[autotest] gizmo_target={editor.gizmo_target} camera_path={editor.camera_path}", flush=True)
    if still_visible or shown_visible:
        print("[autotest] FAIL: visibility is wrong -- participants will see furniture that is not in the "
              "course, or not see a prop they just placed", flush=True)
    if not editor.gizmo_target:
        print("[autotest] FAIL: no prim selected for the translate gizmo; a click in the viewport will grab "
              "a sub-mesh and a drag will appear to break the prop", flush=True)
    if not editor.camera_path:
        print("[autotest] FAIL: no overhead camera set; the editor opens zoomed into one end of the lane",
              flush=True)

    # The camera complaint, measured rather than asserted from a write that returned. One `app.update()` after
    # the state commands, because the viewport applies its camera state on its own cadence.
    for _ in range(30):
        app.update()
    editor._overhead_view()
    for _ in range(30):
        app.update()
    cam = getattr(editor, "camera_report", None)
    print(f"[autotest] camera_after_updates={cam}", flush=True)
    if not cam or not cam.get("position") or cam["position"][2] < 4.0:
        print("[autotest] FAIL: the viewport camera is still where Kit left it -- participants cannot see "
              "the lane they are laying out", flush=True)

    # Props on the floor, per asset, in metres.
    print(f"[autotest] floor_gap_m={editor.floor_errors()}", flush=True)
    floating = {k: v for k, v in editor.floor_errors().items()
                if isinstance(v, float) and abs(v) > 0.03}
    if floating:
        print(f"[autotest] FAIL: these props are not resting on the floor: {floating}", flush=True)

    # A drag on a sub-part has to move the prop, not dismember it.
    # Where the parts of the asset that came apart actually live, because the fix depends on it and the first
    # version of this test passed by silently: the bedside table's wheels may not have translate ops at all, in
    # which case "absorb the sub-part delta" is fixing the wrong thing.
    env0 = editor.stage.GetPrimAtPath("/World/envs/env_0")
    print(f"[autotest] env0_children={[str(c.GetName()) for c in (env0.GetChildren() if env0.IsValid() else [])]}",
          flush=True)
    probe_slot = PROP_SLOTS[0]
    keep = editor.active[probe_slot]
    editor._set_prop(probe_slot, "bedside_table")   # the asset that came apart has to be in the scene to study it
    for probe_slot_try in (probe_slot,):
        probe_slot = probe_slot_try
        root_path, parts = editor._slot_paths(probe_slot)
        root_prim = editor.stage.GetPrimAtPath(root_path) if root_path else None
        desc = list(walk_prims(root_prim)) if root_prim else []
        leaves = [(str(d.GetPath()).split("/")[-1],
                   [o.GetOpName() for o in UsdGeom.Xformable(d).GetOrderedXformOps()]) for d in desc[:8]]
        print(f"[autotest] asset_structure slot={probe_slot} root={root_path} descendants={len(desc)} "
              f"with_translate={len(parts)}", flush=True)
        print(f"[autotest] asset_ops={leaves}", flush=True)
        break
    editor._set_prop(probe_slot, keep)                  # put the template back before the rest of the test reads it

    sub = None
    for slot in PROP_SLOTS:
        _root, parts = editor._slot_paths(slot)
        if len(parts) > 1:
            sub = (slot, parts[1])
            break
    if sub is None:
        print("[autotest] subpart_drag=UNTESTED: no slot has more than one prim with a translate op, so the "
              "asset's parts are positioned some other way and the absorption path has no test -- if a prop "
              "still comes apart on drag, the parts are not in the subtree the editor owns", flush=True)
    if sub:
        slot, path = sub
        print(f"[autotest] subpart_drag probing slot={slot} part={path}", flush=True)
        prim = editor.stage.GetPrimAtPath(path)
        op = next((o for o in UsdGeom.Xformable(prim).GetOrderedXformOps()
                   if "translate" in o.GetOpName().lower()), None)
        before = editor.pose[slot]
        cur = op.Get()
        op.Set(Gf.Vec3d(float(cur[0]) + 0.13, float(cur[1]) + 0.07, float(cur[2])))
        editor._read_moved()
        after = editor.pose[slot]
        moved = (round(after[0] - before[0], 3), round(after[1] - before[1], 3))
        print(f"[autotest] subpart_drag slot={slot} part={path.split('/')[-1]} "
              f"root_moved_by={moved} (asked for (+0.13, +0.07))", flush=True)
        if abs(moved[0] - 0.13) > 0.02 or abs(moved[1] - 0.07) > 0.02:
            print("[autotest] FAIL: dragging a sub-part did not move the whole prop; participants will "
                  "report the asset coming apart", flush=True)

    duck = editor.env.scene["robot"].data.root_pos_w[0]
    print(f"[autotest] duck_start=({float(duck[0]):+.2f}, {float(duck[1]):+.2f}) "
          f"A=({corridor.START[0]:+.2f}, {corridor.START[1]:+.2f})", flush=True)
    if abs(float(duck[0]) - corridor.START[0]) > 0.6:
        print("[autotest] FAIL: the duck is not at A; participants see it mid-lane and cannot place a "
              "course against a start they cannot find", flush=True)

    if not getattr(editor, "menu_installed", False):
        print("[autotest] FAIL: the menu host is not installed, so a participant has no way to validate "
              "or save -- the viewport would look fine and do nothing", flush=True)
    else:
        print("[autotest] menu_host=installed (MicroDuck Gym in the main window's menu bar)", flush=True)

    missing = [variant_name(slot, prop) for slot in PROP_SLOTS for prop in PROPS
               if prop != SLOT_ASSET_FOOTPRINT[slot][0] and not editor._prim(variant_name(slot, prop))]
    print(f"[autotest] variant_prims missing={len(missing)}/{len(PROP_SLOTS) * (len(PROPS) - 1)} "
          f"first={missing[:3]}", flush=True)
    editor._cycle("obstacle")           # prop swap, keeping the pose
    for slot, (x, y) in targets.items():
        editor._put(editor.selected[slot], x, y, 0.0)
    for _ in range(30):
        app.update()
    editor._read_moved()
    err = {s: (round(editor.pose[s][0] - x, 3), round(editor.pose[s][1] - y, 3))
           for s, (x, y) in targets.items()}
    print(f"[autotest] readback_error_m={err}", flush=True)
    # The error above is not enough on its own: a slot whose prim is missing keeps its old pose silently,
    # which looks like a wrong number rather than a no-op. Say which prim each slot is pointing at and
    # whether the stage actually has it.
    print("[autotest] slots_read "
          + " ".join(f"{s2}={editor.selected[s2]}({'in stage' if editor._prim(editor.selected[s2]) else 'ABSENT'})"
                     for s2 in targets), flush=True)
    first = editor.validate()
    print(f"[autotest] validate_with_moved_props ok={first['ok']} {first.get('problems')}", flush=True)

    # Then back to the flat template for the two moved slots, so the accept path is exercised too: a save
    # that only ever works on one layout proves nothing about the panel, only about that layout.
    for slot in targets:
        tx, ty = TEMPLATE[slot][1], TEMPLATE[slot][2]
        editor.pose[slot] = (tx, ty, 0.0)
        editor._put(editor.selected[slot], tx, ty, 0.0)
    for _ in range(20):
        app.update()
    second = editor.validate()
    print(f"[autotest] validate_template ok={second['ok']} {second.get('problems')}", flush=True)
    if not second["ok"]:
        print("[autotest] FAIL: the flat template itself is not passable, so the editor's starting "
              "scene is not a legal course and every participant inherits an unpassable lane", flush=True)
        return
    # Empty slots: the cycle's last stop, and the reason it exists is that six props cannot fit this lane.
    n_before = len(editor.placements())
    editor._cycle("crate")                     # the button itself, not the method behind it
    editor._show("crate", None)
    n_empty = len(editor.placements())
    editor._cycle("crate")
    n_after = len(editor.placements())
    print(f"[autotest] slots props_before={n_before} after_empty={n_empty} after_cycle={n_after} "
          f"labels={[editor.active[k] or 'empty' for k in PROP_SLOTS]}", flush=True)
    if not (n_empty == n_before - 1):
        print("[autotest] FAIL: emptying a slot did not remove exactly one prop from the course", flush=True)

    # The participant-facing verbs, once each: they read the gizmo, call the validator, and open a dialog.
    v = editor.validate_and_report()
    print(f"[autotest] verb validate_and_report ok={v['ok']}", flush=True)
    editor.summary()
    print(f"[autotest] dialogs_open={len(editor._dialogs)} (each must be dismissible by OK)", flush=True)

    if editor.save():
        spec = json.loads(pathlib.Path(editor.save_path).read_text())
        pl = [v for v in spec["slots"].values() if v]
        again = corridor.validate(pl, corridor.DUCK_CLEARANCE)
        print(f"[autotest] saved version={spec['version']} props={len(pl)} "
              f"reload_validates={again['ok']} -> {editor.save_path}", flush=True)
    else:
        print("[autotest] FAIL: Save refused a course the validator had just passed", flush=True)


if args.open:
    # The flag existed and nothing read it, so `OPEN=... make gui-course` opened the flat template and
    # looked like it had loaded the file. A null slot means empty, not "keep the template prop here".
    spec = json.loads(pathlib.Path(args.open).read_text())
    for slot, val in spec.get("slots", {}).items():
        if slot not in PROP_SLOTS:
            continue
        if val is None:
            editor._show(slot, None)
        else:
            editor.pose[slot] = (float(val["x"]), float(val["y"]), float(val.get("yaw_deg", 0.0)))
            editor._show(slot, val["prop"])
    editor._refresh()
    editor._hide_unused()   # the slots just loaded may not be the variants the constructor picked
    print(f"[editor] opened {args.open}: {len(editor.placements())} props", flush=True)
    editor.validate()

if args.autotest:
    autotest()
else:
    deadline = time.time() + args.minutes * 60.0
    ticks = 0
    while time.time() < deadline:
        app.update()
        editor.maybe_overhead()   # until the viewport actually has a camera to point
        # Absorb sub-part drags as they happen, not only when Validate is pressed. The verb-time fix is
        # correct but leaves the participant staring at a bedside table with its wheels left behind until they
        # do something else, and "my prop broke" is the report either way. Six slots, a few dozen transform ops
        # each, ~2 Hz: cheaper than the explanation.
        ticks += 1
        if ticks % 30 == 0:
            editor._read_moved()
print("[editor] CLOSED", flush=True)
