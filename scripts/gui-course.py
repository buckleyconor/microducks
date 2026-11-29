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
from pxr import Gf, UsdGeom  # noqa: E402

from microduck_gym import corridor  # noqa: E402
from microduck_gym.corridor_env import (  # noqa: E402
    PARK_X,
    PROP_SLOTS,
    SLOT_ASSET_FOOTPRINT,
    MicroDuckCorridorEnvCfg,
)

PROPS = list(corridor.PROPS)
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
        for slot in PROP_SLOTS:
            self._show(slot, self.active[slot])
        self._hide_unused()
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
        ops[0].Set(Gf.Vec3d(x, y, 0.02))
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
        print(f"[editor] overhead view on {path} at z={CAMERA_Z} m", flush=True)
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
            if (round(xy[0], 4), round(xy[1], 4)) != (round(self.pose[slot][0], 4),
                                                      round(self.pose[slot][1], 4)):
                changed.append(slot)
            self.pose[slot] = (xy[0], xy[1], self.pose[slot][2])
        return changed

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
    while time.time() < deadline:
        app.update()
        editor.maybe_overhead()   # until the viewport actually has a camera to point
print("[editor] CLOSED", flush=True)
