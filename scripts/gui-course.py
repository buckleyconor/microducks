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
import omni.kit.app  # noqa: E402
import copy  # noqa: E402
import omni.ui as ui  # noqa: E402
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
TEMPLATE = {          # a legal starting layout, so "open editor" is never an empty stage
    "obstacle":  ("trash_can",     -0.90,  0.30),
    "crate":     ("cardboard_box",  0.40, -0.28),
    "tall_box":  ("bedside_table",  1.30,  0.30),
    "low_block": ("traffic_cone",  -1.55, -0.30),
    "cylinder":  ("trash_can",      2.10, -0.25),
    "thin_post": ("cardboard_box",  0.00,  0.38),
}


def variant_name(slot: str, prop: str) -> str:
    """Scene entry that shows `prop` in `slot`; the slot's own name when it already spawns that prop."""
    return slot if prop == SLOT_ASSET_FOOTPRINT[slot][0] else f"{slot}__{prop}"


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
            variant = base.replace(
                prim_path=f"{{ENV_REGEX_NS}}/{slot}__{prop}",
                spawn=copy.deepcopy(src.spawn),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(PARK_X, 0.0, 0.0)),
            )
            setattr(cfg.scene, f"{slot}__{prop}", variant)
    # The duck stays on its start line. This block used to teleport it to (0, 3) "out of the view" by writing
    # `scene.robot.init_state.pos`, which is the line that raised the _Preset AttributeError above. It stays
    # because the launch pocket and the lane-edge rule are both defined relative to where the duck actually
    # starts, so a facilitator should be pointing at that duck, not at an empty start line."""
    return cfg



class CourseEditor:
    """Read the prims the participant moved, ask `corridor.validate`, write the JSON."""

    def __init__(self, env):
        self.env = env
        self.stage = omni.usd.get_context().get_stage()
        self.active = {slot: TEMPLATE[slot][0] for slot in PROP_SLOTS}
        self.pose = {slot: (TEMPLATE[slot][1], TEMPLATE[slot][2], 0.0) for slot in PROP_SLOTS}
        self.selected = {slot: slot for slot in PROP_SLOTS}
        self.status = "drag props with the translate gizmo, then Validate"
        self.prop_labels = {}
        for slot in PROP_SLOTS:
            self._show(slot, self.active[slot])
        self._build_ui()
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
            # Yaw is best-effort. Writing the rotate op raised a UsdStage SetValueImpl exception on the very
            # first prim this panel touched, which would otherwise kill the process during construction --
            # i.e. a participant who never wants to rotate a prop would lose the whole session to a field that
            # is 12% of the file. Position is what the validator's passability verdict depends on, so position
            # is fatal and yaw is reported. If yaw matters on event day, this is the line to fix.
            try:
                ops[1].Set(Gf.Vec3f(0.0, 0.0, yaw_deg))
            except Exception as exc:  # noqa: BLE001
                print(f"[editor] yaw write refused on {name}: {type(exc).__name__} "
                      f"(position only; the prop stays unrotated)", flush=True)

    def _show(self, slot: str, prop: str):
        """Park the variant this slot was showing, un-park the one it should show, keeping the pose."""
        x, y, yaw = self.pose[slot]
        self._put(variant_name(slot, self.active.get(slot, prop)), PARK_X, 0.0, 0.0)
        self.active[slot] = prop
        self.selected[slot] = variant_name(slot, prop)
        self._put(self.selected[slot], x, y, yaw)

    def _read_moved(self):
        """Pick up whatever the gizmo moved, in lane coordinates."""
        for slot in PROP_SLOTS:
            prim = self._prim(self.selected[slot])
            if not prim:
                continue
            m = UsdGeom.Xformable(prim).ComputeLocalTransformation()
            self.pose[slot] = (float(m[0][3]), float(m[1][3]), self.pose[slot][2])

    # -- validate / save -----------------------------------------------------
    def placements(self):
        out = []
        for slot in PROP_SLOTS:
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
    def _build_ui(self):
        """Buttons only, on purpose.

        omni.ui 3.3.10 in this image exports `Window/Label/Button/Stack` and a `ComboBox` widget
        whose constructor the type stubs describe as `(*args, **kwargs)`, and it has no TextField
        class at all. The old draft of this panel called `ui.combo_box(...)` with `ui.StringItem`
        items -- an API from an earlier omni.ui that does not exist here, discovered by reading
        `_ui.pyi` rather than by spending a Kit session finding out. So: cycle props with a button,
        take the save path from --save-to, and let a Label carry the verdict.
        """
        with ui.Window("MicroDuck course editor", width=520, height=560):
            with ui.VStack():
                ui.Label("Drag props with the translate gizmo, then Read moved, Validate, Save.",
                         word_wrap=True)
                for slot in PROP_SLOTS:
                    with ui.HStack():
                        ui.Label(slot, width=90)
                        self.prop_labels[slot] = ui.Label(self.active[slot], width=130)
                        ui.Button("next prop", clicked_fn=lambda slot=slot: self._cycle(slot))
                ui.Button("Read moved props", clicked_fn=self._read_moved)
                ui.Button("Validate", clicked_fn=self.validate)
                ui.Button("Save course", clicked_fn=self.save)
                ui.Label(f"saves to {args.save_to}", word_wrap=True)
                self.status_label = ui.Label(self.status, word_wrap=True)

    def _cycle(self, slot):
        """Next prop in the validated set for this slot, keeping the position it was left at."""
        self._read_moved()
        self._show(slot, PROPS[(PROPS.index(self.active[slot]) + 1) % len(PROPS)])
        self._refresh()

    def _refresh(self):
        try:
            self.status_label.text = self.status
            for slot, label in self.prop_labels.items():
                label.text = self.active[slot]
        except Exception:
            pass



# Built through the registration path, then modified -- see apply_editor_mods.
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402  (post-Kit: this imports pxr)

cfg = parse_env_cfg("IsaacContrib-Corridor-MicroDuck", device="cuda", num_envs=1)
apply_editor_mods(cfg)
print(f"[editor] cfg built from the registered task: robot={type(cfg.scene.robot).__name__}", flush=True)

validate_launch(cfg, args)
env = ManagerBasedRLEnv(cfg)
print(f"[editor] STAGE_READY props per slot={len(PROPS)} slots={len(PROP_SLOTS)}", flush=True)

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
    editor._cycle("obstacle")           # prop swap, keeping the pose
    for slot, (x, y) in targets.items():
        editor._put(editor.selected[slot], x, y, 0.0)
    for _ in range(30):
        app.update()
    editor._read_moved()
    err = {s: (round(editor.pose[s][0] - x, 3), round(editor.pose[s][1] - y, 3))
           for s, (x, y) in targets.items()}
    print(f"[autotest] readback_error_m={err}", flush=True)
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
    if editor.save():
        spec = json.loads(pathlib.Path(editor.save_path).read_text())
        pl = [v for v in spec["slots"].values() if v]
        again = corridor.validate(pl, corridor.DUCK_CLEARANCE)
        print(f"[autotest] saved version={spec['version']} props={len(pl)} "
              f"reload_validates={again['ok']} -> {editor.save_path}", flush=True)
    else:
        print("[autotest] FAIL: Save refused a course the validator had just passed", flush=True)


if args.autotest:
    autotest()
else:
    deadline = time.time() + args.minutes * 60.0
    while time.time() < deadline:
        app.update()
print("[editor] CLOSED", flush=True)
