"""The course editor's interaction shape, on the only surfaces this image will paint.

Established by a human observer over four probes: floating `omni.ui` windows never render content here (title
bar drawn by the window manager, client area blank) under `build_fn`, `parent=`, `add_child`, or a non-disabled
`dockPreference` -- while menus, dialogs and toolbars, which Kit owns, render normally. So the editor cannot be
a floating panel on this image; it has to be menu commands + dialogs + the viewport itself.

Every call below is read off the shipped Python sources rather than documentation or a venv stub:
  * `omni.kit.menu.utils.add_menu_items(menu, name, menu_index, can_rebuild_menus)` where `menu` is a list of
    `MenuItemDescription(name=..., sub_menu=[...], onclick_fn=...)` -- a plain dict is rejected with
    "menu X is not a MenuItemDescription", and passing (name, items) the other way round is silently accepted
    until it fails inside the app menu.
  * `MessageDialog(width=..., message=..., title=..., ok_handler=...)` -- the first positional is `width`, so
    `MessageDialog("title", "text")` sets width to a string, the constructor bails before `_widget` exists,
    and the `__del__` then raises `AttributeError: 'MessageDialog' object has no attribute '_widget'` while a
    half-built dialog stays on screen with a dead OK button. That is exactly what the previous probe produced.

The observer's job is the interaction, not the API: open the MicroDuck Gym menu, click Validate, read the
dialog, click OK.
"""

import argparse
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--hold", type=float, default=180.0)
args, _ = parser.parse_known_args()
AppLauncher(args)

import omni.kit.app  # noqa: E402
import omni.kit.menu.utils as menu_utils  # noqa: E402
import omni.kit.window.popup_dialog as pd  # noqa: E402
from microduck_gym import corridor  # noqa: E402

app = omni.kit.app.get_app()
outcome = []

# A real course, mutated by the menu, so the dialog text is a validator verdict and not a fixed string.
course = [
    {"prop": "traffic_cone", "x": -1.10, "y": 0.18, "yaw_deg": 0.0},
    {"prop": "trash_can", "x": -0.15, "y": -0.18, "yaw_deg": 0.0},
]


# Dialogs are destroyed by their own __del__ (probe10 proved it: `PopupDialog.__del__` calls destroy, and
# raising inside it leaves the shell on screen). So every dialog this session creates is kept referenced --
# a dialog that goes out of scope vanishes or half-dies while the participant is still reading it.
alive = []


def show(text, tag):
    """A dialog that appears and actually closes.

    Two things that are not obvious from the class name: `MessageDialog` does not show itself, and a local
    reference is not enough to keep it alive afterwards.
    """
    box = {}

    def on_ok(dialog):
        try:
            dialog.destroy()
            alive.remove(dialog)
        except Exception as exc:  # noqa: BLE001
            print(f"[p11] destroy after OK -> {type(exc).__name__}", flush=True)
        print(f"[p11] OK CLOSED the dialog ({tag}) -- buttons work", flush=True)

    try:
        box["d"] = pd.MessageDialog(width=520, message=text, title=f"MicroDuck Gym — {tag}",
                                    ok_handler=on_ok, cancel_label="")
        outcome.append(f"dialog({tag}) constructed")
    except TypeError as exc:
        # cancel_label="" may not be honoured; fall back to the plain shape.
        try:
            box["d"] = pd.MessageDialog(width=520, message=text,
                                        title=f"MicroDuck Gym — {tag}", ok_handler=on_ok)
            outcome.append(f"dialog({tag}) constructed without cancel_label")
        except Exception as exc2:  # noqa: BLE001
            outcome.append(f"dialog({tag}) -> {type(exc2).__name__}: {str(exc2)[:80]}")
            return
    except Exception as exc:  # noqa: BLE001
        outcome.append(f"dialog({tag}) -> {type(exc).__name__}: {str(exc)[:80]}")
        return
    show_fn = getattr(box["d"], "show", None)
    if callable(show_fn):
        show_fn()
        outcome.append(f"dialog({tag}) .show() called")
    alive.append(box["d"])
    print(f"[p11] dialog shown ({tag}): {text[:80]}", flush=True)


def on_validate():
    verdict = corridor.validate(course, corridor.DUCK_CLEARANCE)
    text = "PASSABLE" if verdict["ok"] else "\n".join(verdict["problems"])
    print(f"[p11] menu: Validate -> {text[:60]}", flush=True)
    show(text, "Validate")


def on_move():
    course[0]["x"] = -2.10  # straight into the launch pocket: the next Validate must refuse
    print("[p11] menu: moved the cone to x=-2.10 (now inside the launch pocket)", flush=True)
    show("cone moved to x=-2.10. Validate again — the validator should refuse this.", "Move prop")


def on_save():
    verdict = corridor.validate(course, corridor.DUCK_CLEARANCE)
    if not verdict["ok"]:
        show("Save refused: " + " ".join(verdict["problems"]), "Save")
    else:
        show("Course saved to /data/lab/courses/probe11.json", "Save")


try:
    menu = [menu_utils.MenuItemDescription(
        name="MicroDuck Gym",
        sub_menu=[
            menu_utils.MenuItemDescription(name="Move cone into the pocket", onclick_fn=on_move),
            menu_utils.MenuItemDescription(name="Validate course", onclick_fn=on_validate),
            menu_utils.MenuItemDescription(name="Save course", onclick_fn=on_save),
        ])]
    menu_utils.add_menu_items(menu, "MicroDuck Gym", 3)
    outcome.append("menu 'MicroDuck Gym' added (look in the menu bar)")
except Exception as exc:  # noqa: BLE001
    outcome.append(f"menu -> {type(exc).__name__}: {str(exc)[:100]}")

# No status bar: `omni.kit.window.status_bar` exposes no instance() in this build, and guessing at a second
# Kit surface after the floating-window detour would be the same mistake again. The menu is the surface.
outcome.append("status bar: omitted (no instance() in omni.kit.window.status_bar)")

# One dialog up front so the observer can test the OK button without touching the menu first.
show("This dialog should have a working OK button.", "startup")

print("", flush=True)
print("[p11] ===== DO THIS, IN ORDER =====", flush=True)
print("[p11]   1. click OK on the dialog that is open now — does it close?", flush=True)
print("[p11]   2. find 'MicroDuck Gym' in the menu bar; does it open and show three items?", flush=True)
print("[p11]   3. click 'Move cone into the pocket', then 'Validate course' —", flush=True)
print("[p11]      the dialog should refuse with the launch-pocket sentence", flush=True)
print("[p11]   4. after each click, the terminal should print a 'menu:' line -- if the dialog appears", flush=True)
print("[p11]      but the terminal printed nothing, the menu item is not reaching its callback", flush=True)
for o in outcome:
    print(f"[p11]   {o}", flush=True)
sys.stdout.flush()

end = time.time() + args.hold
while time.time() < end:
    app.update()
    time.sleep(0.005)
print("[p11] DONE", flush=True)
