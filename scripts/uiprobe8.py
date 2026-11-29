"""Five windows, five ways to attach a widget. The observer only has to say which titles showed text.

Why a human is running this: `Window.__init__` ends in `**kwargs`, so pybind accepts invented keyword names
silently. `build_fn` was one of them -- the window mapped and rendered blank, which looks like a rendering bug
and is really an attachment bug. `Window` exposes no root/child/content accessor and there is no
`set_root_widget`, so there is nothing to assert on from inside the process. Each window below is built by
exactly one mechanism, and its title names that mechanism, so one glance answers the question.

Windows are created immediately before their widgets on purpose: if this build auto-parents to the most
recently created window, that ordering is what makes the difference.
"""

import argparse
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--hold", type=float, default=150.0)
args, _ = parser.parse_known_args()
AppLauncher(args)

import omni.kit.app  # noqa: E402
import omni.ui as ui  # noqa: E402

app = omni.kit.app.get_app()
results = []


def label_parent_info(widget):
    attrs = [a for a in dir(widget) if "parent" in a.lower()]
    values = {}
    for a in attrs[:3]:
        try:
            values[a] = repr(getattr(widget, a))[:60]
        except Exception as exc:  # noqa: BLE001
            values[a] = f"<{type(exc).__name__}>"
    return attrs, values


print(f"[p8] ui names (window-ish): "
      f"{[n for n in dir(ui) if 'window' in n.lower()]}", flush=True)

# P1 -- the pattern that produced a blank box: a build callable the binding never reads.
w1 = ui.Window("P1 build_fn", width=300, height=120, build_fn=lambda: ui.Label("P1 text"))
results.append("P1 build_fn=lambda: Label (control: expected blank)")

# P2 -- widgets created after the window with no parent at all: tests auto-parenting to the newest window.
w2 = ui.Window("P2 no-parent", width=300, height=120)
ui.Label("P2 text (no parent given)")
results.append("P2 ui.Label(...) with no parent, created right after the window")

# P3 -- explicit parent=window on a stack, label parented to the stack.
w3 = ui.Window("P3 parent=window", width=300, height=120)
try:
    stack3 = ui.VStack(parent=w3)
    lbl3 = ui.Label("P3 text (VStack parent=window)", parent=stack3)
    print(f"[p8] P3 label parent attrs={label_parent_info(lbl3)}", flush=True)
    results.append("P3 VStack(parent=window) + Label(parent=stack)")
except Exception as exc:  # noqa: BLE001
    results.append(f"P3 failed {type(exc).__name__}: {str(exc)[:60]}")

# P4 -- a Label parented straight to the window.
w4 = ui.Window("P4 label parent", width=300, height=120)
try:
    lbl4 = ui.Label("P4 text (Label parent=window)", parent=w4)
    results.append("P4 Label(parent=window)")
except Exception as exc:  # noqa: BLE001
    results.append(f"P4 failed {type(exc).__name__}: {str(exc)[:60]}")

# P5 -- stack created with no parent, children added through add_child, which probe2 confirmed exists.
w5 = ui.Window("P5 add_child", width=300, height=120)
try:
    stack5 = ui.VStack()
    stack5.add_child(ui.Label("P5 text (stack.add_child)"))
    results.append("P5 ui.VStack() with add_child, no explicit window link")
except Exception as exc:  # noqa: BLE001
    results.append(f"P5 failed {type(exc).__name__}: {str(exc)[:60]}")

for w, name in ((w1, "P1"), (w2, "P2"), (w3, "P3"), (w4, "P4"), (w5, "P5")):
    print(f"[p8] {name} visible={getattr(w, 'visible', '?')} "
          f"size={getattr(w, 'width', '?')}x{getattr(w, 'height', '?')}", flush=True)

print("", flush=True)
print("[p8] ===== REPORT WHICH WINDOW TITLES SHOW THEIR TEXT =====", flush=True)
for r in results:
    print(f"[p8]   {r}", flush=True)
print(f"[p8] holding {args.hold:.0f}s -- titles are P1..P5, text inside each names the pattern", flush=True)

end = time.time() + args.hold
while time.time() < end:
    app.update()
    time.sleep(0.005)
print("[p8] DONE", flush=True)
