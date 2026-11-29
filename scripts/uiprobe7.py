"""How does a widget get attached to a window in THIS omni.ui?

`Window.__init__` accepts title/dockPreference and a fixed kwarg list that does not include build_fn, yet the
binding ends in **kwargs so a made-up name is accepted and ignored -- hence a window that maps and renders
blank. Look for the real attachment: a parent kwarg on Widget, a root-widget accessor on Window, or a module
level build/attach helper. Anything that lets a machine count children is preferred, because "the box is
empty" has already cost two round trips.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
AppLauncher(args)

import omni.kit.app  # noqa: E402
import omni.ui as ui  # noqa: E402

names = [n for n in dir(ui) if any(t in n.lower() for t in ("build", "root", "content", "attach", "core", "widget"))]
print(f"[att] ui module names: {names}", flush=True)
for cls in ("Widget", "Label"):
    c = getattr(ui, cls, None)
    doc = ((c.__init__.__doc__ or "") if c else "")
    keep = [ln.strip()[:120] for ln in doc.split("\n") if "parent" in ln.lower() or "__init__" in ln]
    print(f"[att] {cls}: {keep}", flush=True)

w = ui.Window("attach probe", width=320, height=160)
print(f"[att] window attrs with root/child/content: "
      f"{[a for a in dir(w) if any(t in a.lower() for t in ('root', 'child', 'content', 'build'))]}", flush=True)
app = omni.kit.app.get_app()
for _ in range(30):
    app.update()

# Candidate attachments, each reported by whatever child-count accessor exists.
def count(tag):
    for acc in ("child_count", "children_count", "get_child_count"):
        fn = getattr(w, acc, None)
        if callable(fn):
            try:
                print(f"[att] {tag}: window.{acc}()={fn()}", flush=True)
                return
            except Exception as exc:  # noqa: BLE001
                print(f"[att] {tag}: {acc} -> {type(exc).__name__}", flush=True)
                return
    print(f"[att] {tag}: no child-count accessor on Window", flush=True)

count("empty window")

tried = []
try:
    stack = ui.VStack(parent=w)
    ui.Label("parent=window stack", parent=stack)
    tried.append("VStack(parent=window) + Label(parent=stack)")
except Exception as exc:  # noqa: BLE001
    tried.append(f"VStack(parent=window) -> {type(exc).__name__}: {str(exc)[:70]}")
count("after VStack(parent=w)")

try:
    ui.Label("direct parent=window", parent=w)
    tried.append("Label(parent=window)")
except Exception as exc:  # noqa: BLE001
    tried.append(f"Label(parent=window) -> {type(exc).__name__}: {str(exc)[:70]}")
count("after Label(parent=w)")

if hasattr(ui, "set_root_widget"):
    try:
        ui.set_root_widget(ui.Label("root widget setter"), window=w)
        tried.append("ui.set_root_widget(..., window=w)")
    except Exception as exc:  # noqa: BLE001
        tried.append(f"set_root_widget -> {type(exc).__name__}: {str(exc)[:70]}")

for t in tried:
    print(f"[att] TRIED {t}", flush=True)
for _ in range(60):
    app.update()
print("[att] DONE -- look for a window showing text", flush=True)
import time
time.sleep(20)
