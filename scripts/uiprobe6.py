"""Print the signatures omni.ui actually accepts, instead of guessing kwargs it will swallow.

A pybind11 constructor that ends in `**kwargs` will silently accept a name it does not use, which is exactly
how `build_fn` looked like a working answer: the window mapped, and its content was empty. The binding's own
docstring lists the accepted argument names, so read it rather than guessing again.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
AppLauncher(args)

import omni.kit.app  # noqa: E402
import omni.ui as ui  # noqa: E402

for cls in ("Window", "VStack", "Stack", "Label", "Button", "MainWindow"):
    c = getattr(ui, cls, None)
    if c is None:
        print(f"[sig] {cls}: absent", flush=True)
        continue
    doc = (c.__init__.__doc__ or c.__doc__ or "").strip()
    print(f"[sig] === {cls} ===", flush=True)
    for line in doc.split("\n"):
        if line.strip():
            print(f"[sig]   {line.strip()[:180]}", flush=True)

w = ui.Window("sig probe", width=300, height=120, build_fn=lambda: ui.Label("x"))
print(f"[sig] Window instance attrs (full): {[a for a in dir(w) if not a.startswith('_')]}", flush=True)
app = omni.kit.app.get_app()
for _ in range(60):
    app.update()
print("[sig] DONE", flush=True)
