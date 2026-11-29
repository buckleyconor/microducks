"""What does THIS omni.ui expect? Dump the real API and try the plausible content-attaching patterns.

gui-course.py was written against `_ui.pyi`, which is not the module Kit loads: the stub in the venv describes
an omni.ui whose Window was a Python context manager, and the one Kit loads is a pybind11 `WindowHandle`
subclass with no `__enter__` at all. Everything below is measured at runtime, in the process that will
actually build the panel.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
AppLauncher(args)

import omni.kit.app  # noqa: E402
import omni.ui as ui  # noqa: E402

print(f"[api] ui_file={ui.__file__}", flush=True)
print(f"[api] Window_doc={str(ui.Window.__doc__)[:400]}", flush=True)
print(f"[api] Window_dir={[a for a in dir(ui.Window) if not a.startswith('_')]}", flush=True)
for cls in ("VStack", "HStack", "Stack", "Label", "Button", "ScrollingFrame"):
    c = getattr(ui, cls, None)
    print(f"[api] {cls}: enter={hasattr(c, '__enter__')} ctor_doc={str(getattr(c, '__doc__', ''))[:150]}", flush=True)

w = ui.Window("api probe", width=360, height=240)
print(f"[api] instance_dir={[a for a in dir(w) if not a.startswith('_')]}", flush=True)

attempts = []

# 1) constructor build callable, the pattern the newer omni.ui docs show
try:
    w2 = ui.Window("api probe ctor", width=360, height=240,
                   build_fn=lambda: ui.Label("built by ctor build_fn"))
    attempts.append(("ctor build_fn", "OK"))
except Exception as exc:  # noqa: BLE001
    attempts.append(("ctor build_fn", f"{type(exc).__name__}: {str(exc)[:90]}"))

# 2) a build method on the instance
for name in ("build", "set_build_fn", "with_content", "content"):
    fn = getattr(w, name, None)
    if fn is None:
        attempts.append((f"method {name}", "absent"))
        continue
    try:
        fn(lambda: ui.Label(f"built by {name}"))
        attempts.append((f"method {name}", "OK"))
    except Exception as exc:  # noqa: BLE001
        attempts.append((f"method {name}", f"{type(exc).__name__}: {str(exc)[:90]}"))

# 3) explicit child attachment, which is what a pybind UI usually wants
try:
    stack = ui.VStack()
    print(f"[api] VStack instance attrs={[a for a in dir(stack) if not a.startswith('_')][:24]}", flush=True)
    lbl = ui.Label("attached as a child")
    for name in ("add_child", "append", "add"):
        fn = getattr(stack, name, None)
        if fn is None:
            continue
        try:
            fn(lbl)
            attempts.append((f"stack.{name}", "OK"))
            break
        except Exception as exc:  # noqa: BLE001
            attempts.append((f"stack.{name}", f"{type(exc).__name__}: {str(exc)[:90]}"))
except Exception as exc:  # noqa: BLE001
    attempts.append(("stack child", f"{type(exc).__name__}: {str(exc)[:90]}"))

for label, outcome in attempts:
    print(f"[api] PATTERN {label}: {outcome}", flush=True)

import omni.kit.app as _app  # noqa: E402
_appm = _app.get_app()
for _ in range(30):
    _appm.update()
print("[api] DONE", flush=True)
