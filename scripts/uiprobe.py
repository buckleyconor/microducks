"""One Kit session that answers two questions instead of guessing at them.

  1. Why does `with ui.Window(...)` fail with "does not support the context manager protocol"?
     omni.ui ships a stub Window when the UI application is not running, and a stub is exactly the object
     that has no __enter__. So: report what the launcher flags said, whether the extensions that own the UI
     are actually enabled, whether the class has the protocol at all, and whether it changes after a few
     rendered frames (the UI system may not exist until the app has pumped).
  2. Why does writing a prop's rotate op raise a UsdStage SetValueImpl exception? Report each prop's
     ordered ops with their kind, op type and value type, then try the plausible writes (Vec3f, Vec3d,
     float, adding a fresh op) and print which one the stage accepted.

Run inside the station:  see /tmp/uiprobe.sh
"""

import argparse
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()

# What does this launcher even accept? The gui-* scripts pass `--viz kit` and nothing else, so if a flag
# like `--enable_ui` exists, it has never been passed -- and omni.ui's stub Window is what you get when the
# UI app is not running, which is the exact object that has no __enter__.
allflags = {k: v for k, v in sorted(vars(args).items())}
print(f"[probe] LAUNCHER_ARGCOUNT {len(allflags)}", flush=True)
print(f"[probe] LAUNCHER_UIFLAGS "
      f"{ {k: v for k, v in allflags.items() if any(t in k for t in ('ui', 'viz', 'head', 'render', 'camera'))} }",
      flush=True)

AppLauncher(args)
print("[probe] KIT_UP", flush=True)

import omni.appwindow  # noqa: E402,F401
import omni.kit.app  # noqa: E402
import omni.ui as ui  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402

app = omni.kit.app.get_app()
mgr = app.get_extension_manager()


def ui_state(tag):
    enabled = {e: mgr.is_extension_enabled(e) for e in
               ("omni.kit.uiapp", "omni.ui", "omni.kit.mainwindow", "omni.kit.window.status_bar")}
    print(f"[probe] UI_STATE {tag} enabled={enabled} "
          f"Window={ui.Window.__module__}.{ui.Window.__qualname__} "
          f"has_enter={hasattr(ui.Window, '__enter__')} "
          f"has_instance={getattr(ui, 'Application', None) is not None and bool(getattr(ui.Application, 'instance', None))}",
          flush=True)


ui_state("at_startup")

import isaaclab_tasks  # noqa: E402,F401
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.app.sim_launcher import validate_launch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

cfg = parse_env_cfg("IsaacContrib-Corridor-MicroDuck", device="cuda", num_envs=1)
validate_launch(cfg, args)
env = ManagerBasedRLEnv(cfg)
print("[probe] ENV_BUILT", flush=True)

for _ in range(60):
    app.update()
ui_state("after_60_frames")

# ---- the widget question -------------------------------------------------------
try:
    ext_ok = mgr.set_extension_enabled_immediate("omni.kit.uiapp", True)
    print(f"[probe] ENABLE omni.kit.uiapp -> {ext_ok}", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"[probe] ENABLE failed {type(exc).__name__}: {exc}", flush=True)
ui_state("after_enable")

for _ in range(30):
    app.update()

try:
    with ui.Window("probe window", width=320, height=200) as win:
        with ui.VStack():
            ui.Label("hello from the probe")
    for _ in range(30):
        app.update()
    print("[probe] WIDGETS with-statement WORKED (the panel is buildable after this enable)", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"[probe] WIDGETS with-statement still fails: {type(exc).__name__}: {exc}", flush=True)
    # Whatever else exists in this build that can host content without `with`.
    names = [n for n in dir(ui) if any(t in n.lower() for t in ("window", "stack", "label", "button", "scroll"))]
    print(f"[probe] UI_NAMES {names}", flush=True)
    try:
        w = ui.Window("probe window 2", width=320, height=200)
        print(f"[probe] BARE_WINDOW type={type(w).__name__} mro={[c.__name__ for c in type(w).__mro__]}",
              flush=True)
        print(f"[probe] BARE_WINDOW attrs={[a for a in dir(w) if not a.startswith('_')][:40]}", flush=True)
    except Exception as exc2:  # noqa: BLE001
        print(f"[probe] BARE_WINDOW failed {type(exc2).__name__}: {exc2}", flush=True)

# ---- the rotate-op question ----------------------------------------------------
stage = omni.usd.get_context().get_stage()
for name in ("crate", "obstacle", "thin_post__cardboard_box"):
    prim = stage.GetPrimAtPath(f"/World/envs/env_0/{name}")
    if not prim:
        print(f"[probe] PRIM {name}: absent", flush=True)
        continue
    xf = UsdGeom.Xformable(prim)
    ops = xf.GetOrderedXformOps()
    desc = [(o.GetOpName(), str(o.GetOpType()), str(o.GetBaseTypeName()), str(o.GetKind())) for o in ops]
    print(f"[probe] PRIM {name} ops={desc}", flush=True)
    for label, value in (("Vec3f", Gf.Vec3f(0.0, 0.0, 12.0)), ("Vec3d", Gf.Vec3d(0.0, 0.0, 12.0)),
                         ("float", 12.0)):
        for idx in range(len(ops)):
            try:
                ops[idx].Set(value)
                print(f"[probe]   SET {name}[{idx}] {label} OK", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[probe]   SET {name}[{idx}] {label} -> {type(exc).__name__}", flush=True)
    try:
        op = xf.AddRotateZOp()
        op.Set(12.0)
        print(f"[probe]   ADD_ROTATE_Z on {name} OK (value 12.0 accepted)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[probe]   ADD_ROTATE_Z on {name} -> {type(exc).__name__}: {exc}", flush=True)

env.close()
print("[probe] DONE", flush=True)
