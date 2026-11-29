"""Which switch makes omni.ui paint its content?

Observed, by a human: under `--viz kit` a window maps (title bar drawn by the window manager) and its content
area is never painted — a grey box — while Isaac Sim's own menus and toolbars render text normally. A window
only mapped at all once a widget had been attached, which showed widgets auto-parent to the newest window.
So the question is not attachment any more, it is whether omni.ui's content renderer is running in this
experience at all.

The probe enables UI-ish extensions one at a time, ~20 s apart, with a banner each time. Report the step at
which text appears in the panel; if it never does but the stock Isaac Sim experience paints it immediately,
the answer is the experience file rather than an extension.

Content is built the way probe8's P5 built it: create the window, then create widgets, no parent arguments.
"""

import argparse
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--hold", type=float, default=240.0)
args, _ = parser.parse_known_args()
AppLauncher(args)

import carb.settings  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.ui as ui  # noqa: E402

app = omni.kit.app.get_app()
mgr = app.get_extension_manager()
settings = carb.settings.get_settings()

print(f"[p9] ui module file: {ui.__file__}", flush=True)

# A window first, then its widgets: probe8 showed the newest window adopts widgets created after it, and a
# window with no content never maps at all.
win = ui.Window("P9 content renderer", width=460, height=300, auto_resize=True)
stack = ui.VStack()
stack.add_child(ui.Label("P9: if you can read this, content is being painted"))
stack.add_child(ui.Label("step 0 — nothing enabled yet"))
for i in range(3):
    row = ui.HStack()
    row.add_child(ui.Button(f"P9 button {i}"))
    row.add_child(ui.Label(f"row {i}"))
print("[p9] content attached", flush=True)

KEYS = ["/app/renderer/enabled", "/app/hw", "/app/window/enabled", "/app/vulkan", "/app/vulkan/useVisibleOnly",
        "/app/renderer/synchronization", "/app/omni.kit.renderer/async_ui", "/persistent/app/viewport/displayOptions",
        "/app/ui/enabled", "/persistent/omni.kit.ui/main_window"]
print(f"[p9] settings: { {k: settings.get(k) for k in KEYS} }", flush=True)


def installed():
    for fn in ("get_installed_extensions", "get_all_extensions", "get_extensions"):
        f = getattr(mgr, fn, None)
        if not callable(f):
            continue
        try:
            return list(f(include_disabled=True))
        except TypeError:
            return list(f())
        except Exception:  # noqa: BLE001
            continue
    return []


def is_on(name):
    for fn in ("is_extension_enabled", "is_extension_enabled_by_name"):
        f = getattr(mgr, fn, None)
        if callable(f):
            try:
                return bool(f(name))
            except Exception:  # noqa: BLE001
                continue
    return False


# `get_enabled_extensions()` returned an empty list in this build, so "not enabled" was really "everything",
# and the first candidates were asset-importer UI bundles that could not paint anything. Decide per name with
# is_extension_enabled, and only consider the extensions that plausibly own UI rendering.
PREFERRED = ("omni.ui", "omni.kit.ui", "omni.kit.renderer", "omni.kit.mainwindow",
             "omni.kit.widget", "omni.kit.window", "omni.kit.uiadapter")
all_names = [e["name"] if isinstance(e, dict) else getattr(e, "name", str(e)) for e in installed()]
relevant = [n for n in all_names if n.startswith(PREFERRED)]
already = [n for n in relevant if is_on(n)]
print(f"[p9] rendering-relevant extensions: installed={len(relevant)} enabled={len(already)}", flush=True)
print(f"[p9]   enabled: {already[:12]}", flush=True)
candidates = [n for n in relevant if not is_on(n)][:10]
print(f"[p9]   to enable in turn: {candidates}", flush=True)

step = 0
for name in candidates:
    step += 1
    print("", flush=True)
    print(f"[p9] ===== STEP {step}: enabling {name} =====", flush=True)
    print("[p9]   note whether the P9 panel has text NOW", flush=True)
    try:
        mgr.set_extension_enabled_immediate(name, True)
    except Exception as exc:  # noqa: BLE001
        print(f"[p9]   failed {type(exc).__name__}: {str(exc)[:80]}", flush=True)
    try:
        stack.add_child(ui.Label(f"after enabling {name}"))
    except Exception:  # noqa: BLE001
        pass
    end = time.time() + 15.0
    while time.time() < end:
        app.update()
        time.sleep(0.005)

print("[p9] DONE — report the step number where text first appeared, or that it never did", flush=True)
remaining = max(0.0, args.hold - (step + 1) * 15.0)
end = time.time() + remaining
while time.time() < end:
    app.update()
    time.sleep(0.005)
