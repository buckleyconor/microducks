"""Can ANY omni.ui window be seen in this launch configuration?

The editor builds its panel without raising and the viewport draws, yet the panel is not in a screenshot.
Isaac Lab's launcher may bring the app up with the surrounding UI hidden -- a viewport can render while
omni.ui windows are suppressed -- so this creates one labelled window, reports every visibility-ish thing
the object exposes, sets the ones that exist, and holds. scripts/gui-course-proof.sh takes the screenshot.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
AppLauncher(args)

import time  # noqa: E402

import omni.kit.app  # noqa: E402
import omni.ui as ui  # noqa: E402

app = omni.kit.app.get_app()


def report(tag):
    vis = {a: getattr(w, a) for a in dir(ui.Window) if "visib" in a.lower() or a.lower() in
           ("show", "hide", "focus", "is_shown")} if False else {}
    print(f"[w] {tag} attrs={sorted(a for a in dir(w) if not a.startswith('_'))}", flush=True)
    print(f"[w] {tag} visible={getattr(w, 'visible', '?')} title={getattr(w, 'title', lambda: '?')() if callable(getattr(w, 'title', None)) else getattr(w, 'title', '?')}", flush=True)


def content():
    with ui.VStack():
        ui.Label("UIPROBE3 VISIBLE PANEL", word_wrap=True)
        ui.Button("a button", clicked_fn=lambda: None)


w = ui.Window("uiprobe3", width=420, height=260, build_fn=content)
report("after_ctor")
for a in ("visible", "shown"):
    try:
        setattr(w, a, True)
        print(f"[w] set {a}=True ok", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[w] set {a} failed {type(exc).__name__}", flush=True)
for name in ("show", "bring_to_front", "focus"):
    fn = getattr(w, name, None)
    if callable(fn):
        try:
            fn()
            print(f"[w] called {name}()", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[w] {name}() failed {type(exc).__name__}", flush=True)

# Is the *application* UI switched on at all?
import omni.kit.mainwindow as mwin  # noqa: E402
try:
    mw = mwin.get_main_window_interface()
    print(f"[w] mainwindow visible={mw.is_visible() if hasattr(mw, 'is_visible') else '?'} "
          f"attrs={[a for a in dir(mw) if not a.startswith('_')][:14]}", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"[w] mainwindow interface unavailable {type(exc).__name__}", flush=True)

import time

# The capture script waits for STAGE_READY and then screenshots, so say it and then keep the process alive.
# The first version of this probe pumped for 36 s and exited, and the screenshot was taken afterwards --
# "no panel window" from that run measured a closed application, not an invisible panel.
def pump(seconds: float):
    end = time.time() + seconds
    while time.time() < end:
        app.update()
        time.sleep(0.01)


print("[w] STAGE_READY holding for capture", flush=True)
# Step through the ways a window can be made to appear, ~20 s apart, while the capture script takes a frame
# at each step. Whichever frame first shows the panel names the API that was missing; if none of them do, the
# window is being created and never mapped, which is a different problem from a missing call.
print("[w] STEP 1 plain window (already up)", flush=True)
pump(20)

print("[w] STEP 2 auto_resize + explicit visible", flush=True)
try:
    w.auto_resize = True
except Exception as exc:  # noqa: BLE001
    print(f"[w]   auto_resize {type(exc).__name__}", flush=True)
w.visible = True
pump(20)

print("[w] STEP 3 dock into the main window", flush=True)
for attempt in ("deferred_dock_in", "dock_in_window"):
    fn = getattr(w, attempt, None)
    if not callable(fn):
        print(f"[w]   {attempt} absent", flush=True)
        continue
    for arg in (0, None):
        try:
            fn(arg) if arg is not None else fn()
            print(f"[w]   {attempt}({arg}) ok", flush=True)
            break
        except Exception as exc:  # noqa: BLE001
            print(f"[w]   {attempt}({arg}) -> {type(exc).__name__}: {str(exc)[:70]}", flush=True)
pump(20)

print("[w] STEP 4 new window via content manager", flush=True)
try:
    import omni.kit.window.content_manager as cm  # noqa: F401,E402
    print(f"[w]   content_manager module present", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"[w]   content_manager unavailable {type(exc).__name__}", flush=True)
w2 = ui.Window("uiprobe3 step4", width=420, height=200, build_fn=content)
try:
    w2.dock_in_window(0)
except Exception as exc:  # noqa: BLE001
    print(f"[w]   step4 dock {type(exc).__name__}", flush=True)
pump(20)
print("[w] STEPS DONE", flush=True)
