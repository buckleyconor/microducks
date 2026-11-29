"""A window probe designed for a human observer instead of a screenshot diff.

Every version before this one asked a machine "did pixels change". That question has now failed twice in two
different ways: a probe that exited before the capture measured a closed app and looked like an invisible
panel, and a frame where the app window was simply unmapped and looked like a blank desktop. A person watching
can answer the questions a screenshot cannot — is there a panel behind something, is it on another workspace,
does it take a click, does it update while you look at it.

What makes an observation reportable:
  * the panel says which step it is on, so "I saw it" also answers "when did it appear";
  * a button increments a counter, so "I clicked it" is distinguishable from "I saw it";
  * each step tries a different way of making the window map, and prints a banner so the observer can
    correlate what they saw with what the process was doing.

Launch (in the station, with Kit's USD, through the launcher so Kit starts before pxr):
  isaaclab -p /tmp/uiprobe5.py --viz kit
  isaaclab -p /tmp/uiprobe5.py                      # no visualizer at all, to separate --viz kit from the UI
  isaaclab -p /tmp/uiprobe5.py --experience /workspace/isaaclab/apps/isaaclab.python.kit --viz kit
"""

import argparse
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--hold", type=float, default=300.0, help="seconds to stay open for the observer")
args, _ = parser.parse_known_args()

AppLauncher(args)

import carb.settings  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.ui as ui  # noqa: E402

app = omni.kit.app.get_app()
state = {"step": 1, "clicks": 0}
WINDOW_TITLE = "UIPROBE-WATCH"


def content():
    # Text is the payload: if an observer can read the step number, the window is on screen and current;
    # if the number they read is lower than the one the console is printing, it mapped once and froze.
    with ui.VStack():
        ui.Label(f"PANEL VISIBLE  step={state['step']}  clicks={state['clicks']}", word_wrap=True)
        ui.Label("if you can read this, the panel maps", word_wrap=True)
        ui.Button("CLICK ME", clicked_fn=lambda: _click())


def _click():
    state["clicks"] += 1
    print(f"[watch] BUTTON CLICKED, clicks={state['clicks']} -- the panel is on screen AND interactive",
          flush=True)


def banner(n, text):
    print("", flush=True)
    print(f"[watch] ===== STEP {n}: {text} =====", flush=True)
    print(f"[watch]   look at the screen now and note the step number on the panel", flush=True)
    sys.stdout.flush()


def pump(seconds):
    end = time.time() + seconds
    while time.time() < end:
        app.update()
        time.sleep(0.005)


settings = carb.settings.get_settings()
hidden = settings.get("/app/hidden")
print(f"[watch] app.hidden_setting={hidden!r}  (True means Kit was started with the UI suppressed)", flush=True)
print(f"[watch] ui.Window module={ui.Window.__module__} has_enter={hasattr(ui.Window, '__enter__')}", flush=True)

window = ui.Window(WINDOW_TITLE, width=460, height=260, build_fn=content)
print(f"[watch] window created; visible={getattr(window, 'visible', '?')}", flush=True)
print(f"[watch] TITLE to look for: {WINDOW_TITLE}", flush=True)

step_seconds = max(12.0, args.hold / 6.0)

banner(1, "plain window, nothing else done")
pump(step_seconds)

state["step"] = 2
banner(2, "visible=True + auto_resize + focus()")
for setter, value in (("visible", True), ("auto_resize", True)):
    try:
        setattr(window, setter, value)
    except Exception as exc:  # noqa: BLE001
        print(f"[watch]   set {setter} -> {type(exc).__name__}", flush=True)
try:
    window.focus()
except Exception as exc:  # noqa: BLE001
    print(f"[watch]   focus() -> {type(exc).__name__}", flush=True)
pump(step_seconds)

state["step"] = 3
banner(3, "asking Kit to un-hide its UI (/app/hidden = False)")
try:
    settings.set("/app/hidden", False)
    print("[watch]   set /app/hidden=False", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"[watch]   set failed {type(exc).__name__}: {exc}", flush=True)
pump(step_seconds)

state["step"] = 4
banner(4, "second window, new title, no build_fn")
try:
    window2 = ui.Window("UIPROBE-WATCH-B", width=380, height=180)
    state["step"] = 4
    pump(step_seconds)
except Exception as exc:  # noqa: BLE001
    print(f"[watch]   second window failed {type(exc).__name__}: {exc}", flush=True)

state["step"] = 5
banner(5, "widget on the main window instead of a new one")
try:
    with ui.Window("UIPROBE-WATCH-C", width=300, height=120, build_fn=content):
        pass
except Exception:  # noqa: BLE001
    print("[watch]   (context-manager form unavailable in this build, as expected)", flush=True)
try:
    ui.Label("floating label with no window")
    print("[watch]   created a bare ui.Label", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"[watch]   bare label failed {type(exc).__name__}", flush=True)
pump(step_seconds)

print(f"[watch] DONE steps=5 final_clicks={state['clicks']} -- safe to Ctrl-C", flush=True)
