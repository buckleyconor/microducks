"""Host the panel inside the main window instead of in a floating window.

What is known by observation: floating `ui.Window`s map with a title bar drawn by the window manager and a
client area that never gets painted, while Isaac Sim's own menus, tool strip and content browser — which are
omni.ui content too — render text normally inside the main window. So the difference is not rendering, not
fonts, not extensions (omni.kit.uiapp / renderer.core / renderer.imgui / mainwindow are all enabled): it is
where the widget tree lives. This probe attaches content four different ways that do NOT create a floating
window, and the observer says which ones have text. Whatever works here is the shape the course editor gets.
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
outcome = []
print(f"[p10] DockPreference members: {[m for m in dir(ui.DockPreference) if not m.startswith('_')]}", flush=True)

# H1: a real toolbar in the main window. The main window's chrome demonstrably renders text.
desc = {
    "type": "group",
    "items": [
        {"type": "button", "label": "H1 VALIDATE", "description": "probe toolbar button"},
        {"type": "button", "label": "H1 SAVE", "description": "probe toolbar button"},
    ],
}
try:
    from omni.kit.widget.toolbar import Toolbar  # noqa: E402
    print(f"[p10] Toolbar doc: {(Toolbar.__init__.__doc__ or '')[:300]}", flush=True)
    made = None
    try:
        empty = Toolbar()
        print(f"[p10] Toolbar() methods: "
              f"{[m for m in dir(empty) if not m.startswith('_')][:22]}", flush=True)
        # This Toolbar is the viewport's own toolbar (add_widget, DEFAULT_CONTEXT, WINDOW_NAME), not the
        # old description-driven one, so the way in is to hand it widgets.
        for m in ("add_widget", "build", "set_description", "setup", "initialize"):
            fn = getattr(empty, m, None)
            if not callable(fn):
                continue
            for arg in ([], ui.Label("H1 toolbar label"), desc, [desc]):
                try:
                    fn(arg[0] if m == "add_widget" and arg else arg) if False else fn(*arg) if isinstance(arg, list) and m == "add_widget" else fn(arg)
                    outcome.append(f"H1 Toolbar().{m}({'list' if isinstance(arg, list) else 'dict'}) -> constructed")
                    made = empty
                    break
                except Exception:  # noqa: BLE001
                    continue
            if made:
                break
    except Exception as exc:  # noqa: BLE001
        outcome.append(f"H1 Toolbar() then populate -> {type(exc).__name__}: {str(exc)[:70]}")

    for label, call in (("Toolbar(desc)", lambda: Toolbar(desc)),
                        ("Toolbar(description=desc)", lambda: Toolbar(description=desc)),
                        ("Toolbar(desc=desc)", lambda: Toolbar(desc=desc))):
        try:
            made = call()
            outcome.append(f"H1 {label} -> constructed")
            break
        except Exception as exc:  # noqa: BLE001
            outcome.append(f"H1 {label} -> {type(exc).__name__}: {str(exc)[:70]}")
    if made is None:
        # Even without a Toolbar object, the app-level toolbar API is the other way onto the main window.
        import omni.kit.toolbar as kit_tb  # noqa: E402
        inst = getattr(kit_tb, "instance", lambda: None)()
        outcome.append(f"H1 fallback omni.kit.toolbar.instance() -> {inst!r} "
                       f"methods={[m for m in dir(inst) if 'toolbar' in m.lower()][:6] if inst else []}")
except Exception as exc:  # noqa: BLE001
    outcome.append(f"H1 toolbar import -> {type(exc).__name__}: {str(exc)[:90]}")

# H2: items in the main window's menu bar.
try:
    import omni.kit.menu.utils as menu_utils  # noqa: E402
    print(f"[p10] add_menu_items doc: "
          f"{(menu_utils.add_menu_items.__doc__ or '')[:200]}", flush=True)
    items = [{"label": "H2 Validate"}, {"label": "H2 Save"}]
    menu_utils.add_menu_items("MicroDuck Probe", items)
    outcome.append("H2 add_menu_items('MicroDuck Probe', items) -> look for a new menu in the menu bar")
except Exception as exc:  # noqa: BLE001
    outcome.append(f"H2 menu_utils -> {type(exc).__name__}: {str(exc)[:90]}")

# H3: a dialog. These are usually separate windows too, so this is also a control on the floating-window
# theory: if a Kit dialog paints text and a ui.Window does not, the problem is omni.ui's own window surface.
try:
    import omni.kit.window.popup_dialog as pd  # noqa: E402
    names = [n for n in dir(pd) if not n.startswith("_")]
    made = None
    # No usable docstrings on these bindings, so try the plausible call shapes instead of guessing one.
    shapes = [
        (("H3 Kit dialog", "H3 dialog text"), {}),
        (("H3 Kit dialog",), {}),
        ((), {"title": "H3 Kit dialog", "text": "H3 dialog text", "button_labels": ["OK"]}),
        ((), {"title": "H3 Kit dialog", "text": "H3 dialog text", "buttons": ["OK"]}),
        ((), {"title": "H3 Kit dialog", "text": "H3 dialog text"}),
        ((), {}),
    ]
    for cls in ("MessageDialog", "InputDialog", "OptionsDialog", "FormDialog"):
        klass = getattr(pd, cls, None)
        if klass is None:
            continue
        for pos, kw in shapes:
            try:
                made = klass(*pos, **kw)
                # MessageDialog exposes set_message/show rather than constructor text, so finish the job.
                for setter in ("set_message",):
                    fn = getattr(made, setter, None)
                    if callable(fn):
                        try:
                            fn("H3 dialog text via set_message")
                        except Exception:  # noqa: BLE001
                            pass
                show = getattr(made, "show", None)
                if callable(show):
                    try:
                        show()
                    except Exception:  # noqa: BLE001
                        pass
                outcome.append(f"H3 pd.{cls}({','.join(map(repr, pos))} "
                               f"{','.join(kw)}) -> constructed, show() called")
                break
            except Exception:  # noqa: BLE001
                continue
        if made:
            break
    if not made:
        print(f"[p10] MessageDialog methods: {[m for m in dir(pd.MessageDialog) if not m.startswith('_')][:18]}",
              flush=True)
        outcome.append(f"H3 none of 5 call shapes accepted for: {names[:8]}")
except Exception as exc:  # noqa: BLE001
    outcome.append(f"H3 popup_dialog -> {type(exc).__name__}: {str(exc)[:90]}")

# H4: a ui.Window with a non-disabled dock preference, and a floating control window for comparison.
try:
    pref = getattr(ui.DockPreference, "TOP", None) or getattr(ui.DockPreference, "RIGHT", None)
    if pref is not None:
        ui.Window("H4 docked", width=380, height=180, dockPreference=pref)
        stack = ui.VStack()
        stack.add_child(ui.Label("H4 text (docked preference)"))
        outcome.append("H4 ui.Window(dockPreference=non-disabled) + widgets -> constructed")
    else:
        outcome.append("H4 no usable DockPreference member")
except Exception as exc:  # noqa: BLE001
    outcome.append(f"H4 dock preference -> {type(exc).__name__}: {str(exc)[:90]}")

f = ui.Window("H5 floating control", width=380, height=160, auto_resize=True)
fs = ui.VStack()
fs.add_child(ui.Label("H5 text (floating, the known-blank case)"))
outcome.append("H5 floating ui.Window + widgets -> control, expected blank")

print("", flush=True)
print("[p10] ===== REPORT WHICH OF THESE HAVE VISIBLE TEXT =====", flush=True)
for o in outcome:
    print(f"[p10]   {o}", flush=True)
print("[p10]   H1 = a new toolbar row, H2 = a new menu in the menu bar, H3 = a dialog window,", flush=True)
print("[p10]   H4 = a window titled 'H4 docked', H5 = a window titled 'H5 floating control'", flush=True)

end = time.time() + args.hold
while time.time() < end:
    app.update()
    time.sleep(0.005)
print("[p10] DONE", flush=True)
