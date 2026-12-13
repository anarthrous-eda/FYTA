"""Help tips: short notes on how to use FYTA, shown as toast cards
(:meth:`ToastBar.tip`) when the user reaches the part of the tool they are
about.

Each tip has a fixed key, so rewording a tip does not bring it back for
someone who hid it. A tip can be hidden for good ("Don't show again", with
Undo on the card for a few seconds), or all tips turned off ("Hide all
tips", which asks first). Settings > Help tips turns them back on and lists
the hidden ones, each with Show again.

A tip only ever says how to use the tool. A message that says what happened,
or why an action did nothing (a paste with nothing to paste), stays a status
message: hiding it would leave the action silently doing nothing.
"""
from __future__ import annotations

from dataclasses import dataclass

from fyta.viewer import prefs


@dataclass(frozen=True)
class Tip:
    key: str
    #: The tip's name on Settings > Help tips.
    title: str
    text: str


TIPS: dict[str, Tip] = {t.key: t for t in (
    Tip("editor_mode", "Editor mode",
        "Editor mode: click a part to give it a power and a package, or drag a "
        "rectangle to place a part. Press Run (F5) when done."),
    Tip("parts_powers", "Entering powers on the Parts tab",
        "Parts tab: type each part's power in the Power (W) column, or paste a block "
        "from a spreadsheet (Ctrl+V)."),
    Tip("set_up_powers", "No part has a power yet",
        "No part has a power yet: Design > Set up part powers… shows the ways to "
        "enter them."),
    Tip("model_roles", "After importing a 3D model",
        "Set the 3D model's parts' roles and materials on the 3D Model tab, then Run."),
    Tip("contacts", "Chassis contacts",
        "A chassis contact is set on Conditions > Contacts: held at a temperature, or "
        "joined to the chassis through an area resistance."),
    Tip("snap_grid", "Placing on the grid",
        "Place Part: the corners go to the grid shown, measured from the board origin. "
        "Hold Ctrl to draw freely; G turns the grid on or off, Ctrl+G sets its spacing."),
)}


def tips_on() -> bool:
    return prefs.load_help_tips()


def hidden_tips() -> list[str]:
    """The keys of the hidden tips this version knows, in the order of
    :data:`TIPS`."""
    hidden = set(prefs.load_hidden_tips())
    return [k for k in TIPS if k in hidden]


def show_tip(window, key: str) -> bool:
    """Show the tip *key* on *window*'s toasts, unless tips are off or it is
    hidden. Returns whether it was shown."""
    tip = TIPS[key]
    if not tips_on() or key in prefs.load_hidden_tips():
        return False
    window.statusBar().tip(
        key, tip.text,
        on_hide=lambda: hide_tip(window, key),
        on_undo=lambda: unhide_tip(window, key),
        on_hide_all=lambda: confirm_hide_all(window))
    return True


def _changed(window) -> None:
    """Tell *window* (its Settings page) that the tip settings changed."""
    refresh = getattr(window, "help_tips_changed", None)
    if refresh is not None:
        refresh()


def hide_tip(window, key: str) -> None:
    hidden = prefs.load_hidden_tips()
    if key not in hidden:
        prefs.save_hidden_tips([*hidden, key])
    _changed(window)


def unhide_tip(window, key: str) -> None:
    prefs.save_hidden_tips([k for k in prefs.load_hidden_tips() if k != key])
    _changed(window)


def unhide_all(window) -> None:
    """Show every hidden tip again (those of other versions too)."""
    prefs.save_hidden_tips([])
    _changed(window)


def set_tips_on(window, on: bool) -> None:
    prefs.save_help_tips(bool(on))
    if not on:
        window.statusBar().close_tips()
    _changed(window)


def confirm_hide_all(window) -> bool:
    """Ask before turning every tip off; returns True when they were."""
    from PySide6.QtWidgets import QMessageBox
    box = QMessageBox(window)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle("Hide all tips")
    box.setText("Turn off all help tips?")
    box.setInformativeText("Tips explain how to use FYTA as you go. Status messages and "
                           "errors still show. Settings > Help tips turns them back on.")
    off = box.addButton("Turn off tips", QMessageBox.ButtonRole.AcceptRole)
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(off)
    box.exec()
    if box.clickedButton() is not off:
        return False
    set_tips_on(window, False)
    return True
