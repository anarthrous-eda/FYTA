"""Live theme switching: a theme change reaches widgets that set their own colours.

``apply_app_theme`` swaps the app's palette and base stylesheet, which every
widget without colours of its own follows at once. Widgets that do set their
own (a stylesheet built from the theme, an item's text colour, a painted
icon) keep the old ones until they are told. FYPA re-styles them in place
after a switch; this is FYTA's way of doing that:

* :func:`themed_style` sets a widget's stylesheet from a function of the theme
  and keeps the function, so the sheet can be made again;
* a widget with more to redo (tables to refill, icons to repaint) has an
  ``apply_theme()`` method;
* :func:`switch_theme` applies a theme, saves it, then :func:`retheme_all`
  walks every window doing both.
"""
from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QWidget

from fyta.viewer.fypa_copies.theme import _T, apply_app_theme, save_theme_mode

_STYLE_ATTR = "_fyta_themed_style"


def themed_style(widget: QWidget, make: Callable[[dict[str, str]], str]) -> None:
    """``widget.setStyleSheet(make(theme))`` now and again after each theme switch."""
    setattr(widget, _STYLE_ATTR, make)
    widget.setStyleSheet(make(_T()))


def switch_theme(mode: str) -> None:
    """Apply and save *mode*, then bring every window's own colours up to date.

    The walk waits for the event loop: the call usually comes from the theme
    combo box's signal, and a widget it rebuilds may be that combo's parent."""
    app = QApplication.instance()
    if isinstance(app, QApplication):
        apply_app_theme(app, mode)
    save_theme_mode(mode)
    QTimer.singleShot(0, retheme_all)


def retheme_all() -> None:
    for top in QApplication.topLevelWidgets():
        retheme(top)


def retheme(root: QWidget) -> None:
    """*root* and everything in it: themed stylesheets made again, each
    ``apply_theme()`` called, icon buttons repainted, all redrawn."""
    from fyta.viewer.fypa_copies import widgets as fw

    # FYPA's icon buttons draw their icons in the theme's colours.
    icon_buttons = (fw.EyeButton, fw.FillToggleButton, fw.OutlineToggleButton,
                    fw.SplitButton, fw.TransparencyButton)
    t = _T()
    for w in [root, *root.findChildren(QWidget)]:
        try:
            make = getattr(w, _STYLE_ATTR, None)
            if make is not None:
                w.setStyleSheet(make(t))
            hook = getattr(w, "apply_theme", None)
            if callable(hook):
                hook()
            elif isinstance(w, icon_buttons):
                w._apply_icon()
            w.update()
        except RuntimeError:
            continue        # deleted by an earlier widget's apply_theme
