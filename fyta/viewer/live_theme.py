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

from PySide6.QtCore import QRectF, QSignalBlocker, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QComboBox, QFormLayout, QWidget

from fyta.viewer import prefs
from fyta.viewer.fypa_copies.theme import (
    _T,
    apply_app_theme,
    current_colour_scheme,
    current_theme_mode,
    palette_for,
)

_STYLE_ATTR = "_fyta_themed_style"


def themed_style(widget: QWidget, make: Callable[[dict[str, str]], str]) -> None:
    """``widget.setStyleSheet(make(theme))`` now and again after each theme switch."""
    setattr(widget, _STYLE_ATTR, make)
    widget.setStyleSheet(make(_T()))


def _scheme_icon(mode: str, scheme: str) -> QIcon:
    """A small sample of the panel, selection and accent in the chosen brightness."""
    t = palette_for(mode, scheme)
    px = QPixmap(52, 32)
    px.setDevicePixelRatio(2)
    px.fill(Qt.GlobalColor.transparent)
    painter = QPainter(px)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QColor(t["fg_dim"]))
    painter.setBrush(QColor(t["bg"]))
    painter.drawRoundedRect(QRectF(0.5, 0.5, 25, 15), 3, 3)
    painter.fillRect(4, 4, 18, 3, QColor(t["bg_selection"]))
    painter.fillRect(4, 9, 11, 3, QColor(t["tab_bar_setup"]))
    painter.end()
    return QIcon(px)


def add_theme_controls(form: QFormLayout) -> tuple[QComboBox, QComboBox]:
    """The launcher and design window offer the same two independent choices."""
    theme, scheme = QComboBox(), QComboBox()
    for mode in prefs.THEME_MODES:
        theme.addItem(mode.capitalize(), mode)
    for key in prefs.COLOUR_SCHEMES:
        scheme.addItem(key.capitalize(), key)
    scheme.setIconSize(QSize(26, 16))
    scheme.setToolTip("Change the interface and canvas colours. "
                      "Board and result colours stay the same.")
    sync_theme_controls(theme, scheme)
    theme.currentIndexChanged.connect(lambda: switch_theme(theme.currentData()))
    scheme.currentIndexChanged.connect(
        lambda: switch_theme(current_theme_mode(), scheme.currentData()))
    form.addRow("Theme", theme)
    form.addRow("Colour scheme", scheme)
    return theme, scheme


def sync_theme_controls(theme: QComboBox, scheme: QComboBox) -> None:
    """Reflect an import or a change made in another window without saving it again."""
    mode = current_theme_mode()
    with QSignalBlocker(theme), QSignalBlocker(scheme):
        theme.setCurrentIndex(theme.findData(mode))
        scheme.setCurrentIndex(scheme.findData(current_colour_scheme()))
        for i in range(scheme.count()):
            scheme.setItemIcon(i, _scheme_icon(mode, scheme.itemData(i)))


def switch_theme(mode: str, scheme: str | None = None) -> None:
    """Apply and save the appearance, then refresh every window's own colours.

    The walk waits for the event loop: the call usually comes from the theme
    combo box's signal, and a widget it rebuilds may be that combo's parent."""
    if scheme is None:
        scheme = current_colour_scheme()
    app = QApplication.instance()
    if isinstance(app, QApplication):
        apply_app_theme(app, mode, scheme=scheme)
    prefs.save_theme_mode(mode)
    prefs.save_colour_scheme(scheme)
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
