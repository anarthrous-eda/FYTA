# Adapted from FYPA fypa/viewer/viewer_icons.py on feature/current-flow, based on commit
# b06a78f (working tree blob 7c1fc6e). Air velocity and settings icons.
# Board comparison icons follow the same FYPA file on FYPA-scenarios-update
# (working tree based on 71e8517), using FYTA's icon renderer.
# AGPL-3.0-or-later. See NOTICE.
"""Bench colours and line icons for the board, sidebar and result tabs."""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import Qt, QTemporaryDir
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from fyta.viewer.fypa_copies import theme


# Outlines on a 24-unit grid for the native tab, panel and viewport controls.
PATHS = {
    "gear": (
        "M10.3 2h3.4l.6 2.4 1.5.6L18 3.7 20.3 6 19 8.2l.6 1.5 2.4.6v3.4"
        "l-2.4.6-.6 1.5 1.3 2.2-2.3 2.3-2.2-1.3-1.5.6-.6 2.4h-3.4l-.6-2.4"
        "-1.5-.6L6 20.3 3.7 18 5 15.8l-.6-1.5-2.4-.6v-3.4l2.4-.6.6-1.5"
        "L3.7 6 6 3.7 8.2 5l1.5-.6z M8.5 12a3.5 3.5 0 1 0 7 0a3.5 3.5 0 1 0-7 0"
    ),
    "reset": "M3 4v6h6M3.5 10a9 9 0 1 1 2 8",
    "arrows": "M2 17h4l10-10h6m-5-4 5 4-5 4",
    "focus_fan": "M21 2.8v18.4M17 5 3 12l14 7M3 12h14M2.5 12h1",
    "focus_parallel": "M21 2.8v18.4M3 5h14M3 12h14M3 19h14",
    "adjust_spacing": "M3 7h4m4 0h10M3 17h10m4 0h4M7 4v6h4V4zM13 14v6h4v-6z",
    "contours_off": "M2 2l20 20M8 3Q11 2 15 4T21 15M17 20Q14 23 8 20T3 10L5 5",
    "tag_off": "M2 2l20 20M9 4h4l9 9-3 3M15 20l-2 2L3 12V5",
    "contours": "M3 10Q6 0 15 4T20 17Q17 24 8 20T3 10ZM7 10Q8 5 14 8T16 16Q12 20 8 16T7 10ZM11 12a1 1 0 1 0 2 0a1 1 0 1 0-2 0",
    "board": "M3 4h18v16H3z M7 8h5v5H7z M16 8h1m-1 4h1M7 16h10",
    "check": "M4 5h16v16H4z M8 3h8v4H8z M8 13l3 3 5-6",
    "chip": "M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
    "stack": "m2 8 10-5 10 5-10 5z M2 12l10 5 10-5 M2 16l10 5 10-5",
    "air": "M2 8h11a3 3 0 1 0-3-3M2 12h17a2 2 0 1 0-2-2M3 16h10a3 3 0 1 1-3 3",
    "more": "M5 12h.1M12 12h.1M19 12h.1",
    "square": "M4 4h16v16H4z",
    "cube": "M3 7l9-5 9 5v10l-9 5-9-5z M3 7l9 5 9-5M12 12v10",
    "temp": "M9 14V5a3 3 0 1 1 6 0v9a5 5 0 1 1-6 0zM12 9v9m6-12h3m-3 4h2",
    "compare": "M3 4h7v16H3z M14 4h7v16h-7z",
    "chat": "M3 4h18v13H10l-6 4v-4H3z M7 9h10m-10 4h6",
    "tune": "M3 7h3m6 0h9M9 4a3 3 0 1 0 .01 0M3 17h9m6 0h3m-6-3a3 3 0 1 0 .01 0",
    "help": "M12 2a10 10 0 1 0 .01 0M9 9a3 3 0 1 1 4 3q-1 .5-1 2m0 3v.2",
    "fit": "M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6M8 9h8v6H8z",
    "flow": "M2 9C8 1 12 15 21 6M15 5l6 1-1 6M2 17C7 10 12 22 18 17",
    "power": "M14 2 4 14h7l-1 8 10-13h-7z",
    "air_temp": "M5 14V5a2.5 2.5 0 0 1 5 0v9a4.5 4.5 0 1 1-5 0zM7.5 10v8M14 8h4a2 2 0 1 0-2-2M14 12h6a2 2 0 1 1-2 2",
    "convection": "M2 21h20M6 17C10 11 2 10 6 4M12 17C16 11 8 10 12 4M18 17C22 11 14 10 18 4",
    "swipe": "M1 5h9.5v14H1z M13.5 5H23v14h-9.5z M8 12H3.5L6 9.5M3.5 12 6 14.5M16 12h4.5L18 9.5M20.5 12 18 14.5",
    "swap": "M2.5 7h19l-5-5M21.5 17h-19l5 5",
    "tick": "M4 12l5 5L20 6",
    "delta": "M2 20 12 3l10 17z",
    "relief_flat": "M2 8h20M2 16h20",
    "relief_layers": "M2 11C7 11 8 4 12 4S17 11 22 11M2 20C7 20 8 13 12 13S17 20 22 20",
    "relief_shared": "M2 16C8 16 8 3 12 3S16 16 22 16M2 21h20",
    "chip_hidden": (
        "M2 2l20 20M10 5h9v9M5 5v14h14M9 2v1m6-1v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-1 6h1"
    ),
    "table": "M3 4h18v16H3z M3 9h18M3 14h18M10 9v11",
    "pins": "M4 5h16v14H4zM8 9h.1m4 0h.1m4 0h.1M8 15h.1m4 0h.1m4 0h.1",
    "down": "M5 8.5 12 15.5 19 8.5",
    "right": "M8.5 5 15.5 12 8.5 19",
    "up": "M5 15.5 12 8.5 19 15.5",
    "offset_layers": "M2 9h14v12H2z M5 6h14v12 M8 3h14v12",
    "plated_board": "M10 4H4a2 2 0 0 0-2 2v12q0 2 2 2h14q2 0 2-2v-4 M6 9h.1 M6 15h1 M11 15h1 M17 2l1.7 3.3L22 7l-3.3 1.7L17 12l-1.7-3.3L12 7l3.3-1.7z",
    "lens": "M4 6h16v12H4z M7 9h10v6H7z M4 6l3 3m13-3-3 3M4 18l3-3m13 3-3-3",
    "plane": "M4 5h16v14H4z M8 9l8 6m0-6-8 6",
    "tag": "M3 4h10l9 9-9 9-10-10zM8 8a1 1 0 1 0 .01 0",
}

TABS = ("board", "check", "chip", "stack", "air", "cube", "temp", "compare", "chat", "tune", "help")


MODE_ICONS = {
    "temperature": "temp",
    "heat_flow": "flow",
    "power_density": "power",
    "air_temperature": "air_temp",
    "convection": "convection",
    "copper": "board",
    "change": "delta",
    "swipe": "swipe",
}


# The board style button: the layers, then the realistic board. Both states
# use the same stroke and theme colours as the other canvas controls.
BOARD_STYLE_ICONS = ("offset_layers", "plated_board")


@lru_cache(maxsize=96)
def icon(name, colour):
    width = 2.6 if name in ("up", "down", "right", "more") else 1.8
    if name == "swipe":
        width = 1.45
    content = (
        f'<path fill="none" stroke="{colour}" stroke-width="{width}" stroke-linecap="round" '
        f'stroke-linejoin="round" d="{PATHS[name]}"/>'
    )
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{content}</svg>'
    pix = QPixmap(72, 72)
    pix.fill(Qt.GlobalColor.transparent)
    with QPainter(pix) as p:
        QSvgRenderer(svg.encode()).render(p)
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


@lru_cache(maxsize=16)
def swatch(colour):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><path fill="{colour}" d="M0 11L5 4H16L11 11Z"/><path fill="{colour}" fill-opacity=".6" d="M0 12H11L16 5V7L11 14H0Z"/></svg>'
    pix = QPixmap(42, 42)
    pix.fill(Qt.GlobalColor.transparent)
    with QPainter(pix) as p:
        QSvgRenderer(svg.encode()).render(p)
    pix.setDevicePixelRatio(3)
    return pix


_arrow_dir: QTemporaryDir | None = None


@lru_cache(maxsize=32)
def _arrow_url(name, colour):
    """An arrow as a picture file: a stylesheet takes its images only from files."""
    global _arrow_dir
    if _arrow_dir is None:
        _arrow_dir = QTemporaryDir()        # removed when FYTA closes
    path = _arrow_dir.filePath(f"{name}-{colour.lstrip('#')}.png")
    icon(name, colour).pixmap(36, 36).save(path)
    return path


def _arrows(t):
    """The arrows of number boxes and drop-down boxes. Giving either box a border
    stops Qt drawing its own, so the sheet has to supply them."""
    rules = """
        QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {
            subcontrol-origin: border; width: 18px; border: 0; background: transparent;
        }
        QAbstractSpinBox::up-button {subcontrol-position: top right;}
        QAbstractSpinBox::down-button {subcontrol-position: bottom right;}
        QAbstractSpinBox::up-arrow, QAbstractSpinBox::down-arrow {width: 9px; height: 9px;}
        QComboBox::drop-down {
            subcontrol-origin: border; subcontrol-position: center right;
            width: 20px; border: 0; background: transparent;
        }
        QComboBox::down-arrow {width: 10px; height: 10px;}
    """
    for name in ("up", "down"):
        rules += f"""
        QAbstractSpinBox::{name}-button:hover {{background: {t["bg_hover_strong"]};}}
        QAbstractSpinBox::{name}-button:pressed {{background: {t["bg_selection"]};}}
        QAbstractSpinBox::{name}-arrow {{image: url("{_arrow_url(name, t["fg"])}");}}
        QAbstractSpinBox::{name}-arrow:disabled, QAbstractSpinBox::{name}-arrow:off {{
            image: url("{_arrow_url(name, t["fg_dim"])}");
        }}
        """
    return rules + f"""
        QComboBox::down-arrow {{image: url("{_arrow_url("down", t["fg"])}");}}
        QComboBox::down-arrow:disabled {{image: url("{_arrow_url("down", t["fg_dim"])}");}}
    """


def sheet(t):
    pad = 4
    return f"""
        QPushButton {{
            background: {t["bg_hover"]}; color: {t["fg"]}; border: 1px solid {t["border"]};
            border-radius: 5px; padding: {pad}px 8px;
        }}
        QPushButton:hover {{ background: {t["bg_hover_strong"]}; }}
        QPushButton:pressed, QPushButton:checked {{background:{t["bg_selection"]};}}
        QPushButton:disabled {{color:{t["fg_dim"]}; background:{t["bg_alt"]};}}
        QPushButton:focus {{border-color:{t["accent"]};}}
        QCheckBox, QRadioButton {{
            border:1px solid transparent; border-radius:4px; padding-right:3px;
        }}
        QCheckBox:focus, QRadioButton:focus {{border-color:{t["accent"]};}}
        QLineEdit, QAbstractSpinBox, QComboBox {{
            border: 1px solid {t["border"]}; border-radius: 4px;
            background: {t["bg_input"]}; color:{t["fg"]};
        }}
        QLineEdit, QAbstractSpinBox {{padding: 2px 4px;}}
        QAbstractSpinBox QLineEdit, QComboBox QLineEdit {{
            border:none; padding:0; background:transparent;
        }}
        QLineEdit:focus, QComboBox:focus, QAbstractSpinBox:focus {{
            border-color:{t["accent"]};
        }}
        QComboBox:disabled, QAbstractSpinBox:disabled, QLineEdit:disabled {{
            color: {t["fg_dim"]}; background: {t["bg_alt"]};
        }}
        QTableView, QTreeView, QListView {{
            border: 1px solid {t["border"]}; border-radius: 4px;
            gridline-color:{t["gridline"]}; selection-background-color:{t["bg_selection"]};
            selection-color:{t["fg_strong"]};
        }}
        QHeaderView::section {{
            background:{t["bg_header"]}; color:{t["fg_muted"]};
            border:0; border-right:1px solid {t["border"]}; border-bottom:1px solid {t["border"]};
            padding:{pad}px 5px; font-weight:600;
        }}
        QGroupBox {{border:1px solid {t["border"]}; border-radius:6px;
            margin-top:9px; padding-top:7px; font-weight:600;}}
        QGroupBox::title {{subcontrol-origin:margin; left:9px; padding:0 4px;}}
        QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
            background: {t["bg_hover_strong"]}; border-radius: 4px;
        }}
        QToolButton#benchAction {{
            background: transparent; color: {t["fg_muted"]}; border:0; border-radius:5px;
            padding: {pad + 1}px 7px;
        }}
        QToolButton#benchAction:hover {{background:{t["bg_hover"]}; color:{t["fg_strong"]};}}
        QToolButton#benchAction:checked {{background:{t["bg_selection"]}; color:{t["accent"]};}}
        ModeButton#benchAction {{padding-right:19px;}}
        ModeButton#benchAction[comparing="true"] {{padding-right:44px;}}
        QToolButton#benchAction::menu-indicator {{width:0;}}
        QFrame#benchBar, QFrame#benchResults {{
            background:{t["bg_alt"]}; border: 1px solid {t["border"]}; border-radius:5px;
        }}
        QFrame#benchFloating {{background: transparent; border: none;}}
        QFrame#benchFloating QToolButton#benchAction,
        ModeButton#benchAction[floating="true"] {{
            background:{t["bg_alt"]}; border:1px solid {t["border"]}; border-radius:7px;
        }}
        QFrame#benchFloating QToolButton#benchAction:checked,
        ModeButton#benchAction[floating="true"]:checked {{
            background:{t["bg_selection"]}; border-color:{t["accent_btn"]};
        }}
        QFrame#benchFloating QToolButton#benchAction:hover,
        ModeButton#benchAction[floating="true"]:hover {{
            background:{t["bg_hover_strong"]}; border-color:{t["accent"]};
        }}
        QFrame#benchFloating QToolButton#benchAction:pressed,
        ModeButton#benchAction[floating="true"]:pressed {{
            background:{t["bg_selection"]};
        }}
        QFrame#benchFloating QToolButton#benchAction:disabled {{
            background:{t["bg_alt"]}; border-color:{t["border"]}; color:{t["fg_dim"]};
        }}
        QPushButton#benchSummary {{
            background: transparent; border: 1px solid transparent; padding:0;
        }}
        QPushButton#benchSummary:hover {{background: {t["bg_hover"]};}}
        QPushButton#benchSummary:pressed {{background: {t["bg_selection"]};}}
        QPushButton#benchSummary:focus {{border-color: {t["accent"]};}}
        QPushButton#benchSummary QLabel {{background:transparent;}}
        QLabel#benchNumber {{font: 13px Consolas; color:{t["fg_strong"]};}}
        QLabel#benchDim {{color:{t["fg_muted"]};}}
    """ + _arrows(t)


def style_tabs(win):
    strip = win._tab_strip
    t = theme.current_theme()
    pad = 6
    for i, glyph in enumerate(TABS):
        btn = strip.tab_button(i)
        if not btn:
            continue
        # Keep the pending glyph and the tab's original tooltips and state transitions.
        if not strip.tab_pending(i):
            btn.setIcon(icon(glyph, t["accent"]))
        btn.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        btn.setStyleSheet(f"""
            QToolButton {{background:transparent; color:{t["fg"]}; font-weight:500;
                          padding:6px {pad}px; border:0; border-radius:5px;}}
            QToolButton:hover {{background:{t["bg_hover"]};}}
            QToolButton[tabState="stale"] {{color:{t["warn"]}; font-style:italic;}}
            QToolButton[tabState="empty"] {{color:{t["fg_dim"]};}}
            QToolButton:checked {{background:{t["bg_selection"]}; color:{t["fg_strong"]};}}
        """)
    strip.layout().setContentsMargins(6, 4, 3, 5)
    strip._scroll.setFixedHeight(strip._scroll.widget().sizeHint().height() + 2)
