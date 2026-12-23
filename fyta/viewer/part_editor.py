"""Editor mode on the board view, in FYPA's fashion: a toggle pinned to the
view's top-left corner (key E), its tools under it, and a properties panel
floating on the view's right edge.

* **Place Part**: drag a rectangle on the board. It becomes a part on the
  shown side (the bottom layer shown: the bottom; else the top), whose pads
  are the copper under it (:mod:`fyta.placed`). Placed parts can be moved by
  dragging them.
* **Select a part** (click): its power, package and theta values, its body
  height and standoff, and a STEP model for its body (offset and rotation in
  the part's own frame). A design part's position is the design's; a placed
  part's position and size can be edited too, or the part deleted.
* **Snap grid** (:mod:`fyta.viewer.snap_grid`; the grid button or G turns
  it on or off, Ctrl+G opens its menu): a part drawn has its corners on the grid, a placed part
  dragged moves in whole grid steps; Ctrl held draws and moves freely.
* **Select several parts** (drag a box on bare board, as FYPA's marquee:
  dragged upward, parts wholly inside are taken; dragged downward, every
  part the box touches; Shift adds, Ctrl toggles, with a drag or a
  click): the values they share, ``*`` where they differ, and one Apply
  writing only the fields edited to all of them.
* **No part selected** (click the bare board): the board's own values, the
  spread power (:mod:`fyta.viewer.spread_widgets`), written as they are
  entered.

Edits go into the project file (``placed_parts`` and ``parts``); the window
rebuilds its board with the placed parts and marks the results stale.

The layout and button style follow FYPA's fypa/viewer/editor/mode.py and
form.py at e37b443; the toggle's icon is FYPA's assets/icon_editmode.svg
(Font Awesome Free, CC BY 4.0).
"""
from __future__ import annotations

import html
import logging
import math
from pathlib import Path
from typing import cast

from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from fyta import display_units as du
from fyta.parts import (
    POWER_SINKS,
    PartSetup,
    ResolvedPart,
    parse_quantity,
    part_number_of,
    sinks_power,
)
from fyta.placed import PlacedPart, is_placed, placed_parts
from fyta.thermal import materials as mt
from fyta.viewer.fypa_copies.theme import _T, current_colour_scheme, palette_for
from fyta.viewer.live_theme import themed_style
from fyta.viewer.fypa_copies.widgets import HelpBadge, SidebarToggleButton, _ClickAbsorbingPanel
from fyta.viewer.plain_text import plain
from fyta.viewer.spread_widgets import SpreadFields
from fyta.viewer.unit_widgets import UnitLineEdit, UnitSpinBox

log = logging.getLogger(__name__)

#: Designator prefix of a part placed in the editor.
PLACED_PREFIX = "PP"
#: FYPA's editor panel widths (px): default, smallest, and the strip of
#: view always left beside it.
_PANEL_W = 300
_PANEL_MIN_W = 200
_VIEW_RESERVE = 120
_DEFAULT_HINT = ("Click a part on the board to set its power, thermal values and 3D body, "
                 "drag a box round several to set them together, or use Place Part (P, the rectangle button at the top left) to draw one. "
                 "The board's own values are below.")
_EDITOR_HEADING = "<b>Part Editor</b>"
_VIEW_HEADING = "<b>Part Details</b>"
_VIEW_EDIT_TIP = "Editor mode (E) with this part selected, to change its values"
#: A read-only field with no value.
_NONE = "—"
_BTN = 34
#: The Heat margin field's ⓘ text (placed parts only).
HEAT_MARGIN_HELP = (
    "<b>Heat margin</b> (mm, placed parts only)<br>"
    "A part drawn by hand has no real pads, only the copper under its rectangle. "
    "By default its power goes into the board through that copper.<br><br>"
    "Set a margin to spread the power evenly over the part's rectangle instead, "
    "inset by the margin on every side: 2 on a 10 x 10 mm part heats the central "
    "6 x 6 mm; 0 heats the whole rectangle. Leave it blank to go through the "
    "copper.<br><br>"
    "Not used when the part has a package model (θJC and θJB): its heat then goes "
    "through its pads, as θJB is measured.")

#: What a field shows when the selected parts differ on it (FYPA's).
MULTI_MIXED = "*"
#: The package combo's data for its ``*`` item.
MIXED_DATA = "\x00mixed"
#: The PartSetup fields a multi-selection edits, and their names. Not the
#: part number, STEP model or heatsink: one of those for several different
#: parts is rarely what is meant (FYPA leaves out per-part pad lists alike).
MULTI_FIELDS: dict[str, str] = {
    "power_w": "Power", "package": "Package", "theta_jc": "θJC", "theta_jb": "θJB",
    "theta_jc_bot": "θJC bottom", "tj_max_c": "Tj max", "body_height_mm": "Body height",
    "standoff_mm": "Standoff"}

_BTN_QSS = (
    "QToolButton { border: 1px solid %(border)s; border-radius: 6px;"
    "  background-color: %(bg)s; }"
    "QToolButton:hover { background-color: %(hover)s; }"
    "QToolButton:checked { background-color: %(accent)s; border-color: %(accent)s; }")


def _editmode_icon() -> QIcon:
    """FYPA's editor toggle icon, tinted light (off) and dark (on)."""
    from fyta.viewer.assets import ASSETS
    path = Path(ASSETS) / "icon_editmode.svg"
    icon = QIcon()
    try:
        from PySide6.QtSvg import QSvgRenderer
        r = QSvgRenderer(str(path))
        if not r.isValid():
            return icon
        for tint, state in (("#d8dee9", QIcon.State.Off), ("#1d2128", QIcon.State.On)):
            pm = QPixmap(40, 40)
            pm.fill(Qt.GlobalColor.transparent)
            p = QPainter(pm)
            r.render(p)
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            p.fillRect(pm.rect(), QColor(tint))
            p.end()
            icon.addPixmap(pm, QIcon.Mode.Normal, state)
    except ImportError:
        pass
    return icon


def _place_icon() -> QIcon:
    """A dashed rectangle with a corner handle: draw a part."""
    icon = QIcon()
    for tint, state in (("#d8dee9", QIcon.State.Off), ("#1d2128", QIcon.State.On)):
        pm = QPixmap(40, 40)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(tint), 3.0)
        p.setPen(pen)
        p.drawRect(QRectF(7, 10, 22, 18))
        p.setBrush(QColor(tint))
        p.drawEllipse(QPointF(29, 28), 4, 4)
        p.end()
        icon.addPixmap(pm, QIcon.Mode.Normal, state)
    return icon


def _contact_icon() -> QIcon:
    """A hatched rectangle on a base line: a chassis contact."""
    icon = QIcon()
    for tint, state in (("#6fdc8c", QIcon.State.Off), ("#1d2128", QIcon.State.On)):
        pm = QPixmap(40, 40)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(tint), 3.0))
        p.drawRect(QRectF(8, 9, 24, 14))
        for x in (13, 20, 27):
            p.drawLine(QPointF(x, 23), QPointF(x - 5, 31))
        p.drawLine(QPointF(5, 31), QPointF(35, 31))
        p.end()
        icon.addPixmap(pm, QIcon.Mode.Normal, state)
    return icon


def _coin_icon() -> QIcon:
    """A copper block seen edge-on through a board: a copper coin."""
    icon = QIcon()
    for tint, state in (("#ffb36b", QIcon.State.Off), ("#1d2128", QIcon.State.On)):
        pm = QPixmap(40, 40)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(tint), 2.5))
        p.drawLine(QPointF(4, 13), QPointF(36, 13))
        p.drawLine(QPointF(4, 27), QPointF(36, 27))
        fill = QColor(tint)
        fill.setAlpha(170)
        p.setBrush(fill)
        p.drawRect(QRectF(13, 8, 14, 24))
        p.end()
        icon.addPixmap(pm, QIcon.Mode.Normal, state)
    return icon


def _copper_icon() -> QIcon:
    """A filled copper-coloured rectangle with a corner handle: draw a pour."""
    icon = QIcon()
    for tint, state in (("#e0a050", QIcon.State.Off), ("#1d2128", QIcon.State.On)):
        pm = QPixmap(40, 40)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(tint), 2.5))
        fill = QColor(tint)
        fill.setAlpha(140)
        p.setBrush(fill)
        p.drawRect(QRectF(7, 10, 22, 18))
        p.setBrush(QColor(tint))
        p.drawEllipse(QPointF(29, 28), 4, 4)
        p.end()
        icon.addPixmap(pm, QIcon.Mode.Normal, state)
    return icon


def _grid_icon() -> QIcon:
    """A square ruled into 3 x 3 cells: snap to the grid."""
    icon = QIcon()
    for tint, state in (("#d8dee9", QIcon.State.Off), ("#1d2128", QIcon.State.On)):
        pm = QPixmap(40, 40)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setPen(QPen(QColor(tint), 2.0))
        for i in range(4):
            v = 7.0 + 9.0 * i
            p.drawLine(QPointF(v, 7), QPointF(v, 34))
            p.drawLine(QPointF(7, v), QPointF(34, v))
        p.end()
        icon.addPixmap(pm, QIcon.Mode.Normal, state)
    return icon


def _form() -> QFormLayout:
    f = QFormLayout()
    f.setContentsMargins(0, 0, 0, 0)
    return f


def _num_edit(placeholder: str = "") -> QLineEdit:
    e = QLineEdit()
    e.setPlaceholderText(placeholder)
    return e


def _spin(lo: float, hi: float, step: float, decimals: int = 3,
          kind: str | None = None) -> QDoubleSpinBox:
    """A buttonless number field; with a fyta.display_units *kind*, in the
    chosen units."""
    if kind is not None:
        s: QDoubleSpinBox = UnitSpinBox(kind, lo, hi, step, decimals)
    else:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(decimals)
        s.setSingleStep(step)
    s.setKeyboardTracking(False)
    # Sized by the panel, not by the widest value the range allows (which
    # would push the form wider than the panel).
    s.setMinimumWidth(48)
    # FYPA's form has plain number fields: no step arrows.
    s.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
    s.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    return s


def _opt(text: str, unit: str) -> float | None:
    text = text.strip()
    if not text:
        return None
    v = parse_quantity(text, unit) if unit else None
    if v is None:
        try:
            v = float(text)
        except ValueError:
            return None
    return v


def _fmt(v: float | None) -> str:
    return "" if v is None else f"{v:g}"


class PartPanel(_ClickAbsorbingPanel):
    """The right-hand panel, as FYPA's editor panel (fypa/viewer/editor/
    mode.py ``_build_editor_panel`` / ``_apply_editor_panel_theme``): flush
    on the view's right edge, full height, its left edge dragged to resize;
    a bold title and a muted hint, then the selected part's form (plain
    forms under bold headings), Apply and Remove side by side, and a muted
    status line."""

    applied = Signal()
    deleted = Signal()
    heatsinkRequested = Signal()
    #: The read-only details' Edit button: editor mode on the part shown.
    editRequested = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("EditorSidePanel")
        self.setFixedWidth(_PANEL_W)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)
        self.heading = QLabel(_EDITOR_HEADING)
        lay.addWidget(self.heading)
        self.hint = QLabel(_DEFAULT_HINT)
        self.hint.setWordWrap(True)
        lay.addWidget(self.hint)
        # The board's own values, shown while no part is selected.
        self.board_box = QWidget()
        bl = QVBoxLayout(self.board_box)
        bl.setContentsMargins(0, 6, 0, 0)
        bl.setSpacing(6)
        bl.addWidget(QLabel("<b>Board</b>"))
        self.board_spread = SpreadFields(compact=False)
        bl.addWidget(self.board_spread)
        self.board_note = QLabel("The low-power parts' heat as one figure, spread over the "
                                 "board on top of the parts' own power. Also on the Parts "
                                 "tab.")
        self.board_note.setWordWrap(True)
        bl.addWidget(self.board_note)
        lay.addWidget(self.board_box)

        # The form (shown with a selection): scrolls when the view is short.
        self.form_host = QScrollArea()
        self.form_host.setWidgetResizable(True)
        self.form_host.setFrameShape(QScrollArea.Shape.NoFrame)
        self.form_host.setObjectName("EditorFormScroll")
        body = QWidget()
        body.setObjectName("EditorFormBody")
        form_lay = QVBoxLayout(body)
        form_lay.setContentsMargins(0, 0, 0, 0)
        form_lay.setSpacing(6)
        self.form_host.setWidget(body)
        self.form_host.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.form_host.hide()
        lay.addWidget(self.form_host, 1)
        self._build_multi_form()
        lay.addWidget(self.multi_host, 1)
        self._build_view_form()
        lay.addWidget(self.view_host, 1)
        # Takes the slack while there is no form, so the title and hint sit
        # at the top (FYPA's trailing stretch).
        self._idle_fill = QWidget()
        lay.addWidget(self._idle_fill, 1)

        self.title = QLabel("")
        form_lay.addWidget(self.title)

        self.placement = QWidget()
        pl = QVBoxLayout(self.placement)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(6)
        pl.addWidget(QLabel("<b>Placement</b>"))
        f = _form()
        self.des = QLineEdit()
        # Any part's, placed or from the design. Holds the design's (the Part
        # number heading names' first match) until another is typed; only
        # one that differs is kept as the user's.
        self.pn = QLineEdit()
        self._design_pn = ""
        self.pn.textChanged.connect(self._style_pn)
        self.side = QComboBox()
        self.side.addItems(["Top", "Bottom"])
        self.pos_x = _spin(-10000, 10000, 0.1, kind=du.LENGTH)
        self.pos_y = _spin(-10000, 10000, 0.1, kind=du.LENGTH)
        self.size_w = _spin(0.01, 1000, 0.1, kind=du.LENGTH)
        self.size_h = _spin(0.01, 1000, 0.1, kind=du.LENGTH)
        self.rot = _spin(-360, 360, 15, 1)
        for label, w in (("Designator", self.des), ("Part number", self.pn),
                         ("Side", self.side), ("X", self.pos_x),
                         ("Y", self.pos_y), ("Width", self.size_w),
                         ("Height", self.size_h), ("Rotation (deg)", self.rot)):
            f.addRow(label, w)
        #: Placed parts only (a design part's are the design's).
        self._placement_fields = (self.des, self.side, self.pos_x, self.pos_y, self.size_w,
                                  self.size_h, self.rot)
        pl.addLayout(f)
        form_lay.addWidget(self.placement)

        form_lay.addWidget(QLabel("<b>Thermal</b>"))
        f = _form()
        self.power = _num_edit("e.g. 0.8 or 800mW")
        self.package = QComboBox()
        self.package.addItem("(none)", "")
        for name in sorted(mt.packages()):
            self.package.addItem(name, name)
        self.theta_jc = UnitLineEdit(du.TRES, "{unit}")
        self.theta_jb = UnitLineEdit(du.TRES, "{unit}")
        self.theta_jc_bot = UnitLineEdit(du.TRES, "{unit} (exposed pad)")
        self.tj_max = UnitLineEdit(du.TEMP, "{unit}")
        self.heat_margin = UnitLineEdit(du.LENGTH, "{unit} (blank: through its pads)")
        for label, w in (("Power", self.power), ("Package", self.package),
                         ("θJC", self.theta_jc), ("θJB", self.theta_jb),
                         ("θJC bottom", self.theta_jc_bot), ("Tj max", self.tj_max)):
            f.addRow(label, w)
        # Placed parts only: a design part's heat goes in through its real
        # pads. The label carries an ⓘ badge saying what the margin does.
        hm_label = QWidget()
        hl = QHBoxLayout(hm_label)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(3)
        hl.addWidget(QLabel("Heat margin"))
        self.heat_margin_help = HelpBadge(HEAT_MARGIN_HELP)
        hl.addWidget(self.heat_margin_help, 0, Qt.AlignmentFlag.AlignVCenter)
        f.addRow(hm_label, self.heat_margin)
        self._thermal_form = f
        form_lay.addLayout(f)

        form_lay.addWidget(QLabel("<b>Body</b>"))
        # Where the body comes from when it is not the height typed here: the
        # design's 3D model or body, or a STEP model chosen below.
        self.model_info = QLabel("")
        self.model_info.setWordWrap(True)
        self.model_info.hide()
        form_lay.addWidget(self.model_info)
        f = _form()
        self.body_h = UnitLineEdit(du.LENGTH, "{unit} (no 3D model)")
        self.standoff = UnitLineEdit(du.LENGTH, "")
        f.addRow("Body height", self.body_h)
        # The body's length and width (no 3D model): over the package's size
        # and the pads' outline, which on a QFP reaches well past the body.
        self.body_l = UnitLineEdit(du.LENGTH, "{unit} (length)")
        self.body_w = UnitLineEdit(du.LENGTH, "{unit} (width)")
        size_tip = ("The body's length and width, along the part's own x and y, for a part "
                    "with no 3D model. Blank: its package's size, else the outline of its "
                    "pads (on a QFP or a connector that is larger than the body, so the body "
                    "loses heat from too large a top)")
        size_row = QHBoxLayout()
        for w in (self.body_l, self.body_w):
            w.setToolTip(plain(size_tip))
            size_row.addWidget(w, 1)
        size_label = QLabel("Body size")
        size_label.setToolTip(plain(size_tip))
        f.addRow(size_label, size_row)
        f.addRow("Standoff", self.standoff)
        row = QHBoxLayout()
        self.step = QLineEdit()
        self.step_browse = QPushButton("…")
        self.step_browse.setFixedWidth(28)
        self.step_browse.clicked.connect(self._browse)
        row.addWidget(self.step, 1)
        row.addWidget(self.step_browse)
        self.step_label = QLabel("STEP model")
        f.addRow(self.step_label, row)
        #: The body the design gives on its own (fyta.bodies.design_body) and
        #: why a model it names was not used; what the body fields hold while
        #: they are locked (body height, standoff as entered); and the lock
        #: shown: None, "design" (its model or body) or "step" (a STEP model
        #: chosen here). A locked height and standoff are not used, so Apply
        #: leaves them as they were.
        self._design_body = None
        self._design_notes: list[str] = []
        self._entered_body: tuple[float | None, float | None] = (None, None)
        self._body_lock: str | None = None
        self.step.textChanged.connect(self._sync_body_fields)
        self.off = [_spin(-1000, 1000, 0.1, kind=du.LENGTH) for _ in range(3)]
        self.rotm = [_spin(-360, 360, 90, 1) for _ in range(3)]
        for label, ws in (("Offset x, y, z", self.off), ("Rotate x, y, z", self.rotm)):
            r = QHBoxLayout()
            for w in ws:
                r.addWidget(w)
            f.addRow(label, r)
        form_lay.addLayout(f)
        self.note = QLabel("The model's origin is placed at the part's centre, z up from "
                           "the board; offset and rotate it in that frame.")
        self.note.setWordWrap(True)
        form_lay.addWidget(self.note)

        form_lay.addWidget(QLabel("<b>Heatsink</b>"))
        row = QHBoxLayout()
        self.sink_info = QLabel("None")
        self.sink_info.setWordWrap(True)
        self.sink_btn = QPushButton("Heatsink…")
        self.sink_btn.setToolTip("Add, change or remove this part's heatsink")
        self.sink_btn.clicked.connect(self.heatsinkRequested.emit)
        row.addWidget(self.sink_info, 1)
        row.addWidget(self.sink_btn)
        form_lay.addLayout(row)

        btns = QHBoxLayout()
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.clicked.connect(self.applied.emit)
        self.delete_btn = QPushButton("Remove")
        self.delete_btn.setToolTip("Remove this placed part")
        self.delete_btn.clicked.connect(self.deleted.emit)
        btns.addWidget(self.apply_btn)
        btns.addWidget(self.delete_btn)
        form_lay.addLayout(btns)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        form_lay.addWidget(self.status)
        form_lay.addStretch(1)
        self.start_dir = ""
        #: Other editors' forms hosted here (:meth:`add_extra_form`).
        self._extras: list[QWidget] = []
        self.apply_theme()

    def _build_multi_form(self) -> None:
        """The form for a marquee multi-selection (FYPA's fypa/viewer/editor/
        marquee.py ``_populate_multi_editor_form``): the values every part
        has, a ``*`` in each field they differ on, and one Apply writing the
        fields edited to all of them."""
        self.multi_host = QScrollArea()
        self.multi_host.setWidgetResizable(True)
        self.multi_host.setFrameShape(QScrollArea.Shape.NoFrame)
        self.multi_host.setObjectName("EditorFormScroll")
        self.multi_host.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("EditorFormBody")
        ml = QVBoxLayout(body)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(6)
        self.multi_host.setWidget(body)
        self.multi_host.hide()
        self.m_title = QLabel("")
        ml.addWidget(self.m_title)
        self.m_roll = QLabel("")
        self.m_roll.setWordWrap(True)
        ml.addWidget(self.m_roll)
        self.m_note = QLabel(
            f"A field showing <b>{MULTI_MIXED}</b> differs between the selected parts. Apply "
            "writes only the fields you edit; the rest are left as they are on every part.")
        self.m_note.setWordWrap(True)
        ml.addWidget(self.m_note)
        self.m_warn = QLabel("")
        self.m_warn.setWordWrap(True)
        ml.addWidget(self.m_warn)
        ml.addWidget(QLabel("<b>Thermal</b>"))
        f = _form()
        self.m_power = _num_edit("e.g. 0.8 or 800mW")
        self.m_power.setToolTip("Each selected part's own power (not shared between them): "
                                "0.5 W on four parts adds 2 W.")
        self.m_package = QComboBox()
        self.m_theta_jc = UnitLineEdit(du.TRES, "{unit}")
        self.m_theta_jb = UnitLineEdit(du.TRES, "{unit}")
        self.m_theta_jc_bot = UnitLineEdit(du.TRES, "{unit} (exposed pad)")
        self.m_tj_max = UnitLineEdit(du.TEMP, "{unit}")
        for label, w in (("Power", self.m_power), ("Package", self.m_package),
                         ("θJC", self.m_theta_jc), ("θJB", self.m_theta_jb),
                         ("θJC bottom", self.m_theta_jc_bot), ("Tj max", self.m_tj_max)):
            f.addRow(label, w)
        ml.addLayout(f)
        ml.addWidget(QLabel("<b>Body</b>"))
        f = _form()
        self.m_body_h = UnitLineEdit(du.LENGTH, "{unit} (no 3D model)")
        self.m_standoff = UnitLineEdit(du.LENGTH, "{unit}")
        f.addRow("Body height", self.m_body_h)
        f.addRow("Standoff", self.m_standoff)
        ml.addLayout(f)
        #: Field (a PartSetup attribute) -> its line edit.
        self._m_edits: dict[str, QLineEdit] = {
            "power_w": self.m_power, "theta_jc": self.m_theta_jc,
            "theta_jb": self.m_theta_jb, "theta_jc_bot": self.m_theta_jc_bot,
            "tj_max_c": self.m_tj_max, "body_height_mm": self.m_body_h,
            "standoff_mm": self.m_standoff}
        #: The fields edited since the parts were shown.
        self._m_dirty: set[str] = set()
        for k, w in self._m_edits.items():
            w.textEdited.connect(lambda *_a, k=k: self._m_dirty.add(k))
        self.m_package.activated.connect(lambda *_a: self._m_dirty.add("package"))
        self.m_apply_btn = QPushButton("Apply")
        self.m_apply_btn.clicked.connect(self.applied.emit)
        ml.addWidget(self.m_apply_btn)
        self.m_status = QLabel("")
        self.m_status.setWordWrap(True)
        ml.addWidget(self.m_status)
        ml.addStretch(1)

    def _build_view_form(self) -> None:
        """The read-only details shown out of editor mode: the part's values
        as text (no fields to type in), and an Edit button that opens editor
        mode on it. The rows are built for each part by :meth:`show_view`."""
        self.view_host = QScrollArea()
        self.view_host.setWidgetResizable(True)
        self.view_host.setFrameShape(QScrollArea.Shape.NoFrame)
        self.view_host.setObjectName("EditorFormScroll")
        self.view_host.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("EditorFormBody")
        self._view_lay = QVBoxLayout(body)
        self._view_lay.setContentsMargins(0, 0, 0, 0)
        self._view_lay.setSpacing(6)
        self.view_host.setWidget(body)
        self.view_host.hide()
        self.v_title = QLabel("")
        self._view_lay.addWidget(self.v_title)
        self.v_rows = QWidget()
        self._view_lay.addWidget(self.v_rows)
        self.edit_btn = QPushButton("Edit")
        self.edit_btn.setToolTip(plain(_VIEW_EDIT_TIP))
        self.edit_btn.clicked.connect(self.editRequested.emit)
        self._view_lay.addWidget(self.edit_btn)
        self._view_lay.addStretch(1)
        #: Label -> value text of the part shown (for tests).
        self.v_values: dict[str, str] = {}

    def show_view(self, designator: str, placed: bool,
                  sections: list[tuple[str, list[tuple[str, str]]]]) -> None:
        """One part, read only: *sections* are ``(heading, [(label, value),
        ...])`` (:func:`part_details`)."""
        kind = "Placed part" if placed else "Component"
        self.show_details(_VIEW_HEADING, "", f"{kind} <b>{html.escape(designator)}</b>",
                          sections, _VIEW_EDIT_TIP)

    def show_details(self, heading: str, hint: str, title: str,
                     sections: list[tuple[str, list[tuple[str, str]]]],
                     edit_tip: str) -> None:
        """Something's values read only (a part's, the air region's): the
        panel's *heading* and *hint*, a *title* line (HTML), *sections* of
        ``(heading, [(label, value), ...])`` as text, and the Edit button
        with *edit_tip*."""
        self.heading.setText(heading)
        self.hint.setText(hint)
        self.hint.setVisible(bool(hint))
        self.v_title.setText(title)
        self.edit_btn.setToolTip(plain(edit_tip))
        rows = QWidget()
        rl = QVBoxLayout(rows)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(6)
        muted = f"color: {_T()['fg_muted']};"
        self.v_values = {}
        for heading, items in sections:
            rl.addWidget(QLabel(f"<b>{html.escape(heading)}</b>"))
            f = _form()
            for label, value in items:
                val = QLabel(value or _NONE)
                val.setTextFormat(Qt.TextFormat.PlainText)
                val.setWordWrap(True)
                val.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                if not value:
                    val.setStyleSheet(muted)
                f.addRow(plain(label), val)
                self.v_values[label] = value
            rl.addLayout(f)
        self._view_lay.replaceWidget(self.v_rows, rows)
        self.v_rows.deleteLater()
        self.v_rows = rows
        self._idle_fill.hide()
        self.board_box.hide()
        self.form_host.hide()
        self.hide_multi()
        self._hide_extras()
        self.view_host.show()

    def hide_view(self) -> None:
        self.view_host.hide()

    # --- forms of other editors (the air region's) --------------------------------

    def add_extra_form(self, w: QWidget) -> None:
        """Host another editor's form (shown by :meth:`show_extra`), above
        the idle filler."""
        lay = self.layout()
        assert isinstance(lay, QVBoxLayout)
        lay.insertWidget(lay.indexOf(self._idle_fill), w, 1)
        w.hide()
        self._extras.append(w)

    def show_extra(self, w: QWidget, heading: str, hint: str = "") -> None:
        """Show *w* (an :meth:`add_extra_form` form) alone in the panel."""
        self.heading.setText(heading)
        self.hint.setText(hint)
        self.hint.setVisible(bool(hint))
        self.hide_view()
        self.hide_multi()
        self.form_host.hide()
        self.board_box.hide()
        self._idle_fill.hide()
        self._hide_extras()
        w.show()

    def _hide_extras(self) -> None:
        for w in self._extras:
            w.hide()
        self.hint.show()

    def show_multi(self, designators: list[str], setups: list[PartSetup],
                   n_sinks_mode: int = 0) -> None:
        """Several parts: the fields they share, ``*`` where they differ."""
        from fyta.viewer.fypa_copies.editor_multiselect import MIXED, merge_values
        self.heading.setText(_EDITOR_HEADING)
        self.hide_view()
        self._hide_extras()
        n = len(designators)
        self.m_title.setText(f"<b>{n} parts selected</b>")
        self.m_roll.setText(html.escape(", ".join(designators)))
        self.hint.setText("Drag a box round parts to select them: upward takes parts wholly "
                          "inside, downward every part it touches (Shift adds, Ctrl toggles); "
                          "click one part to edit it alone.")
        self.m_warn.setVisible(n_sinks_mode > 0)
        if n_sinks_mode:
            self.m_warn.setText(
                f"<span style='color:{_T()['warn']};'>{n_sinks_mode} of these take their "
                "power from their supply rails (the Parts tab's sinks): Power is not used for "
                "them.</span>")
        vals = {k: merge_values([getattr(s, k) for s in setups]) for k in MULTI_FIELDS}
        for k, w in self._m_edits.items():
            v = vals[k]
            if isinstance(w, UnitLineEdit):
                w.set_si(None if v is MIXED else v)
                if v is MIXED:
                    w.setText(MULTI_MIXED)
            else:
                w.setText(MULTI_MIXED if v is MIXED else _fmt(v))
        pk = vals["package"]
        self.m_package.clear()
        if pk is MIXED:
            self.m_package.addItem(MULTI_MIXED, MIXED_DATA)
        self.m_package.addItem("(none)", "")
        for name in sorted(mt.packages()):
            self.m_package.addItem(name, name)
        self.m_package.setCurrentIndex(
            0 if pk is MIXED else max(self.m_package.findData(pk or ""), 0))
        self.m_apply_btn.setText(f"Apply to {n}")
        self.m_status.setText("")
        self._m_dirty = set()
        self._idle_fill.hide()
        self.board_box.hide()
        self.form_host.hide()
        self.multi_host.show()

    def hide_multi(self) -> None:
        self.multi_host.hide()
        self._m_dirty = set()

    def _m_edited(self) -> set[str]:
        """The fields edited and not left on ``*``."""
        out = set()
        for k in self._m_dirty:
            if k == "package":
                if self.m_package.currentData() != MIXED_DATA:
                    out.add(k)
            elif self._m_edits[k].text().strip() != MULTI_MIXED:
                out.add(k)
        return out

    def multi_dirty(self) -> bool:
        return self.multi_host.isVisibleTo(self) and bool(self._m_edited())

    def discard_multi_edits(self) -> None:
        self._m_dirty = set()

    def multi_edits(self) -> dict[str, object] | None:
        """The fields edited, field -> value (None: cleared on every part);
        None when one is not a value, said in the status line."""
        out: dict[str, object] = {}
        for k in sorted(self._m_edited()):
            if k == "package":
                out[k] = self.m_package.currentData() or None
                continue
            w = self._m_edits[k]
            if k == "power_w":
                text = w.text().strip()
                v = _opt(text, "W")
                if text and v is None:
                    self.set_status(self.m_status, "Power must be a value, e.g. 0.8 or "
                                    "800mW, or blank to clear it on every part.")
                    return None
                out[k] = v
                continue
            try:
                out[k] = cast(UnitLineEdit, w).si()
            except ValueError:
                self.set_status(self.m_status, f"{MULTI_FIELDS[k]} must be a value, or blank "
                                "to clear it on every part.")
                return None
        return out

    def apply_theme(self) -> None:
        """FYPA's ``_apply_editor_panel_theme``: the panel's background, its
        inputs themed (else they take the platform's white boxes), and the
        hint, note and status muted. FYTA's panel also has spin boxes and
        combo boxes, given the same input look."""
        t = _T()
        inputs = "QLineEdit, QDoubleSpinBox, QComboBox"
        self.setStyleSheet(
            f"QWidget#EditorSidePanel {{ background-color: {t['bg']}; }}"
            f"QScrollArea#EditorFormScroll, QWidget#EditorFormBody {{"
            f"            background-color: {t['bg']}; }}"
            f"{inputs} {{ background-color: {t['bg_input']};"
            f"            color: {t['fg']};"
            f"            border: 1px solid {t['border']};"
            f"            padding: 2px 4px;"
            f"            selection-background-color: {t['bg_selection']}; }}"
            f"QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus {{"
            f"            border: 1px solid {t['accent']}; }}"
            f"QLineEdit {{ placeholder-text-color: {t['fg_hint']}; }}")
        muted = f"color: {t['fg_muted']};"
        self.hint.setStyleSheet(muted)
        self.board_note.setStyleSheet(f"{muted} font-size: 8pt;")
        self.board_spread.status.setStyleSheet(f"{muted} font-size: 8pt;")
        self.note.setStyleSheet(f"{muted} font-size: 8pt;")
        self.status.setStyleSheet(f"{muted} font-size: 8pt;")
        for lbl in (self.m_roll, self.m_note, self.m_status):
            lbl.setStyleSheet(f"{muted} font-size: 8pt;")

    @staticmethod
    def set_status(label: QLabel, text: str, ok: bool = False) -> None:
        """Show ``text`` on a status line: pastel green once an edit has been
        applied (``ok``), muted otherwise (prompts and errors)."""
        t = _T()
        label.setStyleSheet(f"color: {t['ok_pastel' if ok else 'fg_muted']}; font-size: 8pt;")
        label.setText(plain(text))

    def clear(self) -> None:
        """No selection: the title and the hint only (FYPA's idle panel)."""
        self.heading.setText(_EDITOR_HEADING)
        self.hint.setText(_DEFAULT_HINT)
        self.hide_view()
        self.hide_multi()
        self._hide_extras()
        self.form_host.hide()
        self.board_box.show()
        self._idle_fill.show()
        self.status.setText("")

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "STEP Model", self.start_dir,
                                              "STEP models (*.step *.stp *.STEP *.STP)")
        if path:
            self.step.setText(path)

    def show_part(self, designator: str, placed: PlacedPart | None, comp,
                  setup: PartSetup, design_part_number: str = "", design_body=None,
                  design_notes: list[str] | tuple[str, ...] = (),
                  design_size: tuple[float, float] | None = None) -> None:
        """Fill the form for one part. *design_body* is the body the design
        gives it on its own (:func:`fyta.bodies.design_body`; None: none),
        *design_notes* why a model the design names was not used,
        *design_size* a design part's body width and height in its own frame
        (:func:`body_size`; None: not known)."""
        kind = "Placed part" if placed is not None else "Component"
        self.heading.setText(_EDITOR_HEADING)
        self.hide_view()
        self._hide_extras()
        self.title.setText(f"{kind} <b>{html.escape(designator)}</b>")
        self.hint.setText("Placed by hand: its pads are the copper under it. Drag it to "
                          "move it." if placed is not None else "")
        self.hint.setVisible(placed is not None)
        self._idle_fill.hide()
        self.board_box.hide()
        self.hide_multi()
        self.form_host.show()
        for w in self._placement_fields:
            w.setEnabled(placed is not None)
        self._design_pn = design_part_number
        self.pn.setPlaceholderText("none found in the design")
        self.pn.setText(setup.part_number or design_part_number)
        self._style_pn()
        self.delete_btn.setVisible(placed is not None)
        self._thermal_form.setRowVisible(self.heat_margin, placed is not None)
        if placed is not None:
            self.des.setText(placed.designator)
            self.side.setCurrentIndex(1 if placed.side == "BOTTOM" else 0)
            self.size_w.setSpecialValueText("")
            self.size_h.setSpecialValueText("")
            for w, v in ((self.pos_x, placed.x_mm), (self.pos_y, placed.y_mm), (self.size_w, placed.w_mm),
                         (self.size_h, placed.h_mm), (self.rot, placed.rotation_deg)):
                w.setValue(v)
        elif comp is not None:
            self.des.setText(designator)
            self.side.setCurrentIndex(1 if str(comp.layer_name).upper().startswith("B") else 0)
            self.pos_x.setValue(comp.center.x)
            self.pos_y.setValue(comp.center.y)
            self.rot.setValue(comp.rotation_deg)
        if placed is None:
            # A design part's body as the model has it (its package's size, or
            # its pads' extent); blank, not the last part's, when not known.
            w, h = design_size if design_size is not None else (None, None)
            for spin, v in ((self.size_w, w), (self.size_h, h)):
                spin.setSpecialValueText("" if v is not None else " ")
                spin.setValue(v if v is not None else spin.minimum())
        self.power.setText(_fmt(setup.power_w))
        i = self.package.findData(setup.package or "")
        self.package.setCurrentIndex(max(i, 0))
        self.theta_jc.set_si(setup.theta_jc)
        self.theta_jb.set_si(setup.theta_jb)
        self.theta_jc_bot.set_si(setup.theta_jc_bot)
        self.tj_max.set_si(setup.tj_max_c)
        self.heat_margin.set_si(setup.heat_margin_mm)
        self._design_body = design_body
        prefix = f"{designator}: "
        self._design_notes = [n[len(prefix):] if n.startswith(prefix) else n
                              for n in design_notes]
        self._body_lock = None
        self._entered_body = (setup.body_height_mm, setup.standoff_mm)
        self.body_h.set_si(setup.body_height_mm)
        self.standoff.set_si(setup.standoff_mm)
        size = list(setup.body_size_mm) if len(setup.body_size_mm) == 2 else [None, None]
        self.body_l.set_si(size[0])
        self.body_w.set_si(size[1])
        self.step.blockSignals(True)
        self.step.setText(setup.step_model or "")
        self.step.blockSignals(False)
        from fyta.heatsinks import Heatsink
        hs = Heatsink.from_dict(setup.heatsink) if setup.heatsink else None
        self.sink_info.setText(plain(hs.describe() if hs is not None else "None"))
        for ws, vals in ((self.off, setup.step_offset), (self.rotm, setup.step_rotate)):
            for w, v in zip(ws, list(vals or ()) + [0.0] * (3 - len(vals or ())), strict=True):
                w.setValue(v)
        self._sync_body_fields()

    def _sync_body_fields(self) -> None:
        """Lock the body height and standoff when they would not be used:
        the design has a 3D model or body (it comes before a height typed
        here), or a STEP model is chosen here (it comes before both). Shown
        locked: the design's own height and standoff, or blank for a STEP
        model (read when the board is drawn). Offset and rotate move only a
        STEP model chosen here, so they are open only with one."""
        has_step = bool(self.step.text().strip())
        db = self._design_body
        lock = "step" if has_step else ("design" if db is not None else None)
        if lock != self._body_lock:
            if self._body_lock is None:
                # Leaving the open state: keep what was typed for coming back.
                self._entered_body = (self.body_h.si_or_none(), self.standoff.si_or_none())
            if lock is None:
                self.body_h.set_si(self._entered_body[0])
                self.standoff.set_si(self._entered_body[1])
            elif db is not None and lock == "design":
                self.body_h.set_si(round(db.height_mm, 3))
                self.standoff.set_si(None if db.gap_assumed else round(db.z_bottom_mm, 3))
            else:
                self.body_h.set_si(None)
                self.standoff.set_si(None)
            self._body_lock = lock
        assumed = du.number(0.1, du.LENGTH, ".1f")
        if lock == "step":
            self.body_h.set_placeholder("{unit} (from the STEP model)")
            self.standoff.set_placeholder("{unit} (from the STEP model)")
        elif lock == "design":
            self.standoff.set_placeholder(f"{{unit}} (not in the design: {assumed} assumed)")
        else:
            self.body_h.set_placeholder("{unit} (no 3D model)")
            self.standoff.set_placeholder(f"{{unit}} (unknown: {assumed} assumed)")
        for w in (self.body_h, self.standoff, self.body_l, self.body_w):
            w.setEnabled(lock is None)
        for w in (*self.off, *self.rotm):
            w.setEnabled(has_step)

        what = ""
        if db is not None:
            from fyta.bodies import SOURCE_DESIGN_MODEL
            if db.source == SOURCE_DESIGN_MODEL:
                name = ("embedded in the design file" if db.model == "embedded model"
                        else Path(db.model).name)
                what = f"3D model imported from the design ({html.escape(name)})"
                kind = "model"
            else:
                what = "3D body from the design (extruded, no model)"
                kind = "3D body"
            self.step_label.setText("Replace with")
            self.step.setPlaceholderText(f"blank: the design's {kind} is used")
            self.step_browse.setToolTip(plain(f"Choose a STEP model to use instead of the design's "
                                        f"{kind}"))
        else:
            self.step_label.setText("STEP model")
            self.step.setPlaceholderText("STEP model (.step / .stp)")
            self.step_browse.setToolTip("Choose a STEP model for the part's body")
        if has_step and db is not None:
            info = (f"{what}, replaced by the STEP model below: the body, its height and "
                    "standoff come from that.")
        elif has_step:
            info = "The body, its height and standoff come from the STEP model below."
        elif db is not None:
            info = f"{what}. Its height and standoff are used; they are not entered here."
        elif self._design_notes:
            info = ("The design names a 3D model that could not be used: "
                    f"{html.escape(self._design_notes[0])} The height and standoff below "
                    "are used instead.")
        else:
            info = ""
        self.model_info.setText(info)
        self.model_info.setVisible(bool(info))
        if has_step:
            self.note.setText("The model's origin is placed at the part's centre, z up from "
                              "the board; offset and rotate it in that frame.")
        elif db is not None:
            self.note.setText("Offset and rotate move only a STEP model chosen here, not the "
                              "design's.")
        else:
            self.note.setText("A STEP model's origin is placed at the part's centre, z up "
                              "from the board; offset and rotate it in that frame.")

    def entered_part_number(self) -> str | None:
        """The part number typed over the design's (None: the design's,
        when the field holds it or is blank)."""
        text = self.pn.text().strip()
        return None if not text or text == self._design_pn.strip() else text

    def _style_pn(self) -> None:
        """Say in the tooltip whether the part number is the design's or
        typed (shown plain either way, as on the Parts tab)."""
        from_design = bool(self._design_pn) and self.entered_part_number() is None
        self.pn.setToolTip(
            ("From the design" if from_design else "The manufacturer part number")
            + ": the design's comes from the parameters named in Settings > Import heading "
              "names > Part number (first match wins). Type another to use it instead; "
              "clear the field to go back to the design's.")

    def _fields(self) -> dict[str, QWidget]:
        return {"des": self.des, "pn": self.pn, "side": self.side, "x": self.pos_x, "y": self.pos_y,
                "w": self.size_w, "h": self.size_h, "rot": self.rot, "power": self.power,
                "package": self.package, "theta_jc": self.theta_jc, "theta_jb": self.theta_jb,
                "theta_jc_bot": self.theta_jc_bot, "tj_max": self.tj_max,
                "heat_margin": self.heat_margin, "body_h": self.body_h,
                "body_l": self.body_l, "body_w": self.body_w,
                "standoff": self.standoff, "step": self.step,
                **{f"off{i}": w for i, w in enumerate(self.off)},
                **{f"rotm{i}": w for i, w in enumerate(self.rotm)}}

    def values(self) -> dict[str, object]:
        """What the form holds now, to tell whether it was edited."""
        out: dict[str, object] = {}
        for k, w in self._fields().items():
            if isinstance(w, UnitLineEdit):
                # The value, so the same value in other units is no edit; text
                # that is not a value yet stays text.
                try:
                    out[k] = w.si()
                except ValueError:
                    out[k] = ("text", w.text())
            elif isinstance(w, QLineEdit):
                out[k] = w.text()
            elif isinstance(w, QComboBox):
                out[k] = w.currentIndex()
            elif isinstance(w, QDoubleSpinBox):
                out[k] = w.value()
        if self._body_lock is not None:
            # Locked fields show the design's or nothing: what counts is
            # what was entered.
            out["body_h"], out["standoff"] = self._entered_body
        return out

    def set_values(self, vals: dict[str, object]) -> None:
        fields = self._fields()
        for k, v in vals.items():
            w = fields[k]
            if k in ("body_h", "standoff") and self._body_lock is not None:
                # Locked: what was entered, shown again when unlocked.
                h, so = self._entered_body
                num = None if isinstance(v, tuple) else cast("float | None", v)
                self._entered_body = (num, so) if k == "body_h" else (h, num)
                continue
            if isinstance(w, UnitLineEdit):
                if isinstance(v, tuple):
                    w.setText(str(v[1]))
                else:
                    w.set_si(cast("float | None", v))
            elif isinstance(w, QLineEdit):
                w.setText(str(v))
            elif isinstance(w, QComboBox):
                w.setCurrentIndex(cast(int, v))
            elif isinstance(w, QDoubleSpinBox):
                w.setValue(cast(float, v))

    def placed_part(self, old: PlacedPart) -> PlacedPart:
        return PlacedPart(designator=self.des.text().strip() or old.designator,
                          x_mm=self.pos_x.value(), y_mm=self.pos_y.value(), w_mm=self.size_w.value(),
                          h_mm=self.size_h.value(), rotation_deg=self.rot.value(),
                          side="BOTTOM" if self.side.currentIndex() == 1 else "TOP",
                          footprint=old.footprint, value=old.value, mpn=old.mpn,
                          origin=old.origin)

    def setup(self, old: PartSetup) -> PartSetup:
        """*old* with the panel's values; a changed field loses its
        data-sheet mark (as on the Parts tab)."""
        s = PartSetup.from_dict(old.to_dict())
        new = {
            "power_w": _opt(self.power.text(), "W"),
            "package": self.package.currentData() or None,
            "theta_jc": self.theta_jc.si_or_none(),
            "theta_jb": self.theta_jb.si_or_none(),
            "theta_jc_bot": self.theta_jc_bot.si_or_none(),
            "tj_max_c": self.tj_max.si_or_none(),
            "heat_margin_mm": self.heat_margin.si_or_none(),
            "body_height_mm": self.body_h.si_or_none(),
            "standoff_mm": self.standoff.si_or_none(),
            "step_model": self.step.text().strip() or None,
            "part_number": self.entered_part_number(),
        }
        bl, bw = self.body_l.si_or_none(), self.body_w.si_or_none()
        new["body_size_mm"] = [bl, bw] if bl and bw and bl > 0 and bw > 0 else []
        if self._body_lock is not None:
            # Not used while locked (a model gives them): kept as entered.
            del new["body_height_mm"], new["standoff_mm"], new["body_size_mm"]
        for k, v in new.items():
            if getattr(s, k) != v:
                setattr(s, k, v)
                s.auto.pop(k, None)
        off = [w.value() for w in self.off]
        rot = [w.value() for w in self.rotm]
        s.step_offset = off if any(off) else []
        s.step_rotate = rot if any(rot) else []
        return s


def body_size(body, rotation_deg: float) -> tuple[float, float] | None:
    """Width and height of a part's *body* outline (board coordinates,
    turned with the part by *rotation_deg*) in the part's own frame; None
    for no outline."""
    if body is None or body.is_empty:
        return None
    from shapely import affinity
    x0, y0, x1, y1 = affinity.rotate(body, -rotation_deg, origin="centroid").bounds
    return x1 - x0, y1 - y0


def heat_path(rp: ResolvedPart, placed: bool) -> str:
    """How a run takes *rp*'s heat into the board, as :mod:`fyta.thermal.build`
    does: its package model, a placed part's heat area, or else the pad tie,
    named as the fallback it is."""
    from fyta.thermal.fem import PAD_TIE_K_PER_W
    if rp.two_resistor:
        board = ("θJB to its pads (θJC bottom to its exposed pad, if it has one)"
                 if rp.theta_jc_bot is not None else "θJB to its pads")
        return f"Package model: {board}, θJC to its case"
    if placed and rp.heat_margin_mm is not None:
        return "Spread over its body inset by the heat margin"
    return (f"Default fallback: its pads tied together by {PAD_TIE_K_PER_W:g} K/W, "
            "as it has no θJC and θJB")


def part_details(placed: PlacedPart | None, comp, setup: PartSetup,
                 design_part_number: str = "", design_body=None,
                 design_notes: list[str] | tuple[str, ...] = (),
                 design_size: tuple[float, float] | None = None,
                 designator: str = "", resolved: ResolvedPart | None = None,
                 ) -> list[tuple[str, list[tuple[str, str]]]]:
    """What the read-only panel shows for one part, as the editor's form
    has it: ``[(heading, [(label, value), ...]), ...]``, a value ``""``
    where there is none. The arguments are :meth:`PartPanel.show_part`'s;
    *resolved* (the part as a run takes it) adds how its heat reaches the
    board."""
    def rot(v: float) -> str:
        return f"{v:g}°"

    place: list[tuple[str, str]] = [
        ("Part number", setup.part_number or design_part_number)]
    if placed is not None:
        place += [("Side", "Bottom" if placed.side == "BOTTOM" else "Top"),
                  ("Position", du.fmt_xy(placed.x_mm, placed.y_mm, ".2f")),
                  ("Size", du.fmt_dims((placed.w_mm, placed.h_mm), du.LENGTH, ".2f")),
                  ("Rotation", rot(placed.rotation_deg))]
    elif comp is not None:
        bottom = str(comp.layer_name).upper().startswith("B")
        place += [("Side", "Bottom" if bottom else "Top"),
                  ("Position", du.fmt_xy(comp.center.x, comp.center.y, ".2f"))]
        if design_size is not None:
            place.append(("Size", du.fmt_dims(design_size, du.LENGTH, ".2f")))
        place.append(("Rotation", rot(comp.rotation_deg)))

    if setup.mode == POWER_SINKS:
        total, _ = sinks_power(setup.sinks)
        if not setup.sinks:
            power = "From its supply rails: none entered"
        elif total is None:
            power = "From its supply rails: total not known"
        else:
            power = f"{total:.4g} W from its supply rails"
    else:
        power = "" if setup.power_w is None else f"{setup.power_w:g} W"
    thermal = [("Power", power), ("Package", setup.package or ""),
               ("θJC", du.fmt_g(setup.theta_jc, du.TRES)),
               ("θJB", du.fmt_g(setup.theta_jb, du.TRES)),
               ("θJC bottom", du.fmt_g(setup.theta_jc_bot, du.TRES)),
               ("Tj max", du.fmt_g(setup.tj_max_c, du.TEMP))]
    if placed is not None:
        thermal.append(("Heat margin", du.fmt_g(setup.heat_margin_mm, du.LENGTH)
                        or "None: through its pads"))
    if resolved is not None:
        thermal.append(("Heat path", heat_path(resolved, placed is not None)))

    assumed = du.fmt(0.1, du.LENGTH, ".1f")
    db = design_body
    if setup.step_model:
        body = [("STEP model", Path(setup.step_model).name),
                ("Body height", "From the STEP model"), ("Standoff", "From the STEP model")]
        if any(setup.step_offset or ()):
            body.append(("Offset x, y, z", du.fmt_dims(setup.step_offset, du.LENGTH, "g", ", ")))
        if any(setup.step_rotate or ()):
            body.append(("Rotate x, y, z", ", ".join(rot(a) for a in setup.step_rotate)))
        if db is not None:
            body.append(("Replaces", "The design's 3D model or body"))
    elif db is not None:
        from fyta.bodies import SOURCE_DESIGN_MODEL
        if db.source == SOURCE_DESIGN_MODEL:
            what = ("Embedded in the design file" if db.model == "embedded model"
                    else Path(db.model).name)
        else:
            what = "Extruded from the design (no model)"
        body = [("3D model", what),
                ("Body height", du.fmt_g(round(db.height_mm, 3), du.LENGTH)),
                ("Standoff", f"Not in the design: {assumed} assumed" if db.gap_assumed
                 else du.fmt_g(round(db.z_bottom_mm, 3), du.LENGTH))]
    else:
        size = (du.fmt_dims(tuple(setup.body_size_mm), du.LENGTH, "g", " × ")
                if len(setup.body_size_mm) == 2 else "")
        body = [("3D model", "None"),
                ("Body height", du.fmt_g(setup.body_height_mm, du.LENGTH)),
                ("Body size", size or "The package's, else the pads' outline"),
                ("Standoff", du.fmt_g(setup.standoff_mm, du.LENGTH)
                 or f"Unknown: {assumed} assumed")]
        if design_notes:
            prefix = f"{designator}: "
            note = design_notes[0]
            body.append(("Design model", "Not used: "
                         + (note[len(prefix):] if prefix and note.startswith(prefix) else note)))

    from fyta.heatsinks import Heatsink
    hs = Heatsink.from_dict(setup.heatsink) if setup.heatsink else None
    sink = [("Heatsink", hs.describe() if hs is not None else "None")]
    return [("Placement", place), ("Thermal", thermal), ("Body", body), ("Heatsink", sink)]


class PartEditor(QObject):
    """Editor mode for *window* (a :class:`fyta.viewer.window.FytaWindow`).

    Out of editor mode a part clicked on the board opens the same panel read
    only (:meth:`view_part`); its Edit button, or E, enters editor mode with
    that part selected."""

    #: The project's placed parts or part setups changed.
    edited = Signal()

    def __init__(self, window) -> None:
        super().__init__(window)
        self.win = window
        v = window.view.viewer
        self.viewer = v
        self.active = False
        self.selected: str | None = None
        #: A marquee multi-selection (two or more parts; else empty and
        #: :attr:`selected` holds the one part).
        self.multi: list[str] = []
        #: Out of editor mode: the part shown read only in the panel (None:
        #: the panel is closed).
        self.viewing: str | None = None
        # The form's values as last shown for the selection: edits not yet
        # applied are what differs from them.
        self._baseline: dict[str, object] | None = None
        def qss(_theme: dict[str, str]) -> str:
            # These controls have white icons and sit on the always-dark board canvas.
            t = palette_for("dark", current_colour_scheme())
            return _BTN_QSS % {"border": t["border"], "bg": t["bg"], "hover": t["border"],
                               "accent": "#9cc3ff"}
        self.toggle_btn = QToolButton(v)
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setIcon(_editmode_icon())
        self.toggle_btn.setIconSize(QSize(20, 20))
        self.toggle_btn.setFixedSize(_BTN, _BTN)
        self.toggle_btn.setToolTip("Editor mode (E): place parts by hand, and give any part "
                                   "a STEP model for its body")
        themed_style(self.toggle_btn, qss)
        self.toggle_btn.toggled.connect(self.set_active)
        self.place_btn = QToolButton(v)
        self.place_btn.setCheckable(True)
        self.place_btn.setIcon(_place_icon())
        self.place_btn.setIconSize(QSize(20, 20))
        self.place_btn.setFixedSize(_BTN, _BTN)
        self.place_btn.setToolTip("Place Part (P): drag a rectangle on the board. Its pads "
                                  "are the copper under it, on the side shown.")
        themed_style(self.place_btn, qss)
        self.place_btn.toggled.connect(self._on_place_armed)
        self.place_btn.hide()
        self.contact_btn = QToolButton(v)
        self.contact_btn.setCheckable(True)
        self.contact_btn.setIcon(_contact_icon())
        self.contact_btn.setIconSize(QSize(20, 20))
        self.contact_btn.setFixedSize(_BTN, _BTN)
        self.contact_btn.setToolTip("Place Chassis Contact: drag a rectangle on the board, on "
                                    "the face shown. Set its temperature or contact resistance "
                                    "on the Conditions tab.")
        themed_style(self.contact_btn, qss)
        self.contact_btn.toggled.connect(self._on_contact_armed)
        self.contact_btn.hide()
        self.coin_btn = QToolButton(v)
        self.coin_btn.setCheckable(True)
        self.coin_btn.setIcon(_coin_icon())
        self.coin_btn.setIconSize(QSize(20, 20))
        self.coin_btn.setFixedSize(_BTN, _BTN)
        self.coin_btn.setToolTip("Place Copper Coin: drag a rectangle on the board for a solid "
                                 "copper block through its whole thickness. Set its metal and "
                                 "bond on the Conditions tab's Copper coins page.")
        themed_style(self.coin_btn, qss)
        self.coin_btn.toggled.connect(self._on_coin_armed)
        self.coin_btn.hide()
        # A sandbox board's Place Copper: a copper rectangle on the layer
        # shown (fyta.importers.sandbox pours).
        self.copper_btn = QToolButton(v)
        self.copper_btn.setCheckable(True)
        self.copper_btn.setIcon(_copper_icon())
        self.copper_btn.setIconSize(QSize(20, 20))
        self.copper_btn.setFixedSize(_BTN, _BTN)
        self.copper_btn.setToolTip("Place Copper (C): drag a rectangle on the board for a "
                                   "copper pour on the layer shown. File > Edit Sandbox Board… "
                                   "lists the pours, to change or delete them.")
        themed_style(self.copper_btn, qss)
        self.copper_btn.toggled.connect(self._on_copper_armed)
        self.copper_btn.hide()
        # The snap grid (fyta.viewer.snap_grid): this button turns it on or
        # off, right-click or Ctrl+G opens its spacing menu.
        from fyta.viewer.snap_grid import GridControl
        self.grid = GridControl(self)
        self.grid.changed.connect(self._on_grid_changed)
        self.grid_btn = QToolButton(v)
        self.grid_btn.setCheckable(True)
        self.grid_btn.setChecked(self.grid.on)
        self.grid_btn.setIcon(_grid_icon())
        self.grid_btn.setIconSize(QSize(20, 20))
        self.grid_btn.setFixedSize(_BTN, _BTN)
        themed_style(self.grid_btn, qss)
        self.grid_btn.toggled.connect(self.grid.set_on)
        self.grid_btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.grid_btn.customContextMenuRequested.connect(
            lambda pos: self.grid.popup(self.grid_btn.mapToGlobal(pos), self.grid_btn))
        self.grid_btn.hide()
        self._refresh_grid_tooltip()
        # The placed part being dragged: (designator, its centre and the
        # cursor at the press), so it moves in whole grid steps.
        self._drag: tuple[str, float, float, float, float] | None = None
        v.editorMarqueeMoved.connect(self._on_band_moved)
        v.mouseHoveredAt.connect(self._on_hover)
        self.panel = PartPanel(v)
        self.panel.hide()
        self.panel.applied.connect(self.apply)
        self.panel.deleted.connect(self.delete)
        self.panel.heatsinkRequested.connect(self._on_heatsink)
        self.panel.editRequested.connect(lambda: self.set_active(True))
        self.panel.board_spread.edited.connect(lambda vals: self.win.set_spread(vals))
        self.panel.leftEdgeResized.connect(self._on_panel_resized)
        self.panel_w = _PANEL_W
        self.collapsed = False
        # FYPA's collapse / resize handle on the panel's left edge.
        self.handle = SidebarToggleButton(v, mirrored=True)
        self.handle.setToolTip("Drag to resize the editor panel · Click to collapse / "
                               "expand (Shift+B)")
        self.handle.clicked.connect(self.toggle_panel)
        self.handle.pressed.connect(lambda: setattr(self, "_drag_w", self.panel.width()))
        self.handle.resizedBy.connect(
            lambda d: self._on_panel_resized(getattr(self, "_drag_w", self.panel_w) - int(d)))
        self.handle.hide()
        v.editorMarqueeSelected.connect(self._on_marquee)
        v.editorDragStarted.connect(self._on_drag_start)
        v.editorDragMoved.connect(self._on_drag_move)
        v.editorDragReleased.connect(self._on_drag_end)
        v.set_editor_drag_hit_test(self._hit_placed)
        window.view.redrawn.connect(self.position)
        # The air region round the board: selected and dragged by its walls,
        # its form in this panel (fyta.viewer.region_editor).
        from fyta.viewer.region_editor import RegionEditor
        self.region = RegionEditor(window, self)
        self.position()

    # --- layout ---------------------------------------------------------------------

    def position(self) -> None:
        """The editor buttons pinned to the view's top-left corner, as in
        FYPA (the viewer's text chip is in the bottom-right corner); the panel
        on the right edge, the text and legend moved clear of it (FYPA's
        legend inset)."""
        v = self.viewer
        self.toggle_btn.move(8, 8)
        self.place_btn.move(8, 8 + _BTN + 6)
        self.contact_btn.move(8, 8 + 2 * (_BTN + 6))
        self.coin_btn.move(8, 8 + 3 * (_BTN + 6))
        row = 4
        if self._sandbox():
            self.copper_btn.move(8, 8 + 4 * (_BTN + 6))
            row = 5
        self.grid_btn.move(8, 8 + row * (_BTN + 6))
        for b in (self.toggle_btn, self.place_btn, self.contact_btn, self.coin_btn,
                  self.copper_btn, self.grid_btn):
            b.raise_()
        # FYPA's _position_editor_panel: flush right, full height, the width
        # kept within the view; the handle on its left edge (or the view's
        # right edge while collapsed); the legend moved clear.
        w = max(_PANEL_MIN_W, min(self.panel_w, max(_PANEL_MIN_W, v.width() - _VIEW_RESERVE)))
        if w != self.panel.width():
            self.panel.setFixedWidth(w)
        h = max(v.height(), 50)
        self.panel.setFixedHeight(h)
        self.panel.move(v.width() - w, 0)
        open_ = self.panel_open()
        self.panel.setVisible(open_ and not self.collapsed)
        self.panel.raise_()
        handle_w = 0
        if open_:
            handle_w = self.handle.width()
            self.handle.setCollapsed(self.collapsed)
            self.handle.setFixedHeight(h)
            self.handle.move(v.width() - handle_w - (0 if self.collapsed else w), 0)
            self.handle.raise_()
        self.handle.setVisible(open_)
        v.set_legend_right_inset(float(handle_w + (w if self.panel.isVisibleTo(v) else 0)))

    def _on_panel_resized(self, proposed: int) -> None:
        """A dragged panel width, kept between the smallest and the view
        less a strip (FYPA's _on_editor_panel_resized)."""
        v = self.viewer
        w = max(_PANEL_MIN_W, min(int(proposed), max(_PANEL_MIN_W, v.width() - _VIEW_RESERVE)))
        if w != self.panel.width():
            self.panel_w = w
            self.panel.setFixedWidth(w)
            self.position()

    def panel_open(self) -> bool:
        """The panel is up: editor mode, or a part or the air region shown
        read only."""
        region = getattr(self, "region", None)
        return (self.active or self.viewing is not None
                or (region is not None and region.selected))

    def toggle_panel(self) -> None:
        """Collapse or expand the panel (its handle, or Shift+B), while it
        is up."""
        if self.panel_open():
            self.collapsed = not self.collapsed
            self.position()

    # --- mode -----------------------------------------------------------------------

    def set_active(self, on: bool) -> None:
        on = bool(on) and getattr(self.win, "editing_scenario", None) is None
        # Ask first, then set the button and the menu action together with
        # their signals blocked: letting one set the other re-entered this
        # with the old state after a Cancel, which asked again and again.
        if not on and self.active and not self.confirm_leave():
            on = True                      # cancelled: stay in editor mode
        self._show_active(on)
        if on == self.active:
            return
        # A part shown read only is carried into editor mode, selected; the
        # one part selected is carried out of it, shown read only.
        carry = self.viewing if on else (None if self.multi else self.selected)
        # The air region selected goes across either way (its form in editor
        # mode, its values read only out of it).
        carry_region = self.region.selected
        self.viewing = None
        self.active = on
        self.viewer.set_editor_mode(on)
        self.place_btn.setVisible(on)
        self.contact_btn.setVisible(on)
        self.coin_btn.setVisible(on)
        self.copper_btn.setVisible(on and self._sandbox())
        self.grid_btn.setVisible(on)
        grid_act = getattr(self.win, "grid_act", None)
        if grid_act is not None:
            grid_act.setEnabled(on)
        # Editor mode outlines every part of the side being edited, whatever
        # the active layer, so there is something to click.
        self.win.view.editing = on
        if on:
            # A part highlighted (white) out of editor mode is let go: the
            # editor's own selection is its yellow box.
            self.win.view.highlight = None
            self.win.select_in_part_list(None)
        self.win._update_part_bodies()
        if not on:
            self.place_btn.setChecked(False)
            self.contact_btn.setChecked(False)
            self.coin_btn.setChecked(False)
            self.copper_btn.setChecked(False)
            self.select(None)
            self.viewer.editor_snap_mm = None
        else:
            self.panel.clear()
            self.region.apply_grid()
            if carry is not None and carry in self.win.view.part_bodies:
                self.select(carry)
        self._drag = None
        self._sync_snap()
        if carry_region:
            self.region.select(True)
        self.position()
        if not on and carry is not None and carry in self.win.view.part_bodies:
            self.win.show_part(carry, switch=False, frame=False, details=True)
            self.win.select_in_part_list(carry)

    def _show_active(self, on: bool) -> None:
        """The editor button and the View menu's action checked as *on*,
        without their signals."""
        for b in (self.toggle_btn, getattr(self.win, "editor_act", None)):
            if b is not None and b.isChecked() != on:
                b.blockSignals(True)
                b.setChecked(on)
                b.blockSignals(False)

    def toggle(self) -> None:
        if self.win.board is not None:
            self.set_active(not self.active)

    def arm_place(self) -> None:
        if self.active:
            self.place_btn.toggle()

    def _sandbox(self) -> bool:
        """The open design is a sandbox board (Place Copper is offered)."""
        b = getattr(self.win, "board", None)
        return b is not None and getattr(b, "kind", "") == "sandbox"

    def arm_copper(self) -> None:
        if self.active and self._sandbox():
            self.copper_btn.toggle()

    def _on_copper_armed(self, on: bool) -> None:
        if on:
            for b in (self.place_btn, self.contact_btn, self.coin_btn):
                if b.isChecked():
                    b.setChecked(False)
        self._on_place_armed(on or self.place_btn.isChecked())

    def place_copper(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        """A pour over the rectangle (mm) on the layer shown (a sandbox
        board's; :meth:`fyta.viewer.window.FytaWindow.add_sandbox_pour`)."""
        w = self.win
        layers = getattr(w.view, "layers", None) or []
        if not layers or abs(x1 - x0) < 0.2 or abs(y1 - y0) < 0.2:
            return False
        idx = min(max(int(w.view.layer_index or 0), 0), len(layers) - 1)
        self.copper_btn.setChecked(False)
        return bool(w.add_sandbox_pour(layers[idx][1], x0, y0, x1, y1))

    def _on_contact_armed(self, on: bool) -> None:
        if on:
            for b in (self.place_btn, self.copper_btn, self.coin_btn):
                if b.isChecked():
                    b.setChecked(False)
        self._on_place_armed(on or self.place_btn.isChecked())

    def _on_coin_armed(self, on: bool) -> None:
        if on:
            for b in (self.place_btn, self.copper_btn, self.contact_btn):
                if b.isChecked():
                    b.setChecked(False)
        self._on_place_armed(on or self.place_btn.isChecked())

    def place_coin(self, x0: float, y0: float, x1: float, y1: float) -> str | None:
        """Add a copper coin over the rectangle (mm)."""
        from fyta.coins import Coin
        w = self.win
        if w.project is None or w.board is None or abs(x1 - x0) < 0.2 or abs(y1 - y0) < 0.2:
            return None
        ts = dict(w.project.thermal_settings)
        coins = [dict(c) for c in ts.get("coins") or ()]
        name = f"Coin {len(coins) + 1}"
        coins.append(Coin(name=name, rect=[round(min(x0, x1), 3), round(min(y0, y1), 3),
                                           round(max(x0, x1), 3), round(max(y0, y1), 3)]
                          ).to_dict())
        ts["coins"] = coins
        w.project.thermal_settings = ts
        self.coin_btn.setChecked(False)
        w.conditions_tab.fill()
        w._on_conditions_changed()
        w.notify(f"{name}: solid copper through the board, bonded, until it is set on the "
                 "Conditions tab.")
        return name

    def place_contact(self, x0: float, y0: float, x1: float, y1: float) -> str | None:
        """Add a chassis contact over the rectangle (mm) on the shown face."""
        w = self.win
        if w.project is None or w.board is None or abs(x1 - x0) < 0.2 or abs(y1 - y0) < 0.2:
            return None
        n_layers = len(w.view.layers)
        side = "bottom" if n_layers > 1 and w.view.layer_index == n_layers - 1 else "top"
        ts = dict(w.project.thermal_settings)
        contacts = [dict(c) for c in ts.get("contacts") or ()]
        name = f"Contact {len(contacts) + 1}"
        contacts.append({"name": name, "side": side, "mode": "resistance", "r_k_cm2_w": 1.0,
                         "rect": [round(min(x0, x1), 3), round(min(y0, y1), 3),
                                  round(max(x0, x1), 3), round(max(y0, y1), 3)]})
        ts["contacts"] = contacts
        w.project.thermal_settings = ts
        self.contact_btn.setChecked(False)
        w.conditions_tab.fill()
        w._on_conditions_changed()
        w.notify(f"{name} on the {side} face: 1 K·cm²/W to a chassis at the ambient until "
                 "it is set.")
        from fyta.viewer.help_tips import show_tip
        show_tip(w, "contacts")
        return name

    def _on_place_armed(self, on: bool) -> None:
        if on and self.place_btn.isChecked():
            for b in (self.contact_btn, self.copper_btn):
                if b.isChecked():
                    b.setChecked(False)
        if on:
            self.viewer.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.viewer.unsetCursor()
        self._sync_snap()
        if self._placing():
            from fyta.viewer.help_tips import show_tip
            show_tip(self.win, "snap_grid")

    # --- snap grid --------------------------------------------------------------------

    def _placing(self) -> bool:
        """Place Part or Place Copper is armed (drawn on the snap grid; not a
        chassis contact)."""
        return self.active and (self.place_btn.isChecked() or self.copper_btn.isChecked())

    def _sync_snap(self) -> None:
        """Show the grid on the view as the state asks: its lines over the
        board, and the rubber band on them, only while snapping is on and a
        part is drawn or a placed part dragged; the readout beside the
        cursor only then. Otherwise the view is as without a grid."""
        v = self.viewer
        busy = self._placing() or self._drag is not None
        v.set_snap_grid(self.grid.pitch_mm if self.grid.on and busy else None)
        v.set_marquee_snap(self.grid.snap if self._placing() else None)
        if not busy:
            v.set_cursor_readout(None)

    def _on_grid_changed(self) -> None:
        if self.grid_btn.isChecked() != self.grid.on:
            self.grid_btn.blockSignals(True)
            self.grid_btn.setChecked(self.grid.on)
            self.grid_btn.blockSignals(False)
        self._refresh_grid_tooltip()
        self._sync_snap()
        if self._placing():
            self.viewer.set_cursor_readout(None)      # the next move shows it again

    def _refresh_grid_tooltip(self) -> None:
        from fyta.viewer.snap_grid import describe_pitch
        state = "on" if self.grid.on else "off"
        self.grid_btn.setToolTip(
            plain(f"Snap to Grid ({state}, {describe_pitch(self.grid.pitch_mm)} from the board "
            "origin): a part drawn has its corners on the grid, and a placed part moves in "
            "whole grid steps. Hold Ctrl to place freely. G turns it on or off; "
            "right-click or Ctrl+G for the spacing."))

    def toggle_grid(self) -> None:
        """G: snap to the grid on or off. Editor mode only."""
        if not self.active:
            return
        from fyta.viewer.snap_grid import describe_pitch
        self.grid.set_on(not self.grid.on)
        self.win.notify(f"Snap to grid on ({describe_pitch(self.grid.pitch_mm)})"
                        if self.grid.on else "Snap to grid off", 2500)

    def open_grid_menu(self) -> None:
        """Ctrl+G: the grid's menu at the cursor when it is over the board,
        else under the grid button. Editor mode only."""
        if not self.active:
            return
        from PySide6.QtGui import QCursor
        v = self.viewer
        at = QCursor.pos()
        if not v.rect().contains(v.mapFromGlobal(at)):
            at = self.grid_btn.mapToGlobal(self.grid_btn.rect().bottomRight())
        self.grid.popup(at, v)

    def _xy_text(self, x: float, y: float) -> str:
        return (f"X {du.number(x, du.LENGTH, '.2f')}   Y {du.number(y, du.LENGTH, '.2f')} "
                f"{du.unit(du.LENGTH)}")

    def _grid_line(self) -> str:
        """The readout's grid line, with the spacing the lines are drawn
        at when coarser than the grid's own."""
        from fyta.viewer.snap_grid import describe_pitch
        text = self.grid.status()
        step = self.viewer.snap_line_step()
        if (self.grid.active() and step is not None
                and step > self.grid.pitch_mm * (1 + 1e-9)):
            text += f" (lines every {describe_pitch(step)})"
        return text

    def _on_hover(self, x: float, y: float, inside: bool) -> None:
        """While Place Part is armed: the point a corner would go to, its
        coordinates and the grid beside the cursor."""
        if not self._placing() or self.viewer.marquee_dragging() or self._drag is not None:
            return
        if not inside:
            self.viewer.set_cursor_readout(None)
            return
        sx, sy = self.grid.snap(x, y)
        self.viewer.set_cursor_readout(f"{self._xy_text(sx, sy)}\n{self._grid_line()}",
                                       (sx, sy))

    def _on_band_moved(self, x0: float, y0: float, x1: float, y1: float) -> None:
        """A part being drawn: its size on the grid beside the cursor."""
        if not self._placing():
            return
        ax, ay = self.grid.snap(x0, y0)
        bx, by = self.grid.snap(x1, y1)
        size = du.fmt_dims((abs(bx - ax), abs(by - ay)), du.LENGTH, ".2f", " × ")
        self.viewer.set_cursor_readout(f"{size}\n{self._grid_line()}", (bx, by))

    # --- selection ------------------------------------------------------------------

    def _placed(self) -> list[PlacedPart]:
        return placed_parts(self.win.project.placed_parts) if self.win.project else []

    def _placed_by_name(self, des: str) -> PlacedPart | None:
        return next((p for p in self._placed() if p.designator == des), None)

    def _on_heatsink(self) -> None:
        des = self.selected
        if des is None:
            return
        from fyta.viewer.heatsink_dialog import edit_heatsink
        if edit_heatsink(self.win, des):
            self.select(des)

    def refresh_spread(self) -> None:
        """Show the project's spread power in the board's fields."""
        from fyta.settings import ThermalSettings
        proj = self.win.project
        self.panel.board_spread.set_settings(
            ThermalSettings.from_dict(proj.thermal_settings) if proj is not None else None)

    def dirty(self) -> bool:
        """The form holds edits not yet applied."""
        if self.multi:
            return self.panel.multi_dirty()
        return self._baseline is not None and self.panel.values() != self._baseline

    def confirm_leave(self) -> bool:
        """Before the form is left with edits not applied: ask to apply or
        discard them (True: go on), or to cancel (False: stay)."""
        if not self.dirty():
            return True
        box = QMessageBox(self.win)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Unsaved Changes")
        if self.multi:
            box.setText(f"The {len(self.multi)} selected parts have changes that were not "
                        "applied.")
            box.setInformativeText("Apply them before leaving the parts?")
        else:
            box.setText(plain(f"{self.selected} has changes that were not applied."))
            box.setInformativeText("Apply them before leaving the part?")
        apply_b = box.addButton("Apply", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        cancel_b = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(apply_b)
        box.setEscapeButton(cancel_b)
        box.exec()
        clicked = box.clickedButton()
        if clicked is cancel_b or clicked is None:
            return False
        if clicked is apply_b:
            self.apply()
        self._baseline = None
        self.panel.discard_multi_edits()
        return True

    def units_changed(self) -> None:
        """The units changed: the fields follow by themselves; show the part
        again for its texts (its heatsink's), keeping edits not applied."""
        if self.selected is not None:
            self.select(self.selected)
        self.refresh_view()

    def _part_data(self, designator: str) -> tuple:
        """What the panel shows for *designator*: ``(placed part, design
        component, setup, design part number, design body, design notes,
        design size)``, :meth:`PartPanel.show_part`'s arguments after the
        designator."""
        board, proj = self.win.board, self.win.project
        comp = next((c for c in board.extract.pcb_components
                     if c.designator == designator), None)
        setup = PartSetup.from_dict(proj.parts.get(designator))
        bc = next((c for c in board.components if c.designator == designator), None)
        # The design's own 3D model or body, which comes before a height
        # entered here (a model is read once and then kept).
        db, dnotes = None, []
        if comp is not None:
            from fyta.bodies import design_body
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                db, dnotes = design_body(board, designator)
            except Exception:  # noqa: BLE001 - the form still opens
                log.exception("%s: the design's 3D body", designator)
            finally:
                QApplication.restoreOverrideCursor()
        # The body outline the board draws (and the model uses): the
        # package's size, or the pads' extent without one.
        size = None
        drawn = self.win.view.part_bodies.get(designator)
        if comp is not None and drawn is not None:
            size = body_size(drawn[1], comp.rotation_deg)
        return (self._placed_by_name(designator), comp, setup,
                part_number_of(bc.parameters) if bc is not None else "", db, dnotes, size)

    def view_part(self, designator: str | None) -> None:
        """Out of editor mode: show *designator*'s values in the panel, read
        only (None, or a part not on the board, closes it)."""
        if self.active:
            return
        w = self.win
        if (designator is not None and (w.board is None or w.project is None
                                        or designator not in w.view.part_bodies)):
            designator = None
        self.viewing = designator
        region = getattr(self, "region", None)
        if designator is not None and region is not None and region.selected:
            region.select(False)                  # a part shown lets the region go
        if designator is None:
            if region is None or not region.selected:
                self.panel.hide_view()
        else:
            data = self._part_data(designator)
            if w.editing_scenario is not None:
                data = (*data[:2], w.parts_tab._setup(designator), *data[3:])
            rp = next((p for p in w._shown_analysis()[1] if p.designator == designator), None)
            self.panel.show_view(designator, data[0] is not None,
                                 part_details(*data, designator=designator, resolved=rp))
        self.position()

    def refresh_view(self) -> None:
        """Show the part shown read only again (its values, the units or
        the board changed); closed when the board no longer highlights it
        (another design loaded)."""
        region = getattr(self, "region", None)
        if region is not None and region.selected and not self.active:
            region.refresh()
        if self.viewing is None:
            return
        self.view_part(self.viewing if self.win.view.highlight == self.viewing else None)

    def reselect(self) -> None:
        """Show the selection again (its values changed elsewhere)."""
        self.refresh_view()
        if self.multi:
            if not self.panel.multi_dirty():
                self._show_multi()
        elif self.selected is not None:
            self.select(self.selected)

    def _restore_view_selection(self) -> None:
        if self.multi:
            self.win.view.set_selected_many(self.multi)
        else:
            self.win.view.set_selected(self.selected)

    def select(self, designator: str | None) -> None:
        if (designator != self.selected or self.multi) and not self.confirm_leave():
            self._restore_view_selection()
            return
        region = getattr(self, "region", None)
        if designator is not None and region is not None and region.selected:
            region.select(False)
        if self.multi:
            self.multi = []
            self.panel.hide_multi()
        # The same part shown again (after a drag or a heatsink edit): edits
        # not yet applied are kept, unless the field itself changed under them.
        kept: dict[str, object] = {}
        old = self._baseline
        if designator is not None and designator == self.selected and old is not None:
            kept = {k: v for k, v in self.panel.values().items() if v != old.get(k)}
        self.selected = designator
        self.win.view.set_selected(designator)
        if designator is None or self.win.board is None or self.win.project is None:
            self._baseline = None
            self.panel.clear()
            self.position()
            return
        if self.win.design is not None:
            self.panel.start_dir = str(self.win.design.parent)
        self.panel.show_part(designator, *self._part_data(designator))
        fresh = self.panel.values()
        self._baseline = fresh
        if kept and old is not None:
            self.panel.set_values({k: v for k, v in kept.items() if fresh.get(k) == old.get(k)})
        self.position()

    def click(self, x: float, y: float) -> bool:
        """A click in editor mode: select the part under it (True: handled).
        Shift+click adds the part to the selection, Ctrl+click adds or takes
        it away (FYPA's). Out of editor mode a wall of the air region still
        selects it, its values shown read only (True); anything else is the
        window's (False)."""
        if not self.active:
            return self.region.click(x, y)
        # A wall of the air region round the board selects the region.
        if self.region.click(x, y):
            return True
        des = self.win.view.part_at(x, y)
        mods = QApplication.keyboardModifiers()
        additive = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        toggle = bool(mods & Qt.KeyboardModifier.ControlModifier)
        if additive or toggle:
            if des is not None:
                self._extend([des], toggle=toggle)
            return True
        self.select(des)
        return True

    # --- multi-selection ------------------------------------------------------------

    def _current(self) -> list[str]:
        return list(self.multi) if self.multi else ([self.selected] if self.selected else [])

    def _extend(self, hits: list[str], *, toggle: bool) -> None:
        """Add *hits* to the selection; with *toggle*, a part already in it
        is taken away instead."""
        out = self._current()
        for des in hits:
            if toggle and des in out:
                out.remove(des)
            elif des not in out:
                out.append(des)
        self.set_multi(out)

    def set_multi(self, designators: list[str]) -> None:
        """Select *designators*: two or more, the multi-part form; one, the
        part's own form; none, the board's."""
        bodies = self.win.view.part_bodies
        des = list(dict.fromkeys(d for d in designators if d in bodies))
        if len(des) < 2:
            self.select(des[0] if des else None)
            return
        if des == self.multi:                  # the same parts: keep edits not applied
            self._restore_view_selection()
            return
        if not self.confirm_leave():
            self._restore_view_selection()
            return
        self.selected = None
        self._baseline = None
        self.multi = des
        self._show_multi()

    def _show_multi(self) -> None:
        proj = self.win.project
        if proj is None or self.win.board is None:
            return
        setups =[PartSetup.from_dict(proj.parts.get(d)) for d in self.multi]
        self.panel.show_multi(self.multi, setups,
                              sum(1 for s in setups if s.mode == POWER_SINKS))
        self.win.view.set_selected_many(self.multi)
        self.position()

    def _apply_multi(self) -> None:
        """Write the fields edited to every selected part, leaving the rest;
        a changed field loses its data-sheet mark (as on the Parts tab)."""
        proj = self.win.project
        if proj is None or not self.multi:
            return
        edits = self.panel.multi_edits()
        if edits is None:
            return
        if not edits:
            self.panel.set_status(self.panel.m_status,
                                  "Nothing to apply: edit a field first. Fields showing "
                                  f"{MULTI_MIXED} are left as they are.")
            return
        for des in self.multi:
            s = PartSetup.from_dict(proj.parts.get(des))
            for k, v in edits.items():
                if getattr(s, k) != v:
                    setattr(s, k, v)
                    s.auto.pop(k, None)
            if s.is_empty():
                proj.parts.pop(des, None)
            else:
                proj.parts[des] = s.to_dict()
        n = len(self.multi)
        self.panel.discard_multi_edits()
        self.edited.emit()
        self._show_multi()
        names = ", ".join(MULTI_FIELDS[k] for k in MULTI_FIELDS if k in edits)
        self.panel.set_status(self.panel.m_status,
                              f"Applied {names} to {n} parts. Run (F5) to see the change.",
                              ok=True)

    # --- placing and moving -----------------------------------------------------------

    def next_designator(self) -> str:
        taken = {c.designator.upper() for c in self.win.board.extract.pcb_components} \
            if self.win.board is not None else set()
        n = 1
        while f"{PLACED_PREFIX}{n}" in taken:
            n += 1
        return f"{PLACED_PREFIX}{n}"

    def place(self, x0: float, y0: float, x1: float, y1: float) -> str | None:
        """Add a part over the rectangle (mm) on the shown side."""
        if self.win.project is None or self.win.board is None:
            return None
        w, h = abs(x1 - x0), abs(y1 - y0)
        if w < 0.2 or h < 0.2:
            return None
        n_layers = len(self.win.view.layers)
        side = "BOTTOM" if n_layers > 1 and self.win.view.layer_index == n_layers - 1 else "TOP"
        des = self.next_designator()
        pp = PlacedPart(des, 0.5 * (x0 + x1), 0.5 * (y0 + y1), w, h, side=side)
        self.win.project.placed_parts.append(pp.to_dict())
        self.place_btn.setChecked(False)
        self.edited.emit()
        self.select(des)
        return des

    def _on_marquee(self, x0: float, y0: float, x1: float, y1: float,
                    additive: bool, toggle: bool) -> None:
        """A rectangle dragged in editor mode: a contact or part placed when
        armed; else parts selected (FYPA's marquee: a plain drag replaces the
        selection, Shift adds, Ctrl toggles). The drag's direction picks the
        test: dragged upward, only the parts wholly inside; dragged downward,
        every part the box touches. (x0, y0) is the press corner and world y
        points up the screen, so a downward drag has y0 > y1."""
        if not self.active:
            return
        if self.contact_btn.isChecked():
            self.place_contact(x0, y0, x1, y1)
        elif self.coin_btn.isChecked():
            x0, y0 = self.grid.snap(x0, y0)
            x1, y1 = self.grid.snap(x1, y1)
            self.viewer.set_cursor_readout(None)
            if self.place_coin(x0, y0, x1, y1) is None:
                self.win.notify("Too small to place: drag over at least one grid step each "
                                "way, or hold Ctrl to draw it freely.")
        elif self.copper_btn.isChecked():
            x0, y0 = self.grid.snap(x0, y0)
            x1, y1 = self.grid.snap(x1, y1)
            self.viewer.set_cursor_readout(None)
            if abs(x1 - x0) < 0.2 or abs(y1 - y0) < 0.2:
                self.win.notify("Too small to place: drag over at least one grid step each "
                                "way, or hold Ctrl to draw it freely.")
            else:
                self.place_copper(x0, y0, x1, y1)
        elif self.place_btn.isChecked():
            # The corners on the snap grid (unless it is off or Ctrl held),
            # as the band showed them.
            x0, y0 = self.grid.snap(x0, y0)
            x1, y1 = self.grid.snap(x1, y1)
            self.viewer.set_cursor_readout(None)
            if self.place(x0, y0, x1, y1) is None and self.place_btn.isChecked():
                self.win.notify("Too small to place: drag over at least one grid step "
                                "each way, or hold Ctrl to draw it freely.")
        else:
            hits = self.win.view.parts_in(x0, y0, x1, y1, touching=y0 > y1)
            if additive or toggle:
                self._extend(hits, toggle=toggle)
                return
            self.set_multi(hits)

    def _hit_placed(self, x: float, y: float) -> bool:
        if not self.active or self.place_btn.isChecked() or self.contact_btn.isChecked() \
                or self.coin_btn.isChecked() or self.copper_btn.isChecked():
            return False
        return any(_inside(p, x, y) for p in self._placed()) or self.region.hit(x, y)

    def _on_drag_start(self, x: float, y: float) -> None:
        p = next((p for p in self._placed() if _inside(p, x, y)), None)
        self._drag = (p.designator, p.x_mm, p.y_mm, x, y) if p is not None else None
        if p is None:
            self.region.drag_start(x, y)
        self._sync_snap()

    def _dragged_to(self, x: float, y: float) -> tuple[str, float, float]:
        """The dragged part and where its centre goes for the cursor at
        (*x*, *y*): moved by the cursor's travel in whole grid steps while
        the grid snaps, so a part on the grid stays on it."""
        assert self._drag is not None
        des, cx, cy, px, py = self._drag
        dx, dy = self.grid.snap_step(x - px, y - py)
        return des, cx + dx, cy + dy

    def _on_drag_move(self, x: float, y: float) -> None:
        if self.region.drag_move(x, y) or self._drag is None:
            return
        des, nx, ny = self._dragged_to(x, y)
        # Within a grid step of where it is: nothing to redraw.
        now = next(((d.get("x_mm"), d.get("y_mm")) for d in self.win.project.placed_parts
                    if d.get("designator") == des), None) if self.win.project else None
        if now != (round(nx, 4), round(ny, 4)):
            self._move(des, nx, ny, commit=False)
        self.viewer.set_cursor_readout(f"{des}: {self._xy_text(nx, ny)}\n{self._grid_line()}",
                                       (nx, ny))

    def _on_drag_end(self, x: float, y: float) -> None:
        if self.region.drag_end(x, y) or self._drag is None:
            return
        des, nx, ny = self._dragged_to(x, y)
        self._drag = None
        self._sync_snap()
        self._move(des, nx, ny, commit=True)
        self.select(des)

    def _move(self, des: str, x: float, y: float, *, commit: bool) -> None:
        if self.win.project is None:
            return
        for d in self.win.project.placed_parts:
            if d.get("designator") == des:
                d["x_mm"], d["y_mm"] = round(x, 4), round(y, 4)
        self.edited.emit() if commit else self.win.preview_placed_parts(parts_only=True)

    # --- apply / delete -------------------------------------------------------------

    def apply(self) -> None:
        if self.multi:
            self._apply_multi()
            return
        des = self.selected
        proj = self.win.project
        if des is None or proj is None:
            return
        old = self._placed_by_name(des)
        new_des = des
        if old is not None:
            new = self.panel.placed_part(old)
            taken = {c.designator.upper() for c in self.win.board.extract.pcb_components
                     if c.designator != des}
            if new.designator.upper() in taken:
                self.win.notify(f"{new.designator} is already used: the designator is kept.")
                new.designator = des
            new_des = new.designator
            proj.placed_parts = [new.to_dict() if d.get("designator") == des else d
                                 for d in proj.placed_parts]
        setup = self.panel.setup(PartSetup.from_dict(proj.parts.get(des)))
        proj.parts.pop(des, None)
        if not setup.is_empty():
            proj.parts[new_des] = setup.to_dict()
        self.selected = new_des
        self._baseline = None                  # applied: shown afresh below
        self.edited.emit()
        self.select(new_des)
        self.panel.set_status(self.panel.status,
                              f"Applied to {new_des}. Run (F5) to see the change.", ok=True)

    def delete(self) -> None:
        des = self.selected
        proj = self.win.project
        if des is None or proj is None or self._placed_by_name(des) is None:
            return
        proj.placed_parts = [d for d in proj.placed_parts if d.get("designator") != des]
        proj.parts.pop(des, None)
        self._baseline = None                  # removed: nothing to apply
        self.select(None)
        self.edited.emit()


def _inside(p: PlacedPart, x: float, y: float) -> bool:
    c, s = math.cos(math.radians(-p.rotation_deg)), math.sin(math.radians(-p.rotation_deg))
    dx, dy = x - p.x_mm, y - p.y_mm
    lx, ly = c * dx - s * dy, s * dx + c * dy
    return abs(lx) <= 0.5 * p.w_mm and abs(ly) <= 0.5 * p.h_mm


def placed_in(board) -> set[str]:
    return {c.designator for c in board.extract.pcb_components if is_placed(c.parameters)}
