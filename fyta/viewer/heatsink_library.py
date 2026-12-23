"""The heatsink library browser: find a manufacturer's sink by maker, style,
size and rating.

Opened from the heatsink editor's *Browse Library…*. The filters sit over a
table that sorts on any column and filters on any from its header's funnel, as
the Parts tab's does; the pane beside it shows the picked sink (a
sketch from its size and fins, its rating and curve, where the figures came
from, and links to its data sheet and 3D model). *Near the part's size* fills
the size filters from the part the sink is for. Sinks the user made in the
heatsink generator are listed under their manufacturer ("Custom" for one of
their own), their θSA computed from their shape. *Add Rated Heatsink…* enters
a rated sink from its data sheet into the user's library; *Edit…* and
*Delete* change or remove one of the user's own (never FYTA's).
"""
from __future__ import annotations

import html

import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from fyta import display_units as du
from fyta import heatsinks as hsm
from fyta.heatsinks import LibraryEntry, LibraryFilter
from fyta.settings import ThermalSettings
from fyta.viewer.fypa_copies.table_filter import TableColumnFilter
from fyta.viewer.plain_text import plain
from fyta.viewer.sort_item import SortItem
from fyta.viewer.unit_widgets import UnitLineEdit, UnitSpinBox, headers

#: How far from the part's own size *Near the part's size* looks: a sink is
#: usually the size of the part's top or a little larger.
NEAR_LEAST = 0.75
NEAR_MOST = 1.5

_NAME_ROLE = Qt.ItemDataRole.UserRole + 1
C_MAKER, C_PN, C_STYLE, C_L, C_W, C_H, C_STILL, C_MOVING, C_FITS, C_MODEL = range(10)
#: The columns whose header filter has a Min / Max range.
NUMERIC_COLS = (C_L, C_W, C_H, C_STILL, C_MOVING)

#: What the browser was last left showing, for the next time it opens in
#: this session: its filters (the header's too), sort column and size.
_last: dict = {}


class SinkSketch(QWidget):
    """A sink drawn from its size and fins, seen from above one corner."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._tris: np.ndarray | None = None
        self.setMinimumHeight(150)

    def sizeHint(self) -> QSize:
        return QSize(260, 170)

    def set_heatsink(self, hs: hsm.Heatsink | None) -> None:
        self._tris = None if hs is None else hsm.local_triangles(hs).reshape(-1, 3, 3)
        self.update()

    def triangle_count(self) -> int:
        return 0 if self._tris is None else len(self._tris)

    def paintEvent(self, _ev) -> None:  # noqa: N802 (Qt override)
        if self._tris is None or not len(self._tris):
            return
        dpr = self.devicePixelRatioF()
        w, h = int(self.width() * dpr * _SS), int(self.height() * dpr * _SS)
        if w < 8 or h < 8:
            return
        base = self.palette().mid().color()
        rgb = (150, 156, 164) if base.lightness() < 60 else (base.red(), base.green(),
                                                              base.blue())
        img = QImage(render(self._tris, w, h, rgb).data, w, h, 4 * w,
                     QImage.Format.Format_RGBA8888)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(self.rect(), img)
        p.end()


#: The sketch is drawn this many times larger and scaled down, to smooth its edges.
_SS = 2


def render(tris: np.ndarray, w: int, h: int, rgb=(150, 156, 164)) -> np.ndarray:
    """Triangles (n, 3, 3; z up) seen from above one corner as an RGBA image
    (h, w, 4), transparent where there is nothing: flat shaded, nearest
    surface kept per pixel (a depth buffer)."""
    az, el = np.radians(-35.0), np.radians(28.0)
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1.0]])
    rx = np.array([[1.0, 0, 0], [0, np.sin(el), np.cos(el)], [0, -np.cos(el), np.sin(el)]])
    t = np.asarray(tris, dtype=np.float64) @ (rx @ rz).T   # x right, y up, z to the eye
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    length = np.linalg.norm(normal, axis=1)
    keep = length > 1e-12
    t, normal, length = t[keep], normal[keep], length[keep]
    out = np.zeros((h, w, 4), dtype=np.uint8)
    if not len(t):
        return out
    light = np.array([-0.35, 0.55, 0.76])
    # Either winding: a model's triangles are not always wound outwards.
    shade = 0.4 + 0.6 * np.abs((normal / length[:, None]) @ light)
    lo, hi = t[:, :, :2].min(axis=(0, 1)), t[:, :, :2].max(axis=(0, 1))
    span = np.maximum(hi - lo, 1e-9)
    m = 0.06 * min(w, h)
    s = min((w - 2 * m) / span[0], (h - 2 * m) / span[1])
    px = (t[:, :, 0] - lo[0]) * s + 0.5 * (w - s * span[0])
    py = h - ((t[:, :, 1] - lo[1]) * s + 0.5 * (h - s * span[1]))
    pz = t[:, :, 2]
    depth = np.full((h, w), -np.inf)
    colour = np.asarray(rgb, dtype=np.float64)
    for i in range(len(t)):
        x, y, z = px[i], py[i], pz[i]
        x0, x1 = max(int(np.floor(x.min())), 0), min(int(np.ceil(x.max())) + 1, w)
        y0, y1 = max(int(np.floor(y.min())), 0), min(int(np.ceil(y.max())) + 1, h)
        if x0 >= x1 or y0 >= y1:
            continue
        den = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(den) < 1e-12:
            continue
        gx = np.arange(x0, x1) + 0.5
        gy = (np.arange(y0, y1) + 0.5)[:, None]
        a = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / den
        b = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / den
        c = 1.0 - a - b
        zz = a * z[0] + b * z[1] + c * z[2]
        win = depth[y0:y1, x0:x1]
        hit = (a >= -1e-6) & (b >= -1e-6) & (c >= -1e-6) & (zz > win)
        if not hit.any():
            continue
        win[hit] = zz[hit]
        out[y0:y1, x0:x1][hit] = (*(colour * shade[i]).astype(np.uint8), 255)
    return out


def _link(url: str, text: str) -> str:
    return f'<a href="{html.escape(url, quote=True)}">{html.escape(text)}</a>'


def details_html(e: LibraryEntry, speed_m_s: float | None = None) -> str:
    """What the library says about *e*, for the pane beside the table."""
    hs = e.heatsink
    rows = [("Size", du.fmt_dims((hs.length_mm, hs.width_mm, hs.height_mm))
             + " (along the fins × across × high)")]
    if e.style:
        rows.append(("Style", e.style))
    if e.user:
        rows.append(("Library", "yours: " + ("made in the heatsink generator" if e.computed
                                             else "entered from its data sheet")))
    if e.fits:
        rows.append(("Made for", e.fits))
    if e.attach:
        rows.append(("Attached by", e.attach))
    if hs.fin_count >= 2:
        rows.append(("Fins", f"{hs.fin_count}, {du.fmt_g(hs.fin_thickness_mm, du.LENGTH_BIG)} "
                             f"thick, on a {du.fmt_g(hs.base_mm, du.LENGTH_BIG)} base"))
    elif hs.kind in (hsm.KIND_PIN, hsm.KIND_ELLIPTIC):
        size = (du.fmt_g(hs.pin_diameter_mm, du.LENGTH_BIG) if hs.kind == hsm.KIND_PIN else
                f"{du.fmt_g(hs.pin_diameter_mm, du.LENGTH_BIG)} x "
                f"{du.fmt_g(hs.pin_minor_mm, du.LENGTH_BIG)}")
        rows.append(("Pins", f"{hs.pins_x} x {hs.pins_y}, {size}, on a "
                             f"{du.fmt_g(hs.base_mm, du.LENGTH_BIG)} base"))
    if hs.kind == hsm.KIND_CROSSCUT:
        rows.append(("Cuts", f"{hs.cuts}, {du.fmt_g(hs.cut_mm, du.LENGTH_BIG)} wide"))
    rows.append(("Material", f"{hs.material}; {hs.finish}"))
    if e.computed:
        rise = du.fmt(hsm.BROWSE_RISE_K, du.DTEMP, ".0f")
        rows.append(("θSA in still air", du.fmt(e.theta_at(None), du.TRES, ".3g",
                                                  "not complete")
                     + f" (computed by FYTA at a {rise} rise)"))
        if speed_m_s is not None:
            rows.append((f"At {du.fmt(speed_m_s, du.SPEED, '.3g')}",
                         du.fmt(e.theta_at(speed_m_s), du.TRES, ".3g", "not complete")
                         + " (computed, along the fins)"))
        if hs.approximated:
            rows.append(("Approximation", hs.approximated))
    else:
        rows.append(("θSA in still air", du.fmt_g(hs.theta_sa, du.TRES, "not given")))
        if hs.curve:
            pts = ", ".join(f"{du.fmt_g(th, du.TRES)} at {du.fmt(sp, du.SPEED, '.3g')}"
                            for sp, th in hs.curve)
            rows.append(("In moving air", pts))
            if speed_m_s is not None:
                rows.append((f"At {du.fmt(speed_m_s, du.SPEED, '.3g')}",
                             du.fmt(e.theta_at(speed_m_s), du.TRES, ".3g")))
        else:
            rows.append(("In moving air", "no curve given"))
    out = [f"<h3>{html.escape(e.manufacturer)} {html.escape(e.part_number)}</h3>", "<table>"]
    out += [f"<tr><td><b>{html.escape(k)}</b>&nbsp;&nbsp;</td><td>{html.escape(v)}</td></tr>"
            for k, v in rows]
    out.append("</table>")
    if e.note:
        out.append(f"<p><i>{html.escape(e.note)}</i></p>")
    links = [_link(u, t) for u, t in ((e.datasheet, "Data sheet"), (e.product_url, "Product page"),
                                      (e.model_url, "3D model (STEP)")) if u]
    if links:
        out.append("<p>" + " · ".join(links) + "</p>")
    if e.source:
        out.append(f"<p><b>Source</b>: {html.escape(e.source)}</p>")
    return "".join(out)


class HeatsinkLibraryDialog(QDialog):
    """Pick a library heatsink. After ``exec()`` accepted: ``picked`` is its
    library name. *part_size* (two sides, mm) and *part_name* are the part
    the sink is for, when known."""

    def __init__(self, settings: ThermalSettings | None = None, parent=None, *,
                 part_size: tuple[float, float] | None = None, part_name: str = "",
                 current: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle("Heatsink Library")
        self.setSizeGripEnabled(True)
        self.settings = settings or ThermalSettings()
        self.part_size = part_size
        self.picked = ""
        self.entries = hsm.library_entries()
        self._by_name = {e.name: e for e in self.entries}
        lay = QVBoxLayout(self)

        # --- the filters ----------------------------------------------------------------
        self.search = QLineEdit()
        self.search.setPlaceholderText("A part number, maker, style or package, e.g. 27 x 27 "
                                       "(* and ? are wildcards)")
        self.search.setClearButtonEnabled(True)
        self.maker = QComboBox()
        self.style_box = QComboBox()
        self._fill_choices()
        row = QHBoxLayout()
        row.addWidget(QLabel("Find"))
        row.addWidget(self.search, 1)
        row.addSpacing(12)
        row.addWidget(QLabel("Manufacturer"))
        row.addWidget(self.maker)
        row.addSpacing(12)
        row.addWidget(QLabel("Style"))
        row.addWidget(self.style_box)
        lay.addLayout(row)

        row = QHBoxLayout()
        self.ranges: dict[str, tuple[UnitLineEdit, UnitLineEdit]] = {}
        for key, label, tip in (("length", "Length", "Along the fins"),
                                ("width", "Width", "Across the fins"),
                                ("height", "Height", "Overall, base included")):
            lo = UnitLineEdit(du.LENGTH_BIG, "least")
            hi = UnitLineEdit(du.LENGTH_BIG, "most")
            for w in (lo, hi):
                w.setToolTip(plain(f"{tip}, in {du.unit(du.LENGTH_BIG)} (blank: any)"))
                w.setFixedWidth(64)
                w.textChanged.connect(self.refresh)
            self.ranges[key] = (lo, hi)
            row.addWidget(QLabel(label))
            row.addWidget(lo)
            row.addWidget(QLabel("to"))
            row.addWidget(hi)
            row.addWidget(QLabel(du.unit(du.LENGTH_BIG)))
            row.addSpacing(12)
        self.either = QCheckBox("Either way round")
        self.either.setToolTip("Length and width may be swapped: the sink turned 90° on the "
                               "part")
        self.either.setChecked(True)
        row.addWidget(self.either)
        self.near_btn = QPushButton("Near the Part's Size")
        if part_size:
            a, b = sorted(part_size, reverse=True)
            name = part_name or "the part"
            self.near_btn.setText(f"Near {name}'s Size")
            self.near_btn.setToolTip(
                plain(f"{name} is {du.fmt_dims((a, b))}: show sinks {NEAR_LEAST:g} to "
                f"{NEAR_MOST:g} times that, either way round"))
        else:
            self.near_btn.setEnabled(False)
            self.near_btn.setToolTip("The part's size is not known here")
        self.near_btn.clicked.connect(self.near_part)
        row.addWidget(self.near_btn)
        row.addStretch(1)
        lay.addLayout(row)

        row = QHBoxLayout()
        self.theta_max = UnitLineEdit(du.TRES, "any")
        self.theta_max.setFixedWidth(64)
        self.theta_max.setToolTip("Leave out sinks rated worse than this (and those with no "
                                  "figure for the air chosen)")
        self.theta_air = QComboBox()
        self.theta_air.addItem("in still air", False)
        self.theta_air.addItem("in moving air", True)
        forced = self.settings.h_mode == "forced"
        self.speed = UnitSpinBox(du.SPEED, 0.1, 30.0, 0.5, 1)
        self.speed.setValue(self.settings.top_speed_m_s if forced else 1.0)
        self.speed.setToolTip("The air speed the moving-air column and filter are for"
                              + (" (the Conditions tab's)" if forced else ""))
        self.speed.setKeyboardTracking(False)
        self.theta_air.setCurrentIndex(1 if forced else 0)
        self.with_model = QCheckBox("With a 3D model")
        self.with_model.setToolTip("Only sinks whose maker publishes a STEP model")
        self.clear_btn = QPushButton("Clear Filters")
        self.clear_btn.clicked.connect(self.clear_filters)
        row.addWidget(QLabel("θSA up to"))
        row.addWidget(self.theta_max)
        row.addWidget(QLabel(du.unit(du.TRES)))
        row.addWidget(self.theta_air)
        row.addSpacing(12)
        row.addWidget(QLabel("Moving air at"))
        row.addWidget(self.speed)
        row.addSpacing(12)
        row.addWidget(self.with_model)
        row.addStretch(1)
        row.addWidget(self.clear_btn)
        lay.addLayout(row)

        # --- the table and the picked sink --------------------------------------------
        split = QSplitter(Qt.Orientation.Horizontal)
        self.table = QTableWidget(0, 10)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(True)
        # Excel-style filters on every column, as the Parts tab's: a funnel in
        # each header (or a right-click on it) narrows the rows the bars above
        # leave, by value or, for the numbers, by a range.
        self.col_filter = TableColumnFilter(self.table, numeric_cols=NUMERIC_COLS)
        self.col_filter.changed.connect(self._apply_column_filter)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._on_select)
        self.table.itemDoubleClicked.connect(lambda _it: self.accept())
        split.addWidget(self.table)
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        self.sketch = SinkSketch()
        self.sketch.setToolTip("Drawn from the library's size and fins (a block where the "
                               "fins are not given)")
        self.details = QTextBrowser()
        self.details.setOpenExternalLinks(True)
        sl.addWidget(self.sketch)
        sl.addWidget(self.details, 1)
        split.addWidget(side)
        split.setStretchFactor(0, 5)
        split.setStretchFactor(1, 2)
        split.setSizes([760, 340])
        lay.addWidget(split, 1)

        bottom = QHBoxLayout()
        bottom.addWidget(self.col_filter.make_clear_button())
        self.add_btn = QPushButton("Add Rated Heatsink…")
        self.add_btn.setToolTip("Enter a heatsink from its maker's data sheet (θSA, its curve, "
                                "its size) into your library, under its maker's name")
        self.add_btn.clicked.connect(self.add_rated)
        bottom.addWidget(self.add_btn)
        self.edit_btn = QPushButton("Edit…")
        self.edit_btn.setToolTip("Change one of your own heatsinks: a rated one in its data-sheet "
                                 "form, a generated one in the heatsink generator")
        self.edit_btn.clicked.connect(self.edit_picked)
        bottom.addWidget(self.edit_btn)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setToolTip("Take one of your own heatsinks out of the library (FYTA's "
                                   "own cannot be)")
        self.delete_btn.clicked.connect(self._delete_user)
        bottom.addWidget(self.delete_btn)
        self.count = QLabel("")
        bottom.addWidget(self.count, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.use_btn = buttons.addButton("Use This Heatsink",
                                         QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        bottom.addWidget(buttons)
        lay.addLayout(bottom)

        self.search.textChanged.connect(self.refresh)
        self.theta_max.textChanged.connect(self.refresh)
        for combo in (self.maker, self.style_box, self.theta_air):
            combo.currentIndexChanged.connect(self.refresh)
        self.speed.valueChanged.connect(self.refresh)
        for box in (self.either, self.with_model):
            box.toggled.connect(self.refresh)

        self._restore(current)
        self.search.setFocus()

    # --- the filters -----------------------------------------------------------------

    def filter(self) -> LibraryFilter:
        def pair(key: str) -> tuple[float | None, float | None]:
            lo, hi = self.ranges[key]
            return lo.si_or_none(), hi.si_or_none()
        return LibraryFilter(
            text=self.search.text(), manufacturer=str(self.maker.currentData() or ""),
            style=str(self.style_box.currentData() or ""), length=pair("length"),
            width=pair("width"), height=pair("height"), either_way=self.either.isChecked(),
            theta_max=self.theta_max.si_or_none(),
            speed_m_s=self.speed.value() if self.theta_air.currentData() else None,
            with_model=self.with_model.isChecked())

    def clear_filters(self) -> None:
        self.search.clear()
        self.maker.setCurrentIndex(0)
        self.style_box.setCurrentIndex(0)
        for lo, hi in self.ranges.values():
            lo.set_si(None)
            hi.set_si(None)
        self.theta_max.set_si(None)
        self.either.setChecked(True)
        self.with_model.setChecked(False)
        self.col_filter.clear_all()
        self.refresh()

    def near_part(self) -> None:
        """Length and width within reach of the part's own sides."""
        if not self.part_size:
            return
        a, b = sorted(self.part_size, reverse=True)
        for key, side in (("length", a), ("width", b)):
            lo, hi = self.ranges[key]
            lo.set_si(round(NEAR_LEAST * side, 2))
            hi.set_si(round(NEAR_MOST * side, 2))
        self.either.setChecked(True)
        self.refresh()

    # --- the table --------------------------------------------------------------------

    def shown(self) -> list[str]:
        """The library names in the table, in the order shown (not those the
        header's filters hide)."""
        return [self._name_at(r) for r in range(self.table.rowCount())
                if not self.table.isRowHidden(r)]

    def _name_at(self, r: int) -> str:
        """The library name of table row *r* ("" if it has no cell)."""
        it = self.table.item(r, 0)
        return str(it.data(_NAME_ROLE)) if it is not None else ""

    def refresh(self, *_a) -> None:
        f = self.filter()
        keep = self.current_name()
        speed = self.speed.value()
        rows = [e for e in self.entries if f.matches(e)]
        t = self.table
        t.setHorizontalHeaderLabels(headers([
            "Manufacturer", "Part number", "Style", ("Length", du.LENGTH_BIG),
            ("Width", du.LENGTH_BIG), ("Height", du.LENGTH_BIG), ("θSA still", du.TRES),
            f"θSA at {du.fmt(speed, du.SPEED, '.3g')}", "Made for", "3D model"]))
        t.setSortingEnabled(False)
        t.blockSignals(True)
        t.setRowCount(len(rows))
        for r, e in enumerate(rows):
            hs = e.heatsink
            cells: list[tuple[str, float | None]] = [
                (e.manufacturer, None), (e.part_number, None), (e.style, None),
                *((du.number(v, du.LENGTH_BIG, "g"), v)
                  for v in (hs.length_mm, hs.width_mm, hs.height_mm)),
                *((du.number(v, du.TRES, ".3g") if v is not None else "", v)
                  for v in (e.theta_at(None), e.theta_at(speed))),
                (e.fits, None), ("STEP" if e.model_url else "", None)]
            for c, (text, value) in enumerate(cells):
                it = SortItem(text)
                if value is not None:
                    it.setData(Qt.ItemDataRole.UserRole, float(value))
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                        | Qt.AlignmentFlag.AlignVCenter)
                if c == 0:
                    it.setData(_NAME_ROLE, e.name)
                t.setItem(r, c, it)
        t.blockSignals(False)
        t.setSortingEnabled(True)
        self._hide_rows(keep)

    def _apply_column_filter(self) -> None:
        """A header filter changed: hide the rows it leaves out."""
        self._hide_rows(self.current_name())

    def _hide_rows(self, keep: str) -> None:
        """Hide the rows the header's filters leave out, count those shown and
        keep *keep* picked if it is still shown (else the first row shown)."""
        t = self.table
        for r in range(t.rowCount()):
            t.setRowHidden(r, not self.col_filter.accepts(r))
        shown = len(self.shown())
        self.count.setText(f"{shown} of {len(self.entries)} heatsinks"
                           if shown != len(self.entries) else f"{shown} heatsinks")
        if not self.select(keep):
            first = next((r for r in range(t.rowCount()) if not t.isRowHidden(r)), -1)
            if first >= 0:
                t.selectRow(first)
            else:
                t.clearSelection()
        self._on_select()

    def select(self, name: str) -> bool:
        for r in range(self.table.rowCount()):
            it = self.table.item(r, 0)
            if it is not None and it.data(_NAME_ROLE) == name and not self.table.isRowHidden(r):
                self.table.selectRow(r)
                self.table.scrollToItem(it)
                return True
        return False

    def current_name(self) -> str:
        r = self.table.currentRow()
        it = self.table.item(r, 0) if r >= 0 and not self.table.isRowHidden(r) else None
        return str(it.data(_NAME_ROLE)) if it is not None and it.isSelected() else ""

    # --- the user's own heatsinks ----------------------------------------------------------

    def _fill_choices(self) -> None:
        """The manufacturer and style lists, from the entries."""
        for combo, what, values in (
                (self.maker, "manufacturers", [e.manufacturer for e in self.entries]),
                (self.style_box, "styles", [e.style for e in self.entries if e.style])):
            keep = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(f"All {what}", "")
            for v in sorted(set(values), key=str.casefold):
                combo.addItem(f"{v} ({values.count(v)})", v)
            combo.setCurrentIndex(max(combo.findData(keep), 0))
            combo.blockSignals(False)

    def reload(self, select: str = "") -> None:
        """Read the library again (after the user's own changed) and pick *select*."""
        self.entries = hsm.library_entries()
        self._by_name = {e.name: e for e in self.entries}
        self._fill_choices()
        self.refresh()
        if select and not self.select(select):
            # Narrowed out by a filter: clear them so the new entry shows.
            self.clear_filters()
            self.select(select)

    def add_rated(self) -> str:
        """Enter a rated sink from its data sheet; its library name ("" if not)."""
        from fyta.viewer.heatsink_rated import RatedHeatsinkDialog
        dlg = RatedHeatsinkDialog(None, self, keep=True, settings=self.settings)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return ""
        self.reload(dlg.library_name)
        return dlg.library_name

    def edit_picked(self) -> str:
        """Change the picked user heatsink in the form it was made in."""
        name = self.current_name()
        e = self._by_name.get(name)
        if e is None or not e.user:
            return ""
        if e.computed:
            from fyta.viewer.heatsink_generator import HeatsinkGeneratorDialog
            dlg = HeatsinkGeneratorDialog(e.heatsink, self.settings, self, name=name,
                                          keep=True)
            dlg.keep.setEnabled(False)
        else:
            from fyta.viewer.heatsink_rated import RatedHeatsinkDialog
            dlg = RatedHeatsinkDialog(e.heatsink, self, name=name, keep=True,
                                      settings=self.settings)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return ""
        self.reload(dlg.library_name)
        return dlg.library_name

    def delete_user(self, name: str) -> bool:
        """Take the user's heatsink *name* out of the library and the table."""
        if not hsm.delete_user(name):
            return False
        self.reload()
        return True

    def _delete_user(self) -> None:
        from PySide6.QtWidgets import QMessageBox
        name = self.current_name()
        e = self._by_name.get(name)
        if e is None or not e.user:
            return
        ask = QMessageBox.question(self, "Delete Heatsink",
                                   plain(f"Take {name} out of the heatsink library? Projects that "
                                   "use it keep their own copy."))
        if ask == QMessageBox.StandardButton.Yes:
            self.delete_user(name)

    def _on_select(self) -> None:
        e = self._by_name.get(self.current_name())
        self.use_btn.setEnabled(e is not None)
        self.delete_btn.setEnabled(e is not None and e.user)
        self.edit_btn.setEnabled(e is not None and e.user)
        if e is None:
            self.sketch.set_heatsink(None)
            self.details.setHtml("<p>No heatsink matches. Loosen a filter, or press "
                                 "<i>Clear Filters</i>.</p>" if not self.shown() else "")
            return
        self.sketch.set_heatsink(e.heatsink)
        self.details.setHtml(details_html(
            e, self.speed.value() if self.theta_air.currentData() else None))

    # --- opening and closing ------------------------------------------------------------

    def _restore(self, current: str) -> None:
        """As it was last left in this session; else sorted by maker and part
        number, sized to most of the screen."""
        t = self.table
        st = _last
        if st:
            self.search.setText(st["text"])
            self.maker.setCurrentIndex(max(self.maker.findData(st["maker"]), 0))
            self.style_box.setCurrentIndex(max(self.style_box.findData(st["style"]), 0))
            for col, (excluded, lo, hi) in st.get("columns", {}).items():
                self.col_filter.set_state(col, excluded=excluded, lo=lo, hi=hi)
            self.resize(st["size"])
        else:
            screen = self.screen() or QGuiApplication.primaryScreen()
            avail = screen.availableGeometry() if screen is not None else None
            self.resize(min(1180, avail.width() - 60) if avail else 1100,
                        min(700, avail.height() - 80) if avail else 660)
        self.refresh()
        t.sortByColumn(st.get("sort", C_PN), st.get("order", Qt.SortOrder.AscendingOrder))
        if not st:
            t.sortByColumn(C_MAKER, Qt.SortOrder.AscendingOrder)
        t.resizeColumnsToContents()
        if current:
            self.select(current)

    def done(self, result: int) -> None:
        head = self.table.horizontalHeader()
        _last.update(text=self.search.text(), maker=self.maker.currentData(),
                     style=self.style_box.currentData(), size=self.size(),
                     sort=head.sortIndicatorSection(), order=head.sortIndicatorOrder(),
                     columns={c: (set(s.excluded), s.lo, s.hi)
                              for c, s in self.col_filter._states.items() if s.active()})
        super().done(result)

    def accept(self) -> None:
        name = self.current_name()
        if not name:
            return
        self.picked = name
        super().accept()


__all__ = ["HeatsinkLibraryDialog", "SinkSketch", "details_html"]
