"""The Temperatures tab (RESULTS): tiles, each part's margin, each layer's
hottest point and where the heat goes, from one :class:`fyta.analysis.Analysis`.

Every number says which model produced it ("FEM" for the board model, "FEM
+ 2R" for a junction from a two-resistor package model) and the part table's
tooltips give the inputs' sources, as PLAN section 6 asks.
"""
from __future__ import annotations

import html
from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fyta import analysis as an
from fyta import display_units as du
from fyta.viewer import kpi
from fyta.viewer.fypa_copies.table_export import TableCsvExport
from fyta.viewer.fypa_copies.table_filter import TableColumnFilter
from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.live_theme import themed_style
from fyta.viewer.plain_text import plain
from fyta.viewer.sort_item import SortItem
from fyta.viewer.unit_widgets import headers

_STATUS = {an.PASS: kpi.PASS, an.WARN: kpi.WARN, an.FAIL: kpi.FAIL,
           an.UNCHECKED: kpi.UNCHECKED}
_TONE = {an.PASS: "pass", an.WARN: "warn", an.FAIL: "fail"}


def _num(text: str, value: float | None) -> QTableWidgetItem:
    it = SortItem(text)
    if value is not None:
        it.setData(Qt.ItemDataRole.UserRole, float(value))
    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return it


def _txt(text: str) -> QTableWidgetItem:
    it = SortItem(text)
    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return it


def _f(v: float | None, spec: str = ".1f") -> str:
    return "" if v is None else format(v, spec)


def _u(v: float | None, kind: str, spec: str = ".1f") -> QTableWidgetItem:
    """A number cell in the shown unit; it sorts and filters by that number."""
    return _num(du.number(v, kind, spec), None if v is None else du.to_display(v, kind))


def psi_tip(p: an.PartRow, which: str) -> str:
    """A part's ΨJT ("jt") or ΨJB ("jb") cell's tooltip: what it was taken
    from, and the data sheet's value where the library has one."""
    got = p.psi_jt if which == "jt" else p.psi_jb
    sheet = p.psi_jt_sheet if which == "jt" else p.psi_jb_sheet
    if got is None:
        if p.t_junction_c is None:
            return "Needs a junction: give the part θJC and θJB"
        if which == "jb":
            return "The package's edge is off the board"
        return ""
    if which == "jt":
        lines = [f"(Tj {du.fmt(p.t_junction_c, du.TEMP)} - T case "
                 f"{du.fmt(p.t_case_c, du.TEMP)}) / {p.power_w:.3g} W"]
    else:
        where = ("on the lead's pad at the middle of its longest side"
                 if p.board_edge_on == "pad" else
                 "on the board at the middle of its longest side, "
                 f"{du.fmt(0.5, du.LENGTH, '.1f')} outside the body")
        lines = [f"(Tj {du.fmt(p.t_junction_c, du.TEMP)} - T board "
                 f"{du.fmt(p.t_board_edge_c, du.TEMP)}) / {p.power_w:.3g} W",
                 f"T board read {where}"]
    if sheet is not None:
        pkg = p.sources.get("package_name") or "package"
        lines.append(f"Data sheet ({pkg}): {du.fmt_g(sheet, du.TRES)}, on a JEDEC board in "
                     "still air")
    return "\n".join(lines)


def _table(cols: list) -> QTableWidget:
    t = QTableWidget(0, len(cols))
    t.setHorizontalHeaderLabels(headers(cols))
    t.verticalHeader().setVisible(False)
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    return t


class TemperaturesTab(QWidget):
    #: A part row was double-clicked: show it on the board.
    partPicked = Signal(str)
    #: A layer row was double-clicked: show that layer's hotspot.
    layerPicked = Signal(int)

    #: A ``(name, kind)`` heading carries the shown unit (unit_widgets.headers).
    PART_COLS = ["Part", "Status", "Budget used", ("Tj", du.TEMP), ("Tj max", du.TEMP),
                 ("T case", du.TEMP), ("T sink", du.TEMP), ("T board", du.TEMP),
                 ("ΨJT", du.TRES), ("ΨJB", du.TRES), "Power (W)",
                 "Case to air (W)", "Heatsink (W)", "Vias (W)", "Coin / pedestal (W)",
                 "Laminate (W)",
                 "Board face (W)", "Sideways (W)", "Via share", "Model", "Footprint", "Side"]
    NUMERIC = tuple(range(2, 19))
    #: The characterisation parameters' columns.
    C_PSI_JT, C_PSI_JB = 8, 9
    C_POWER = 10
    #: The first heat-route column (:data:`fyta.analysis.ROUTE_KEYS` in order).
    C_ROUTES = 11
    C_VIA_SHARE, C_MODEL, C_FOOTPRINT, C_SIDE = 18, 19, 20, 21
    ROUTE_TIPS = {
        11: "Through θJC and off the case top (two-resistor parts), less what goes on into "
            "a heatsink",
        12: "Through the part's heatsink to the air",
        13: "Down the plated vias inside the part's footprint to the next copper layer",
        14: "Down the copper coins' or pedestal's metal inside the part's footprint to the "
            "next copper layer",
        15: "Through the laminate under the footprint to the next copper layer",
        16: "Off the board's own face inside the footprint",
        17: "Out of the footprint sideways in the mounting layer's copper (the rest)",
        18: "Share of the part's power going down its vias: how much they do",
    }
    PSI_TIPS = {
        8: "Junction-to-top characterisation parameter as mounted on this board (JESD51-2A): "
           "(Tj - T case) / the part's power. Measure the case top and Tj = T case + ΨJT × "
           "power. From the two-resistor model, whose case temperature is its weakest "
           "number: expect the right size, not the data sheet's figure",
        9: "Junction-to-board characterisation parameter as mounted on this board "
           "(JESD51-2A, JESD51-8): (Tj - the board at the package's edge) / the part's "
           "power. The board is read on the lead's pad at the middle of the package's "
           "longest side, where the standard solders the thermocouple. Measure it there "
           "and Tj = T board + ΨJB × power",
    }
    LAYER_COLS = ["Layer", ("T max", du.TEMP), ("T mean", du.TEMP), ("Hotspot x", du.LENGTH),
                  ("Hotspot y", du.LENGTH)]
    ROUTE_COLS = ["Heat leaves by", "Power (W)", "Share"]

    def __init__(self, window, notify: Callable[[str], None], parent=None) -> None:
        super().__init__(parent)
        self.main = window
        self.analysis: an.Analysis | None = None
        self.stale = False
        self._summary = ""
        lay = QVBoxLayout(self)
        self.headline = QLabel("Not run yet. Press Run on the Board tab (F5).")
        self.headline.setWordWrap(True)
        lay.addWidget(self.headline)
        self.kpi = kpi.KpiStrip()
        lay.addWidget(self.kpi)

        def stem() -> str:
            return window.design.stem if window.design else "design"

        def start() -> str:
            return str(window.design.parent) if window.design else ""

        split = QSplitter(Qt.Orientation.Vertical)
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        # The heading, then at the right, as FYPA's tables: clear the column
        # filters, how many rows are shown, and Export table.
        head = QHBoxLayout()
        head.addWidget(QLabel("<b>Parts</b> - sorted worst first. Budget used = (Tj - "
                              "ambient) / (Tj max - ambient); over 85 % warns."))
        head.addStretch(1)
        tl.addLayout(head)
        self.parts = _table(self.PART_COLS)
        for col, tip in self.ROUTE_TIPS.items():
            h = self.parts.horizontalHeaderItem(col)
            if h is not None:
                h.setToolTip(plain(tip + ". Net flows out of the footprint: a neighbour's heat "
                             "passing through mixes in."))
        for col, tip in self.PSI_TIPS.items():
            h = self.parts.horizontalHeaderItem(col)
            if h is not None:
                h.setToolTip(plain(tip + "."))
        self.parts_filter = TableColumnFilter(self.parts, numeric_cols=self.NUMERIC)
        self.parts_filter.changed.connect(self._apply_filter)
        # Click a header to sort by it; no column is sorted until one is clicked,
        # so the rows start in their own order.
        self.parts.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.parts.setSortingEnabled(True)
        self.parts.cellDoubleClicked.connect(self._on_part_double)
        head.addWidget(self.parts_filter.make_clear_button())
        self.parts_count = QLabel("")
        themed_style(self.parts_count, lambda t: f"QLabel {{ color: {t['fg_muted']}; }}")
        head.addWidget(self.parts_count)
        self.parts_export = TableCsvExport(self.parts, name="Part temperatures",
                                           numeric_cols=self.NUMERIC,
                                           file_stem=stem, start_dir=start, notify=notify)
        head.addWidget(self.parts_export.make_button())
        tl.addWidget(self.parts, 1)
        split.addWidget(top)

        bottom = QWidget()
        bl = QHBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        col = QVBoxLayout()
        self.layers = _table(self.LAYER_COLS)
        self.layers.cellDoubleClicked.connect(lambda r, _c: self.layerPicked.emit(r))
        self.layers_export = TableCsvExport(self.layers, name="Layer temperatures",
                                            numeric_cols=(1, 2, 3, 4), file_stem=stem,
                                            start_dir=start, notify=notify)
        lhead = QHBoxLayout()
        lhead.addWidget(QLabel("<b>Layers</b>"))
        lhead.addStretch(1)
        lhead.addWidget(self.layers_export.make_button())
        col.addLayout(lhead)
        col.addWidget(self.layers, 1)
        bl.addLayout(col, 3)
        col = QVBoxLayout()
        col.addWidget(QLabel("<b>Where the heat goes</b>"))
        self.routes = _table(self.ROUTE_COLS)
        col.addWidget(self.routes, 1)
        bl.addLayout(col, 2)
        col = QVBoxLayout()
        col.addWidget(QLabel("<b>Model</b>"))
        self.model_info = QLabel("")
        self.model_info.setWordWrap(True)
        self.model_info.setTextFormat(Qt.TextFormat.RichText)
        self.model_info.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.model_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        themed_style(self.model_info, lambda t: f"QLabel {{ background-color: {t['bg_alt']}; "
                                                "border: none; padding: 6px; }")
        # The assumptions list can run past the panel: scroll it, with the bar
        # only showing when the text does not fit.
        model_scroll = QScrollArea()
        model_scroll.setObjectName("modelInfoScroll")
        model_scroll.setWidget(self.model_info)
        model_scroll.setWidgetResizable(True)
        model_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        model_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        themed_style(model_scroll, lambda t: (
            f"QScrollArea#modelInfoScroll {{ background-color: "
            f"{t['bg_alt']}; border: 1px solid {t['border']}; border-radius: 4px; }}"))
        col.addWidget(model_scroll, 1)
        bl.addLayout(col, 3)
        split.addWidget(bottom)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        lay.addWidget(split, 1)

    def _set_headers(self) -> None:
        """Headings in the units as they are now."""
        self.parts.setHorizontalHeaderLabels(headers(self.PART_COLS))
        self.layers.setHorizontalHeaderLabels(headers(self.LAYER_COLS))
        for col, tip in {**self.ROUTE_TIPS, **self.PSI_TIPS}.items():
            h = self.parts.horizontalHeaderItem(col)
            if h is not None:
                h.setToolTip(plain(tip + (". Net flows out of the footprint: a neighbour's heat "
                                    "passing through mixes in." if col in self.ROUTE_TIPS
                                    else ".")))

    def set_stale(self, stale: bool) -> None:
        """Mark the figures as from before a setup change: the summary line says so and
        the verdict colours go grey, so an old pass isn't read as a current one."""
        if stale != self.stale:
            self.stale = stale
            self._show_stale()

    def _show_stale(self) -> None:
        a = self.analysis
        if a is None:
            return
        old = (f"<b style='color:{_T()['warn']}'>Out of date</b> · " if self.stale else "")
        self.headline.setText(old + self._summary)
        self.kpi.set_dimmed(self.stale)
        status = {p.designator: _STATUS[p.status] for p in a.part_rows}
        for row in range(self.parts.rowCount()):
            name, cell = self.parts.item(row, 0), self.parts.item(row, 1)
            if name is not None and cell is not None:
                cell.setForeground(QColor(_T()["fg_dim"] if self.stale
                                          else kpi.status_colour(status[name.text()])))
        for table in (self.parts, self.routes):
            table.viewport().update()       # the budget and share bars

    def clear(self) -> None:
        self.analysis = None
        self.headline.setText("Not run yet. Press Run on the Board tab (F5).")
        self.kpi.clear()
        for t in (self.parts, self.layers, self.routes):
            t.setRowCount(0)
        self.parts_count.setText("")
        self.model_info.setText("")

    def show_analysis(self, a: an.Analysis) -> None:
        self.analysis = a
        r = a.result
        c = a.counts
        self._set_headers()
        self._summary = (
            f"Hottest point <b>{du.fmt(r.t_max_c, du.TEMP)}</b> with {r.power_in_w:.3g} W in "
            f"{du.fmt_g(r.ambient_c, du.TEMP)} air. {c[an.FAIL]} part(s) over their limit, {c[an.WARN]} "
            f"over {an.WARN_BUDGET:.0%} of their budget, {c[an.UNCHECKED]} without a "
            "junction model.")
        self.headline.setTextFormat(Qt.TextFormat.RichText)
        self.kpi.set_tiles([(v, label, _TONE.get(s, "")) for v, label, s in a.kpis()])
        t = self.parts
        t.setSortingEnabled(False)
        t.setRowCount(len(a.part_rows))
        for i, p in enumerate(a.part_rows):
            t.setItem(i, 0, _txt(p.designator))
            st = kpi.status_item(_STATUS[p.status])
            st.setToolTip(plain(p.accuracy))
            t.setItem(i, 1, st)
            t.setItem(i, 2, _num("" if p.budget_used is None else
                                 f"{100 * p.budget_used:.0f} %",
                                 None if p.budget_used is None else 100 * p.budget_used))
            t.setItem(i, 3, _u(p.t_junction_c, du.TEMP))
            tj = _u(p.tj_max_c, du.TEMP, ".0f")
            tj.setToolTip(plain(f"From the {p.sources.get('tj_max') or 'nowhere'}"))
            t.setItem(i, 4, tj)
            t.setItem(i, 5, _u(p.t_case_c, du.TEMP))
            t.setItem(i, 6, _u(p.t_sink_c, du.TEMP))
            t.setItem(i, 7, _u(p.t_board_c, du.TEMP))
            jt = _u(p.psi_jt, du.TRES, ".3g")
            jt.setToolTip(plain(psi_tip(p, "jt")))
            t.setItem(i, self.C_PSI_JT, jt)
            jb = _u(p.psi_jb, du.TRES, ".3g")
            jb.setToolTip(plain(psi_tip(p, "jb")))
            t.setItem(i, self.C_PSI_JB, jb)
            pw = _num(f"{p.power_w:.3g}", p.power_w)
            pw.setToolTip(plain(f"From the {p.sources.get('power') or 'nowhere'}"))
            t.setItem(i, self.C_POWER, pw)
            c0 = self.C_ROUTES
            for col, key in zip(range(c0, c0 + len(an.ROUTE_KEYS)), an.ROUTE_KEYS,
                                strict=True):
                v = p.routes.get(key)
                if key in ("heatsink", "coin") and not v:
                    v = None
                t.setItem(i, col, _num(_f(v, ".3g"), v))
            vs = p.via_share
            t.setItem(i, self.C_VIA_SHARE, _num("" if vs is None else f"{100 * vs:.0f} %",
                                                None if vs is None else 100 * vs))
            m = _txt(p.level)
            pkg = p.sources.get("package_name")
            m.setToolTip(plain(p.accuracy + (f"\nPackage: {pkg} (from the "
                                       f"{p.sources.get('package')})" if pkg else "")))
            t.setItem(i, self.C_MODEL, m)
            t.setItem(i, self.C_FOOTPRINT, _txt(p.footprint))
            t.setItem(i, self.C_SIDE, _txt(p.side))
        t.setSortingEnabled(True)
        t.resizeColumnsToContents()
        self._apply_filter()
        self._show_stale()

        lt = self.layers
        lt.setRowCount(len(a.layer_rows))
        for i, la in enumerate(a.layer_rows):
            lt.setItem(i, 0, _txt(la.name))
            lt.setItem(i, 1, _u(la.t_max_c, du.TEMP))
            lt.setItem(i, 2, _u(la.t_mean_c, du.TEMP))
            lt.setItem(i, 3, _u(la.hotspot_xy[0], du.LENGTH, ".2f"))
            lt.setItem(i, 4, _u(la.hotspot_xy[1], du.LENGTH, ".2f"))
        lt.resizeColumnsToContents()

        rt = self.routes
        routes = [(k, v) for k, v in r.routes_w.items() if abs(v) > 1e-12]
        rt.setRowCount(len(routes))
        for i, (k, v) in enumerate(routes):
            rt.setItem(i, 0, _txt(k))
            rt.setItem(i, 1, _num(f"{v:.3g}", v))
            share = 100 * v / r.power_in_w if r.power_in_w else 0.0
            rt.setItem(i, 2, _num(f"{share:.1f} %", share))
        rt.resizeColumnsToContents()
        rt.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)

        lines = []
        for name, fh in r.face_h.items():
            lines.append(f"<b>{html.escape(name)} face</b>: convection {fh.h:.2f} W/m²K "
                         f"({fh.correlation}{', outside its range' if fh.extrapolated else ''}"
                         f"), radiation {r.face_h_rad_mean.get(name, 0.0):.2f} W/m²K"
                         + (f" to {du.fmt(r.surround_faces_c[name], du.TEMP)}"
                            if name in r.surround_faces_c else ""))
        if r.sun_w > 0:
            lines.append(f"<b>Sun</b>: {r.sun_w:.3g} W absorbed by the board and the parts' "
                         "tops, on top of the power dissipated.")
        for s in a.sink_rows:
            th = f", θSA {du.fmt(s.theta_sa, du.TRES, '.3g')}" if s.theta_sa is not None else ""
            lines.append(f"<b>Heatsink on {html.escape(s.designator)}</b>: {du.fmt(s.t_sink_c, du.TEMP)} in "
                         f"{du.fmt(s.t_air_c, du.TEMP)} air, {s.heat_w:.3g} W{th}; joined to its "
                         f"{html.escape(s.attached)}. {html.escape(s.how)}.")
        lines.extend(f"<b>Air</b>: {html.escape(x)}" for x in a.air_summary())
        if a.box is not None:
            lines.append(f"<b>Enclosure</b>: {html.escape(a.box.describe())} Margins are judged against "
                         f"the room ({du.fmt_g(a.room_c, du.TEMP)}).")
        info = r.info
        mesh = a.model.mesh
        lines.append(f"<b>Mesh</b>: {mesh.n_nodes} nodes × {len(a.model.layers)} layers, "
                     f"{mesh.n_tris} triangles; {a.info.n_barrels} barrels.")
        lines.append(f"<b>Solver</b>: {info.get('unknowns', '?')} unknowns, {r.iterations} "
                     f"iterations ({'converged' if r.converged else 'NOT converged'}), "
                     f"{r.method}, {a.elapsed_s:.1f} s; energy balance error "
                     f"{r.balance_error_w:.2g} W.")
        lines.append("<b>Assumptions</b>:<ul>" + "".join(
            f"<li>{html.escape(x)}</li>" for x in a.settings.assumptions()) + "</ul>")
        if a.info.notes:
            lines.append("<b>Notes</b>:<ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in a.info.notes)
                         + "</ul>")
        self.model_info.setText("<br>".join(lines))

    def _on_part_double(self, row: int, _col: int) -> None:
        it = self.parts.item(row, 0)
        if it is not None:
            self.partPicked.emit(it.text())

    def _apply_filter(self) -> None:
        total = self.parts.rowCount()
        shown = 0
        for r in range(total):
            keep = self.parts_filter.accepts(r)
            self.parts.setRowHidden(r, not keep)
            shown += int(keep)
        self.parts_count.setText(f"{shown} of {total} part(s)")
