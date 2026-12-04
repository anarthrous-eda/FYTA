"""The Temperatures tab (RESULTS): tiles, each part's margin, each layer's
hottest point and where the heat goes, from one :class:`fyta.analysis.Analysis`.

Every number says which model produced it ("FEM" for the board model, "FEM
+ 2R" for a junction from a two-resistor package model) and the part table's
tooltips give the inputs' sources, as PLAN section 6 asks.
"""
from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fyta import analysis as an
from fyta.viewer import kpi
from fyta.viewer.fypa_copies.table_export import TableCsvExport
from fyta.viewer.fypa_copies.table_filter import TableColumnFilter
from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.sort_item import SortItem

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
        lines = [f"(Tj {p.t_junction_c:.1f} °C - T case {p.t_case_c:.1f} °C) / "
                 f"{p.power_w:.3g} W"]
    else:
        where = ("on the lead's pad at the middle of its longest side"
                 if p.board_edge_on == "pad" else
                 "on the board at the middle of its longest side, 0.5 mm outside the body")
        lines = [f"(Tj {p.t_junction_c:.1f} °C - T board {p.t_board_edge_c:.1f} °C) / "
                 f"{p.power_w:.3g} W", f"T board read {where}"]
    if sheet is not None:
        pkg = p.sources.get("package_name") or "package"
        lines.append(f"Data sheet ({pkg}): {sheet:g} °C/W, on a JEDEC board in still air")
    return "\n".join(lines)


def _table(cols: list[str]) -> QTableWidget:
    t = QTableWidget(0, len(cols))
    t.setHorizontalHeaderLabels(cols)
    t.verticalHeader().setVisible(False)
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    return t


class TemperaturesTab(QWidget):
    #: A part row was double-clicked: show it on the board.
    partPicked = Signal(str)
    #: A layer row was double-clicked: show that layer's hotspot.
    layerPicked = Signal(int)

    PART_COLS = ["Part", "Status", "Budget used", "Tj (°C)", "Tj max (°C)", "T case (°C)",
                 "T sink (°C)", "T board (°C)", "ΨJT (°C/W)", "ΨJB (°C/W)", "Power (W)",
                 "Case to air (W)", "Heatsink (W)", "Vias (W)", "Laminate (W)",
                 "Board face (W)", "Sideways (W)", "Via share", "Model", "Footprint", "Side"]
    NUMERIC = tuple(range(2, 18))
    #: The characterisation parameters' columns.
    C_PSI_JT, C_PSI_JB = 8, 9
    C_POWER = 10
    #: The first heat-route column (:data:`fyta.analysis.ROUTE_KEYS` in order).
    C_ROUTES = 11
    C_VIA_SHARE, C_MODEL, C_FOOTPRINT, C_SIDE = 17, 18, 19, 20
    ROUTE_TIPS = {
        11: "Through θJC and off the case top (two-resistor parts), less what goes on into "
            "a heatsink",
        12: "Through the part's heatsink to the air",
        13: "Down the plated vias inside the part's footprint to the next copper layer",
        14: "Through the laminate under the footprint to the next copper layer",
        15: "Off the board's own face inside the footprint",
        16: "Out of the footprint sideways in the mounting layer's copper (the rest)",
        17: "Share of the part's power going down its vias: how much they do",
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
    LAYER_COLS = ["Layer", "T max (°C)", "T mean (°C)", "Hotspot x (mm)", "Hotspot y (mm)"]
    ROUTE_COLS = ["Heat leaves by", "Power (W)", "Share"]

    def __init__(self, window, notify: Callable[[str], None], parent=None) -> None:
        super().__init__(parent)
        self.main = window
        self.analysis: an.Analysis | None = None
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
        tl.addWidget(QLabel("<b>Parts</b> - sorted worst first. Budget used = (Tj - "
                            "ambient) / (Tj max - ambient); over 85 % warns."))
        self.parts = _table(self.PART_COLS)
        for col, tip in self.ROUTE_TIPS.items():
            h = self.parts.horizontalHeaderItem(col)
            if h is not None:
                h.setToolTip(tip + ". Net flows out of the footprint: a neighbour's heat "
                             "passing through mixes in.")
        for col, tip in self.PSI_TIPS.items():
            h = self.parts.horizontalHeaderItem(col)
            if h is not None:
                h.setToolTip(tip + ".")
        self.parts_filter = TableColumnFilter(self.parts, numeric_cols=self.NUMERIC)
        self.parts_filter.changed.connect(self._apply_filter)
        # Click a header to sort by it; no column is sorted until one is clicked,
        # so the rows start in their own order.
        self.parts.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.parts.setSortingEnabled(True)
        self.parts.cellDoubleClicked.connect(self._on_part_double)
        tl.addWidget(self.parts, 1)
        row = QHBoxLayout()
        row.addWidget(self.parts_filter.make_clear_button())
        row.addStretch(1)
        self.parts_export = TableCsvExport(self.parts, name="Part temperatures",
                                           numeric_cols=self.NUMERIC,
                                           file_stem=stem, start_dir=start, notify=notify)
        row.addWidget(self.parts_export.make_button())
        tl.addLayout(row)
        split.addWidget(top)

        bottom = QWidget()
        bl = QHBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        col = QVBoxLayout()
        col.addWidget(QLabel("<b>Layers</b>"))
        self.layers = _table(self.LAYER_COLS)
        self.layers.cellDoubleClicked.connect(lambda r, _c: self.layerPicked.emit(r))
        col.addWidget(self.layers, 1)
        self.layers_export = TableCsvExport(self.layers, name="Layer temperatures",
                                            numeric_cols=(1, 2, 3, 4), file_stem=stem,
                                            start_dir=start, notify=notify)
        col.addWidget(self.layers_export.make_button(), 0, Qt.AlignmentFlag.AlignRight)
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
        t = _T()
        self.model_info.setStyleSheet(f"QLabel {{ background-color: {t['bg_alt']}; border: "
                                      f"1px solid {t['border']}; border-radius: 4px; "
                                      "padding: 6px; }")
        col.addWidget(self.model_info, 1)
        bl.addLayout(col, 3)
        split.addWidget(bottom)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        lay.addWidget(split, 1)

    def clear(self) -> None:
        self.analysis = None
        self.headline.setText("Not run yet. Press Run on the Board tab (F5).")
        self.kpi.clear()
        for t in (self.parts, self.layers, self.routes):
            t.setRowCount(0)
        self.model_info.setText("")

    def show_analysis(self, a: an.Analysis) -> None:
        self.analysis = a
        r = a.result
        c = a.counts
        self.headline.setText(
            f"Hottest point <b>{r.t_max_c:.1f} °C</b> with {r.power_in_w:.3g} W in "
            f"{r.ambient_c:g} °C air. {c[an.FAIL]} part(s) over their limit, {c[an.WARN]} "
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
            st.setToolTip(p.accuracy)
            t.setItem(i, 1, st)
            t.setItem(i, 2, _num("" if p.budget_used is None else
                                 f"{100 * p.budget_used:.0f} %",
                                 None if p.budget_used is None else 100 * p.budget_used))
            t.setItem(i, 3, _num(_f(p.t_junction_c), p.t_junction_c))
            tj = _num(_f(p.tj_max_c, ".0f"), p.tj_max_c)
            tj.setToolTip(f"From the {p.sources.get('tj_max') or 'nowhere'}")
            t.setItem(i, 4, tj)
            t.setItem(i, 5, _num(_f(p.t_case_c), p.t_case_c))
            t.setItem(i, 6, _num(_f(p.t_sink_c), p.t_sink_c))
            t.setItem(i, 7, _num(_f(p.t_board_c), p.t_board_c))
            jt = _num(_f(p.psi_jt, ".3g"), p.psi_jt)
            jt.setToolTip(psi_tip(p, "jt"))
            t.setItem(i, self.C_PSI_JT, jt)
            jb = _num(_f(p.psi_jb, ".3g"), p.psi_jb)
            jb.setToolTip(psi_tip(p, "jb"))
            t.setItem(i, self.C_PSI_JB, jb)
            pw = _num(f"{p.power_w:.3g}", p.power_w)
            pw.setToolTip(f"From the {p.sources.get('power') or 'nowhere'}")
            t.setItem(i, self.C_POWER, pw)
            c0 = self.C_ROUTES
            for col, key in zip(range(c0, c0 + len(an.ROUTE_KEYS)), an.ROUTE_KEYS,
                                strict=True):
                v = p.routes.get(key)
                if key == "heatsink" and not v:
                    v = None
                t.setItem(i, col, _num(_f(v, ".3g"), v))
            vs = p.via_share
            t.setItem(i, self.C_VIA_SHARE, _num("" if vs is None else f"{100 * vs:.0f} %",
                                                None if vs is None else 100 * vs))
            m = _txt(p.level)
            pkg = p.sources.get("package_name")
            m.setToolTip(p.accuracy + (f"\nPackage: {pkg} (from the "
                                       f"{p.sources.get('package')})" if pkg else ""))
            t.setItem(i, self.C_MODEL, m)
            t.setItem(i, self.C_FOOTPRINT, _txt(p.footprint))
            t.setItem(i, self.C_SIDE, _txt(p.side))
        t.setSortingEnabled(True)
        t.resizeColumnsToContents()
        self._apply_filter()

        lt = self.layers
        lt.setRowCount(len(a.layer_rows))
        for i, la in enumerate(a.layer_rows):
            lt.setItem(i, 0, _txt(la.name))
            lt.setItem(i, 1, _num(f"{la.t_max_c:.1f}", la.t_max_c))
            lt.setItem(i, 2, _num(f"{la.t_mean_c:.1f}", la.t_mean_c))
            lt.setItem(i, 3, _num(f"{la.hotspot_xy[0]:.2f}", la.hotspot_xy[0]))
            lt.setItem(i, 4, _num(f"{la.hotspot_xy[1]:.2f}", la.hotspot_xy[1]))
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
            lines.append(f"<b>{name} face</b>: convection {fh.h:.2f} W/m²K "
                         f"({fh.correlation}{', outside its range' if fh.extrapolated else ''}"
                         f"), radiation {r.face_h_rad_mean.get(name, 0.0):.2f} W/m²K")
        for s in a.sink_rows:
            th = f", θSA {s.theta_sa:.3g} °C/W" if s.theta_sa is not None else ""
            lines.append(f"<b>Heatsink on {s.designator}</b>: {s.t_sink_c:.1f} °C in "
                         f"{s.t_air_c:.1f} °C air, {s.heat_w:.3g} W{th}; joined to its "
                         f"{s.attached}. {s.how}.")
        lines.extend(f"<b>Air</b>: {x}" for x in a.air_summary())
        if a.box is not None:
            lines.append(f"<b>Enclosure</b>: {a.box.describe()} Margins are judged against "
                         f"the room ({a.room_c:g} °C).")
        info = r.info
        mesh = a.model.mesh
        lines.append(f"<b>Mesh</b>: {mesh.n_nodes} nodes × {len(a.model.layers)} layers, "
                     f"{mesh.n_tris} triangles; {a.info.n_barrels} barrels.")
        lines.append(f"<b>Solver</b>: {info.get('unknowns', '?')} unknowns, {r.iterations} "
                     f"iterations ({'converged' if r.converged else 'NOT converged'}), "
                     f"{r.method}, {a.elapsed_s:.1f} s; energy balance error "
                     f"{r.balance_error_w:.2g} W.")
        lines.append("<b>Assumptions</b>:<ul>" + "".join(
            f"<li>{x}</li>" for x in a.settings.assumptions()) + "</ul>")
        if a.info.notes:
            lines.append("<b>Notes</b>:<ul>" + "".join(f"<li>{x}</li>" for x in a.info.notes)
                         + "</ul>")
        self.model_info.setText("<br>".join(lines))

    def _on_part_double(self, row: int, _col: int) -> None:
        it = self.parts.item(row, 0)
        if it is not None:
            self.partPicked.emit(it.text())

    def _apply_filter(self) -> None:
        for r in range(self.parts.rowCount()):
            self.parts.setRowHidden(r, not self.parts_filter.accepts(r))
