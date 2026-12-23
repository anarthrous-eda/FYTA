"""Import Part Data: read each part's power, supply rails and package values
from a spreadsheet, a CSV file or a pasted block
(:mod:`fyta.importers.part_data`).

Two steps. **Columns** shows what each column of the sheet was taken to hold,
the layout found and which design net each rail is, all of which can be
corrected; the heading names it went by are a button away. **Review** shows
every value against what the part has now, lets any of them be edited (an
edited value carries FYPA's pencil) and writes the ticked parts on Apply.
Nothing changes until then.
"""
from __future__ import annotations

import html
import logging
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QFont, QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from fyta import display_units as du
from fyta.board import NET_POWER
from fyta.importers import part_data as pd
from fyta.importers.tables import FILE_FILTER, Table, parse_text, read_table
from fyta.netclass import rail_voltage
from fyta.settings import ThermalSettings
from fyta.thermal import materials as mt
from fyta.viewer.edit_mark import draw_edited_outline, edited_icon
from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.plain_text import plain
from fyta.viewer.prefs import (
    load_import_headings,
    load_small_parts,
    load_spread_names,
    save_import_headings,
    save_small_parts,
)

log = logging.getLogger(__name__)

_EDITED_ROLE = int(Qt.ItemDataRole.UserRole) + 7
_REF_ROLE = int(Qt.ItemDataRole.UserRole) + 8

_STATUS_TIP = {
    pd.NEW: "New: the part has no value here yet.",
    pd.SAME: "The same as the part has now: nothing to write.",
    pd.BLANK: "Blank in the sheet: the part's value is left alone.",
}


def supply_nets(board) -> list[str]:
    """The nets a rail may be: the design's supplies, or every net when it
    marks none."""
    nets: list[str] = list(getattr(board, "nets", ()) or ())
    power: list[str] = sorted(n for n in nets if board.net_role(n) == NET_POWER)
    return power if power else sorted(nets)


class _ReviewDelegate(QStyledItemDelegate):
    """Edits a review cell through the dialog (the cell's text shows the
    change, not only the value) and outlines an edited one."""

    def __init__(self, dialog: PartImportDialog) -> None:
        super().__init__(dialog.tree)
        self._dialog = dialog

    def createEditor(self, parent, option, index):  # noqa: N802 - Qt override
        spec = self._dialog.cell_spec(index)
        if spec is None:
            return None
        if spec[0] == "field" and spec[2] == pd.PKG:
            combo = QComboBox(parent)
            combo.addItems(["", *mt.packages()])
            return combo
        return QLineEdit(parent)

    def setEditorData(self, editor, index) -> None:  # noqa: N802 - Qt override
        text = self._dialog.edit_text(index)
        if isinstance(editor, QComboBox):
            editor.setCurrentIndex(max(editor.findText(text), 0))
        else:
            editor.setText(text)

    def setModelData(self, editor, model, index) -> None:  # noqa: N802 - Qt override
        text = editor.currentText() if isinstance(editor, QComboBox) else editor.text()
        self._dialog.commit(index, text)

    def paint(self, painter, option, index) -> None:
        super().paint(painter, option, index)
        if index.data(_EDITED_ROLE):
            draw_edited_outline(painter, option.rect)


class PartImportDialog(QDialog):
    """The import window on one table; see the module doc."""

    #: The Columns step's table.
    M_COL, M_HEAD, M_SAMPLE, M_HOLDS, M_UNIT = range(5)
    #: The rails table.
    R_RAIL, R_NET, R_VOLTS, R_NOTE = range(4)
    #: The review tree: ``(key, heading)``; a heading with a kind gets its unit.
    REVIEW = (("part", "Part"), ("row", "Row"), (pd.PART_NUMBER, "Part number"),
              (pd.POWER_W, "Power (W)"),
              ("voltage", "Voltage (V)"), ("current", "Current (A)"), (pd.PKG, "Package"),
              ("theta_jc", ("θJC", du.TRES)), ("theta_jb", ("θJB", du.TRES)),
              ("theta_jc_bot", ("θJC bot", du.TRES)), ("tj_max_c", ("Tj max", du.TEMP)),
              (pd.EXCLUDED, "Exclude"), ("note", "Notes"))
    V_PART, V_ROW = 0, 1
    #: The review's notes box shows this many lines before it scrolls.
    _NOTE_LINES = 4

    def __init__(self, window, table: Table, *, path: Path | None = None,
                 cmap: pd.ColumnMap | None = None, review: bool = False) -> None:
        super().__init__(window)
        self.main = window
        self.setWindowTitle("Import Part Data")
        self.resize(1180, 760)
        self.plan: pd.Plan | None = None
        self.applied: int | None = None
        self._filling = False
        self._col = {key: i for i, (key, _h) in enumerate(self.REVIEW)}
        board = window.board
        self._nets = list(getattr(board, "nets", ()) or ())
        self._supply = supply_nets(board) if board is not None else []
        self._part_nets = {c.designator: c.nets for c in getattr(board, "components", ())}

        lay = QVBoxLayout(self)
        self.pages = QStackedWidget()
        lay.addWidget(self.pages, 1)
        self.pages.addWidget(self._build_columns_page())
        self.pages.addWidget(self._build_review_page())
        self.set_table(table, path=path, cmap=cmap)
        if review and self._ready_for_review():
            self.show_review()

    # ==================================================================================
    # The Columns step
    # ==================================================================================

    def _build_columns_page(self):
        from PySide6.QtWidgets import QWidget
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        intro = QLabel(
            "FYTA matched the sheet's headings to what it can import. Check what each "
            "column holds and correct any that is wrong; a column set to Not imported is "
            "ignored. Parts are matched by designator. Nothing changes until you Apply on "
            "the next step.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        src = QHBoxLayout()
        self.source = QLabel("")
        src.addWidget(self.source, 1)
        self.sheet_label = QLabel("Worksheet:")
        src.addWidget(self.sheet_label)
        self.sheet = QComboBox()
        self.sheet.activated.connect(self._on_sheet)
        src.addWidget(self.sheet)
        open_btn = QPushButton("Open File…")
        open_btn.clicked.connect(self._on_open)
        src.addWidget(open_btn)
        paste_btn = QPushButton("Paste")
        paste_btn.setToolTip("Read the block on the clipboard (copied from a spreadsheet)")
        paste_btn.clicked.connect(self._on_paste)
        src.addWidget(paste_btn)
        lay.addLayout(src)

        opts = QHBoxLayout()
        opts.addWidget(QLabel("Headings on row"))
        self.header_row = QSpinBox()
        self.header_row.setSpecialValueText("None")
        self.header_row.setToolTip("The row the column headings are on (None: the sheet has "
                                   "no headings; choose what each column holds below)")
        self.header_row.valueChanged.connect(self._on_header_row)
        opts.addWidget(self.header_row)
        opts.addSpacing(16)
        opts.addWidget(QLabel("Layout"))
        self.layout_combo = QComboBox()
        for key in pd.LAYOUTS:
            self.layout_combo.addItem(pd.LAYOUT_LABELS[key], key)
        self.layout_combo.setToolTip(
            "How the sheet gives a part's power: one figure on its row, a row for each of "
            "its supply rails (voltage and current), or a column for each rail.")
        self.layout_combo.activated.connect(self._on_layout)
        opts.addWidget(self.layout_combo)
        opts.addSpacing(16)
        self.power_label = QLabel("A part's power from")
        opts.addWidget(self.power_label)
        self.power_from = QComboBox()
        self.power_from.addItem("Its rails (the total is checked against them)", pd.POWER_AUTO)
        self.power_from.addItem("The total power column", pd.POWER_TOTAL)
        self.power_from.setToolTip(
            "The sheet has a total and rails. Its rails: the part gets supply rails and "
            "the review flags a total that disagrees with their sum. The total: the part "
            "gets the one figure and the rails are not imported.")
        self.power_from.activated.connect(self._on_power_from)
        opts.addWidget(self.power_from)
        opts.addStretch(1)
        lay.addLayout(opts)

        self.columns = QTableWidget(0, 5)
        self.columns.setHorizontalHeaderLabels(["Column", "Heading", "First values", "Holds",
                                                "Unit"])
        self.columns.verticalHeader().setVisible(False)
        self.columns.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.columns.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.columns.horizontalHeader().setSectionResizeMode(
            self.M_SAMPLE, QHeaderView.ResizeMode.Stretch)
        it = self.columns.horizontalHeaderItem(self.M_UNIT)
        if it is not None:
            it.setToolTip("The unit of a number with none written after it. A unit in the "
                          "heading (Power (mW)) or in the cell (500mW) is used as written.")
        lay.addWidget(self.columns, 3)

        self.rails_box = QGroupBox("Rails")
        rl = QVBoxLayout(self.rails_box)
        note = QLabel("Each rail the sheet names and the net of the design it is. The "
                      "voltage is used where the sheet gives none for a row (it is read "
                      "from the net's name; type it when the name has none).")
        note.setWordWrap(True)
        rl.addWidget(note)
        self.rails_table = QTableWidget(0, 4)
        self.rails_table.setHorizontalHeaderLabels(["Rail in the sheet", "Net in the design",
                                                    "Voltage (V)", ""])
        self.rails_table.verticalHeader().setVisible(False)
        self.rails_table.horizontalHeader().setSectionResizeMode(
            self.R_NOTE, QHeaderView.ResizeMode.Stretch)
        self.rails_table.setColumnWidth(self.R_NET, 260)
        self.rails_table.itemChanged.connect(self._on_rail_voltage)
        rl.addWidget(self.rails_table)
        lay.addWidget(self.rails_box, 2)

        self.problems = QLabel("")
        self.problems.setWordWrap(True)
        self.problems.setStyleSheet(f"QLabel {{ color: {_T()['warn_fg']}; }}")
        lay.addWidget(self.problems)
        self.read_notes = QLabel("")
        self.read_notes.setWordWrap(True)
        lay.addWidget(self.read_notes)

        foot = QHBoxLayout()
        names = QPushButton("Heading Names…")
        names.setToolTip("The headings each value's column may go by (also on the Settings "
                         "tab). Add your sheets' headings and they are read by themselves.")
        names.clicked.connect(self.open_heading_names)
        foot.addWidget(names)
        self.remember = QCheckBox("Remember the headings I set here")
        self.remember.setChecked(True)
        self.remember.setToolTip("On Apply, add the heading of each column you pointed at a "
                                 "value to that value's heading names, so the same sheet is "
                                 "read by itself next time.")
        foot.addWidget(self.remember)
        foot.addStretch(1)
        self.next_btn = QPushButton("Review →")
        self.next_btn.setDefault(True)
        self.next_btn.clicked.connect(self.show_review)
        foot.addWidget(self.next_btn)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        foot.addWidget(cancel)
        lay.addLayout(foot)
        return w

    def set_table(self, table: Table, *, path: Path | None = None,
                  cmap: pd.ColumnMap | None = None) -> None:
        """Read *table* afresh (a new file, sheet or paste)."""
        self.table = table
        self.path = path
        self._manual: dict[int, str | None] = {}
        self._rail_edits: dict[str, tuple[str | None, float | None]] = {}
        self._field_edits: dict[tuple[str, str], str] = {}
        self._sink_edits: dict[tuple[str, str, str], str] = {}
        self.rails: dict[str, pd.RailNet] = {}
        shown = table.name or "the clipboard"
        size = f"{len(table.rows)} row(s), {table.n_cols} column(s)"
        self.source.setText(f"From <b>{html.escape(shown)}</b>: {size}")
        self._filling = True
        self.sheet.clear()
        self.sheet.addItems(list(table.sheets))
        self.sheet.setCurrentIndex(max(self.sheet.findText(table.sheet), 0))
        many = len(table.sheets) > 1
        self.sheet.setVisible(many)
        self.sheet_label.setVisible(many)
        self.header_row.setRange(0, max(len(table.rows), 0))
        self._filling = False
        self.read_notes.setText(plain(" ".join(table.notes)))
        self.read_notes.setVisible(bool(table.notes))
        if cmap is not None:
            self.cmap = cmap
            self._fill_columns()
        else:
            self._detect()

    def _detect(self, *, layout: str | None = None, header: int | None | str = "find") -> None:
        old = getattr(self, "cmap", None)
        cmap = pd.detect(self.table, load_import_headings(), nets=self._nets, layout=layout,
                         header_row=header)
        allowed = {p.key for p in pd.params_for(cmap.layout)}
        for i, param in self._manual.items():
            if i < len(cmap.columns) and (param is None or param in allowed):
                pd.set_column(cmap, cmap.columns[i], param)
        if old is not None and layout is not None:
            cmap.power_from = old.power_from
        self.cmap = cmap
        self._fill_columns()

    def _fill_columns(self) -> None:
        self._filling = True
        cmap = self.cmap
        self.header_row.setValue(0 if cmap.header_row is None else cmap.header_row + 1)
        self.layout_combo.setCurrentIndex(max(self.layout_combo.findData(cmap.layout), 0))
        self.power_from.setCurrentIndex(max(self.power_from.findData(cmap.power_from), 0))
        t = self.columns
        t.setRowCount(len(cmap.columns))
        params = pd.params_for(cmap.layout)
        for r, c in enumerate(cmap.columns):
            t.setItem(r, self.M_COL, QTableWidgetItem(c.letter))
            head = QTableWidgetItem(c.heading)
            t.setItem(r, self.M_HEAD, head)
            sample = QTableWidgetItem(",  ".join(c.samples))
            sample.setToolTip(plain("\n".join(c.samples)))
            t.setItem(r, self.M_SAMPLE, sample)
            holds = QComboBox()
            holds.addItem("Not imported", None)
            for p in params:
                holds.addItem(p.label, p.key)
                holds.setItemData(holds.count() - 1, p.tip, Qt.ItemDataRole.ToolTipRole)
            holds.setCurrentIndex(max(holds.findData(c.param), 0))
            holds.activated.connect(lambda _i, r=r, combo=holds: self._on_holds(r, combo))
            t.setCellWidget(r, self.M_HOLDS, holds)
            self._set_unit_cell(r, c)
        t.resizeColumnsToContents()
        t.horizontalHeader().setSectionResizeMode(self.M_SAMPLE, QHeaderView.ResizeMode.Stretch)
        self._filling = False
        self._after_map_change()

    def _set_unit_cell(self, r: int, c: pd.Column) -> None:
        kind = pd.PARAM[c.param].kind if c.param else ""
        choices = pd.unit_choices(kind)
        unit = QComboBox()
        if choices:
            default = pd.default_unit(kind)
            given = c.unit or default
            shown = list(choices)
            match = next((u for u in shown if pd.same_unit(u, given)), None)
            if match is None:
                shown.append(given)
                match = given
            unit.addItems(shown)
            unit.setCurrentText(match)
            unit.setToolTip("Bare numbers in this column are in this unit")
            unit.activated.connect(lambda _i, r=r, combo=unit: self._on_unit(r, combo))
        else:
            unit.setEnabled(False)
        self.columns.setCellWidget(r, self.M_UNIT, unit)

    def set_column(self, index: int, param: str | None) -> None:
        """Point sheet column *index* at *param* (None: not imported), as the
        Holds drop-down does."""
        c = self.cmap.columns[index]
        pd.set_column(self.cmap, c, param)
        self._manual[index] = param
        self._filling = True
        holds = self.columns.cellWidget(index, self.M_HOLDS)
        if isinstance(holds, QComboBox):
            holds.setCurrentIndex(max(holds.findData(param), 0))
        self._set_unit_cell(index, c)
        self._filling = False
        self._after_map_change()

    def _on_holds(self, r: int, combo: QComboBox) -> None:
        if not self._filling:
            self.set_column(r, combo.currentData())

    def _on_unit(self, r: int, combo: QComboBox) -> None:
        if self._filling:
            return
        c = self.cmap.columns[r]
        c.unit = combo.currentText()
        # The rail columns of one sheet are nearly always in one unit: set
        # the others that state none.
        if c.rail:
            for i, other in enumerate(self.cmap.columns):
                if other is not c and other.rail and other.param == c.param \
                        and not pd.heading_key(other.heading)[1]:
                    other.unit = c.unit
                    self._filling = True
                    self._set_unit_cell(i, other)
                    self._filling = False

    def _on_header_row(self, value: int) -> None:
        if self._filling:
            return
        self._manual.clear()
        self._detect(header=None if value == 0 else value - 1)

    def _on_layout(self, _index: int) -> None:
        if self._filling:
            return
        self._detect(layout=self.layout_combo.currentData(), header=self.cmap.header_row)

    def _on_power_from(self, _index: int) -> None:
        self.cmap.power_from = self.power_from.currentData()

    def _on_sheet(self, _index: int) -> None:
        if self._filling or self.path is None:
            return
        try:
            self.set_table(read_table(self.path, self.sheet.currentText()), path=self.path)
        except (OSError, ValueError) as e:
            self.problems.setText(plain(str(e)))

    def _on_open(self) -> None:
        start = str(self.path.parent) if self.path else (
            str(self.main.design.parent) if self.main.design else "")
        path, _ = QFileDialog.getOpenFileName(self, "Import Part Data", start, FILE_FILTER)
        if path:
            self.load_file(Path(path))

    def load_file(self, path: Path, sheet: str | None = None) -> bool:
        try:
            self.set_table(read_table(path, sheet), path=path)
        except (OSError, ValueError) as e:
            self.problems.setText(plain(str(e)))
            return False
        return True

    def _on_paste(self) -> None:
        text = QGuiApplication.clipboard().text()
        if not text.strip():
            self.problems.setText("The clipboard holds no text: copy the cells in the "
                                  "spreadsheet first.")
            return
        self.set_table(parse_text(text, name="Clipboard"))

    def open_heading_names(self):
        """The heading names (the Settings box, in a window of its own);
        the sheet is read again when it closes. Returned for tests."""
        from fyta.viewer.import_headings import HeadingNamesDialog
        dlg = HeadingNamesDialog(self)
        dlg.finished.connect(lambda _r: self._detect(
            layout=None, header=self.cmap.header_row))
        dlg.setModal(True)
        dlg.show()
        return dlg

    def _after_map_change(self) -> None:
        """The columns changed: the rails they name, what stops the read."""
        cmap = self.cmap
        has_rails = cmap.layout != pd.LAYOUT_PART
        both = has_rails and cmap.first(pd.POWER_W) is not None
        self.power_from.setVisible(both)
        self.power_label.setVisible(both)
        data = pd.extract(self.table, cmap, load_spread_names())
        matched = pd.match_rails(data.rails, self._nets)
        for key, rn in matched.items():
            net, volts = self._rail_edits.get(key, (None, None))
            if net is not None:
                rn.net = net
                rn.in_design = net.upper() in {n.upper() for n in self._nets}
                named = rail_voltage(net)
                rn.voltage = named if named is not None else rail_voltage(rn.rail)
            if volts is not None:
                rn.voltage, rn.entered = volts, True
        self.rails = matched
        self._fill_rails(data.rails)
        self.rails_box.setVisible(has_rails and bool(data.rails))
        problems = pd.map_problems(cmap)
        self.problems.setText(plain("\n".join(problems)))
        self.problems.setVisible(bool(problems))
        self.next_btn.setEnabled(not problems)

    def _fill_rails(self, names: list[str]) -> None:
        self._filling = True
        t = self.rails_table
        t.setRowCount(len(names))
        for r, name in enumerate(names):
            rn = self.rails[name.upper()]
            it = QTableWidgetItem(name or "(not named)")
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            it.setData(Qt.ItemDataRole.UserRole, name.upper())
            t.setItem(r, self.R_RAIL, it)
            net = QComboBox()
            net.setEditable(True)
            net.addItems(self._supply)
            net.setCurrentText(rn.net)
            key = name.upper()
            net.currentTextChanged.connect(
                lambda text, key=key: self._on_rail_net(key, text))
            t.setCellWidget(r, self.R_NET, net)
            v = QTableWidgetItem("" if rn.voltage is None else format(rn.voltage, ".4g"))
            if rn.voltage is None:
                v.setToolTip("Not in the name: type the rail's voltage (or the rows of the "
                             "sheet must give it)")
            t.setItem(r, self.R_VOLTS, v)
            self._show_rail_note(r, rn)
        t.resizeColumnToContents(self.R_RAIL)
        self._filling = False

    def _show_rail_note(self, r: int, rn: pd.RailNet) -> None:
        """What is missing for a rail, beside it."""
        bits = []
        if self._nets and not rn.in_design:
            bits.append("not a net of this design: choose the net it is, or keep the name")
        if rn.voltage is None:
            bits.append("no voltage in its name: type it, unless the sheet's rows give it")
        was = self._filling
        self._filling = True
        it = QTableWidgetItem("; ".join(bits).capitalize())
        it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
        it.setForeground(QBrush(QColor(_T()["warn_fg"])))
        self.rails_table.setItem(r, self.R_NOTE, it)
        self._filling = was

    def _on_rail_net(self, key: str, text: str) -> None:
        if self._filling:
            return
        self.set_rail(key, net=text.strip())

    def _on_rail_voltage(self, item: QTableWidgetItem) -> None:
        if self._filling or item.column() != self.R_VOLTS:
            return
        name = self.rails_table.item(item.row(), self.R_RAIL)
        key = name.data(Qt.ItemDataRole.UserRole) if name is not None else None
        if key is None:
            return
        text = item.text().strip()
        try:
            volts = pd.parse_value(text, pd.VOLTAGE) if text else None
        except ValueError as e:
            self.problems.setText(plain(str(e)))
            self.problems.setVisible(True)
            return
        self.set_rail(key, voltage=volts, clear_voltage=volts is None)

    def set_rail(self, rail: str, *, net: str | None = None, voltage: float | None = None,
                 clear_voltage: bool = False) -> None:
        """Say which design *net* a sheet rail is, or its *voltage*."""
        key = rail.upper()
        had_net, had_volts = self._rail_edits.get(key, (None, None))
        if net is not None:
            had_net = net
        if voltage is not None:
            had_volts = voltage
        elif clear_voltage:
            had_volts = None
        self._rail_edits[key] = (had_net, had_volts)
        rn = self.rails.get(key)
        if rn is None:
            return
        if had_net is not None:
            rn.net = had_net
            rn.in_design = had_net.upper() in {n.upper() for n in self._nets}
        named = rail_voltage(rn.net)
        rn.voltage = named if named is not None else rail_voltage(rn.rail)
        rn.entered = had_volts is not None
        if had_volts is not None:
            rn.voltage = had_volts
        for r in range(self.rails_table.rowCount()):
            it = self.rails_table.item(r, self.R_RAIL)
            if it is None or it.data(Qt.ItemDataRole.UserRole) != key:
                continue
            # Show the voltage that follows from a new net.
            if net is not None and had_volts is None:
                self._filling = True
                v = self.rails_table.item(r, self.R_VOLTS)
                if v is not None:
                    v.setText("" if rn.voltage is None else format(rn.voltage, ".4g"))
                self._filling = False
            self._show_rail_note(r, rn)

    def _ready_for_review(self) -> bool:
        """Nothing left to ask on the Columns step: every column with a
        heading holds something, and the map reads."""
        if pd.map_problems(self.cmap):
            return False
        return all(c.param is not None for c in self.cmap.columns if c.heading)

    # ==================================================================================
    # The Review step
    # ==================================================================================

    def _build_review_page(self):
        from PySide6.QtWidgets import QWidget
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        intro = QLabel(
            "What the sheet gives each part, against what it has now. A plain value is "
            "new; <i>a → b</i> changes a value; grey is the same as now; red could not be "
            "read and is left out. Double-click a value to change it (a pencil marks the "
            "ones you changed). Untick a part to leave it as it is. Nothing is written "
            "until you press Apply.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(len(self.REVIEW))
        self.tree.setEditTriggers(QTreeWidget.EditTrigger.DoubleClicked
                                  | QTreeWidget.EditTrigger.EditKeyPressed)
        self.tree.setItemDelegate(_ReviewDelegate(self))
        self.tree.itemChanged.connect(self._on_item_changed)
        lay.addWidget(self.tree, 1)
        self.unmatched = QLabel("")
        self.unmatched.setWordWrap(True)
        self.unmatched.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.unmatched)
        # One note a line in a box of a few lines that scrolls: a large sheet's
        # notes would otherwise push the table off the window.
        self.plan_notes = QPlainTextEdit()
        self.plan_notes.setReadOnly(True)
        self.plan_notes.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        fm = self.plan_notes.fontMetrics()
        self.plan_notes.setMaximumHeight(fm.lineSpacing() * self._NOTE_LINES + 12)
        lay.addWidget(self.plan_notes)
        opts = QHBoxLayout()
        self.blank_clears = QCheckBox("Blank cells clear my values")
        self.blank_clears.setToolTip(
            "Off: a blank cell leaves the part's value alone. On: a blank cell in an "
            "imported column takes away the value you entered for the part, so the "
            "design's or the library's applies again.")
        self.blank_clears.toggled.connect(lambda _on: self._replan())
        opts.addWidget(self.blank_clears)
        self.replace_sinks = QCheckBox("Replace each part's rails with the sheet's")
        self.replace_sinks.setToolTip(
            "Off: the sheet's rails are merged into the part's supply rails by net (a "
            "rail the sheet does not name is kept). On: the part's rails become exactly "
            "the sheet's.")
        opts.addWidget(self.replace_sinks)
        opts.addSpacing(18)
        on, below = load_small_parts()
        self.small_on = QCheckBox("Parts under")
        self.small_on.setChecked(on)
        self.small_on.setToolTip(
            "Put a part whose power is under this figure into the spread power, spread "
            "over the board, instead of putting it in at the part: a ferrite bead's or a "
            "pull-up's heat is too small to be worth a heat load of its own. A part at or "
            "over it comes back out. Right-click a part on the Parts tab to change one.")
        self.small_on.toggled.connect(lambda _on: self._on_small_parts())
        opts.addWidget(self.small_on)
        self.small_w = QLineEdit(f"{below * 1e3:g} mW")
        self.small_w.setMaximumWidth(90)
        self.small_w.setToolTip(self.small_on.toolTip())
        self.small_w.editingFinished.connect(self._on_small_parts)
        opts.addWidget(self.small_w)
        opts.addWidget(QLabel("go into the spread power"))
        self.small_count = QLabel("")
        opts.addWidget(self.small_count)
        opts.addStretch(1)
        lay.addLayout(opts)
        foot = QHBoxLayout()
        back = QPushButton("← Columns")
        back.clicked.connect(lambda: self.pages.setCurrentIndex(0))
        foot.addWidget(back)
        foot.addStretch(1)
        self.count = QLabel("")
        foot.addWidget(self.count)
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.clicked.connect(self.apply)
        foot.addWidget(self.apply_btn)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        foot.addWidget(cancel)
        lay.addLayout(foot)
        return w

    def show_review(self) -> bool:
        """Go to the Review step; False when the columns do not read yet."""
        if pd.map_problems(self.cmap):
            self.pages.setCurrentIndex(0)
            return False
        self._replan()
        self.pages.setCurrentIndex(1)
        self.apply_btn.setDefault(True)
        return True

    def _replan(self) -> None:
        if self.main.project is None:
            return
        data = pd.extract(self.table, self.cmap, load_spread_names())
        spread_now = ThermalSettings.from_dict(self.main.project.thermal_settings).spread_power_w
        self.plan = pd.plan(data, self.main.parts, self.main.project.parts,
                            rails=self.rails, nets=self._nets, part_nets=self._part_nets,
                            power_from=self.cmap.power_from,
                            blank_clears=self.blank_clears.isChecked(),
                            spread_now=spread_now)
        for pp in self.plan.parts:
            des = pp.designator.upper()
            for key, c in pp.fields.items():
                text = self._field_edits.get((des, key))
                if text is not None:
                    pd.edit_field(c, text)
            for k in pp.sinks:
                for which in ("voltage", "current"):
                    text = self._sink_edits.get((des, k.net.upper(), which))
                    if text is not None:
                        pd.edit_sink(k, which, text)
            if pp.writes():
                pp.ticked = True
        self._mark_small()
        self._fill_review()

    def small_parts_w(self) -> float | None:
        """The small-parts rule's figure (W), None when it is off or does
        not read."""
        if not self.small_on.isChecked():
            return None
        from fyta.parts import parse_quantity
        text = self.small_w.text().strip()
        w = parse_quantity(text, "W")
        if w is None:
            try:
                w = float(text.replace(",", "."))
            except ValueError:
                return None
        return w if w > 0 else None

    def _mark_small(self) -> None:
        if self.plan is None:
            return
        pd.mark_small(self.plan, self.small_parts_w())
        self._show_small_count()
        bad = self.small_on.isChecked() and self.small_parts_w() is None
        self.small_w.setStyleSheet(f"color: {_T()['warn_fg']};" if bad else "")

    def _show_small_count(self) -> None:
        """How many ticked parts go into the spread power, and their power."""
        small = [pp for pp in self.plan.parts if pp.to_spread and pp.ticked] \
            if self.plan is not None else []
        w = sum(pp.power_after() or 0.0 for pp in small)
        self.small_count.setText(plain(f"{du.plural(len(small), 'part')}, {du.watts(w)}"
                                 if small else ""))

    def _on_small_parts(self) -> None:
        w = self.small_parts_w()
        if w is not None or not self.small_on.isChecked():
            save_small_parts(self.small_on.isChecked(), w if w is not None
                             else load_small_parts()[1])
        if self.plan is None or self.pages.currentIndex() != 1:
            return
        self._mark_small()
        self._fill_review()

    def _fill_review(self) -> None:
        plan = self.plan
        if plan is None:
            return
        self._filling = True
        tree = self.tree
        tree.clear()
        tree.setHeaderLabels([h if isinstance(h, str) else du.label(h[0], h[1])
                              for _k, h in self.REVIEW])
        self._refs: list[tuple[pd.PartPlan, pd.SinkChange | None]] = []
        self._tops: list[tuple[QTreeWidgetItem, pd.PartPlan]] = []
        for pp in plan.parts:
            top = QTreeWidgetItem(tree)
            top.setFlags(top.flags() | Qt.ItemFlag.ItemIsUserCheckable
                         | Qt.ItemFlag.ItemIsEditable)
            top.setData(0, _REF_ROLE, len(self._refs))
            self._refs.append((pp, None))
            self._tops.append((top, pp))
            top.setText(self.V_PART, pp.designator)
            top.setText(self.V_ROW, str(pp.row))
            top.setCheckState(self.V_PART, Qt.CheckState.Checked if pp.ticked
                              else Qt.CheckState.Unchecked)
            for k in pp.sinks:
                ch = QTreeWidgetItem(top)
                ch.setFlags(ch.flags() | Qt.ItemFlag.ItemIsEditable)
                ch.setData(0, _REF_ROLE, len(self._refs))
                self._refs.append((pp, k))
                ch.setText(self.V_ROW, "")
            self._show_part(top, pp)
            top.setExpanded(True)
        used = {key for pp in plan.parts for key in pp.fields}
        sinks = any(pp.sinks for pp in plan.parts)
        for key, i in self._col.items():
            if key in ("part", "row", "note"):
                continue
            show = sinks if key in ("voltage", "current") else (
                key in used or (key == pd.POWER_W and sinks))
            tree.setColumnHidden(i, not show)
        for i in range(len(self.REVIEW) - 1):
            tree.resizeColumnToContents(i)
        self._filling = False
        if plan.unmatched:
            names = ", ".join(f"{d} (row {r})" for d, r in plan.unmatched[:40])
            more = len(plan.unmatched) - 40
            self.unmatched.setText(
                f"<b>Not in this design ({len(plan.unmatched)}):</b> {html.escape(names)}"
                + (f" and {more} more" if more > 0 else "") + ". These rows are not imported.")
        self.unmatched.setVisible(bool(plan.unmatched))
        self.plan_notes.setPlainText("\n".join(plan.notes))
        self.plan_notes.setVisible(bool(plan.notes))
        self._update_count()

    def _show_part(self, top: QTreeWidgetItem, pp: pd.PartPlan) -> None:
        """(Re)draw a part's row and its rails."""
        was = self._filling
        self._filling = True
        for key, c in pp.fields.items():
            self._show_change(top, self._col[key], c)
        notes = list(pp.notes)
        if pp.sinks:
            total = pp.rails_power
            col = self._col[pd.POWER_W]
            top.setText(col, "?" if total is None else pd.format_value(total, pd.POWER))
            top.setToolTip(col, "The sum of its rails below")
            if pp.to_sinks:
                notes.append("Its power becomes the sum of its rails.")
            for i, k in enumerate(pp.sinks):
                self._show_sink(top.child(i), k)
        notes += [f"{pd.PARAM[key].label}: {c.error}" for key, c in pp.fields.items()
                  if c.error]
        if pp.to_spread:
            notes.append("Under the small-parts figure: its power goes into the spread "
                         "power, not to the part"
                         + (", and the power it has now is taken away." if pp.had_power
                            else "."))
        note = " ".join(notes)
        top.setText(self._col["note"], note)
        top.setToolTip(self._col["note"], plain(note))
        self._filling = was

    def _style(self, item: QTreeWidgetItem, col: int, status: str, edited: bool) -> None:
        t = _T()
        colour = {pd.SAME: t["fg_dim"], pd.BLANK: t["fg_dim"],
                  pd.ERROR: t["warn_fg"]}.get(status, t["fg"])
        item.setForeground(col, QBrush(QColor(colour)))
        font = QFont(self.tree.font())
        font.setBold(edited)
        item.setFont(col, font)
        item.setIcon(col, edited_icon() if edited else self._no_icon())
        item.setData(col, _EDITED_ROLE, bool(edited))

    @staticmethod
    def _no_icon():
        from PySide6.QtGui import QIcon
        return QIcon()

    def _show_change(self, item: QTreeWidgetItem, col: int, c: pd.Change) -> None:
        new = pd.format_value(c.new, c.kind)
        old = pd.format_value(c.old, c.kind)
        if c.status == pd.ERROR:
            text, tip = c.raw, f"{c.error}. Not imported: double-click to correct it."
        elif c.status == pd.CHANGED:
            text = f"{old} → {new}"
            tip = (f"Changes {old} to {new}. The value now is "
                   + ("one you entered." if c.old_user
                      else "from the design, a data sheet or the library."))
        elif c.status == pd.CLEARED:
            text, tip = f"{old} → (cleared)", ("Blank in the sheet: the value you entered "
                                               "is taken away.")
        else:
            text, tip = new, _STATUS_TIP.get(c.status, "")
        if c.edited:
            tip = (tip + " " if tip else "") + "Edited here."
        item.setText(col, text)
        item.setToolTip(col, plain(tip))
        self._style(item, col, c.status, c.edited)

    def _show_sink(self, item: QTreeWidgetItem, k: pd.SinkChange) -> None:
        item.setText(self.V_PART, (k.net or "(no net)") + (" (output)" if k.delivers else ""))
        if k.rail and k.rail.upper() != k.net.upper():
            item.setToolTip(self.V_PART, plain(f"'{k.rail}' in the sheet"))
        for which, kind, old in (("voltage", pd.VOLTAGE, k.old.voltage_v if k.old else None),
                                 ("current", pd.CURRENT, k.old.current_a if k.old else None)):
            col = self._col[which]
            value = getattr(k, which)
            new = pd.format_value(value, kind)
            changed = k.old is not None and not pd.same_value(value, old, kind)
            item.setText(col, f"{pd.format_value(old, kind) or '?'} → {new or '?'}"
                         if changed else new)
            status = k.status if k.status in (pd.ERROR, pd.SAME) else (
                pd.CHANGED if changed else (pd.NEW if k.old is None else pd.SAME))
            self._style(item, col, status, which in k.edited)
        pw = k.power_w
        item.setText(self._col[pd.POWER_W], "" if pw is None else pd.format_value(pw, pd.POWER))
        note = "; ".join([*k.notes, *([k.error] if k.error else [])])
        item.setText(self._col["note"], note)
        item.setToolTip(self._col["note"], plain(note))
        colour = _T()["warn_fg"] if k.error or k.voltage is None else _T()["fg_dim"]
        item.setForeground(self._col["note"], QBrush(QColor(colour)))

    # --- editing the review ---------------------------------------------------------

    def _ref(self, item: QTreeWidgetItem | None):
        if item is None:
            return None
        i = item.data(0, _REF_ROLE)
        return self._refs[i] if isinstance(i, int) and 0 <= i < len(self._refs) else None

    def cell_spec(self, index):
        """What a review cell edits: ``("field", part, key)``, ``("sink",
        part, sink, which)`` or None (not editable)."""
        ref = self._ref(self.tree.itemFromIndex(index))
        if ref is None:
            return None
        pp, sink = ref
        key = self.REVIEW[index.column()][0]
        if sink is None:
            return ("field", pp, key) if key in pp.fields else None
        return ("sink", pp, sink, key) if key in ("voltage", "current") else None

    def edit_text(self, index) -> str:
        spec = self.cell_spec(index)
        if spec is None:
            return ""
        if spec[0] == "field":
            c = spec[1].fields[spec[2]]
            return c.raw if c.error else pd.format_value(c.new, c.kind)
        value = getattr(spec[2], spec[3])
        return pd.format_value(value, pd.VOLTAGE if spec[3] == "voltage" else pd.CURRENT)

    def commit(self, index, text: str) -> None:
        """A review cell was edited to *text*."""
        spec = self.cell_spec(index)
        if spec is None or text.strip() == self.edit_text(index).strip():
            return
        pp = spec[1]
        des = pp.designator.upper()
        if spec[0] == "field":
            pd.edit_field(pp.fields[spec[2]], text)
            self._field_edits[(des, spec[2])] = text
        else:
            pd.edit_sink(spec[2], spec[3], text)
            self._sink_edits[(des, spec[2].net.upper(), spec[3])] = text
        self._mark_small()                  # its power may have crossed the figure
        item = self.tree.itemFromIndex(index)
        top = item.parent() or item
        if pp.writes() and not pp.ticked:
            pp.ticked = True
            self._filling = True
            top.setCheckState(self.V_PART, Qt.CheckState.Checked)
            self._filling = False
        self._show_part(top, pp)
        self._update_count()

    def edit_cell(self, designator: str, key: str, text: str, net: str | None = None) -> None:
        """Edit a review value as a double-click and typing would: field
        *key* of a part, or (with *net*) a rail's ``"voltage"`` /
        ``"current"``."""
        col = self._col[key]
        for top, pp in self._tops:
            if pp.designator.upper() != designator.upper():
                continue
            item = top
            if net is not None:
                item = next((top.child(i) for i, k in enumerate(pp.sinks)
                             if k.net.upper() == net.upper()), None)
            if item is not None:
                self.commit(self.tree.indexFromItem(item, col), text)
            return
        raise KeyError(designator)

    def _on_item_changed(self, item: QTreeWidgetItem, col: int) -> None:
        if self._filling or col != self.V_PART:
            return
        ref = self._ref(item)
        if ref is None or ref[1] is not None:
            return
        ref[0].ticked = item.checkState(self.V_PART) == Qt.CheckState.Checked
        self._update_count()

    def _update_count(self) -> None:
        plan = self.plan
        if plan is None:
            return
        n = plan.counts()
        ticked = [pp for pp in plan.parts if pp.ticked]
        bits = [f"{n[pd.NEW]} new", f"{n[pd.CHANGED]} changed", f"{n[pd.SAME]} the same"]
        if n[pd.CLEARED]:
            bits.append(f"{n[pd.CLEARED]} cleared")
        if n[pd.ERROR]:
            bits.append(f"{n[pd.ERROR]} not readable (left out)")
        self._show_small_count()
        self.count.setText(f"{len(ticked)} of {du.plural(len(plan.parts), 'part')} ticked: "
                           + ", ".join(bits))
        self.apply_btn.setEnabled(any(pp.writes() or (pp.to_spread and pp.power_after())
                                      for pp in ticked))

    def summary(self) -> str:
        return self.count.text()

    # --- applying -------------------------------------------------------------------

    def apply(self) -> None:
        if self.main.project is None or self.plan is None:
            return
        setups, n = pd.apply(self.main.project.parts, self.plan,
                             replace_sinks=self.replace_sinks.isChecked())
        ts = ThermalSettings.from_dict(self.main.project.thermal_settings)
        spread, shares = pd.spread_after(self.plan, ts.spread_power_w, ts.spread_parts)
        if self.remember.isChecked():
            learnt = pd.remembered(load_import_headings(), self.cmap)
            if learnt is not None:
                save_import_headings(learnt)
        self.applied = n
        self.main.project.parts = setups
        self.main.parts_tab.changed.emit()
        if spread is not None:
            self.main.set_spread({"spread_power_w": spread, "spread_parts": shares})
        msg = (f"Imported part data for {du.plural(n, 'part')} from "
               f"{self.table.name or 'the clipboard'}")
        into = [pp for pp in self.plan.parts if pp.ticked and pp.to_spread]
        if into:
            w = sum(pp.power_after() or 0.0 for pp in into)
            msg += f" ({du.plural(len(into), 'small part')}, {du.watts(w)}, into the spread power)"
        if spread is not None:
            msg += (f", and the spread power is now {du.watts(spread)}" if spread > 0
                    else ", and cleared the spread power")
        if self.plan.unmatched:
            msg += f"; {len(self.plan.unmatched)} row(s) were not in this design"
        log.info(msg)
        for d, r in self.plan.unmatched:
            log.info("Import Part Data: row %s (%s) is not in this design", r, d)
        self.main.notify(msg + ".")
        self.accept()
