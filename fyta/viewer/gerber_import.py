# Adapted from FYPA (github.com/anarthrous-eda/FYPA) fypa/gerber/import_ui.py
# (GerberFilesPage, GerberStackupPage) and fypa/viewer/gerber_import_wizard.py
# (GerberImportWizard) at commit e37b443. Changes: FYTA's roles (X3 component
# layers, the job file) and their source shown; roles pre-filled from the job
# file and the X2 file functions, the stackup from the job file; an Add
# Folder... button; the last step saves the Gerber design (.fyta) instead of
# importing in the window; FYTA's theme. AGPL-3.0-or-later; see NOTICE.
"""The Import Gerber Files window.

One window with the steps listed down the left and the current step on the
right, as FYPA's:

1. **Files & roles** - the picked files and each one's role (copper layer,
   drill, outline, silk, X3 component layer, job file, ignore), pre-filled
   from the Gerber job file, the files' X2 ``.FileFunction`` or their names,
   and editable.
2. **Stackup** - copper and dielectric thickness per copper layer,
   pre-filled from the job file's material stackup when there is one.
3. **Review & save** - a summary; Save asks where to write the Gerber
   design (``.fyta``) and writes it
   (:func:`fyta.importers.gerber.design.create_gerber_design`).

Entry point: :func:`import_gerber_dialog`.
"""
from __future__ import annotations

import html
import logging
import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fyta.importers.gerber.design import (
    COPPER_WEIGHTS,
    ROLE_JOB,
    ROLE_LABELS,
    Classified,
    MappingCheck,
    classify_paths,
    create_gerber_design,
    default_layer_name,
    default_stackup,
    role_label,
    validate_mapping,
)
from fyta.importers.gerber.extract import GerberStackupLayer
from fyta.importers.gerber.jobfile import DEFAULT_BOARD_MM, JobFile, read_job_file
from fyta.viewer.fypa_copies.theme import _file_dialog_options, _T

log = logging.getLogger(__name__)

STEP_FILES = 0
STEP_STACKUP = 1
STEP_REVIEW = 2

_STEPS = (
    ("Files & roles",
     "Pick the board's Gerber, drill and job files and check what each one is."),
    ("Stackup",
     "Set the copper and dielectric thickness of each copper layer."),
    ("Review & save",
     "Check the summary, then save the Gerber design. You can still go back."),
)

#: File-picker filter for Add Files...
GERBER_FILE_FILTER: str = (
    "Gerber / Excellon / job ("
    "*.gbr *.GBR *.gbrjob *.gtl *.GTL *.gbl *.GBL *.g* *.G* "
    "*.cmp *.CMP *.sol *.SOL *.gko *.GKO *.gm1 *.GM1 "
    "*.gto *.GTO *.gbo *.GBO "
    "*.drl *.DRL *.xln *.XLN *.txt *.TXT *.tap *.TAP *.nc *.NC);;"
    "All files (*)"
)
#: Extensions Add Folder... picks up (lower case; ``.g<n>`` inner layers too).
_FOLDER_SUFFIXES = frozenset({
    ".gbr", ".gbrjob", ".gtl", ".gbl", ".gko", ".gm1", ".gto", ".gbo", ".gtp", ".gbp",
    ".gts", ".gbs", ".cmp", ".sol", ".drl", ".xln", ".tap", ".nc", ".txt", ".ger",
})


def _path_key(path: Path) -> str:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path.absolute()
    return os.path.normcase(str(resolved))


def _folder_files(folder: Path) -> list[Path]:
    out = []
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in _FOLDER_SUFFIXES or (len(suf) > 2 and suf[1] == "g" and suf[2:].isdigit()):
            out.append(p)
    return out


def _bullets(items: list[str], colour: str) -> str:
    rows = "".join(f"<li>{html.escape(s)}</li>" for s in items)
    return f"<ul style='margin:0; -qt-list-indent:1; color:{colour};'>{rows}</ul>"


# --- Files & roles page -------------------------------------------------------

class GerberFilesPage(QWidget):
    """One row per picked file; the user picks a role from a combo box.
    Files come in through **Add Files...**, **Add Folder...** or by dropping
    them on the page. Adding files re-reads the classification of the rows
    the user has not changed (a job file added later re-labels them)."""

    changed = Signal()

    def __init__(self, files: list[Path] | None = None, dialog_options=None,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._files: list[Path] = []
        self._combos: list[QComboBox] = []
        self._touched: set[int] = set()
        self._dialog_options = dialog_options
        self.start_dir = ""
        self.job: JobFile | None = None
        self.setAcceptDrops(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        intro = QLabel(
            "Add every copper Gerber and drill file for the board, and the job file "
            "(.gbrjob) and component layers (Gerber X3) if there are any. FYTA reads "
            "each file's role from the job file, the file's own X2 attributes or its "
            "name; change any that came out wrong.")
        intro.setWordWrap(True)
        header.addWidget(intro, 1)
        self.add_btn = QPushButton("Add Files...", self)
        self.add_btn.clicked.connect(self._on_add_files)
        header.addWidget(self.add_btn, 0, Qt.AlignmentFlag.AlignTop)
        self.add_folder_btn = QPushButton("Add Folder...", self)
        self.add_folder_btn.setToolTip("Add the Gerber, drill and job files in a folder.")
        self.add_folder_btn.clicked.connect(self._on_add_folder)
        header.addWidget(self.add_folder_btn, 0, Qt.AlignmentFlag.AlignTop)
        self.remove_btn = QPushButton("Remove", self)
        self.remove_btn.setEnabled(False)
        self.remove_btn.clicked.connect(self.remove_selected)
        header.addWidget(self.remove_btn, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(header)

        self.notice = QLabel("", self)
        self.notice.setWordWrap(True)
        self.notice.hide()
        layout.addWidget(self.notice)

        self.empty_label = QLabel(
            "No files yet.\n\nClick Add Files... or Add Folder..., or drop Gerber "
            "and drill files here.", self)
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        layout.addWidget(self.empty_label, 1)

        self._table = QTableWidget(0, 3, self)
        self._table.setHorizontalHeaderLabels(["File", "Role", "Read from"])
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        hh = self._table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._table.itemSelectionChanged.connect(self._sync_buttons)
        layout.addWidget(self._table, 1)

        if files:
            self.add_files(list(files))
        self._sync_buttons()

    # ---- file list -----------------------------------------------------------

    def files(self) -> list[Path]:
        return list(self._files)

    def assignments(self) -> list[tuple[Path, int]]:
        return [(self._files[i], cb.currentData()) for i, cb in enumerate(self._combos)]

    def check(self) -> MappingCheck:
        return validate_mapping(self.assignments())

    def add_files(self, paths: list[Path]) -> int:
        seen = {_path_key(p) for p in self._files}
        added = 0
        for path in paths:
            key = _path_key(Path(path))
            if key in seen:
                continue
            seen.add(key)
            self._append_row(Path(path))
            added += 1
        skipped = len(paths) - added
        self._reclassify()
        self._set_notice(f"{skipped} of the picked file(s) were already in the list and "
                         "were not added again." if skipped else "")
        self._sync_buttons()
        if added:
            self._table.scrollToBottom()
            self.changed.emit()
        return added

    def _append_row(self, path: Path) -> None:
        row = self._table.rowCount()
        self._table.insertRow(row)
        self._files.append(path)
        item = QTableWidgetItem(path.name)
        item.setToolTip(str(path))
        self._table.setItem(row, 0, item)
        combo = QComboBox(self)
        for lid, label in ROLE_LABELS:
            combo.addItem(label, lid)
        combo.currentIndexChanged.connect(lambda _i, c=combo: self._on_combo(c))
        self._combos.append(combo)
        self._table.setCellWidget(row, 1, combo)
        self._table.setItem(row, 2, QTableWidgetItem(""))

    def _reclassify(self) -> None:
        """Pre-fill the roles of the rows the user hasn't changed."""
        guessed, job, notes = classify_paths(self._files)
        self.job = job
        for row, c in enumerate(guessed):
            if row in self._touched:
                continue
            self._set_row(row, c)
        if notes:
            self._set_notice(" ".join(notes))

    def _set_row(self, row: int, c: Classified) -> None:
        combo = self._combos[row]
        combo.blockSignals(True)
        combo.setCurrentIndex(max(combo.findData(c.role), 0))
        combo.blockSignals(False)
        src = self._table.item(row, 2)
        if src is not None:
            src.setText(c.source)

    def _on_combo(self, combo: QComboBox) -> None:
        row = self._combos.index(combo)
        self._touched.add(row)
        src = self._table.item(row, 2)
        if src is not None:
            src.setText("you")
        if combo.currentData() == ROLE_JOB:
            try:
                self.job = read_job_file(self._files[row])
            except ValueError as e:
                self._set_notice(str(e))
        self.changed.emit()

    def remove_selected(self) -> int:
        rows = sorted({i.row() for i in self._table.selectionModel().selectedIndexes()},
                      reverse=True)
        for row in rows:
            self._table.removeRow(row)
            del self._files[row]
            del self._combos[row]
            self._touched = {r - (r > row) for r in self._touched if r != row}
        self._set_notice("")
        self._sync_buttons()
        if rows:
            self._reclassify()
            self.changed.emit()
        return len(rows)

    def set_role(self, row: int, role: int) -> None:
        """Set a row's role (tests and scripts)."""
        combo = self._combos[row]
        combo.setCurrentIndex(combo.findData(role))

    def _set_notice(self, text: str) -> None:
        self.notice.setText(text)
        self.notice.setVisible(bool(text))

    def _sync_buttons(self) -> None:
        has_rows = bool(self._files)
        self._table.setVisible(has_rows)
        self.empty_label.setVisible(not has_rows)
        self.remove_btn.setEnabled(self._table.selectionModel().hasSelection())

    def _start_dir(self) -> str:
        return str(self._files[-1].parent) if self._files else self.start_dir

    def _on_add_files(self) -> None:
        kwargs = {} if self._dialog_options is None else {"options": self._dialog_options}
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add Gerber, drill and job files", self._start_dir(), GERBER_FILE_FILTER,
            **kwargs)
        if paths:
            self.add_files([Path(p) for p in paths])

    def _on_add_folder(self) -> None:
        kwargs = {} if self._dialog_options is None else {"options": self._dialog_options}
        folder = QFileDialog.getExistingDirectory(self, "Add a folder of Gerber files",
                                                  self._start_dir(), **kwargs)
        if folder:
            found = _folder_files(Path(folder))
            if found:
                self.add_files(found)
            else:
                self._set_notice(f"No Gerber or drill files found in {folder}.")

    # ---- drag and drop -------------------------------------------------------

    @staticmethod
    def _dropped_files(event) -> list[Path]:
        md = event.mimeData()
        if md is None or not md.hasUrls():
            return []
        out = []
        for url in md.urls():
            if url.isLocalFile():
                p = Path(url.toLocalFile())
                if p.is_dir():
                    out.extend(_folder_files(p))
                elif p.is_file():
                    out.append(p)
        return out

    def dragEnterEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if self._dropped_files(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802 (Qt override)
        self.dragEnterEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802 (Qt override)
        paths = self._dropped_files(event)
        if not paths:
            event.ignore()
            return
        event.acceptProposedAction()
        self.add_files(paths)


# --- Stackup page -------------------------------------------------------------

class GerberStackupPage(QWidget):
    """Per-copper-layer thickness editor (FYPA's). :meth:`set_layers` takes
    the copper stack top to bottom and renders one row per layer: name,
    copper thickness and the dielectric below it. Values typed for layers
    that are still there are kept when the stack changes."""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._layer_ids: list[int] = []
        self._built = False
        self._building = False
        self._job: JobFile | None = None
        self._from_job = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.intro = QLabel(self)
        self.intro.setWordWrap(True)
        layout.addWidget(self.intro)

        header = QFormLayout()
        self._total_spin = QDoubleSpinBox(self)
        self._total_spin.setRange(0.1, 50.0)
        self._total_spin.setDecimals(3)
        self._total_spin.setSingleStep(0.1)
        self._total_spin.setSuffix(" mm")
        self._total_spin.setValue(DEFAULT_BOARD_MM)
        self._total_spin.valueChanged.connect(self._emit_changed)
        header.addRow("Total board thickness:", self._total_spin)
        self._weight_combo = QComboBox(self)
        for label, _mm in COPPER_WEIGHTS:
            self._weight_combo.addItem(label)
        self._weight_combo.setCurrentIndex(1)
        header.addRow("Copper weight (applied to every layer):", self._weight_combo)
        self.redistribute_btn = QPushButton("Apply weight + re-distribute dielectric", self)
        self.redistribute_btn.clicked.connect(self.apply_defaults)
        header.addRow(self.redistribute_btn)
        layout.addLayout(header)

        self._table = QTableWidget(0, 4, self)
        self._table.setHorizontalHeaderLabels(
            ["Layer", "Name", "Copper (mm)", "Dielectric below (mm)"])
        self._table.verticalHeader().setVisible(False)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.itemChanged.connect(self._emit_changed)
        layout.addWidget(self._table, 1)
        self._set_intro()

    def _set_intro(self) -> None:
        if self._from_job and self._job is not None:
            self.intro.setText(
                f"Filled in from the job file {self._job.path.name}. Check the values; "
                "they only need to be in the right ballpark.")
        else:
            self.intro.setText(
                "These Gerber files don't give the stackup. Enter the copper thickness "
                "and the dielectric below each layer. Defaults assume 1 oz copper and a "
                "1.6 mm board split evenly across the dielectrics; they only need to be "
                "in the right ballpark.")

    def layer_ids(self) -> list[int]:
        return list(self._layer_ids)

    def _weight_mm(self) -> float:
        return COPPER_WEIGHTS[self._weight_combo.currentIndex()][1]

    def set_job(self, job: JobFile | None) -> None:
        """Use ``job``'s stackup for the next :meth:`set_layers` (a new job
        file rebuilds the rows)."""
        if job is not self._job:
            self._job = job
            self._built = False
            if job is not None and job.board_thickness_mm:
                self._total_spin.setValue(job.board_thickness_mm)

    def set_layers(self, ordered_layer_ids: list[int]) -> None:
        ordered = list(ordered_layer_ids)
        if self._built and ordered == self._layer_ids:
            return
        keep = {L.layer_id: L for L in self.values()} if self._built else {}
        rows = {r.layer_id: r for r in default_stackup(
            ordered, self._job, float(self._total_spin.value()), self._weight_mm())}
        self._from_job = (self._job is not None and not keep
                          and len(self._job.copper) == len(ordered))
        self._building = True
        try:
            self._table.setRowCount(0)
            self._layer_ids = ordered
            self._table.setRowCount(len(ordered))
            for row, lid in enumerate(ordered):
                src = keep.get(lid) or rows[lid]
                item = QTableWidgetItem(role_label(lid))
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self._table.setItem(row, 0, item)
                self._table.setItem(row, 1, QTableWidgetItem(src.name))
                cu = QDoubleSpinBox(self)
                cu.setRange(0.001, 1.0)
                cu.setDecimals(4)
                cu.setSingleStep(0.005)
                cu.setSuffix(" mm")
                cu.setValue(src.copper_thickness_mm)
                cu.valueChanged.connect(self._emit_changed)
                self._table.setCellWidget(row, 2, cu)
                di = QDoubleSpinBox(self)
                di.setRange(0.0, 50.0)
                di.setDecimals(3)
                di.setSingleStep(0.05)
                di.setSuffix(" mm")
                di.setValue(src.dielectric_thickness_mm)
                if row == len(ordered) - 1:
                    di.setValue(0.0)
                    di.setEnabled(False)
                di.valueChanged.connect(self._emit_changed)
                self._table.setCellWidget(row, 3, di)
        finally:
            self._building = False
        self._built = True
        self._set_intro()
        self.changed.emit()

    def _spin(self, row: int, col: int) -> QDoubleSpinBox:
        w = self._table.cellWidget(row, col)
        assert isinstance(w, QDoubleSpinBox)
        return w

    def _emit_changed(self, *_a) -> None:
        if not self._building:
            self.changed.emit()

    def apply_defaults(self) -> None:
        """The header's copper weight on every row, and what the total
        thickness leaves split evenly across the gaps."""
        n = len(self._layer_ids)
        rows = default_stackup(self._layer_ids, None, float(self._total_spin.value()),
                               self._weight_mm())
        self._building = True
        try:
            for row in range(n):
                self._spin(row, 2).setValue(rows[row].copper_thickness_mm)
                self._spin(row, 3).setValue(rows[row].dielectric_thickness_mm)
        finally:
            self._building = False
        self._from_job = False
        self._set_intro()
        self.changed.emit()

    def values(self) -> list[GerberStackupLayer]:
        out: list[GerberStackupLayer] = []
        for row, lid in enumerate(self._layer_ids):
            name_item = self._table.item(row, 1)
            name = name_item.text().strip() if name_item else ""
            out.append(GerberStackupLayer(
                layer_id=lid, name=name or default_layer_name(lid),
                copper_thickness_mm=float(self._spin(row, 2).value()),
                dielectric_thickness_mm=float(self._spin(row, 3).value())))
        return out

    def total_thickness_mm(self) -> float:
        return float(self._total_spin.value())

    def soldermask_mm(self) -> dict[str, float] | None:
        """The job file's soldermask thicknesses while its stackup is used."""
        j = self._job
        if j is None:
            return None
        return {k: v for k, v in (("top", j.soldermask_top_mm),
                                  ("bottom", j.soldermask_bottom_mm)) if v}

    def problems(self) -> list[str]:
        out = [f"Copper thickness for {role_label(L.layer_id)} must be more than 0."
               for L in self.values() if L.copper_thickness_mm <= 0]
        names = [L.name for L in self.values()]
        if len(set(names)) != len(names):
            out.append("Each copper layer needs its own name.")
        return out

    def sum_warning(self) -> str | None:
        rows = self.values()
        if not rows:
            return None
        summed = sum(L.copper_thickness_mm + L.dielectric_thickness_mm for L in rows)
        total = self.total_thickness_mm()
        if abs(summed - total) <= 0.1:
            return None
        return (f"Copper + dielectric add up to {summed:.3f} mm, but the total board "
                f"thickness is {total:.3f} mm. That's fine for an asymmetric stackup or "
                "thick soldermask; otherwise click Apply weight + re-distribute "
                "dielectric.")


# --- the window ---------------------------------------------------------------

class GerberImportWizard(QDialog):
    def __init__(self, parent=None, *, start_dir: str = "", dialog_options=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import Gerber Files")
        self.resize(940, 580)
        self.saved_path: Path | None = None
        self._current = STEP_FILES
        self._furthest = STEP_FILES
        self._dialog_options = dialog_options
        self._start_dir = start_dir
        t = _T()
        self._t = t

        self.step_list = QListWidget(self)
        self.step_list.setFixedWidth(190)
        self.step_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.step_list.setStyleSheet(
            f"QListWidget {{ background-color: {t['bg_alt']};"
            f" border: 1px solid {t['border']}; border-radius: 6px; padding: 6px; }}"
            "QListWidget::item { padding: 8px 6px; border-radius: 4px; }"
            f"QListWidget::item:selected {{ background-color: {t['bg_selection']};"
            f" color: {t['fg_strong']}; }}")
        for _s in _STEPS:
            self.step_list.addItem(QListWidgetItem())
        self.step_list.itemClicked.connect(
            lambda item: self._on_step_clicked(self.step_list.row(item)))

        self.title_label = QLabel(self)
        self.title_label.setTextFormat(Qt.TextFormat.RichText)
        self.subtitle_label = QLabel(self)
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setStyleSheet(f"color: {t['fg_muted']};")

        self.files_page = GerberFilesPage(dialog_options=dialog_options, parent=self)
        self.files_page.start_dir = start_dir
        self.files_page.notice.setStyleSheet(f"color: {t['fg_muted']};")
        self.files_page.empty_label.setStyleSheet(
            f"color: {t['fg_dim']}; border: 1px dashed {t['border']};"
            " border-radius: 6px; padding: 24px;")
        self.stackup_page = GerberStackupPage(self)
        self.review_page = QWidget(self)
        rl = QVBoxLayout(self.review_page)
        rl.setContentsMargins(0, 0, 0, 0)
        self.summary_label = QLabel(self.review_page)
        self.summary_label.setTextFormat(Qt.TextFormat.RichText)
        self.summary_label.setWordWrap(True)
        self.summary_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        rl.addWidget(self.summary_label)
        rl.addStretch(1)

        self.pages = QStackedWidget(self)
        for page in (self.files_page, self.stackup_page, self.review_page):
            self.pages.addWidget(page)
        self.message_label = QLabel(self)
        self.message_label.setTextFormat(Qt.TextFormat.RichText)
        self.message_label.setWordWrap(True)

        right = QVBoxLayout()
        right.setSpacing(8)
        right.addWidget(self.title_label)
        right.addWidget(self.subtitle_label)
        right.addWidget(self.pages, 1)
        right.addWidget(self.message_label)
        body = QHBoxLayout()
        body.setSpacing(14)
        body.addWidget(self.step_list)
        body.addLayout(right, 1)

        self.cancel_btn = QPushButton("Cancel", self)
        self.back_btn = QPushButton("< Back", self)
        self.next_btn = QPushButton("Next >", self)
        for b in (self.cancel_btn, self.back_btn, self.next_btn):
            b.setAutoDefault(False)
            b.setDefault(False)
        self.cancel_btn.clicked.connect(self.reject)
        self.back_btn.clicked.connect(lambda: self._go_to(self._current - 1))
        self.next_btn.clicked.connect(self._on_next)
        buttons = QHBoxLayout()
        buttons.addWidget(self.cancel_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.back_btn)
        buttons.addWidget(self.next_btn)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 12)
        outer.addLayout(body, 1)
        outer.addLayout(buttons)

        self.files_page.changed.connect(self._refresh)
        self.stackup_page.changed.connect(self._refresh)
        self._review_msg = ""
        self._show_step(STEP_FILES)

    # --- summary -------------------------------------------------------------

    def _summary_html(self) -> str:
        t = self._t
        chk = self.files_page.check()
        stack = {L.layer_id: L for L in self.stackup_page.values()}
        rows = []
        for lid in chk.ordered_copper:
            L = stack.get(lid)
            thick = f"{L.copper_thickness_mm:.4g} mm copper" if L is not None else ""
            rows.append(
                f"<tr><td style='padding:1px 14px 1px 0;'>{html.escape(role_label(lid))}"
                f"</td><td style='padding:1px 14px 1px 0;'>"
                f"{html.escape(chk.copper[lid].name)}</td>"
                f"<td style='color:{t['fg_muted']};'>{thick}</td></tr>")

        def names(paths) -> str:
            paths = [p for p in paths if p is not None]
            return (html.escape(", ".join(p.name for p in paths)) if paths
                    else f"<span style='color:{t['fg_dim']};'>none</span>")

        total = sum(L.copper_thickness_mm + L.dielectric_thickness_mm for L in stack.values())
        parts = [
            f"<b>{len(chk.copper)} copper layers</b>",
            f"<table style='margin:4px 0 10px 12px;'>{''.join(rows)}</table>",
            f"<b>Drill:</b> {names(chk.drills)}<br>",
            f"<b>Outline:</b> {names([chk.outline])}<br>",
            f"<b>Component layers (X3):</b> "
            f"{names([chk.component_top, chk.component_bot])}<br>",
            f"<b>Job file:</b> {names([chk.job])}<br>",
            f"<b>Ignored:</b> {len(chk.ignored)} file(s)<br>",
            f"<b>Board thickness:</b> {total:.3f} mm "
            f"(stated {self.stackup_page.total_thickness_mm():.3f} mm)",
            "<p style='margin:10px 0 2px 0;'>Parts, pads and nets are read from the "
            "files' Gerber X2 / X3 attributes when the design is opened.</p>",
        ]
        warnings = list(chk.notes)
        sw = self.stackup_page.sum_warning()
        if sw:
            warnings.append(sw)
        if warnings:
            parts.append("<p style='margin:10px 0 2px 0;'><b>Check:</b></p>"
                         + _bullets(warnings, t["warn"]))
        return "".join(parts)

    # --- steps -----------------------------------------------------------------

    def _step_problems(self, step: int) -> list[str]:
        if step == STEP_FILES:
            return self.files_page.check().problems
        if step == STEP_STACKUP:
            return self.stackup_page.problems()
        return []

    def _step_ok(self, step: int) -> bool:
        return not self._step_problems(step)

    def _can_reach(self, step: int) -> bool:
        return step <= self._furthest and all(self._step_ok(s) for s in range(step))

    def _sync_stackup_layers(self) -> None:
        chk = self.files_page.check()
        if chk.ok:
            job = self.files_page.job if chk.job is not None else None
            self.stackup_page.set_job(job)
            self.stackup_page.set_layers(chk.ordered_copper)

    def _go_to(self, step: int) -> None:
        if step == self._current or step < 0 or step >= len(_STEPS):
            return
        if step > self._current and (step > self._furthest + 1
                                     or not all(self._step_ok(s) for s in range(step))):
            return
        self._show_step(step)

    def _show_step(self, step: int) -> None:
        if step >= STEP_STACKUP:
            self._sync_stackup_layers()
        self._current = step
        self._furthest = max(self._furthest, step)
        self._review_msg = ""
        self.pages.setCurrentIndex(step)
        title, sub = _STEPS[step]
        self.title_label.setText(f"<h3 style='margin:0;'>Step {step + 1} of {len(_STEPS)}: "
                                 f"{html.escape(title)}</h3>")
        self.subtitle_label.setText(sub)
        self._refresh()

    def _refresh(self) -> None:
        t = self._t
        step = self._current
        for i, (title, _sub) in enumerate(_STEPS):
            item = self.step_list.item(i)
            visited = i <= self._furthest
            ok = self._step_ok(i)
            mark = ("▶" if i == step else ("✓" if ok else "!")
                    if visited and i < STEP_REVIEW else " ")
            item.setText(f"{mark}  {i + 1}. {title}")
            enabled = i == step or self._can_reach(i)
            flags = Qt.ItemFlag.ItemIsSelectable | (Qt.ItemFlag.ItemIsEnabled if enabled else Qt.ItemFlag.NoItemFlags)
            item.setFlags(flags)
            if visited and not ok and i != step:
                item.setForeground(QColor(t["warn"]))
            elif not enabled and i != step:
                item.setForeground(QColor(t["fg_dim"]))
            else:
                item.setForeground(QColor(t["fg"]))
            font = QFont(item.font())
            font.setBold(i == step)
            item.setFont(font)
        self.step_list.setCurrentRow(step)

        problems = self._step_problems(step)
        if step == STEP_FILES:
            chk = self.files_page.check()
            msg = ""
            if chk.problems and self.files_page.files():
                msg += _bullets(chk.problems, t["err"])
            if chk.notes:
                msg += _bullets(chk.notes, t["warn"])
        elif step == STEP_STACKUP:
            msg = _bullets(problems, t["err"]) if problems else ""
            sw = self.stackup_page.sum_warning()
            if sw:
                msg += _bullets([sw], t["warn"])
        else:
            msg = self._review_msg
            self.summary_label.setText(self._summary_html())
        self.message_label.setText(msg)
        self.message_label.setVisible(bool(msg))

        self.back_btn.setEnabled(step > 0)
        if step == STEP_REVIEW:
            self.next_btn.setText("Save Design...")
            self.next_btn.setEnabled(self._can_reach(step))
        else:
            self.next_btn.setText("Next >")
            self.next_btn.setEnabled(not problems)

    def _on_step_clicked(self, step: int) -> None:
        if step != self._current:
            self._go_to(step)
        self.step_list.setCurrentRow(self._current)

    def _on_next(self) -> None:
        if self._current != STEP_REVIEW:
            self._go_to(self._current + 1)
            return
        target = self._ask_save_path()
        if target is not None and self.write_design(target) is not None:
            self.accept()

    # --- saving ------------------------------------------------------------------

    def _suggested_path(self) -> Path:
        chk = self.files_page.check()
        first = chk.job or (chk.copper.get(1) if chk.copper else None) or (
            self.files_page.files()[0] if self.files_page.files() else Path("board"))
        stem = Path(first).stem
        return Path(first).parent / f"{stem}.fyta"

    def _ask_save_path(self) -> Path | None:
        kwargs = {} if self._dialog_options is None else {"options": self._dialog_options}
        path, _ = QFileDialog.getSaveFileName(
            self, "Save the Gerber design", str(self._suggested_path()),
            "FYTA Gerber design (*.fyta)", **kwargs)
        return Path(path) if path else None

    def write_design(self, target: Path) -> Path | None:
        """Write the design to ``target``; on failure say why on the page and
        return None."""
        chk = self.files_page.check()
        try:
            out = create_gerber_design(
                self.files_page.files(), target,
                layer_assignments=[r for _p, r in self.files_page.assignments()],
                stackup=self.stackup_page.values(),
                board_thickness_mm=self.stackup_page.total_thickness_mm(),
                soldermask_mm=self.stackup_page.soldermask_mm() if chk.job else None)
        except (OSError, ValueError) as e:
            log.warning("Saving the Gerber design failed: %s", e)
            self._review_msg = (f"<span style='color:{self._t['err']};'><b>Could not save:"
                                f"</b> {html.escape(str(e))}</span>")
            self._refresh()
            return None
        self.saved_path = out
        return out

    def reject(self) -> None:
        if self.files_page.files() and self.saved_path is None and self.isVisible():
            ans = QMessageBox.question(
                self, "Discard this import?",
                "Close the import window? The files and settings you entered will not "
                "be kept.")
            if ans != QMessageBox.StandardButton.Yes:
                return
        super().reject()


def import_gerber_dialog(parent, start_dir: str = "") -> Path | None:
    """Show the Import Gerber Files window over ``parent``: pick the files
    (or a folder), check their roles and the stackup, and save the Gerber
    design. Returns the saved ``.fyta`` path, or None when cancelled."""
    dlg = GerberImportWizard(parent, start_dir=start_dir,
                             dialog_options=_file_dialog_options())
    try:
        if dlg.exec() == QDialog.DialogCode.Accepted:
            return dlg.saved_path
        return None
    finally:
        dlg.deleteLater()


__all__ = ["GerberImportWizard", "GerberFilesPage", "GerberStackupPage",
           "import_gerber_dialog", "STEP_FILES", "STEP_STACKUP", "STEP_REVIEW"]
