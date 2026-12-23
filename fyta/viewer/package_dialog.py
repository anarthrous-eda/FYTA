"""File > Save Package…: what goes in the zip, then where to write it
(:mod:`fyta.package` does the work)."""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHeaderView,
    QLabel,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from fyta import package as pk
from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.plain_text import plain

log = logging.getLogger(__name__)

_ROLE_LABELS = {"design": "Design", "model": "3D model", "placement": "Pick-and-place",
                "bom": "BOM", "chassis": "Chassis model", "report": "Report",
                "setup": "Setup (.fyta)"}


def plan_for_window(window, include_reports: bool = False) -> pk.PackagePlan:
    """The package of the window's open design and project file."""
    reports = window.last_report_files if include_reports else ()
    return pk.plan_package(window.project, window.design, window.project_path,
                           board=window.design_board, reports=reports)


def _size(n: int) -> str:
    if n >= 1e6:
        return f"{n / 1e6:.1f} MB"
    return f"{max(n, 0) / 1e3:.0f} kB"


class PackageDialog(QDialog):
    """The files the package holds and what is left out; OK asks where."""

    C_NAME, C_ROLE, C_SIZE = range(3)

    def __init__(self, window) -> None:
        super().__init__(window)
        self.window_ = window
        self.setWindowTitle("Save Package")
        self.resize(760, 480)
        lay = QVBoxLayout(self)
        head = QLabel(
            plain(f"A zip with {window.design.name}, its setup ({window._project_file().name}) and "
            "the files they read, for someone without the design: they unzip it anywhere and "
            "open the .fyta. The last run is not in it (a saved run can't safely be opened "
            "from someone else's file): they press Run, and the same setup gives the same "
            "results."))
        head.setWordWrap(True)
        lay.addWidget(head)

        t = self.table = QTableWidget(0, 3)
        t.setHorizontalHeaderLabels(["In the package", "What", "Size"])
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        t.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        hh = t.horizontalHeader()
        hh.setSectionResizeMode(self.C_NAME, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(self.C_ROLE, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(self.C_SIZE, QHeaderView.ResizeMode.ResizeToContents)
        lay.addWidget(t, 1)

        self.notes = QLabel()
        self.notes.setWordWrap(True)
        self.notes.setStyleSheet(f"QLabel {{ color: {_T()['fg_muted']}; }}")
        lay.addWidget(self.notes)

        reports = [p for p in window.last_report_files if Path(p).is_file()]
        self.reports_box = QCheckBox(
            "Include the last report (" + ", ".join(Path(p).name for p in reports) + ")")
        self.reports_box.setChecked(bool(reports))
        self.reports_box.setVisible(bool(reports))
        self.reports_box.toggled.connect(self._refill)
        lay.addWidget(self.reports_box)

        self.total = QLabel()
        lay.addWidget(self.total)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                        | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Save Package…")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        self.plan: pk.PackagePlan | None = None
        self._refill()

    def _refill(self) -> None:
        self.plan = plan = plan_for_window(self.window_, self.reports_box.isChecked())
        rows = [(f.arcname, _ROLE_LABELS.get(f.role, f.role), _size(f.size), str(f.src))
                for f in plan.files]
        rows.insert(0, (plan.project_arcname, _ROLE_LABELS["setup"], "",
                        str(self.window_._project_file())))
        t = self.table
        t.setRowCount(len(rows))
        for r, (name, role, size, tip) in enumerate(rows):
            for c, text in ((self.C_NAME, name), (self.C_ROLE, role), (self.C_SIZE, size)):
                item = QTableWidgetItem(text)
                item.setToolTip(plain(tip))
                if c == self.C_SIZE:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter)
                t.setItem(r, c, item)
        self.notes.setText(plain("\n".join(plan.notes)))
        self.notes.setVisible(bool(plan.notes))
        self.total.setText(f"{len(rows)} files, {_size(plan.total_bytes)} before compression.")


def save_package_interactive(window) -> Path | None:
    """Show what goes in, ask where, write the zip. Returns the path written."""
    dlg = PackageDialog(window)
    if dlg.exec() != QDialog.DialogCode.Accepted or dlg.plan is None:
        return None
    current = window._project_file()
    start = current.with_name(current.stem + ".zip")
    picked, _ = QFileDialog.getSaveFileName(window, "Save Package", str(start),
                                            "Zip archive (*.zip)")
    if not picked:
        return None
    return write_for_window(window, dlg.plan, Path(picked))


def write_for_window(window, plan: pk.PackagePlan, target: Path) -> Path | None:
    """Write *plan* to *target*, telling the user how it went."""
    QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        written = pk.write_package(plan, window.project, target)
    except OSError as e:
        QGuiApplication.restoreOverrideCursor()
        QMessageBox.warning(window, "Save Package",
                            plain(f"Could not write {target.name}: {e.strerror or e}."))
        return None
    QGuiApplication.restoreOverrideCursor()
    try:
        size = _size(written.stat().st_size)
    except OSError:
        size = "?"
    log.info("Saved the package %s (%d files, %s).", written, len(plan.files) + 1, size)
    window.notify(f"Saved the package {written.name} ({len(plan.files) + 1} files, {size}) "
                  f"in {written.parent}.", 10000)
    return written
