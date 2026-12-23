# The flow (settings dialog, then where to save, then a build off the GUI
# thread) follows FYSA's fysa/viewer/report_dialog.py (github.com/anarthrous-eda/FYSA,
# commit 4999f4b) and FYPA's fypa/viewer/report_export.py; the fields and the
# build are FYTA's. AGPL-3.0-or-later; see NOTICE.
"""Reports > Generate Report…: what goes in the report, where it is saved,
and the build in the background.

The first fields are the same in every tool of the suite (prepared by,
revision, format, the numbers as JSON, open when done); the rest are FYTA's
own. The choices are kept in the design's project file, the folder among
them, so the next report of the design goes where the last one did.
"""
from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QWidget,
)

from fyta import analysis as an
from fyta.report import ReportSettings, build_report, write_report
from fyta.report import files as rf
from fyta.viewer.plain_text import plain

log = logging.getLogger(__name__)

_FORMATS = (("html", "HTML page"), ("pdf", "PDF document"), ("both", "HTML page and PDF"))
_FILTERS = {"html": "HTML report (*.html)", "pdf": "PDF report (*.pdf)",
            "both": "HTML and PDF report (*.html)"}


class ReportDialog(QDialog):
    """The report's settings. :attr:`settings` holds the choice once
    accepted."""

    def __init__(self, settings: ReportSettings, design: Path | None = None,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Generate Report")
        self._design = design
        self._folder = settings.folder
        f = QFormLayout(self)
        self.author = QLineEdit(settings.author)
        self.author.setPlaceholderText("who made this report")
        self.revision = QLineEdit(settings.revision)
        self.revision.setPlaceholderText("the design's revision, e.g. B")
        self.revision.setToolTip("Shown in the report's header and in its file name.")
        self.fmt = QComboBox()
        for key, text in _FORMATS:
            self.fmt.addItem(text, key)
        self.fmt.setCurrentIndex(max(self.fmt.findData(settings.fmt), 0))
        self.fmt.setToolTip("HTML opens in any browser; PDF is the one to file or send. "
                            "Both writes the two under one name.")
        self.figures = QCheckBox("Temperature maps of every copper layer")
        self.figures.setChecked(settings.figures)
        self.scenarios = QCheckBox("Include the scenarios")
        self.scenarios.setChecked(settings.scenarios)
        self.scenarios.setToolTip("Uses the Scenarios tab's results when they are up to "
                                  "date; otherwise the report solves the saved scenarios "
                                  "(this can take a while).")
        self.json = QCheckBox("Also write the numbers (JSON)")
        self.json.setChecked(settings.json)
        self.json.setToolTip("A .json beside the report with every number in it, in SI: "
                             "for scripts, and for comparing two revisions.")
        self.open_after = QCheckBox("Open the report when it is done")
        self.open_after.setChecked(settings.open_after)
        self.where = QLabel()
        self.where.setWordWrap(True)
        self.where.setObjectName("reportWhere")
        f.addRow("Prepared by", self.author)
        f.addRow("Revision", self.revision)
        f.addRow("Format", self.fmt)
        f.addRow("", self.figures)
        f.addRow("", self.scenarios)
        f.addRow("", self.json)
        f.addRow("", self.open_after)
        f.addRow(self.where)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Next…")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.settings = settings
        self.revision.textChanged.connect(self._show_where)
        self.fmt.currentIndexChanged.connect(self._show_where)
        self._show_where()

    def chosen(self) -> ReportSettings:
        return ReportSettings(
            author=self.author.text().strip(), revision=self.revision.text().strip(),
            figures=self.figures.isChecked(), fmt=self.fmt.currentData(),
            json=self.json.isChecked(), folder=self._folder,
            scenarios=self.scenarios.isChecked(), open_after=self.open_after.isChecked())

    def _show_where(self) -> None:
        """The name and folder the next step will offer."""
        if self._design is None:
            self.where.setText("")
            return
        s = self.chosen()
        p = rf.default_report_path(self._design, s.revision, s.fmt, s.folder)
        names = " and ".join(p.with_suffix("." + e).name for e in rf.format_exts(s.fmt))
        self.where.setText(plain(f"Saved as {names} in {p.parent} (the next step lets you "
                           "choose another place; it is remembered for this design)."))

    def _accept(self) -> None:
        self.settings = self.chosen()
        self.accept()


class _Worker(QObject):
    progress = Signal(str)
    done = Signal(object)
    failed = Signal(str)
    stopped = Signal()

    def __init__(self, board, project, settings: ReportSettings, path: Path, *,
                 analysis, shapes, scenario_results, with_scenarios: bool) -> None:
        super().__init__()
        self.board = board
        # A copy, as the solve takes: the window stays the owner of its own.
        self.project = copy.deepcopy(project)
        self.settings = settings
        self.path = path
        self.kw: dict[str, Any] = {"analysis": analysis, "shapes": shapes,
                   "scenario_results": scenario_results, "with_scenarios": with_scenarios}
        self.cancel = False

    def run(self) -> None:
        try:
            report = build_report(self.board, self.project, settings=self.settings,
                                  progress=self.progress.emit,
                                  cancelled=lambda: self.cancel, **self.kw)
            if self.cancel:
                self.stopped.emit()
                return
            self.progress.emit(f"Writing {self.path.name}…")
            written = write_report(report, self.path, self.settings.fmt,
                                   json_sidecar=self.settings.json)
            self.done.emit((report, written))
        except an.Cancelled:
            self.stopped.emit()
        except Exception as e:  # noqa: BLE001 - shown to the user
            log.exception("Report failed")
            self.failed.emit(f"{type(e).__name__}: {e}")


class ReportJob(QObject):
    """One report being built. Lives in the GUI thread and takes the
    worker's signals there (a lambda slot would run in the worker's thread
    and touch widgets from it, which Qt does not allow)."""

    def __init__(self, window, worker: _Worker, open_after: bool, solved_afresh: bool) -> None:
        super().__init__(window)
        self.window = window
        self.worker = worker
        self.open_after = open_after
        self.solved_afresh = solved_afresh
        self.written: list[Path] = []
        self.error = ""
        self.finished = False
        self.worker_thread = QThread(window)
        worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(worker.run)
        worker.progress.connect(self._on_progress)
        worker.done.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        worker.stopped.connect(self._on_stopped)
        for sig in (worker.done, worker.failed, worker.stopped):
            sig.connect(self.worker_thread.quit)
        self.worker_thread.finished.connect(self._on_thread_finished)
        self.dialog = window._progress_dialog("Generate Report", "Starting the report…",
                                              self.cancel)

    def start(self) -> None:
        self.worker_thread.start()

    def cancel(self) -> None:
        self.worker.cancel = True
        if self.dialog is not None:
            self.window._progress_stopping(self.dialog)

    def wait(self, timeout_ms: int = 300000) -> bool:
        """Block (processing events) until the report is written or has
        failed. For tests."""
        return self.window._wait(lambda: self.finished, timeout_ms)

    def _close_dialog(self) -> None:
        dlg, self.dialog = self.dialog, None
        if dlg is not None:
            dlg.canceled.disconnect(self.cancel)
            dlg.hide()
            dlg.deleteLater()

    def _on_progress(self, msg: str) -> None:
        if self.dialog is not None and not self.worker.cancel:
            self.dialog.setLabelText(plain(msg))

    def _on_done(self, res) -> None:
        self._close_dialog()
        report, self.written = res
        sev, head, _why = report.verdict()
        log.info("Report %s: %s (%s)", self.written[0], head, sev)
        self.window.last_report = self.written[0]
        # Every file it wrote (the report and any JSON beside it): Save Package offers them.
        self.window.last_report_files = list(self.written)
        extra = (" (solved afresh: the results on screen were missing or out of date)"
                 if self.solved_afresh else "")
        self.window.notify("Wrote " + ", ".join(p.name for p in self.written)
                           + f" in {self.written[0].parent}" + extra, 10000)
        if self.open_after:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.written[0])))

    def _on_failed(self, msg: str) -> None:
        self._close_dialog()
        self.error = msg
        box = QMessageBox(QMessageBox.Icon.Warning, "Generate Report",
                          plain(f"The report failed.\n\n{msg}\n\nMessages has the details."),
                          QMessageBox.StandardButton.Ok, self.window)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    def _on_stopped(self) -> None:
        self._close_dialog()
        self.window.notify("The report was cancelled: nothing was written.", 6000)

    def _on_thread_finished(self) -> None:
        self._close_dialog()
        self.worker.deleteLater()
        self.worker_thread.deleteLater()
        if getattr(self.window, "_report_job", None) is self:
            self.window._report_job = None
        self.finished = True
        self.deleteLater()


def _ask_path(window, settings: ReportSettings) -> Path | None:
    """The file to write, from a save dialog that starts at the design's
    report folder with the report's standard name. ``None``: cancelled."""
    start = rf.default_report_path(window.design, settings.revision, settings.fmt,
                                   settings.folder)
    made = not start.parent.exists()
    try:
        # The dialog can only start in a folder that is there.
        start.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        made = False
        start = window.design.parent / start.name
    picked, _ = QFileDialog.getSaveFileName(window, "Save Report", str(start),
                                            _FILTERS[settings.fmt])
    path = Path(picked) if picked else None
    if made and (path is None or path.parent != start.parent):
        try:
            start.parent.rmdir()        # not used after all: leave no empty folder
        except OSError:
            pass
    if path is None:
        return None
    ext = rf.format_exts(settings.fmt)[0]
    allowed = (".html", ".htm") if ext == "html" else (".pdf",)
    if path.suffix.lower() not in allowed:
        path = path.with_name(path.name + "." + ext)
    return path


def generate_report(window, path: str | Path | None = None,
                    settings: ReportSettings | None = None) -> ReportJob | None:
    """Ask for the settings and the file (unless given), then build the
    report in a worker. Returns the job (tests wait on it), or ``None`` when
    nothing was started."""
    if window.board is None or window.project is None or window.design is None:
        return None
    if getattr(window, "_report_job", None) is not None:
        window.statusBar().showMessage("A report is already being written…", 3000)
        return None
    if window._solve_thread is not None:
        window.statusBar().showMessage("Wait for the run to finish, then generate the "
                                       "report.", 5000)
        return None
    if settings is None:
        dlg = ReportDialog(ReportSettings.from_dict(window.project.report_settings),
                           window.design, window)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        settings = dlg.settings
    if path is None:
        path = _ask_path(window, settings)
        if path is None:
            return None
    path = Path(path)
    # The folder is remembered with the rest, for this design's next report.
    settings.folder = rf.folder_setting(window.design, path.parent)
    window.project.report_settings = settings.to_dict()
    window._save_project()

    fresh = window.analysis if not window._stale else None
    results, solve_scenarios = [], False
    if settings.scenarios:
        tab = window.scenarios_tab
        results = tab.current_results()
        # Some saved scenarios have no current result: the report solves them.
        solve_scenarios = len(results) < len(tab.scenarios)
    worker = _Worker(window.board, window.project, settings, path, analysis=fresh,
                     shapes=window.copper.shapes if window.copper else None,
                     scenario_results=None if solve_scenarios else results,
                     with_scenarios=solve_scenarios)
    job = ReportJob(window, worker, settings.open_after, solved_afresh=fresh is None)
    window._report_job = job
    job.start()
    return job
