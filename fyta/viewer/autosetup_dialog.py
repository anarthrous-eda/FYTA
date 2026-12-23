"""Auto Setup: find each part's supply sinks, regulator losses and thermal
values from the design and a data-sheet folder, review them, apply the
ticked ones (:mod:`fyta.autosetup`)."""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from fyta.autosetup import AutoSetupResult, PartSuggestion, apply_suggestions, run_autosetup
from fyta.viewer.plain_text import plain

log = logging.getLogger(__name__)

#: Where the folder is remembered (the project's viewer settings).
DATASHEETS_KEY = "datasheets_dir"


class _Worker(QObject):
    progress = Signal(float, str)
    finished = Signal(object, str)      # result, error

    def __init__(self, board, folder: str, setups=None) -> None:
        super().__init__()
        self.board, self.folder = board, folder
        self.setups = {k: dict(v) for k, v in (setups or {}).items()}
        self.cancel = False

    def run(self) -> None:
        try:
            res = run_autosetup(self.board, datasheet_dir=self.folder or None,
                                progress=lambda f, m: self.progress.emit(f, m),
                                cancelled=lambda: self.cancel, setups=self.setups)
            self.finished.emit(res, "")
        except InterruptedError:
            self.finished.emit(None, "Stopped.")
        except Exception as e:  # noqa: BLE001 - shown in the dialog
            log.exception("Auto setup failed")
            self.finished.emit(None, f"Auto setup failed: {e}")


def _w(v: float | None, spec: str = ".3g") -> str:
    return "" if v is None else format(v, spec)


class AutoSetupDialog(QDialog):
    """Review auto setup's suggestions and apply the ticked ones."""

    COLS = ["Part", "Part number", "What it is", "Power (W)", "θJC", "θJB", "θJC bot",
            "Tj max", "Package column", "Data sheet", "Notes"]
    (C_DES, C_MPN, C_ROLE, C_P, C_JC, C_JB, C_JCB, C_TJ, C_PKG, C_DS, C_NOTE) = range(11)

    def __init__(self, window) -> None:
        super().__init__(window)
        self.main = window
        self.setWindowTitle("Auto Setup")
        self.resize(1250, 720)
        self.result: AutoSetupResult | None = None
        self._thread: QThread | None = None
        self._worker: _Worker | None = None
        lay = QVBoxLayout(self)
        intro = QLabel(
            "FYTA reads the design's pin names to find each part's supply rails (every rail "
            "it has a VCC / VDD / VS-style pin on, the voltage from the rail's name) and its "
            "regulators (input, output, switch pins). With a folder of data sheets (PDFs, "
            "matched by part number) it takes each rail's worst-case current from the "
            "electrical characteristics, a regulator's quiescent current and efficiency, and "
            "θJC, θJB, θJC(bottom) and Tj max from the thermal tables. A regulator's load is "
            "the sum of what its output rail supplies. Nothing changes until you Apply; values you "
            "entered by hand are kept unless you tick Replace. Values not found are left for "
            "you to enter.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        row = QHBoxLayout()
        row.addWidget(QLabel("Data sheets folder:"))
        self.folder = QLineEdit()
        self.folder.setPlaceholderText("optional: a folder of PDF data sheets")
        proj = window.project
        if proj is not None:
            self.folder.setText(str(proj.viewer_settings.get(DATASHEETS_KEY, "")))
        row.addWidget(self.folder, 1)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row.addWidget(browse)
        # One button that reads Go, and Stop while the search runs. It is as
        # wide as a Find and a Stop button side by side, so it doesn't jump
        # about and is easy to hit.
        self.run_btn = QPushButton("Go")
        gap = row.spacing() if row.spacing() >= 0 else 6
        self.run_btn.setFixedWidth(QPushButton("Find").sizeHint().width()
                                   + QPushButton("Stop").sizeHint().width() + gap)
        self.run_btn.clicked.connect(self._go_or_stop)
        row.addWidget(self.run_btn)
        lay.addLayout(row)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(True)
        self.bar.setFormat("")
        lay.addWidget(self.bar)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(len(self.COLS))
        self.tree.setHeaderLabels(self.COLS)
        self.tree.header().setSectionResizeMode(self.C_NOTE, QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.tree, 1)
        self.notes = QLabel("")
        self.notes.setWordWrap(True)
        lay.addWidget(self.notes)
        foot = QHBoxLayout()
        self.overwrite = QCheckBox("Replace values I entered by hand")
        foot.addWidget(self.overwrite)
        foot.addStretch(1)
        self.count = QLabel("")
        foot.addWidget(self.count)
        self.apply_btn = QPushButton("Apply Ticked")
        self.apply_btn.setEnabled(False)
        self.apply_btn.clicked.connect(self.apply)
        foot.addWidget(self.apply_btn)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        foot.addWidget(close)
        lay.addLayout(foot)

    # --- running ----------------------------------------------------------------

    def _browse(self) -> None:
        start = self.folder.text() or (str(self.main.design.parent) if self.main.design else "")
        d = QFileDialog.getExistingDirectory(self, "Data sheets folder", start)
        if d:
            self.folder.setText(d)

    def start(self) -> None:
        if self.main.board is None or self._thread is not None:
            return
        folder = self.folder.text().strip()
        if folder and not Path(folder).is_dir():
            self.notes.setText(plain(f"{folder} is not a folder."))
            return
        if self.main.project is not None:
            if folder:
                self.main.project.viewer_settings[DATASHEETS_KEY] = folder
            else:
                self.main.project.viewer_settings.pop(DATASHEETS_KEY, None)
        self.run_btn.setText("Stop")
        self.apply_btn.setEnabled(False)
        self.tree.clear()
        self.notes.setText("")
        thread = QThread(self)
        worker = _Worker(self.main.board, folder,
                         self.main.project.parts if self.main.project is not None else None)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_progress)
        worker.finished.connect(self._on_done)
        worker.finished.connect(thread.quit)
        self._thread, self._worker = thread, worker
        thread.start()

    def _go_or_stop(self) -> None:
        if self._thread is None:
            self.start()
        else:
            self.stop()

    def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel = True
            # Stays greyed out until the search notices and finishes.
            self.run_btn.setEnabled(False)

    def wait(self, seconds: float = 120.0) -> bool:
        """Block until the search is done (for tests)."""
        from PySide6.QtCore import QCoreApplication, QElapsedTimer
        t = QElapsedTimer()
        t.start()
        while self._thread is not None and t.elapsed() < seconds * 1000:
            QCoreApplication.processEvents()
            if self._thread is not None:
                self._thread.wait(20)
        QCoreApplication.processEvents()
        return self._thread is None

    def _on_progress(self, frac: float, msg: str) -> None:
        self.bar.setValue(int(1000 * frac))
        self.bar.setFormat(msg)

    def _on_done(self, result, error: str) -> None:
        if self._thread is not None:
            # The queued quit() from the worker runs after this slot, so
            # waiting without quitting first would never return.
            self._thread.quit()
            self._thread.wait()
        self._thread, self._worker = None, None
        self.run_btn.setText("Go")
        self.run_btn.setEnabled(True)
        if error:
            self.notes.setText(plain(error))
            self.bar.setFormat(error)
            return
        self.result = result
        self.bar.setValue(1000)
        self.bar.setFormat("Done")
        self._fill(result)

    # --- review -----------------------------------------------------------------

    def _fill(self, res: AutoSetupResult) -> None:
        self.tree.clear()
        self._items: list[tuple[QTreeWidgetItem, PartSuggestion]] = []
        for s in res.suggestions:
            top = QTreeWidgetItem(self.tree)
            top.setFlags(top.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            useful = s.power_w is not None or bool(s.thermal_values())
            top.setCheckState(self.C_DES, Qt.CheckState.Checked if useful
                              else Qt.CheckState.Unchecked)
            top.setText(self.C_DES, s.designator)
            top.setText(self.C_MPN, s.mpn)
            top.setText(self.C_ROLE, s.role)
            self._set_values(top, s)
            top.setText(self.C_DS, s.datasheet.name if s.datasheet else "")
            if s.datasheet:
                top.setToolTip(self.C_DS, plain(str(s.datasheet)))
            note = "; ".join(s.notes + s.problems)
            top.setText(self.C_NOTE, note)
            top.setToolTip(self.C_NOTE, plain(note))
            for k in s.sinks:
                ch = QTreeWidgetItem(top)
                sign = "output" if k.delivers else "rail"
                pw = k.power_w
                ch.setText(self.C_MPN, f"{sign} {k.net}" + (f" ({k.pins})" if k.pins else ""))
                ch.setText(self.C_ROLE, f"{_w(k.voltage_v, '.4g') or '?'} V × "
                                        f"{_w(k.current_a, '.4g') or '?'} A")
                ch.setText(self.C_P, "" if pw is None else f"{-pw if k.delivers else pw:.4g}")
                ch.setText(self.C_NOTE, k.note)
                ch.setToolTip(self.C_NOTE, plain(k.note))
            if len(s.thermal) > 1:
                combo = QComboBox()
                for c in s.thermal:
                    combo.addItem(c.label)
                combo.setCurrentIndex(s.thermal_index or 0)
                combo.currentIndexChanged.connect(
                    lambda i, s=s, top=top: self._pick_column(s, top, i))
                self.tree.setItemWidget(top, self.C_PKG, combo)
            elif s.column is not None:
                top.setText(self.C_PKG, s.column.label)
            self._items.append((top, s))
        for c in range(self.C_NOTE):
            self.tree.resizeColumnToContents(c)
        self.notes.setText(plain(" ".join(res.notes)))
        n_power = sum(1 for s in res.suggestions if s.power_w is not None)
        self.count.setText(f"{len(res.suggestions)} part(s): {n_power} with a power, "
                           f"{res.matched} matched to a data sheet of {res.datasheets}")
        self.apply_btn.setEnabled(bool(res.suggestions))

    def _set_values(self, top: QTreeWidgetItem, s: PartSuggestion) -> None:
        v = s.thermal_values()
        top.setText(self.C_P, _w(s.power_w, ".4g") if s.sinks else "")
        for col, key in ((self.C_JC, "theta_jc"), (self.C_JB, "theta_jb"),
                         (self.C_JCB, "theta_jc_bot"), (self.C_TJ, "tj_max_c")):
            got = v.get(key)
            top.setText(col, _w(got[0]) if got else "")
            top.setToolTip(col, plain(got[1] if got else "not found"))

    def _pick_column(self, s: PartSuggestion, top: QTreeWidgetItem, i: int) -> None:
        s.thermal_index = i
        self._set_values(top, s)

    def ticked(self) -> list[PartSuggestion]:
        return [s for it, s in getattr(self, "_items", [])
                if it.checkState(self.C_DES) == Qt.CheckState.Checked]

    def apply(self) -> None:
        if self.main.project is None:
            return
        chosen = self.ticked()
        self.main.project.parts = apply_suggestions(self.main.project.parts, chosen,
                                                    overwrite=self.overwrite.isChecked())
        self.main.parts_tab.changed.emit()
        self.main.statusBar().showMessage(f"Auto setup applied to {len(chosen)} part(s)", 6000)
        self.accept()

    def reject(self) -> None:
        self.stop()
        if self._thread is not None:
            self._thread.wait(5000)
        super().reject()
