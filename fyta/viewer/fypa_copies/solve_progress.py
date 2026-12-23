# Copied from FYPA (github.com/anarthrous-eda/FYPA) fypa/viewer/solve_worker.py
# (_SolveProgressUpdater) at commit e37b443; the imports and the worker's type hint differ,
# and FYTA adds stopping() (Stop's "Stopping…" text, kept over the stage updates).
# FYTA: the bar shows the stages finished, not counting the one running (it read
# 100 % all through the last stage).
# AGPL-3.0-or-later; see NOTICE.
# Text goes to Qt through plain(), as on FYPA's fix/security-audit branch (from
# commit a0b699c).
"""FYPA's solve progress dialog driver: stage, its elapsed time, a
"Currently:" line, a total elapsed counter and a bar that turns
determinate once the worker says how many stages there are."""
from __future__ import annotations

import time

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtWidgets import QLabel, QProgressDialog, QPushButton
from fyta.viewer.plain_text import plain


class _SolveProgressUpdater(QObject):
    """Wires a :class:`_SolveWorker`'s ``stage_changed`` / ``substage_changed``
    signals to a :class:`QProgressDialog`, with a live elapsed-time
    counter for the current stage so the user can see that long opaque
    steps (e.g. the ~20 s "Meshing + solving") are still making progress.

    The dialog's label text is rendered as up to two lines:

      | Meshing + solving (21 (layer, net) slabs, 67 networks)…  (12s)
      | Currently: Constructing the Laplace operators

    A second, independent counter - the total wall-clock time since the
    load started - ticks in the dialog's bottom-left corner ("Elapsed:
    Ns"). Unlike the per-stage counter it never resets between stages.

    Both counters tick once a second via a QTimer parented to ``self``
    (so it dies when the updater is deleted). Call :meth:`stop` from the
    worker's cleanup path to stop ticking before the dialog closes.

    The dialog starts as an indeterminate barber-pole (the caller builds
    it with range 0-0) and is upgraded to a determinate bar as soon as
    the worker emits ``total_stages``. Each subsequent ``stage_changed``
    ticks the bar one step; if the worker overruns its forecast, the
    maximum is extended so progress is always monotonic.
    """

    def __init__(self, dlg: QProgressDialog, worker,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._dlg = dlg
        self._stage_text: str = ""
        self._substage_text: str = ""
        self._stage_start: float = 0.0
        #: Set by stopping(): the text shown in place of the stage lines.
        self._stopping_text: str = ""
        self._stopping_start: float = 0.0
        # Determinate-bar bookkeeping: a stage counter that ticks once per
        # stage_changed and a maximum that's set when the worker emits
        # total_stages. Until then the dialog stays in barber-pole mode
        # (range 0-0); the swap to a determinate bar happens the moment
        # we hear back from the worker - typically within milliseconds of
        # start().
        self._stage_count: int = 0
        self._stage_max: int = 0
        # Wall-clock start of the whole load, for the bottom-left total
        # counter. Set now (the dialog is already shown) so it counts
        # from the moment the dialog appears, not from the first stage.
        self._total_start: float = time.monotonic()
        # The dialog's own message label (looked up before the elapsed
        # label is added, which is also a QLabel child).
        self._label: QLabel | None = dlg.findChild(QLabel)
        self._elapsed_label: QLabel = self._make_elapsed_label(dlg)
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._render)
        # Tick immediately - the total counter must run even before the
        # first stage_changed arrives (e.g. during the solve-cache probe).
        self._timer.start()
        worker.stage_changed.connect(self._on_stage)
        worker.substage_changed.connect(self._on_substage)
        # Both _SolveWorker and _GerberImportWorker expose total_stages;
        # duck-typed so a future worker that doesn't can still be used
        # with this updater (the dialog just stays indeterminate).
        if hasattr(worker, "total_stages"):
            worker.total_stages.connect(self._on_total_stages)
        self._render()

    def _on_total_stages(self, n: int) -> None:
        if n <= 0:
            return
        self._stage_max = n
        # setRange(0, N) flips QProgressDialog out of barber-pole mode
        # into a determinate bar. Reflect whatever stages have already
        # fired (rare in practice - total_stages is emitted at the top
        # of run(), before any stage_changed) so the bar starts at the
        # right position rather than snapping back to 0.
        self._dlg.setRange(0, n)
        self._dlg.setValue(min(max(self._stage_count - 1, 0), n))

    @staticmethod
    def _make_elapsed_label(dlg: QProgressDialog) -> QLabel:
        """Build the total-elapsed label pinned to the dialog's
        bottom-left, level with the Cancel button.

        The dialog is fixed-size by the time this runs, and the Cancel
        button's vertical position depends only on the dialog height
        (unchanged by the width-only stretch in the caller) - so a
        one-shot move() holds for the dialog's whole lifetime.
        """
        label = QLabel(dlg)
        label.setObjectName("_elapsed_timer_label")
        # Size for the widest text we'll ever show: the label isn't
        # layout-managed, so a later setText() won't grow it and a
        # too-narrow label would clip the seconds count.
        label.setText("Elapsed: 0000s")
        label.adjustSize()
        label.setText("Elapsed: 0s")
        cancel_btn = dlg.findChild(QPushButton)
        if cancel_btn is not None and cancel_btn.height() > 0:
            y = cancel_btn.y() + (cancel_btn.height() - label.height()) // 2
        else:
            y = dlg.height() - label.height() - 9
        label.move(11, y)
        label.show()
        label.raise_()
        return label

    def _on_stage(self, text: str) -> None:
        self._stage_text = text
        self._substage_text = ""
        self._stage_start = time.monotonic()
        self._stage_count += 1
        if self._stage_max > 0:
            # If the worker emits more stages than _expected_stage_count
            # forecast (e.g. an unexpected fallback branch), extend the
            # maximum on the fly. We never shrink it, so visual progress
            # only ever moves forward.
            if self._stage_count > self._stage_max:
                self._stage_max = self._stage_count
                self._dlg.setMaximum(self._stage_max)
            # FYTA: the stages before this one are done; this one is not yet.
            self._dlg.setValue(self._stage_count - 1)
        self._render()

    def _on_substage(self, text: str) -> None:
        self._substage_text = text
        self._render()

    def _render(self) -> None:
        if self._dlg is None:
            return
        # Total wall-clock counter (bottom-left) - updated every tick,
        # independent of which stage is currently running.
        total = int(time.monotonic() - self._total_start)
        self._elapsed_label.setText(f"Elapsed: {total}s")
        if self._stopping_text:
            elapsed = int(time.monotonic() - self._stopping_start)
            self._dlg.setLabelText(plain(self._fit_lines(
                [f"{self._stopping_text}  ({elapsed}s)" if elapsed > 0
                 else self._stopping_text])))
            return
        if not self._stage_text:
            return
        elapsed = int(time.monotonic() - self._stage_start)
        first = f"{self._stage_text}  ({elapsed}s)" if elapsed > 0 \
            else self._stage_text
        lines = [first]
        if self._substage_text:
            lines.append(f"Currently: {self._substage_text}")
        self._dlg.setLabelText(plain(self._fit_lines(lines)))

    def _fit_lines(self, lines: list[str]) -> str:
        """Elide each line (with "…") to the dialog label's width.

        The dialog is fixed-size, so an over-long stage or substage message
        would otherwise be clipped at both edges of the centred label.
        """
        label = self._label
        if label is not None and label.width() > 0:
            width = label.width()
            fm = label.fontMetrics()
        else:
            width = self._dlg.width() - 24
            fm = self._dlg.fontMetrics()
        out: list[str] = []
        for line in lines:
            for part in line.split("\n"):
                out.append(fm.elidedText(part, Qt.ElideRight, max(width, 50)))
        return "\n".join(out)

    def stopping(self, text: str) -> None:
        """Show *text* (with its own seconds count) in place of the stage
        lines until the dialog closes: the stage updates still coming from
        the worker would otherwise write over it. The total counter goes on."""
        self._stopping_text = text
        self._stopping_start = time.monotonic()
        self._render()

    def stop(self) -> None:
        """Stop the elapsed-time timer. Safe to call multiple times."""
        if self._timer.isActive():
            self._timer.stop()
