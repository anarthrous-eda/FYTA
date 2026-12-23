"""Taking in a FYPA run's heat (:mod:`fyta.importers.fyheat`): the window
that asks what to take from the file, and the Parts tab's Copper heating row.

The window shows where the file came from, anything that suggests it is not
of this board, and two ticks: **Part power** (opens Import Part Data on its
review) and **Copper heating** (kept with the project, on the row below the
spread power). The window itself (``FytaWindow.open_fypa_heat``) does the
taking in.
"""
from __future__ import annotations

import html
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from fyta import display_units as du
from fyta.importers.fyheat import HeatFile
from fyta.viewer.fypa_copies.widgets import HelpBadge
from fyta.viewer.plain_text import plain

#: The ⓘ text beside the Copper heating row.
COPPER_HELP = (
    "<b>Copper heating</b> (from FYPA)<br>"
    "The heat the current makes in the copper itself: the planes, the traces and "
    "the vias, as FYPA solved it. It goes into each copper layer where FYPA found "
    "it, on top of the parts' own power.<br><br>"
    "Take it in with <b>File &gt; Import &gt; FYPA Results…</b> from a file FYPA wrote "
    "with <b>File &gt; Export &gt; Heat for FYTA…</b>. FYTA keeps a copy beside the "
    "project. Untick to run without it; <b>Remove</b> drops the copy.<br><br>"
    "The heat is FYPA's at the copper temperature FYPA used; it does not change "
    "as FYTA's board warms. A scenario's power multiplier scales it by its square.")


def _w(v: float | None) -> str:
    return "?" if v is None else f"{v:.3g} W"


class CopperHeatRow(QWidget):
    """The Parts tab's row for the copper heating: on or off, how much, and
    Remove. Hidden when the project has none."""

    toggled = Signal(bool)
    removeRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.on = QCheckBox("Copper heating")
        self.on.setToolTip("Include the copper's own heat from FYPA in the run")
        self.on.toggled.connect(self._on_toggled)
        lay.addWidget(self.on)
        lay.addWidget(HelpBadge(COPPER_HELP), 0, Qt.AlignmentFlag.AlignVCenter)
        self.amount = QLabel("")
        lay.addWidget(self.amount)
        self.remove = QPushButton("Remove")
        self.remove.setToolTip("Drop the copper heating and FYTA's copy of it")
        self.remove.clicked.connect(self.removeRequested)
        lay.addWidget(self.remove)
        lay.addStretch(1)
        self._filling = False
        self.setVisible(False)

    def set_entry(self, entry: dict[str, Any] | None) -> None:
        """Show the project's ``copper_heat`` entry (empty or None: hidden)."""
        entry = entry or {}
        self.setVisible(bool(entry.get("file")))
        if not entry.get("file"):
            return
        self._filling = True
        try:
            self.on.setChecked(bool(entry.get("on", True)))
        finally:
            self._filling = False
        planes = entry.get("planes_w") or 0.0
        vias = entry.get("vias_w") or 0.0
        self.amount.setText(f"{planes + vias:.3g} W (planes and traces {planes:.3g} W, "
                            f"vias {vias:.3g} W)")
        self.amount.setEnabled(self.on.isChecked())
        tip = [f"From {entry.get('source') or 'a FYPA heat file'}"]
        for key, label in (("producer", "Written by"), ("run", "Run"),
                           ("design", "Design"), ("created", "Exported")):
            if entry.get(key):
                tip.append(f"{label}: {entry[key]}")
        t = entry.get("copper_temperature_c")
        tip.append(f"Copper at {t:g} °C in FYPA's solve" if isinstance(t, (int, float))
                   else "Copper temperature: FYPA's own, per triangle")
        self.amount.setToolTip(plain("\n".join(tip)))

    def total_w(self, entry: dict[str, Any] | None) -> float:
        """The copper heating *entry* adds while it is on (W)."""
        entry = entry or {}
        if not entry.get("file") or not entry.get("on", True):
            return 0.0
        return float(entry.get("planes_w") or 0.0) + float(entry.get("vias_w") or 0.0)

    def _on_toggled(self, on: bool) -> None:
        self.amount.setEnabled(on)
        if not self._filling:
            self.toggled.emit(on)


class FypaHeatDialog(QDialog):
    """What to take from a FYPA heat file: its part power, its copper
    heating, or both. *warnings*: why the file may not be of this board."""

    def __init__(self, parent, heat: HeatFile, warnings: list[str] | None = None) -> None:
        super().__init__(parent)
        self.heat = heat
        self.setWindowTitle("Import FYPA Results")
        lay = QVBoxLayout(self)
        name = heat.path.name if heat.path is not None else "the file"
        head = QLabel(f"<b>{html.escape(name)}</b><br>{html.escape(heat.describe())}")
        head.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(head)
        for w in warnings or ():
            lab = QLabel(plain(f"⚠ {w}"))
            lab.setWordWrap(True)
            lab.setObjectName("warning")
            lay.addWidget(lab)

        n = heat.n_parts
        self.parts = QCheckBox(f"Part power: {du.plural(n, 'part')}, {_w(heat.parts_w)}"
                               if heat.parts_csv else "Part power: not in this file")
        self.parts.setToolTip("Each part's power, as its supply rails (a regulator's input "
                              "and output, so its loss). You review the values before they "
                              "are applied.")
        self.parts.setEnabled(bool(heat.parts_csv))
        self.parts.setChecked(bool(heat.parts_csv))
        lay.addWidget(self.parts)

        c = heat.copper
        self.copper = QCheckBox(
            f"Copper heating: {c.total_w:.3g} W (planes and traces {c.planes_w:.3g} W, "
            f"vias {c.vias_w:.3g} W)" if c is not None else "Copper heating: not in this file")
        self.copper.setToolTip("The heat the current makes in the copper itself, placed on "
                               "each copper layer where FYPA solved it. It replaces any "
                               "copper heating the project has.")
        self.copper.setEnabled(c is not None)
        self.copper.setChecked(c is not None)
        lay.addWidget(self.copper)

        check = self.balance_text()
        if check:
            self.balance = QLabel(check)
            self.balance.setWordWrap(True)
            self.balance.setToolTip(
                "FYPA books each part's power at the mean voltage of its pins and the "
                "supplies' at their own, so the two differ by a little even when every "
                "watt is accounted for.")
            lay.addWidget(self.balance)

        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                               | QDialogButtonBox.StandardButton.Cancel)
        self.ok = box.button(QDialogButtonBox.StandardButton.Ok)
        self.ok.setText("Import")
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box)
        for cb in (self.parts, self.copper):
            cb.toggled.connect(self._enable)
        self._enable()

    #: The supplies and what the parts and copper take agreeing this closely
    #: (a share of the supplies) is agreement: FYPA books a part's power at
    #: the mean of its pins' voltages, the supplies at their own, so the two
    #: never match to the last milliwatt.
    BALANCE_AGREE = 0.01

    def balance_text(self) -> str:
        """FYPA's energy check: what its supplies deliver against what the
        parts and the copper take, shown only when they differ by more than
        :data:`BALANCE_AGREE` (empty too when the file gives no supplies'
        total)."""
        h = self.heat
        supplies = h.total("supplies")
        if supplies is None or supplies <= 0:
            return ""
        parts = h.parts_w or 0.0
        copper = h.copper.total_w if h.copper is not None else \
            (h.total("copper") or 0.0) + (h.total("vias") or 0.0)
        booked = parts + copper
        gap = supplies - booked
        head = (f"FYPA's supplies deliver {du.watts(supplies)}; the parts take "
                f"{du.watts(parts)} and the copper {du.watts(copper)}")
        if abs(gap) <= self.BALANCE_AGREE * supplies:
            return ""
        if gap > 0:
            return head + (f": {du.watts(gap)} is in no part FYPA lists (pads, or parts "
                           "with no directive).")
        return head + (f": {du.watts(-gap)} more than the supplies deliver. Check the "
                       "regulators' efficiencies in FYPA.")

    def _enable(self) -> None:
        self.ok.setEnabled(self.parts.isChecked() or self.copper.isChecked())

    def choice(self) -> tuple[bool, bool]:
        """``(parts, copper)``: what is ticked."""
        return (self.parts.isChecked() and self.parts.isEnabled(),
                self.copper.isChecked() and self.copper.isEnabled())


__all__ = ["COPPER_HELP", "CopperHeatRow", "FypaHeatDialog"]
