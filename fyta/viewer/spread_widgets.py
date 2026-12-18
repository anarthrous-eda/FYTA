"""The spread power's fields: one figure for the low-power parts' heat (the
"peanut butter"), where it goes and which side takes it.

The same fields sit on the Parts tab (a row under its buttons) and in the
board editor's panel when no part is selected; both write the project's
:class:`~fyta.settings.ThermalSettings` through the window
(``FytaWindow.set_spread``), which shows the new values in both.
"""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QWidget,
)

from fyta import display_units as du
from fyta.parts import parse_quantity
from fyta.settings import (
    SPREAD_REGION_LABELS,
    SPREAD_REGIONS,
    SPREAD_SIDE_LABELS,
    SPREAD_SIDES,
    ThermalSettings,
)
from fyta.viewer.fypa_copies.widgets import HelpBadge

#: The ⓘ text beside the fields.
SPREAD_HELP = (
    "<b>Spread power</b> (the \"peanut butter\")<br>"
    "Enter the main hot parts one by one, and the rest of the board's parts as one "
    "figure here: their power added up. It is spread over the board on top of the "
    "parts' own power, so the board warms as it would with them all.<br><br>"
    "<b>Over</b>: evenly over the whole board, or over the bodies of the parts with no "
    "power of their own (each by its area), which puts it where those parts are.<br>"
    "<b>Side</b>: split between the top and the bottom by the area of the parts with "
    "no power on each, half each, or one side only.<br><br>"
    "A row named OTHER, MISC or REST (Settings &gt; Spread power rows) in an imported "
    "sheet sets it too. A scenario's power multiplier scales it with the parts.")


def parse_watts(text: str) -> float | None:
    """*text* as watts ("3", "3 W", "750mW"); blank is 0; None when it does
    not read or is negative."""
    text = text.strip()
    if not text:
        return 0.0
    v = parse_quantity(text, "W")
    if v is None:
        try:
            v = float(text.replace(",", "."))
        except ValueError:
            return None
    return v if v >= 0 else None


def format_watts(w: float) -> str:
    return f"{w:g}" if w > 0 else ""


class SpreadFields(QWidget):
    """The spread power, where it goes and which side takes it. *compact*
    lays them in a row (the Parts tab), else a form (the editor panel).
    :attr:`edited` carries the settings changed, as ThermalSettings keys."""

    edited = Signal(dict)

    def __init__(self, compact: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._filling = False
        self._shown: dict[str, Any] = {}
        self.power = QLineEdit()
        self.power.setPlaceholderText("0 W (none)")
        self.power.setToolTip("The low-power parts' heat as one figure (W), spread over the "
                              "board on top of the parts' own power; e.g. 3 or 750mW. "
                              "Blank or 0: none.")
        self.power.setMaximumWidth(110 if compact else 16777215)
        self.power.editingFinished.connect(self._on_edit)
        self.region = QComboBox()
        for key in SPREAD_REGIONS:
            self.region.addItem(SPREAD_REGION_LABELS[key], key)
        self.region.setToolTip("Evenly over the whole board, or over the bodies of the parts "
                               "with no power of their own (each by its area)")
        self.region.currentIndexChanged.connect(self._on_edit)
        self.sides = QComboBox()
        for key in SPREAD_SIDES:
            self.sides.addItem(SPREAD_SIDE_LABELS[key], key)
        self.sides.setToolTip("Which side of the board takes it: split by the area of the "
                              "parts with no power on each side, half each, or one side")
        self.sides.currentIndexChanged.connect(self._on_edit)
        self.help = HelpBadge(SPREAD_HELP)
        #: How much of the figure the last part import's small parts put in.
        self.from_parts = QLabel("")
        self.from_parts.setToolTip(
            "Import Part Data put the parts under its small-parts figure into the spread "
            "power instead of giving them a power of their own. Importing again replaces "
            "their share rather than adding to it.")
        self.status = QLabel("")
        if compact:
            lay = QHBoxLayout(self)
            lay.setContentsMargins(0, 0, 0, 0)
            label = QLabel("Spread power")
            label.setToolTip(self.power.toolTip())
            lay.addWidget(label)
            lay.addWidget(self.help, 0, Qt.AlignmentFlag.AlignVCenter)
            lay.addWidget(self.power)
            lay.addWidget(self.from_parts)
            lay.addWidget(QLabel("over"))
            lay.addWidget(self.region)
            lay.addWidget(QLabel("side"))
            lay.addWidget(self.sides)
            lay.addWidget(self.status)
            lay.addStretch(1)
        else:
            f = QFormLayout(self)
            f.setContentsMargins(0, 0, 0, 0)
            label = QWidget()
            hl = QHBoxLayout(label)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(3)
            hl.addWidget(QLabel("Spread power"))
            hl.addWidget(self.help, 0, Qt.AlignmentFlag.AlignVCenter)
            f.addRow(label, self.power)
            f.addRow("", self.from_parts)
            f.addRow("Over", self.region)
            f.addRow("Side", self.sides)
            self.status.setWordWrap(True)
            f.addRow(self.status)
        self._enable()

    def set_settings(self, s: ThermalSettings | None) -> None:
        """Show *s*'s spread (None: no design, the fields off)."""
        small = s.spread_parts if s is not None else {}
        self.from_parts.setText(
            f"includes {du.watts(s.spread_parts_w)} from "
            f"{du.plural(len(small), 'small part')}" if small and s is not None else "")
        self.from_parts.setVisible(bool(small))
        self._filling = True
        try:
            self.setEnabled(s is not None)
            s = s or ThermalSettings()
            self.power.setText(format_watts(s.spread_power_w))
            self.region.setCurrentIndex(max(self.region.findData(s.spread_region), 0))
            self.sides.setCurrentIndex(max(self.sides.findData(s.spread_sides), 0))
            self.status.setText("")
            self._shown = self.values() or {}
        finally:
            self._filling = False
        self._enable()

    def values(self) -> dict[str, Any] | None:
        """The fields as ThermalSettings keys (None: the power does not read)."""
        w = parse_watts(self.power.text())
        if w is None:
            return None
        return {"spread_power_w": w, "spread_region": self.region.currentData(),
                "spread_sides": self.sides.currentData()}

    def _enable(self) -> None:
        on = (parse_watts(self.power.text()) or 0.0) > 0
        self.region.setEnabled(on)
        self.sides.setEnabled(on)

    def _on_edit(self, *_args) -> None:
        if self._filling:
            return
        vals = self.values()
        if vals is None:
            self.status.setText("Not a power: enter watts, e.g. 3 or 750mW.")
            return
        self.status.setText("")
        self._enable()
        changed = {k: v for k, v in vals.items() if self._shown.get(k) != v}
        if changed:
            self._shown = vals
            self.edited.emit(changed)
