"""Fields that show an SI value in the chosen units (:mod:`fyta.display_units`)
and read what is typed, a unit included ("10mil", "77 °F", "200 LFM").

The value held is always SI, so ``value()`` / ``setValue()`` and the
``valueChanged`` signal mean what they did before units were a setting. Every
live field follows a change of units by itself.
"""
from __future__ import annotations

import weakref

from PySide6.QtCore import QEvent, QRect, QSize, Qt
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QLineEdit,
    QSizePolicy,
    QStyle,
    QStyleOptionSpinBox,
    QTableWidgetItem,
)

from fyta import display_units as du

_live: weakref.WeakSet = weakref.WeakSet()


def _on_units_changed() -> None:
    for w in list(_live):
        try:
            w.units_changed()
        except RuntimeError:        # its C++ side is gone
            pass


du.add_listener(_on_units_changed)


def text(v: float | None, kind: str) -> str:
    """An SI value as an editable number in the shown unit: as ``:g`` gives
    it where the unit is the SI one, to 4 figures where it is converted."""
    if v is None:
        return ""
    u = du.to_display(v, kind)
    exact = du.from_display(1.0, kind) - du.from_display(0.0, kind) == 1.0 and \
        du.from_display(0.0, kind) == 0.0
    return format(u, "g" if exact else ".4g")


class UnitSpinBox(QDoubleSpinBox):
    """A spin box over an SI range (*lo*, *hi*), stepping by *step* and
    showing *decimals* places as the SI unit would, both re-pointed for the
    shown unit (1 °C steps are 2 °F steps)."""

    def __init__(self, kind: str, lo: float, hi: float, step: float, decimals: int,
                 parent=None) -> None:
        super().__init__(parent)
        self.kind = kind
        self._si_step = step
        self._si_decimals = decimals
        self._places = decimals
        # The value is held to 9 places so 10 mil (0.254 mm) is not rounded to
        # what a 2-place mm box would keep.
        self.setDecimals(9)
        self.setRange(lo, hi)
        self._apply_units()
        _live.add(self)

    def _apply_units(self) -> None:
        k = self.kind
        shown_step = du.nice_step(k, self._si_step)
        places = du.decimals(k, self._si_decimals)
        if shown_step < 1:
            places = max(places, len(f"{shown_step:.10f}".rstrip("0").split(".")[1]))
        self._places = places
        self.setSingleStep(du.from_display(shown_step, k) - du.from_display(0.0, k))
        # A new suffix redraws the text (Qt's updateEdit), in the new unit.
        self.setSuffix("")
        self.setSuffix(f" {du.unit(k)}")

    def units_changed(self) -> None:
        self._apply_units()

    # --- Qt overrides ---------------------------------------------------------------

    def textFromValue(self, value: float) -> str:  # noqa: N802 - Qt override
        return format(du.to_display(value, self.kind), f".{self._places}f")

    def _strip(self, s: str) -> str:
        s = s.strip()
        suffix = self.suffix().strip()
        if suffix and s.endswith(suffix):
            s = s[: -len(suffix)].strip()
        return s

    def _parse(self, s: str) -> float | None:
        s = self._strip(s)
        if s == self.textFromValue(self.value()):
            # What is shown already: the value as held, not as rounded.
            return self.value()
        return du.try_parse(s, self.kind)

    def valueFromText(self, s: str) -> float:  # noqa: N802 - Qt override
        if self.specialValueText() and s.strip() == self.specialValueText():
            return self.minimum()
        v = self._parse(s)
        return self.value() if v is None else v

    def validate(self, s: str, pos: int):  # noqa: D401 - Qt override
        if self.specialValueText() and s.strip() == self.specialValueText():
            return QValidator.State.Acceptable, s, pos
        v = self._parse(s)
        if v is not None and self.minimum() - 1e-9 <= v <= self.maximum() + 1e-9:
            return QValidator.State.Acceptable, s, pos
        # Anything else may be on its way to a value ("10 m" before "10 mil").
        return QValidator.State.Intermediate, s, pos

    def fixup(self, s: str) -> str:
        return s


class CompactUnitSpinBox(UnitSpinBox):
    """A :class:`UnitSpinBox` as wide as the text it shows (no less than
    "0.0" and its unit) and its arrows, not as wide as its largest value:
    following a new value, a new unit, what is typed and a new theme."""

    #: QLineEdit's own margin each side of its text, and room for the cursor.
    _EDIT_PAD = 2 * 2 + 2

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        sp = self.sizePolicy()
        sp.setHorizontalPolicy(QSizePolicy.Policy.Fixed)
        self.setSizePolicy(sp)
        self.valueChanged.connect(self.updateGeometry)
        self.lineEdit().textChanged.connect(self.updateGeometry)
        # Qt redraws the text with no signal when it puts back what was shown.
        self.editingFinished.connect(self.updateGeometry)

    def units_changed(self) -> None:
        super().units_changed()
        self.updateGeometry()

    def changeEvent(self, e) -> None:  # noqa: N802 - Qt override
        super().changeEvent(e)
        if e.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self.updateGeometry()

    def _width(self, height: int) -> int:
        self.ensurePolished()
        fm = self.fontMetrics()
        shown = max(fm.horizontalAdvance(self.lineEdit().text()),
                    fm.horizontalAdvance(self.prefix() + "0.0" + self.suffix()))
        # The frame and arrows: what the style keeps of a box for its edit field.
        opt = QStyleOptionSpinBox()
        self.initStyleOption(opt)
        probe = 400
        opt.rect = QRect(0, 0, probe, height)
        edit = self.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, opt,
                                           QStyle.SubControl.SC_SpinBoxEditField, self)
        return shown + self._EDIT_PAD + probe - edit.width()

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        h = super().sizeHint().height()
        return QSize(self._width(h), h)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt override
        h = super().minimumSizeHint().height()
        return QSize(self._width(h), h)


class UnitLineEdit(QLineEdit):
    """A free-text field for an optional SI value: blank is None. A
    *placeholder* may name the unit as ``{unit}``."""

    def __init__(self, kind: str, placeholder: str = "", parent=None) -> None:
        super().__init__(parent)
        self.kind = kind
        self._placeholder = placeholder
        self._shown = ""
        self._si: float | None = None
        self._typed: float | None = None
        self.textEdited.connect(self._on_edited)
        self._apply_placeholder()
        _live.add(self)

    def _apply_placeholder(self) -> None:
        self.setPlaceholderText(self._placeholder.replace("{unit}", du.unit(self.kind)))

    def set_placeholder(self, placeholder: str) -> None:
        """A new placeholder (``{unit}`` names the shown unit)."""
        self._placeholder = placeholder
        self._apply_placeholder()

    def _on_edited(self, s: str) -> None:
        self._typed = du.try_parse(s, self.kind) if s.strip() else None

    def set_si(self, v: float | None) -> None:
        self._si = v
        self._shown = text(v, self.kind)
        self._typed = None
        self.setText(self._shown)

    def si(self) -> float | None:
        """The value in SI: None when blank. Raises ValueError when what is
        typed is not a value."""
        s = self.text().strip()
        if not s:
            return None
        if s == self._shown.strip():
            return self._si
        return du.parse(s, self.kind)

    def si_or_none(self) -> float | None:
        try:
            return self.si()
        except ValueError:
            return None

    def units_changed(self) -> None:
        self._apply_placeholder()
        s = self.text().strip()
        if not s:
            return
        if s == self._shown.strip():
            self.set_si(self._si)
        elif self._typed is not None:
            # Typed but not yet taken: keep what it meant.
            keep = self._typed
            self._shown = text(keep, self.kind)
            self._si = keep
            self._typed = None
            self.setText(self._shown)


#: Where an editable table cell keeps its SI value and the text shown for it.
UNIT_ROLE = Qt.ItemDataRole.UserRole + 41


def unit_item(v: float | None, kind: str) -> QTableWidgetItem:
    """An editable cell showing SI *v* in the shown unit."""
    it = QTableWidgetItem()
    set_unit_item(it, v, kind)
    return it


def set_unit_item(it: QTableWidgetItem, v: float | None, kind: str) -> None:
    t = text(v, kind)
    it.setData(UNIT_ROLE, (t, v))
    it.setText(t)


def item_si(it: QTableWidgetItem | None, kind: str) -> float | None:
    """A cell's value in SI: None when blank. As shown, the value it was
    given (not the rounded text); typed, parsed with any unit. Raises
    ValueError when it is not a value."""
    if it is None:
        return None
    s = it.text().strip()
    if not s:
        return None
    held = it.data(UNIT_ROLE)
    if isinstance(held, (tuple, list)) and len(held) == 2 and s == str(held[0]).strip():
        return held[1]
    return du.parse(s, kind)


def headers(cols) -> list[str]:
    """Column headings: a plain string stays, a ``(name, kind)`` pair gets the
    shown unit (``"Tj (°F)"``)."""
    return [c if isinstance(c, str) else du.label(c[0], c[1]) for c in cols]


__all__ = ["UNIT_ROLE", "CompactUnitSpinBox", "UnitLineEdit", "UnitSpinBox", "headers", "item_si", "set_unit_item",
           "text", "unit_item"]
