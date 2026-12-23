# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/kpi.py at commit
# 4999f4b, with names changed for FYTA, the verdict colours read from the theme and
# tiles that can be greyed. AGPL-3.0-or-later; see NOTICE.
"""Summary tiles for the result tabs, and the colours of a verdict.

A :class:`KpiStrip` is a row of small tiles above a results table: a count
or a figure, what it counts, and a tone (pass, warn, fail or neutral), so a
tab reads at a glance before any row is. The same three colours
(:func:`status_colour`) mark a row's status cell (:func:`status_item`), so
green, amber and red mean the same everywhere.
The tones differ in text too (a glyph leads each), not by colour alone.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QTableWidgetItem, QVBoxLayout, QWidget

from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.plain_text import plain
from fyta.viewer.sort_item import SortItem

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
UNCHECKED = "UNCHECKED"
INFO = "INFO"

_THEME_KEY = {PASS: "ok", WARN: "warn", FAIL: "err", UNCHECKED: "fg_dim", INFO: "fg_dim"}
STATUS_GLYPH = {PASS: "✓", WARN: "!", FAIL: "✗", UNCHECKED: "–", INFO: "i"}
STATUS_TEXT = {PASS: "pass", WARN: "warning", FAIL: "fail", UNCHECKED: "not checked",
               INFO: "info"}
_TONE = {"pass": PASS, "warn": WARN, "fail": FAIL}


def status_colour(status: str) -> str:
    """The theme's colour for a verdict. Looked up on each use, never kept, so it
    follows a change of theme."""
    t = _T()
    return t[_THEME_KEY.get(status, "fg")]


def status_item(status: str, text: str | None = None) -> QTableWidgetItem:
    """A read-only table cell for a status: its glyph and word, in its
    colour; sorts fail, warn, pass, unchecked."""
    label = text if text is not None else STATUS_TEXT.get(status, status.lower())
    it = SortItem(f"{STATUS_GLYPH.get(status, '')} {label}".strip())
    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
    it.setForeground(QBrush(QColor(status_colour(status))))
    it.setData(Qt.ItemDataRole.UserRole, float(
        {FAIL: 0, WARN: 1, PASS: 2}.get(status, 3)))
    return it


class KpiStrip(QWidget):
    """A row of summary tiles. :meth:`set_tiles` takes ``(value, label,
    tone)`` with tone ``"pass"``, ``"warn"``, ``"fail"`` or ``""``."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._lay = QHBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(8)
        self._lay.addStretch(1)
        self.tiles: list[tuple[str, str, str]] = []
        self._dimmed = False
        self.setVisible(False)

    def clear(self) -> None:
        self.set_tiles([])

    def apply_theme(self) -> None:
        """The tiles again, in the theme's colours."""
        self.set_tiles(self.tiles)

    def set_dimmed(self, dimmed: bool) -> None:
        """Grey the verdict colours: the figures are not the setup's any more."""
        if dimmed != self._dimmed:
            self._dimmed = dimmed
            self.set_tiles(self.tiles)

    def set_tiles(self, tiles: list[tuple[str, str, str]]) -> None:
        self.tiles = list(tiles)
        while self._lay.count() > 1:
            item = self._lay.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.deleteLater()
        t = _T()
        for i, (value, label, tone) in enumerate(tiles):
            if self._dimmed:
                colour = t["fg_dim"]
            else:
                colour = status_colour(_TONE[tone]) if tone in _TONE else t["fg_strong"]
            box = QFrame()
            box.setObjectName("kpiTile")
            box.setStyleSheet(
                f"QFrame#kpiTile {{ background-color: {t['bg_alt']}; border: 1px solid "
                f"{t['border']}; border-left: 4px solid "
                f"{colour if tone else t['border']}; border-radius: 4px; }}"
                "QLabel { border: none; background: transparent; }")
            v = QVBoxLayout(box)
            v.setContentsMargins(10, 4, 12, 4)
            v.setSpacing(0)
            glyph = STATUS_GLYPH.get(_TONE.get(tone, ""), "")
            val = QLabel(plain(f"{glyph} {value}".strip()))
            val.setStyleSheet(f"QLabel {{ color: {colour}; font-size: 15pt; "
                              "font-weight: 600; }")
            lab = QLabel(plain(label))
            lab.setStyleSheet(f"QLabel {{ color: {t['fg_dim']}; }}")
            v.addWidget(val)
            v.addWidget(lab)
            self._lay.insertWidget(i, box)
        self.setVisible(bool(tiles))

    def texts(self) -> list[str]:
        """``"value label"`` per tile (for tests and screen readers)."""
        return [f"{v} {label}" for v, label, _t in self.tiles]
