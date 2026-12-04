"""A QTableWidgetItem that sorts the way the table reads.

QTableWidgetItem compares display text, so "10.0" sorts before "9.5" and every
tick box ties. This one compares, in turn:

* the number on ``Qt.UserRole`` when both cells have one (a cell without one
  goes after those with one in an ascending sort),
* the tick state of a checkable cell,
* the text, naturally (R2 before R10) and ignoring case.
"""
from __future__ import annotations

import re

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTableWidgetItem

_DIGITS = re.compile(r"(\d+)")


def _natural(text: str) -> list:
    return [(0, int(p), "") if p.isdigit() else (1, 0, p)
            for p in _DIGITS.split(text.casefold()) if p]


def _number(item: QTableWidgetItem):
    v = item.data(Qt.ItemDataRole.UserRole)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


class SortItem(QTableWidgetItem):
    def __lt__(self, other) -> bool:
        if not isinstance(other, QTableWidgetItem):
            return super().__lt__(other)
        a, b = _number(self), _number(other)
        if a is not None or b is not None:
            if a is None or b is None:
                return a is not None
            if a != b:
                return a < b
        ca = self.data(Qt.ItemDataRole.CheckStateRole)
        cb = other.data(Qt.ItemDataRole.CheckStateRole)
        if ca is not None and cb is not None and ca != cb:
            return Qt.CheckState(ca).value < Qt.CheckState(cb).value
        return _natural(self.text()) < _natural(other.text())
