"""Find (Ctrl+F): a bar over the board view that finds a part by its
designator or its part number.

A hit is the same as a click on the part (:meth:`FytaWindow.find_part`): out
of editor mode it is highlighted and its details shown read only; in editor
mode it becomes the selection, after the Unsaved Changes question when the
form holds edits not applied. Find also reaches a part on the other side of
the board, which a click cannot. The one option is *Zoom to* (2D only),
remembered for the next launch.

Nothing is selected while typing: Enter goes to the first match and then to
the next, Shift+Enter to the one before (F3 / Shift+F3 from anywhere in the
window), and the bar says which match of how many is shown. Esc closes the
bar and leaves the part selected.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QToolButton,
    QWidget,
)

from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.fypa_copies.widgets import _ClickAbsorbingPanel
from fyta.viewer.part_editor import _BTN
from fyta.viewer.plain_text import plain

#: Gap under the view toolbar's row of buttons, which the bar sits below.
_GAP = 6
_TOP = 8 + _BTN + _GAP


def _natural(text: str) -> list:
    """A sort key that puts R2 before R10."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text.casefold())]


def _wildcard(term: str) -> re.Pattern:
    """*term* with ``*`` (any run) and ``?`` (any one character) as a pattern."""
    return re.compile("".join(".*" if c == "*" else "." if c == "?" else re.escape(c)
                              for c in term))


def _rank(term: str, des: str, pn: str) -> int | None:
    """How well *term* finds a part (lower is better; None: not at all). The
    designator comes before the part number, a whole match before a start,
    a start before a match inside."""
    if "*" in term or "?" in term:
        pat = _wildcard(term)
        return 0 if pat.fullmatch(des) else 1 if pn and pat.fullmatch(pn) else None
    for rank, hit in enumerate((des == term, pn == term, des.startswith(term),
                                pn.startswith(term), term in des, term in pn)):
        if hit:
            return rank
    return None


def find_matches(query: str, parts: Iterable[tuple[str, str]]) -> list[str]:
    """The designators of *parts* (``(designator, part number)`` pairs) that
    *query* finds, best first and then in designator order.

    Letter case is ignored. A plain word finds the designators and part
    numbers that contain it; with ``*`` or ``?`` it has to match the whole of
    one. Commas separate several words, each finding its own parts."""
    terms = [t for t in (t.strip().casefold() for t in query.split(",")) if t]
    found = []
    for des, pn in parts:
        d, p = des.casefold(), (pn or "").casefold()
        ranks = [r for r in (_rank(t, d, p) for t in terms) if r is not None]
        if ranks:
            found.append((min(ranks), _natural(des), des))
    found.sort()
    return [des for _rank_, _key, des in found]


def _clear_of_left_buttons(bar, top: int) -> int:
    """The smallest x that keeps *bar* (about to sit at *top*) clear of the
    buttons pinned to the board view's left edge (the editor's column), so
    a narrow view slides the bar right rather than over them."""
    gl = bar.parentWidget()
    left = 0
    bottom = top + bar.sizeHint().height()
    for w in gl.children() if gl is not None else ():
        if w is bar or not isinstance(w, QWidget) or not w.isVisible():
            continue
        g = w.geometry()
        if g.left() < 60 and g.top() < bottom and g.bottom() > top:
            left = max(left, g.right() + 8)
    return left


class _FindEdit(QLineEdit):
    """The bar's field: Enter and Shift+Enter step, Esc closes."""

    stepRequested = Signal(int)
    closeRequested = Signal()

    def keyPressEvent(self, ev) -> None:  # noqa: N802 (Qt override)
        key = ev.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            back = bool(ev.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self.stepRequested.emit(-1 if back else 1)
            ev.accept()
        elif key == Qt.Key.Key_Escape:
            self.closeRequested.emit()
            ev.accept()
        else:
            super().keyPressEvent(ev)


class FindBar(_ClickAbsorbingPanel):
    """The find bar over the board view of *window* (a :class:`FytaWindow`)."""

    def __init__(self, window) -> None:
        super().__init__(window.view.viewer, enable_left_edge_resize=False)
        self.win = window
        self.setObjectName("FindBar")
        #: The part the last step went to (None: none yet for this text).
        self.current: str | None = None
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 6, 6, 6)
        row.setSpacing(6)
        self.edit = _FindEdit(self)
        self.edit.setPlaceholderText("Designator or part number")
        self.edit.setClearButtonEnabled(True)
        self.edit.setFixedWidth(210)
        self.edit.setToolTip(
            "Find a part by its designator or part number. Enter: the first match, then "
            "the next; Shift+Enter: the one before.\n* stands for any run of characters "
            "and ? for any one (U1*); commas separate several (R1, R5, C3).")
        self.edit.textChanged.connect(self._on_text)
        self.edit.stepRequested.connect(self.step)
        self.edit.closeRequested.connect(self.close_bar)
        row.addWidget(self.edit)
        self.count = QLabel(self)
        self.count.setMinimumWidth(120)
        row.addWidget(self.count)

        def button(text: str, tip: str, slot) -> QToolButton:
            b = QToolButton(self)
            b.setText(text)
            b.setToolTip(plain(tip))
            b.setAutoRaise(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(slot)
            row.addWidget(b)
            return b

        self.prev_btn = button("▲", "The match before (Shift+Enter, Shift+F3)",
                               lambda: self.step(-1))
        self.next_btn = button("▼", "The next match (Enter, F3)", lambda: self.step(1))
        from fyta.viewer.prefs import load_find_zoom, save_find_zoom
        self.zoom_box = QCheckBox("Zoom to", self)
        self.zoom_box.setChecked(load_find_zoom())
        self.zoom_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.zoom_box.toggled.connect(lambda on: save_find_zoom(bool(on)))
        row.addWidget(self.zoom_box)
        self.close_btn = button("✕", "Close (Esc)", self.close_bar)
        self.hide()
        self.sync()
        self._show_count()

    # --- showing --------------------------------------------------------------------

    def open(self) -> None:
        """Show the bar with its text selected, ready to type over."""
        if self.win.board is None:
            return
        self.sync()
        self.show()
        self.position()
        self.edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.edit.selectAll()
        self._show_count()

    def close_bar(self) -> None:
        """Hide the bar; the part it found stays selected."""
        if self.isVisible():
            self.hide()
            self.win.view.viewer.setFocus(Qt.FocusReason.OtherFocusReason)

    def sync(self) -> None:
        """Zoom to is 2D's: greyed in the 3D view."""
        in_3d = self.win.view3d_act.isChecked()
        self.zoom_box.setEnabled(not in_3d)
        self.zoom_box.setToolTip(
            "Zoom to works in the 2D view only (2)." if in_3d else
            "Frame the part found as well as selecting it. Remembered.")
        self._apply_theme()

    def position(self) -> None:
        """Under the view toolbar, centred in the view left of the editor's panel."""
        v = self.parentWidget()
        if v is None or not self.isVisible():
            return
        self.adjustSize()
        width = v.width() - int(getattr(v, "_legend_right_inset", 0))
        banner = self.win.scenario_indicator.banner
        top = banner.geometry().bottom() + 1 + _GAP if banner.isVisible() else _TOP
        self.move(max(_clear_of_left_buttons(self, top), (width - self.width()) // 2), top)
        self.raise_()

    def apply_theme(self) -> None:
        self._apply_theme(getattr(self, "_error", False))

    def _apply_theme(self, error: bool = False) -> None:
        self._error = error
        t = _T()
        edge = t["err"] if error else t["border"]
        self.setStyleSheet(
            f"QWidget#FindBar {{ background-color: {t['bg']};"
            f"  border: 1px solid {t['border']}; border-radius: 6px; }}"
            f"QLineEdit {{ background-color: {t['bg_input']}; color: {t['fg']};"
            f"  border: 1px solid {edge}; padding: 2px 4px;"
            f"  selection-background-color: {t['bg_selection']};"
            f"  placeholder-text-color: {t['fg_hint']}; }}"
            f"QLineEdit:focus {{ border: 1px solid {t['err'] if error else t['accent']}; }}"
            f"QLabel, QCheckBox {{ color: {t['fg']}; }}"
            f"QCheckBox:disabled {{ color: {t['fg_dim']}; }}"
            f"QToolButton {{ color: {t['fg']}; border: none; border-radius: 4px;"
            f"  padding: 2px 5px; }}"
            f"QToolButton:hover {{ background-color: {t['bg_hover_strong']}; }}"
            f"QToolButton:disabled {{ color: {t['fg_dim']}; }}")
        self.count.setStyleSheet(f"color: {t['err'] if error else t['fg_muted']};")

    # --- finding --------------------------------------------------------------------

    def matches(self) -> list[str]:
        """The parts the text finds now, best first."""
        return find_matches(self.edit.text(), self.win.find_candidates())

    def _on_text(self, _text: str) -> None:
        self.current = None
        self._show_count()

    def refresh(self) -> None:
        """The board's parts changed (another design): count again."""
        self.current = None
        self._show_count()

    def _show_count(self) -> None:
        """Say what the text finds, without going to any of it."""
        typed = bool(self.edit.text().strip())
        found = self.matches() if typed else []
        if not typed:
            text = ""
        elif not found:
            text = "No matches"
        elif self.current in found:
            text = f"{self.current}   {found.index(self.current) + 1} of {len(found)}"
        else:
            text = "1 match" if len(found) == 1 else f"{len(found)} matches"
        self.count.setText(plain(text))
        self.prev_btn.setEnabled(bool(found))
        self.next_btn.setEnabled(bool(found))
        self._apply_theme(error=typed and not found)
        self.position()

    def step(self, direction: int = 1) -> bool:
        """Go to the next match (*direction* -1: the one before), starting at
        the first (the last); True when a part was reached. The Unsaved
        Changes question's Cancel leaves everything as it was."""
        found = self.matches()
        if not found:
            self._show_count()
            return False
        if self.current in found:
            k = (found.index(self.current) + direction) % len(found)
        else:
            k = 0 if direction > 0 else len(found) - 1
        if not self.win.find_part(found[k], zoom=self.zoom_box.isChecked()):
            return False
        self.current = found[k]
        self._show_count()
        return True
