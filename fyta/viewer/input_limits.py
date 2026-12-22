"""Says so when a number typed into a spin box is outside its limits.

Qt refuses such an entry without a word, in one of two ways: it puts the old
value back, or it ignores the digits that would pass the maximum, so that
20000 typed into a box that stops at 11000 is taken as 2000. A watched box
lets the whole number be typed, then on Enter or on leaving the box puts back
the value it had before the edit and shows a short notice under it with the
limit::

    Maximum is 200 °C. Kept 30.0 °C.

:mod:`fyta.viewer.wheel_guard`, the application's one event filter, calls
:func:`watch` on each spin box before it is first shown, so no form has to
ask for it. The notice is a small window of its own: it shows over a modal
dialog, where the main window's toasts are covered, and stays readable when
OK closes the dialog. The next click anywhere outside it closes it.
"""
from __future__ import annotations

import math
import weakref

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer
from PySide6.QtGui import QGuiApplication, QMouseEvent, QValidator
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QDoubleSpinBox,
    QLabel,
    QSpinBox,
    QWidget,
)

from fyta.viewer.fypa_copies.theme import current_theme
from fyta.viewer.unit_widgets import UnitSpinBox

NOTICE_MS = 7000
_ENTER = (Qt.Key.Key_Return, Qt.Key.Key_Enter)
_STEP = (Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_PageUp, Qt.Key.Key_PageDown)

NumberBox = QSpinBox | QDoubleSpinBox


# --- what is typed, and the limits --------------------------------------------------


def _bare(box: NumberBox, text: str) -> str:
    """*text* without the box's prefix and suffix."""
    s = text.strip()
    s = s.removeprefix(box.prefix().strip()).removesuffix(box.suffix().strip())
    return s.strip()


def typed_value(box: NumberBox, text: str | None = None) -> float | None:
    """The number in the box's text (None: not a number), in or out of range."""
    text = box.text() if text is None else text
    special = box.specialValueText()
    if special and text.strip() == special.strip():
        return None
    if isinstance(box, UnitSpinBox):
        return box._parse(text)
    v, ok = box.locale().toDouble(_bare(box, text))
    return v if ok and math.isfinite(v) else None


def _number(box: NumberBox, v: float, inward: int) -> str:
    """The limit *v* as the box shows numbers, with places added until it is
    close and rounded *inward* (-1 for a maximum, 1 for a minimum), so that
    the figure quoted is one the box takes."""
    if isinstance(box, QSpinBox):
        return str(int(v))
    if isinstance(box, UnitSpinBox):
        from fyta import display_units as du
        shown, places = du.to_display(v, box.kind), box._places
    else:
        shown, places = v, box.decimals()
    out = shown
    for p in range(places, places + 4):
        scaled = shown * 10 ** p
        near = round(scaled)
        if abs(scaled - near) > 1e-6:
            near = math.floor(scaled) if inward < 0 else math.ceil(scaled)
        out, places = near / 10 ** p, p
        if abs(out - shown) <= 0.005 * abs(shown):
            break
    s = f"{out:.{places}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def refusal(box: NumberBox) -> str | None:
    """Why the box will not take what is typed in it: the limit it passes,
    as a sentence. None when it is within the limits or is no number."""
    v = typed_value(box)
    if v is None:
        return None
    if v > box.maximum() + 1e-9:
        name, limit, inward = "Maximum", box.maximum(), -1
    elif v < box.minimum() - 1e-9:
        name, limit, inward = "Minimum", box.minimum(), 1
    else:
        return None
    return f"{name} is {_number(box, limit, inward)}{box.suffix()}."


# --- the notice ---------------------------------------------------------------------


class _Notice(QLabel):
    """The card under the box: no focus, gone at the next click outside it or
    after a while."""

    def __init__(self) -> None:
        super().__init__(None, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("inputLimitNotice")
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        # The click that leaves a box is what refuses its entry, and Qt goes on
        # delivering it after the notice is up. Clicks count from the next turn
        # of the event loop, or that one would close the notice unseen.
        self._arm = QTimer(self)
        self._arm.setSingleShot(True)
        self._arm.setInterval(0)
        self._arm.timeout.connect(self._watch_clicks)
        app = QApplication.instance()
        if isinstance(app, QGuiApplication):
            app.applicationStateChanged.connect(self._on_app_state)

    def _on_app_state(self, state) -> None:
        # A tooltip window would otherwise stay above other programs.
        if state != Qt.ApplicationState.ApplicationActive:
            self.hide()

    def _watch_clicks(self) -> None:
        app = QApplication.instance()
        if app is not None and self.isVisible():
            app.installEventFilter(self)

    def hideEvent(self, ev) -> None:  # noqa: N802 - Qt override
        self._arm.stop()
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        super().hideEvent(ev)

    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:  # noqa: N802 - Qt override
        if (ev.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.NonClientAreaMouseButtonPress)
                and isinstance(ev, QMouseEvent)
                and not self.geometry().contains(ev.globalPosition().toPoint())):
            self.hide()
        return False            # the click still does what it was for

    def say(self, box: QWidget, text: str) -> None:
        self.hide()
        t = current_theme()
        self.setStyleSheet(
            f"QLabel#inputLimitNotice {{ background: {t['toast_bg']}; color: {t['toast_fg']}; "
            f"border: 1px solid {t['toast_border']}; "
            f"border-left: 4px solid {t['toast_stripe']}; padding: 5px 9px; }}")
        self.setText(text)
        self.adjustSize()
        at = box.mapToGlobal(QPoint(0, box.height() + 3))
        screen = box.screen()
        if screen is not None:
            room = screen.availableGeometry()
            if at.y() + self.height() > room.bottom():
                at.setY(box.mapToGlobal(QPoint(0, 0)).y() - self.height() - 3)
            at.setX(max(room.left(), min(at.x(), room.right() - self.width())))
        self.move(at)
        self.show()
        self.raise_()
        self._timer.start(NOTICE_MS)
        self._arm.start()


_notice: _Notice | None = None


def show_notice(box: QWidget, text: str) -> None:
    """Show *text* in the notice under *box*, in place of any showing."""
    global _notice
    if _notice is None:
        _notice = _Notice()
    _notice.say(box, text)


def hide_notice() -> None:
    if _notice is not None:
        _notice.hide()


def notice_text() -> str:
    """The notice showing now ("" for none)."""
    return _notice.text() if _notice is not None and _notice.isVisible() else ""


# --- the watch on the boxes ---------------------------------------------------------
#
# Nothing here keeps a reference to a box. A box and a Python object holding
# each other would be freed together by the garbage collector, with Qt still
# sending events to both.


class _LimitValidator(QValidator):
    """A box's own validation, except that a number outside the limits may
    be typed (never committed) where Qt would drop its last digits."""

    def validate(self, text: str, pos: int):  # noqa: D401 - Qt override
        edit = self.parent()
        box = edit.parent() if edit is not None else None
        if not isinstance(box, (QSpinBox, QDoubleSpinBox)):
            return QValidator.State.Acceptable, text, pos
        got = box.validate(text, pos)
        state = got[0] if isinstance(got, tuple) else got
        if state == QValidator.State.Invalid:
            v = typed_value(box, text)
            bare = _bare(box, text)
            # Qt drops a minus sign where none is allowed, and -50 becomes 50.
            minus = box.minimum() >= 0 and bare.startswith("-")
            if (bare == "-" and minus) or (
                    v is not None
                    and (minus or not box.minimum() <= v <= box.maximum())):
                return QValidator.State.Intermediate, text, pos
        return state, text, pos


class _Watcher(QObject):
    """Judges the entry in a box just before Qt does. One for every box."""

    def __init__(self) -> None:
        super().__init__()
        # The box being edited and its value before that. Needed for a box
        # that follows each keystroke: it has already taken the first digits.
        self._editing: tuple[weakref.ref, float] | None = None

    def _before(self, box: NumberBox) -> float:
        if box.keyboardTracking() and self._editing is not None and self._editing[0]() is box:
            return self._editing[1]
        return box.value()

    def _refuse(self, box: NumberBox) -> bool:
        """Put the old value back and say why, if the entry is outside the
        limits. Either way the edit is over."""
        why = refusal(box)
        before = self._before(box)
        self._editing = None
        if why is None:
            return False
        box.setValue(before)  # ty: ignore[invalid-argument-type]
        kept = box.text().strip()
        show_notice(box, f"{why} Kept {kept}." if kept else why)
        return True

    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:  # noqa: N802 - Qt override
        t = ev.type()
        if t not in _JUDGED or not isinstance(obj, (QSpinBox, QDoubleSpinBox)):
            return False
        if t == QEvent.Type.KeyPress:
            hide_notice()
            key = ev.key()  # ty: ignore[unresolved-attribute]
            if key in _ENTER:
                if self._refuse(obj):
                    obj.selectAll()
                    # Not passed on: Enter would also press the dialog's OK.
                    return True
                return False
            if key in _STEP:
                self._refuse(obj)
                return False
        elif t in (QEvent.Type.FocusOut, QEvent.Type.Wheel, QEvent.Type.MouseButtonPress):
            self._refuse(obj)
            return False
        # An edit may start here: by key, input method, or the menu's Paste.
        if (t == QEvent.Type.FocusIn or self._editing is None
                or self._editing[0]() is not obj):
            self._editing = (weakref.ref(obj), obj.value())
        return False


_JUDGED = frozenset((
    QEvent.Type.KeyPress, QEvent.Type.FocusIn, QEvent.Type.FocusOut, QEvent.Type.Wheel,
    QEvent.Type.MouseButtonPress, QEvent.Type.InputMethod, QEvent.Type.ContextMenu))
_watcher: _Watcher | None = None


def watch(box: QAbstractSpinBox) -> None:
    """Have *box* say when an entry is outside its limits (once per box)."""
    global _watcher
    if (not isinstance(box, (QSpinBox, QDoubleSpinBox))
            or isinstance(box.lineEdit().validator(), _LimitValidator)):
        return
    if _watcher is None:
        _watcher = _Watcher()
    box.lineEdit().setValidator(_LimitValidator(box.lineEdit()))
    box.installEventFilter(_watcher)


__all__ = ["hide_notice", "notice_text", "refusal", "show_notice", "typed_value", "watch"]
