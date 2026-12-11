# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/fypa_copies/toast.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
# Copied from FYPA (github.com/anarthrous-eda/FYPA) fypa/viewer/toast.py at commit 9a991e6.
# Changes: import paths, and swiping a card off to the right. AGPL-3.0-or-later;
# see NOTICE.
"""Toast notifications for the main window, in place of a status bar.

A ``QStatusBar`` keeps its strip along the bottom of the window once it has
been shown, message or not, taking that height from the board for good. The
window's ``statusBar()`` returns a :class:`ToastBar` instead: the same
``showMessage`` / ``clearMessage`` calls float a small card in the bottom-right
corner of the board view, which goes away after its timeout or when its × is
clicked, or when it is swiped off to the right, and takes no room in the layout.

Cards stack upward from that corner: the status message keeps the bottom slot
(a new one replaces it, as on a status bar) and :meth:`ToastBar.notify` adds
further cards above it.
"""
from __future__ import annotations

import html

from PySide6.QtCore import (QEasingCurve, QElapsedTimer, QEvent, QObject, QPoint,
                            Qt, QTimer, QVariantAnimation)
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel,
                               QToolButton, QWidget)

from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.live_theme import themed_style

_TEXT_WIDTH_PX = 300   # widest a card's text gets before it wraps
_EDGE_GAP_PX = 14      # gap to the right and bottom edges of the anchor
_STACK_GAP_PX = 8      # gap between stacked cards
_CLOSE_PX = 22
_STRIPE_PX = 4         # the stripe down a card's left edge
_SWIPE_FRACTION = 0.35  # dragged this share of its width, a card is swiped off
_SWIPE_MIN_PX = 60      # ... or at least this far, for a narrow card
_FLICK_PX_PER_MS = 0.8  # let go moving right this fast, it goes regardless
_SLIDE_MS = 160         # the slide off, or back home, after letting go
_RESUME_MIN_MS = 1500   # a timeout paused by a drag gets at least this back


class _Toast(QFrame):
    """One card: wrapped text and a × button.

    The card can be dragged to the right. Let go far enough (or flicked),
    it slides off and closes; otherwise it slides back. Its timeout is
    paused while it is held."""

    def __init__(self, window, on_close) -> None:
        super().__init__(window)
        self.setObjectName("fypaToast")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 8, 6, 8)
        row.setSpacing(8)
        self.label = QLabel(self)
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setWordWrap(True)
        self.label.linkActivated.connect(self._on_link_clicked)
        self.label.installEventFilter(self)
        self._on_link = None
        self._on_close = on_close
        row.addWidget(self.label, 1)
        close = QToolButton(self)
        close.setText("✕")
        close.setToolTip("Dismiss")
        close.setCursor(Qt.CursorShape.PointingHandCursor)
        close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        close.setFixedSize(_CLOSE_PX, _CLOSE_PX)
        close.clicked.connect(lambda: on_close(self))
        row.addWidget(close, 0, Qt.AlignmentFlag.AlignTop)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(lambda: on_close(self))
        # Swipe state. ``home`` is where ToastBar places the card; ``dx`` is
        # how far right of it the card is dragged or sliding.
        self.home = QPoint(0, 0)
        self.dx = 0
        self._press_x: int | None = None   # global x of the press, if held
        self._dragging = False
        self._paused_ms = -1               # timeout left when the press began
        self._last_x = 0
        self._last_t = QElapsedTimer()
        self._speed = 0.0                  # px/ms, + to the right
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(_SLIDE_MS)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_step)
        self._anim_done = None
        self._anim.finished.connect(self._on_anim_finished)
        self.hide()

    # --- position and swipe -------------------------------------------------

    def place_at(self, home: QPoint) -> None:
        self.home = home
        self._apply_pos()

    def _apply_pos(self) -> None:
        self.move(self.home.x() + self.dx, self.home.y())

    def reset_swipe(self) -> None:
        self._anim.stop()
        self._anim_done = None
        self._press_x = None
        self._dragging = False
        self.dx = 0
        self.unsetCursor()
        self._apply_pos()

    def _slide_to(self, target: int, done=None) -> None:
        self._anim.stop()
        self._anim_done = done
        self._anim.setStartValue(self.dx)
        self._anim.setEndValue(target)
        self._anim.start()

    def _on_anim_step(self, value) -> None:
        self.dx = int(value)
        self._apply_pos()

    def _on_anim_finished(self) -> None:
        done, self._anim_done = self._anim_done, None
        if done is not None:
            done()

    def _off_screen_dx(self) -> int:
        parent = self.parentWidget()
        right = parent.width() if parent is not None else self.home.x()
        return max(right - self.home.x(), self.width()) + 1

    def eventFilter(self, obj, event):  # noqa: N802 (Qt override)
        # A label showing a link takes the press itself, so the drag is
        # followed from here too. The press and an undragged release still
        # reach the label, so its link stays clickable.
        if obj is self.label:
            kind = event.type()
            if kind == QEvent.Type.MouseButtonPress:
                if event.button() == Qt.MouseButton.LeftButton:
                    self._begin(event)
            elif kind == QEvent.Type.MouseMove and self._press_x is not None:
                self._drag(event)
                return self._dragging
            elif kind == QEvent.Type.MouseButtonRelease \
                    and self._press_x is not None \
                    and event.button() == Qt.MouseButton.LeftButton:
                dragged = self._dragging
                self._end()
                return dragged
        return False

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        if self._press_x is None:     # else begun by the label's filter
            self._begin(event)
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if self._press_x is None:
            super().mouseMoveEvent(event)
            return
        self._drag(event)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if self._press_x is None or event.button() != Qt.MouseButton.LeftButton:
            super().mouseReleaseEvent(event)
            return
        self._end()
        event.accept()

    def _begin(self, event) -> None:
        self._anim.stop()
        self._anim_done = None
        x = int(event.globalPosition().x())
        self._press_x = x - self.dx        # pick up a card mid-slide in place
        self._dragging = self.dx != 0
        self._last_x = x
        self._last_t.start()
        self._speed = 0.0
        self._paused_ms = self.timer.remainingTime() if self.timer.isActive() \
            else -1
        self.timer.stop()

    def _drag(self, event) -> None:
        x = int(event.globalPosition().x())
        if not self._dragging:
            if abs(x - self._press_x) < QApplication.startDragDistance():
                return
            self._dragging = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        ms = self._last_t.restart()
        if ms > 0:
            self._speed = (x - self._last_x) / ms
        self._last_x = x
        self.dx = max(0, x - self._press_x)   # right only
        self._apply_pos()

    def _end(self) -> None:
        self._press_x = None
        self._dragging = False
        self.unsetCursor()
        # A pause before letting go is no flick.
        speed = self._speed if self._last_t.elapsed() < 80 else 0.0
        far = max(_SWIPE_MIN_PX, int(self.width() * _SWIPE_FRACTION))
        if self.dx > 0 and (self.dx >= far or speed >= _FLICK_PX_PER_MS):
            self._slide_to(self._off_screen_dx(),
                           lambda: self._on_close(self))
        else:
            if self.dx > 0:
                self._slide_to(0)
            if self._paused_ms >= 0:
                self.timer.start(max(self._paused_ms, _RESUME_MIN_MS))
        self._paused_ms = -1

    def _on_link_clicked(self, _href: str) -> None:
        on_link = self._on_link
        self._on_close(self)
        if on_link is not None:
            on_link()

    def set_message(self, text: str, timeout_ms: int, *,
                    link: str = "", on_link=None) -> None:
        """``link``: a part of ``text`` to show as an underlined link;
        clicking it closes the card and calls ``on_link``."""
        self.reset_swipe()
        t = _T()
        themed_style(self, lambda t: (      # FYTA: follows a theme switch
            f"QFrame#fypaToast {{ background: {t['toast_bg']}; "
            f"border: 1px solid {t['toast_border']}; "
            f"border-left: {_STRIPE_PX}px solid {t['toast_stripe']}; "
            "border-radius: 6px; }"
            f"QFrame#fypaToast QLabel {{ color: {t['toast_fg']}; "
            "background: transparent; border: none; }"
            "QFrame#fypaToast QToolButton { background: transparent; "
            f"border: none; border-radius: 4px; color: {t['toast_close']}; }}"
            "QFrame#fypaToast QToolButton:hover { "
            f"background: {t['toast_hover']}; color: {t['toast_fg']}; }}"
        ))
        before, found, after = text.partition(link) if link else (text, "", "")
        if found and on_link is not None:
            self._on_link = on_link
            self.label.setTextFormat(Qt.TextFormat.RichText)
            self.label.setText(
                f"{html.escape(before)}<a href='#' style='color: "
                f"{t['toast_fg']}; text-decoration: underline;'>"
                f"{html.escape(found)}</a>{html.escape(after)}")
        else:
            self._on_link = None
            self.label.setTextFormat(Qt.TextFormat.PlainText)
            self.label.setText(text)
        # A short message keeps its own width; a long one wraps into a card.
        text_w = self.label.fontMetrics().horizontalAdvance(text) + 4
        self.label.setFixedWidth(max(40, min(text_w, _TEXT_WIDTH_PX)))
        self.adjustSize()
        if timeout_ms and timeout_ms > 0:
            self.timer.start(int(timeout_ms))
        else:
            self.timer.stop()


class ToastBar(QObject):
    """The slice of ``QStatusBar`` the viewer uses, shown as toasts.

    ``showMessage`` behaves as on a status bar - one message, a new one
    replacing the one showing. ``timeout_ms`` of 0 keeps it until it is
    cleared, replaced or closed by the user."""

    def __init__(self, window) -> None:
        super().__init__(window)
        self._window = window
        self._status: _Toast | None = None
        self._extra: list[_Toast] = []     # oldest first; stacked above
        window.installEventFilter(self)

    # --- QStatusBar look-alikes ---------------------------------------------

    def showMessage(self, text: str, timeout_ms: int = 0) -> None:  # noqa: N802
        if not text:
            self.clearMessage()
            return
        if self._status is None:
            self._status = _Toast(self._window, self._close)
        self._status.set_message(text, timeout_ms)
        self._status.show()
        self._place()

    def clearMessage(self) -> None:  # noqa: N802
        if self._status is not None and self._status.isVisible():
            self._close(self._status)

    def currentMessage(self) -> str:  # noqa: N802
        if self._status is None or not self._status.isVisible():
            return ""
        return self._status.label.text()

    # --- further cards ------------------------------------------------------

    def notify(self, text: str, timeout_ms: int = 15000, *,
               link: str = "", on_link=None) -> None:
        """Show ``text`` on a card of its own, stacked above the others, so
        it is not replaced by the next status message. ``link`` / ``on_link``:
        a part of the text to show as a link, and what clicking it does."""
        if not text:
            return
        toast = _Toast(self._window, self._close)
        self._extra.append(toast)
        toast.set_message(text, timeout_ms, link=link, on_link=on_link)
        toast.show()
        self._place()

    # --- internals ----------------------------------------------------------

    def _close(self, toast: _Toast) -> None:
        toast.timer.stop()
        toast.hide()
        toast.reset_swipe()
        if toast in self._extra:
            self._extra.remove(toast)
            toast.deleteLater()
        self._place()

    def _corner(self) -> QPoint:
        """Bottom-right corner to stack from, in window coordinates: the
        board view's when it is showing, so the cards sit clear of the
        readout strip under it and the panels beside it; else the window's
        central area."""
        win = self._window
        # The tab pages rather than the whole central area: the Design
        # issues panel sits under them.
        for anchor in (getattr(win, "_gl_viewer", None),
                       getattr(win, "tabs", None), win.centralWidget()):
            if isinstance(anchor, QWidget) and anchor.isVisible():
                return anchor.mapTo(win, anchor.rect().bottomRight())
        return win.rect().bottomRight()

    def _place(self) -> None:
        corner = self._corner()
        right = corner.x() - _EDGE_GAP_PX
        y = corner.y() - _EDGE_GAP_PX
        stack = ([self._status] if self._status is not None else []) \
            + self._extra
        for toast in stack:
            if not toast.isVisible():
                continue
            y -= toast.height()
            toast.place_at(QPoint(max(0, right - toast.width()), max(0, y)))
            toast.raise_()
            y -= _STACK_GAP_PX

    def eventFilter(self, obj, event):  # noqa: N802 (Qt override)
        if obj is self._window and event.type() in (
                QEvent.Type.Resize, QEvent.Type.LayoutRequest):
            self._place()
        return False


__all__ = ["ToastBar"]
