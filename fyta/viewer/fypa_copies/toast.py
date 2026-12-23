# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/fypa_copies/toast.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
# Copied from FYPA (github.com/anarthrous-eda/FYPA) fypa/viewer/toast.py at commit 9a991e6;
# its progress cards (ToastBar.progress / end_progress) brought over at d48cd93.
# Changes: import paths, swiping a card off to the right, and help tip cards
# (ToastBar.tip). AGPL-3.0-or-later; see NOTICE.
# Text goes to Qt through plain(), as on FYPA's fix/security-audit branch (from
# commit a0b699c).
"""Toast notifications for the main window, in place of a status bar.

A ``QStatusBar`` keeps its strip along the bottom of the window once it has
been shown, message or not, taking that height from the board for good. The
window's ``statusBar()`` returns a :class:`ToastBar` instead: the same
``showMessage`` / ``clearMessage`` calls float a small card in the bottom-right
corner of the board view, which goes away after its timeout or when its × is
clicked, or when it is swiped off to the right, and takes no room in the layout.

Cards stack upward from that corner: the status message keeps the bottom slot
(a new one replaces it, as on a status bar) and :meth:`ToastBar.notify` adds
further cards above it. :meth:`ToastBar.progress` shows a card with a progress
bar for a long job, updated in place, and :meth:`ToastBar.end_progress`
turns it into a closing message.

:meth:`ToastBar.tip` adds a help tip: a card of the same width under a TIP
strip, with "Don't show again", "Hide all tips" and "Got it". What hiding
means is the caller's (fyta.viewer.help_tips); the card only turns into
"Tip hidden. Undo" for a few seconds, so a tip hidden by mistake comes back
with one click.
"""
from __future__ import annotations

import html

from PySide6.QtCore import (QEasingCurve, QElapsedTimer, QEvent, QObject, QPoint,
                            QPointF, QRectF, Qt, QTimer, QVariantAnimation)
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QProgressBar,
                               QPushButton, QToolButton, QVBoxLayout, QWidget)

from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.live_theme import themed_style
from fyta.viewer.plain_text import plain

_TEXT_WIDTH_PX = 300   # widest a card's text gets before it wraps
_EDGE_GAP_PX = 14      # gap to the right and bottom edges of the anchor
_STACK_GAP_PX = 8      # gap between stacked cards
_CLOSE_PX = 22
_STRIPE_PX = 4         # the stripe down a card's left edge
_MARGIN_L, _MARGIN_R, _MARGIN_V = 12, 6, 8   # a card's contents margins
_SPACING_PX = 8        # between a card's text and its x
_PROGRESS_WIDTH_PX = 240  # a progress card's text width: fixed, so the card
                          # does not change size as its count goes up
_BAR_PX = 4            # a progress card's bar height
_SWIPE_FRACTION = 0.35  # dragged this share of its width, a card is swiped off
_SWIPE_MIN_PX = 60      # ... or at least this far, for a narrow card
_FLICK_PX_PER_MS = 0.8  # let go moving right this fast, it goes regardless
_SLIDE_MS = 160         # the slide off, or back home, after letting go
_RESUME_MIN_MS = 1500   # a timeout paused by a drag gets at least this back
TIP_TIMEOUT_MS = 20000  # a help tip's time on screen (paused under the mouse)
UNDO_TIMEOUT_MS = 6000  # "Tip hidden. Undo", before it goes
TIP_HIDDEN_TEXT = "Tip hidden."


def text_width(fm: QFontMetrics, text: str) -> int:
    """The width a card gives *text*: its own, for a short message; at
    most :data:`_TEXT_WIDTH_PX`, past which it wraps."""
    return max(40, min(fm.horizontalAdvance(text) + 4, _TEXT_WIDTH_PX))


def card_width(fm: QFontMetrics, text: str) -> int:
    """The width of a status card showing *text*: its text, the margins, the
    x and the borders (the stripe on the left, 1 px on the right). A tip
    card is made this wide too, so every card in the stack lines up."""
    return (_STRIPE_PX + _MARGIN_L + text_width(fm, text) + _SPACING_PX + _CLOSE_PX
            + _MARGIN_R + 1)


def _close_button(parent: QWidget, on_click) -> QToolButton:
    close = QToolButton(parent)
    close.setText("✕")
    close.setToolTip("Dismiss")
    close.setCursor(Qt.CursorShape.PointingHandCursor)
    close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    close.setFixedSize(_CLOSE_PX, _CLOSE_PX)
    close.clicked.connect(on_click)
    return close


class _SwipeCard(QFrame):
    """A card that closes after its timeout, and can be dragged to the
    right. Let go far enough (or flicked), it slides off and closes;
    otherwise it slides back. Its timeout is paused while it is held."""

    #: Pause the timeout while the mouse is over the card (help tips: a
    #: tip is read, and its buttons are aimed at).
    pause_on_hover = False

    def __init__(self, window, on_close) -> None:
        super().__init__(window)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._on_close = on_close
        self._drag_sources: tuple[QWidget, ...] = ()
        self._hover_ms = -1                # timeout left when the mouse came in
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

    def enterEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if self.pause_on_hover and self.timer.isActive():
            self._hover_ms = self.timer.remainingTime()
            self.timer.stop()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if self._hover_ms >= 0 and self._press_x is None:
            self.timer.start(max(self._hover_ms, _RESUME_MIN_MS))
        self._hover_ms = -1
        super().leaveEvent(event)

    def eventFilter(self, obj, event):  # noqa: N802 (Qt override)
        # A label showing a link takes the press itself, so the drag is
        # followed from here too. The press and an undragged release still
        # reach the label, so its link stays clickable.
        if obj in self._drag_sources:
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
            else self._hover_ms
        self._hover_ms = -1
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
                self._start_timer(max(self._paused_ms, _RESUME_MIN_MS))
        self._paused_ms = -1

    def _start_timer(self, ms: int) -> None:
        """Start the timeout, or keep it for when the mouse leaves if the
        card pauses under the mouse and it is there."""
        if self.pause_on_hover and self.underMouse():
            self._hover_ms = int(ms)
            self.timer.stop()
        else:
            self.timer.start(int(ms))


class _Toast(_SwipeCard):
    """One status card: wrapped text, an optional progress bar under it and
    a × button."""

    def __init__(self, window, on_close) -> None:
        super().__init__(window, on_close)
        self.setObjectName("fypaToast")
        #: The :meth:`ToastBar.progress` key of a progress card, else None.
        self.key: str | None = None
        row = QHBoxLayout(self)
        row.setContentsMargins(_MARGIN_L, _MARGIN_V, _MARGIN_R, _MARGIN_V)
        row.setSpacing(_SPACING_PX)
        # Its own size is cached apart from the row's: see _resize.
        column = self._column = QVBoxLayout()
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        self.label = QLabel(self)
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setWordWrap(True)
        self.label.linkActivated.connect(self._on_link_clicked)
        self.label.installEventFilter(self)
        self._drag_sources = (self.label,)
        self._on_link = None
        column.addWidget(self.label)
        self.bar = QProgressBar(self)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(_BAR_PX)
        self.bar.hide()
        column.addWidget(self.bar)
        row.addLayout(column, 1)
        row.addWidget(_close_button(self, lambda: on_close(self)), 0,
                      Qt.AlignmentFlag.AlignTop)

    def _on_link_clicked(self, _href: str) -> None:
        on_link = self._on_link
        self._on_close(self)
        if on_link is not None:
            on_link()

    def _restyle(self) -> None:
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
            f"QFrame#fypaToast QProgressBar {{ background: {t['toast_hover']}; "
            "border: none; border-radius: 2px; }"
            "QFrame#fypaToast QProgressBar::chunk { "
            f"background: {t['toast_stripe']}; border-radius: 2px; }}"
        ))

    def _resize(self) -> None:
        """Fit the card to its text: the text's column is a layout of its
        own, whose cached size a change of the text's width does not clear,
        so a short message after a long one would keep the long one's width."""
        self._column.invalidate()
        self.adjustSize()

    def set_progress(self, text: str, value: int | None, maximum: int | None) -> None:
        """Show ``text`` over a bar ``value`` of ``maximum`` full, or a busy
        bar when either is None. No timeout: the card stays until it is
        ended or closed. A card being swiped is left where it is."""
        if not self.bar.isVisibleTo(self):  # becoming a progress card: not each update
            self._restyle()
            self._on_link = None
            self.label.setTextFormat(Qt.TextFormat.PlainText)
            self.label.setFixedWidth(_PROGRESS_WIDTH_PX)
        self.label.setText(text)
        if value is None or maximum is None or maximum <= 0:
            self.bar.setRange(0, 0)
        else:
            self.bar.setRange(0, int(maximum))
            self.bar.setValue(max(0, min(int(value), int(maximum))))
        self.bar.show()
        self.timer.stop()
        self._resize()

    def set_message(self, text: str, timeout_ms: int, *,
                    link: str = "", on_link=None) -> None:
        """``link``: a part of ``text`` to show as an underlined link;
        clicking it closes the card and calls ``on_link``."""
        self.reset_swipe()
        t = _T()
        self._restyle()
        self.bar.hide()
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
        self.label.setFixedWidth(text_width(self.label.fontMetrics(), text))
        self._resize()
        if timeout_ms and timeout_ms > 0:
            self.timer.start(int(timeout_ms))
        else:
            self.timer.stop()


class _BulbIcon(QWidget):
    """A small light bulb, in line strokes, for a tip card's strip."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setFixedSize(14, 14)
        self.colour = QColor("#f6c453")

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt override)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(self.colour, 1.4)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        bulb = QRectF(2.8, 1.4, 8.4, 8.4)
        path = QPainterPath()
        path.arcMoveTo(bulb, -55)
        path.arcTo(bulb, -55, 290)
        p.drawPath(path)
        p.drawLine(QPointF(4.6, 9.0), QPointF(5.2, 11.0))
        p.drawLine(QPointF(9.4, 9.0), QPointF(8.8, 11.0))
        p.drawLine(QPointF(5.2, 11.0), QPointF(8.8, 11.0))
        p.drawLine(QPointF(5.7, 13.0), QPointF(8.3, 13.0))
        p.end()


class _TipCard(_SwipeCard):
    """A help tip: a TIP strip with an x, the tip's text, and "Don't show
    again", "Hide all tips" and "Got it". "Don't show again" turns the card
    into "Tip hidden. Undo" until its own timeout.

    It is as wide as a status card with the same text (:func:`card_width`),
    or as its buttons need if that is wider. Its timeout waits while the
    mouse is over it."""

    pause_on_hover = True

    def __init__(self, window, on_close, key: str) -> None:
        super().__init__(window, on_close)
        self.setObjectName("fytaTip")
        self.key = key
        self.hidden = False             # showing "Tip hidden. Undo"
        self.on_hide = None             # "Don't show again"
        self.on_undo = None             # "Undo"
        self.on_hide_all = None         # "Hide all tips": returns True when done
        self.relayout = None            # the bar re-stacks its cards
        self._timeout_ms = TIP_TIMEOUT_MS
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.head = QWidget(self)
        self.head.setObjectName("fytaTipHead")
        self.head.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        hrow = QHBoxLayout(self.head)
        hrow.setContentsMargins(_MARGIN_L, 2, _MARGIN_R - 1, 2)
        hrow.setSpacing(6)
        self.bulb = _BulbIcon(self.head)
        hrow.addWidget(self.bulb)
        title = QLabel("TIP", self.head)
        title.setObjectName("tipTitle")
        f = QFont(title.font())
        f.setBold(True)
        f.setPointSizeF(max(6.0, f.pointSizeF() * 0.85))
        f.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 110)
        title.setFont(f)
        hrow.addWidget(title)
        hrow.addStretch(1)
        hrow.addWidget(_close_button(self.head, lambda: self._on_close(self)))
        outer.addWidget(self.head)

        self.tip_part = QWidget(self)
        tcol = QVBoxLayout(self.tip_part)
        tcol.setContentsMargins(_MARGIN_L, 8, _MARGIN_L, 0)
        tcol.setSpacing(6)
        self.body = QLabel(self.tip_part)
        self.body.setObjectName("tipBody")
        self.body.setTextFormat(Qt.TextFormat.PlainText)
        self.body.setWordWrap(True)
        tcol.addWidget(self.body)
        self.actions = QWidget(self.tip_part)
        arow = QHBoxLayout(self.actions)
        arow.setContentsMargins(0, 0, 0, _MARGIN_V)
        arow.setSpacing(6)
        arow.addStretch(1)
        self.hide_btn = self._button("Don't show again", self._on_hide_clicked,
                                     "Hide this tip from now on (Settings > Help "
                                     "tips shows it again)")
        self.hide_all_btn = self._button("Hide all tips", self._on_hide_all_clicked,
                                         "Turn off every help tip")
        self.got_btn = self._button("Got it", lambda: self._on_close(self))
        self.got_btn.setObjectName("tipGotIt")
        for b in (self.hide_btn, self.hide_all_btn, self.got_btn):
            arow.addWidget(b)
        tcol.addWidget(self.actions)
        outer.addWidget(self.tip_part)

        self.undo_part = QWidget(self)
        urow = QHBoxLayout(self.undo_part)
        urow.setContentsMargins(_MARGIN_L, _MARGIN_V - 2, _MARGIN_R - 1, _MARGIN_V - 2)
        urow.setSpacing(_SPACING_PX)
        self.undo_label = QLabel(TIP_HIDDEN_TEXT, self.undo_part)
        urow.addWidget(self.undo_label, 1)
        self.undo_btn = self._button("Undo", self._on_undo_clicked, "Show this tip again")
        self.undo_btn.setObjectName("tipUndo")
        urow.addWidget(self.undo_btn)
        urow.addWidget(_close_button(self.undo_part, lambda: self._on_close(self)))
        outer.addWidget(self.undo_part)
        self.undo_part.hide()

        themed_style(self, lambda t: (
            f"QFrame#fytaTip {{ background: {t['toast_bg']}; "
            f"border: 1px solid {t['toast_border']}; border-radius: 6px; }}"
            f"QWidget#fytaTipHead {{ background: {t['tip_head']}; border: none; "
            "border-top-left-radius: 5px; border-top-right-radius: 5px; }"
            f"QFrame#fytaTip QLabel {{ color: {t['toast_fg']}; "
            "background: transparent; border: none; }"
            f"QFrame#fytaTip QLabel#tipTitle {{ color: {t['tip_accent']}; }}"
            "QFrame#fytaTip QToolButton { background: transparent; "
            f"border: none; border-radius: 4px; color: {t['toast_close']}; }}"
            "QFrame#fytaTip QToolButton:hover { "
            f"background: {t['toast_hover']}; color: {t['toast_fg']}; }}"
            f"QFrame#fytaTip QPushButton {{ background: transparent; color: {t['tip_btn_fg']}; "
            f"border: 1px solid {t['tip_btn_border']}; border-radius: 4px; "
            "padding: 2px 9px; min-width: 0; }"
            f"QFrame#fytaTip QPushButton:hover {{ background: {t['toast_hover']}; }}"
            f"QFrame#fytaTip QPushButton#tipGotIt {{ background: {t['tip_accent']}; "
            f"color: {t['tip_accent_fg']}; border-color: {t['tip_accent']}; "
            "font-weight: 600; }"
            f"QFrame#fytaTip QPushButton#tipGotIt:hover {{ border-color: {t['toast_fg']}; }}"
            f"QFrame#fytaTip QPushButton#tipUndo {{ border: none; color: {t['tip_accent']}; "
            "font-weight: 600; text-decoration: underline; padding: 2px 4px; }"
        ))
        self.bulb.colour = QColor(_T()["tip_accent"])

    def _button(self, text: str, on_click, tip: str = "") -> QPushButton:
        b = QPushButton(text, self)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        if tip:
            b.setToolTip(plain(tip))
        b.clicked.connect(on_click)
        return b

    # --- the two faces ----------------------------------------------------------------

    def set_tip(self, text: str, timeout_ms: int = TIP_TIMEOUT_MS) -> None:
        self.reset_swipe()
        self._timeout_ms = int(timeout_ms)
        self.body.setText(text)
        self._show_tip()

    def _show_tip(self) -> None:
        self.ensurePolished()           # the buttons' size is the stylesheet's
        self.hidden = False
        self.undo_part.hide()
        self.head.show()
        self.tip_part.show()
        w = max(card_width(self.body.fontMetrics(), self.body.text()),
                self.actions.sizeHint().width() + 2 * _MARGIN_L + 2)
        self.body.setFixedWidth(w - 2 * _MARGIN_L - 2)
        self._fit(w)
        if self._timeout_ms > 0:
            self._start_timer(self._timeout_ms)
        else:
            self.timer.stop()

    def _show_hidden(self) -> None:
        self.hidden = True
        self.head.hide()
        self.tip_part.hide()
        self.undo_part.show()
        w = max(card_width(self.undo_label.fontMetrics(), f"{TIP_HIDDEN_TEXT} Undo"),
                self.undo_part.sizeHint().width() + 2)
        self._fit(w)
        self._start_timer(UNDO_TIMEOUT_MS)

    def _fit(self, width: int) -> None:
        self.setFixedWidth(width)
        lay = self.layout()
        lay.invalidate()
        lay.activate()
        self.setFixedHeight(lay.totalHeightForWidth(width) if lay.hasHeightForWidth()
                            else lay.totalSizeHint().height())
        if self.relayout is not None:
            self.relayout()

    # --- buttons ----------------------------------------------------------------------

    def _on_hide_clicked(self) -> None:
        self._show_hidden()
        if self.on_hide is not None:
            self.on_hide()

    def _on_undo_clicked(self) -> None:
        self._show_tip()
        if self.on_undo is not None:
            self.on_undo()

    def _on_hide_all_clicked(self) -> None:
        if self.on_hide_all is not None:
            self.on_hide_all()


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
        self._progress: dict[str, _Toast] = {}  # progress cards, by key
        self._dismissed: set[str] = set()       # progress cards closed by x or swipe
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

    # --- progress cards -----------------------------------------------------

    def progress(self, key: str, text: str, value: int | None = None,
                 maximum: int | None = None, *, delay_ms: int = 0) -> None:
        """Show or update the progress card for ``key``: ``text`` over a bar
        ``value`` of ``maximum`` full (a busy bar without them). A new card
        appears only after ``delay_ms``, so a job that ends sooner shows
        nothing. A card closed with its x (or swiped off) stays closed until
        :meth:`end_progress` is called for its key."""
        if key in self._dismissed:
            return
        toast = self._progress.get(key)
        if toast is None:
            toast = _Toast(self._window, self._close)
            toast.key = key
            self._progress[key] = toast
            self._extra.append(toast)
            toast.set_progress(text, value, maximum)
            if delay_ms > 0:
                QTimer.singleShot(int(delay_ms), toast, lambda: self._reveal(toast))
                return
            toast.show()
        else:
            toast.set_progress(text, value, maximum)
        if toast.isVisible():
            self._place()

    def end_progress(self, key: str, text: str = "", timeout_ms: int = 6000, *,
                     always: bool = False) -> None:
        """End the progress card for ``key``: show ``text`` on it for
        ``timeout_ms`` instead, or close it when ``text`` is empty. When the
        card never appeared (it was still within its delay) the text is
        shown only if ``always``; when it was closed by the user, never."""
        dismissed = key in self._dismissed
        self._dismissed.discard(key)
        toast = self._progress.pop(key, None)
        if toast is not None and not toast.isVisible():
            self._extra.remove(toast)
            toast.deleteLater()
            toast = None
            shown = False
        else:
            shown = toast is not None
        if not text or dismissed or not (shown or always):
            if toast is not None:
                self._close(toast)
            return
        if toast is None:
            self.notify(text, timeout_ms)
            return
        toast.key = None
        toast.set_message(text, timeout_ms)
        self._place()

    def progress_text(self, key: str) -> str:
        """The text on the progress card for ``key``, "" without one."""
        toast = self._progress.get(key)
        return toast.label.text() if toast is not None else ""

    def _reveal(self, toast: _Toast) -> None:
        if toast.key is not None and self._progress.get(toast.key) is toast:
            toast.show()
            self._place()

    # --- help tips ----------------------------------------------------------

    def tip(self, key: str, text: str, timeout_ms: int = TIP_TIMEOUT_MS, *,
            on_hide=None, on_undo=None, on_hide_all=None) -> _TipCard:
        """Show the help tip *key* on a card of its own, at the top of the
        stack; a tip already showing under that key is moved there and
        shown afresh. ``on_hide``: "Don't show again" (the card then offers
        Undo, which calls ``on_undo``). ``on_hide_all``: "Hide all tips";
        it returns True when tips were turned off, and every tip card
        closes."""
        card = next((c for c in self._extra
                     if isinstance(c, _TipCard) and c.key == key), None)
        if card is None:
            card = _TipCard(self._window, self._close, key)
        else:
            self._extra.remove(card)
        self._extra.append(card)
        card.on_hide = on_hide
        card.on_undo = on_undo

        def hide_all() -> None:
            if on_hide_all is None or on_hide_all():
                self.close_tips()
        card.on_hide_all = hide_all
        card.relayout = self._place
        card.set_tip(text, timeout_ms)
        card.show()
        self._place()
        return card

    def tips(self) -> list[_TipCard]:
        """The tip cards showing, oldest first."""
        return [c for c in self._extra if isinstance(c, _TipCard) and c.isVisible()]

    def close_tips(self) -> None:
        for card in self.tips():
            self._close(card)

    # --- internals ----------------------------------------------------------

    def _close(self, toast: _Toast) -> None:
        toast.timer.stop()
        toast.hide()
        toast.reset_swipe()
        key = toast.key if isinstance(toast, _Toast) else None
        if key is not None and self._progress.get(key) is toast:
            # Closed by the user: the job goes on, its card stays away.
            del self._progress[key]
            self._dismissed.add(key)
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
        # A closed window's attributes can be garbage collected before Qt
        # has finished sending it events, so ``_window`` may be gone.
        if obj is getattr(self, "_window", None) and event.type() in (
                QEvent.Type.Resize, QEvent.Type.LayoutRequest):
            self._place()
        return False


__all__ = ["ToastBar"]
