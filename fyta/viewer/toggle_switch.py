"""A slide switch with its words: an on / off setting that reads as one.

The switch and its words sit close together and are one button: a click on
either flips it, and one rounded highlight covers both on hover (and an
outline on keyboard focus), so they never read as two controls. On, the
track is green with the knob to the right and the words bright; off, the
track is dark with the knob to the left and the words muted.

Colours are read when painting, so a theme switch shows at once.
"""
from __future__ import annotations

from PySide6.QtCore import QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QWidget

from fyta.viewer.fypa_copies.theme import _T, current_theme_mode

#: The track while on, and its edge: the same green as a soldermask ply.
_ON = {"dark": ("#2f7a45", "#46a862"), "light": ("#3f9a5f", "#2e7d4a")}


class ToggleSwitch(QAbstractButton):
    """A checkable slide switch followed by its words (the button's text)."""

    TRACK_W, TRACK_H = 34, 18
    #: Between the switch and its words: close, so they pair.
    GAP = 6
    #: Around both, for the hover highlight.
    PAD = 6

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setText(text)
        self.setAccessibleName(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        fm = self.fontMetrics()
        return QSize(self.PAD + self.TRACK_W + self.GAP + fm.horizontalAdvance(self.text())
                     + self.PAD, max(self.TRACK_H, fm.height()) + 8)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return self.sizeHint()

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().leaveEvent(event)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt override
        t = _T()
        on, live = self.isChecked(), self.isEnabled()
        green, edge = _ON.get(current_theme_mode(), _ON["dark"])
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        whole = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if live and self.underMouse():
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t["bg_hover"]))
            p.drawRoundedRect(whole, 5, 5)
        if self.hasFocus():
            p.setPen(QPen(QColor(t["accent"]), 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(whole, 5, 5)
        h = self.height()
        track = QRectF(self.PAD, (h - self.TRACK_H) / 2, self.TRACK_W, self.TRACK_H)
        r = self.TRACK_H / 2
        p.setPen(QPen(QColor(edge if on else t["border"]), 1))
        p.setBrush(QColor(green if on else t["bg_input"]))
        if not live:
            p.setOpacity(0.5)
        p.drawRoundedRect(track, r, r)
        knob = self.TRACK_H - 4
        kx = track.right() - 2 - knob if on else track.left() + 2
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#ffffff" if on else t["fg_dim"]))
        p.drawEllipse(QRectF(kx, track.top() + 2, knob, knob))
        x = int(track.right()) + self.GAP
        p.setPen(QColor(t["fg"] if on else t["fg_muted"]))
        p.drawText(QRect(x, 0, self.width() - x, h), Qt.AlignmentFlag.AlignVCenter, self.text())
        p.end()
