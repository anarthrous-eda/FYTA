"""A VS Code-style title bar: the menu bar shares one row with the window buttons.

Spike on PySide6-Frameless-Window (``qframelesswindow``, LGPLv3). The library
removes the Windows frame and keeps its behaviour (edge resizing, the shadow,
dragging to snap, a maximised window fitting the screen); this module adds
FYTA's row: app icon, menu bar, centred title, minimise / maximise / close.
"""
from __future__ import annotations

import sys

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QColor, QIcon
from PySide6.QtWidgets import QLabel, QMenuBar, QSizePolicy
from qframelesswindow import FramelessMainWindow, TitleBar
from qframelesswindow.utils import startSystemMove, toggleMaxState


_HEIGHT = 32
#: The app icon's tile colour (assets/icon.svg), the title bar's in both themes.
BRAND = "#C8553D"


class _DragMenuBar(QMenuBar):
    """The menu bar's empty space acts as title bar: drag moves the window,
    double-click maximises / restores it."""

    def __init__(self, parent) -> None:
        super().__init__(parent)
        self._drag = False

    def _on_empty(self, e) -> bool:
        return (e.button() == Qt.MouseButton.LeftButton
                and self.actionAt(e.position().toPoint()) is None)

    def mousePressEvent(self, e) -> None:  # noqa: N802 (Qt override)
        self._drag = self._on_empty(e)
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e) -> None:  # noqa: N802 (Qt override)
        # Started on move, not press, so a double-click still arrives.
        if self._drag and e.buttons() & Qt.MouseButton.LeftButton:
            self._drag = False
            startSystemMove(self.window(), e.globalPosition().toPoint())
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802 (Qt override)
        self._drag = False
        super().mouseReleaseEvent(e)

    def mouseDoubleClickEvent(self, e) -> None:  # noqa: N802 (Qt override)
        if self._on_empty(e):
            toggleMaxState(self.window())
            return
        super().mouseDoubleClickEvent(e)


class FytaTitleBar(TitleBar):
    """Icon, menu bar, centred title and the window buttons, in the theme's colours."""

    def __init__(self, parent) -> None:
        super().__init__(parent)
        self.setObjectName("fytaTitleBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedHeight(_HEIGHT)

        self.icon_label = QLabel(self)
        self.icon_label.setFixedSize(16, 16)
        self.menu_bar = _DragMenuBar(self)
        self.menu_bar.setSizePolicy(QSizePolicy.Policy.Expanding,
                                    QSizePolicy.Policy.Preferred)
        # The title floats centred over the row and lets clicks through to it.
        self.title_label = QLabel(self)
        self.title_label.setObjectName("fytaTitleText")
        self.title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        # TitleBar's layout is [stretch, min, max, close]: the menu bar takes the stretch.
        lay = self.hBoxLayout
        lay.takeAt(0)
        lay.insertSpacing(0, 10)
        lay.insertWidget(1, self.icon_label, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.insertSpacing(2, 4)
        lay.insertWidget(3, self.menu_bar, 1, Qt.AlignmentFlag.AlignVCenter)

        window = self.window()
        window.windowTitleChanged.connect(self._set_title)
        window.windowIconChanged.connect(self._set_icon)
        self._set_title(window.windowTitle())
        self._set_icon(window.windowIcon())
        self._sheet = ""
        self.restyle()

    def _set_title(self, title: str) -> None:
        self.title_label.setText(title)
        self.title_label.adjustSize()
        self._place_title()

    def _set_icon(self, icon: QIcon) -> None:
        self.icon_label.setPixmap(QIcon(icon).pixmap(16, 16))

    def _place_title(self) -> None:
        """Centred on the window; hidden when it would run into the menus."""
        lab = self.title_label
        lab.move((self.width() - lab.width()) // 2, (self.height() - lab.height()) // 2)
        mb = self.menu_bar
        menus_right = max((mb.actionGeometry(a).right() for a in mb.actions()), default=0)
        lab.setVisible(lab.x() > mb.x() + menus_right + 16
                       and lab.x() + lab.width() < self.minBtn.x() - 16)

    def resizeEvent(self, e) -> None:  # noqa: N802 (Qt override)
        super().resizeEvent(e)
        self._place_title()

    def showEvent(self, e) -> None:  # noqa: N802 (Qt override)
        super().showEvent(e)
        self._place_title()     # the menus have their sizes now

    def restyle(self) -> None:
        """The app icon's tile colour in both themes, white on it. Only the
        menu bar row: the menus that drop from it keep the theme's look."""
        sheet = (f"#fytaTitleBar {{ background-color: {BRAND}; }}"
                 "#fytaTitleText { background: transparent; color: #ffffff; }")
        if sheet == self._sheet:
            return
        self._sheet = sheet
        self.setStyleSheet(sheet)
        self.menu_bar.setStyleSheet(
            "QMenuBar { background: transparent; color: #ffffff; }"
            "QMenuBar::item { background: transparent; padding: 4px 10px; }"
            "QMenuBar::item:selected, QMenuBar::item:pressed {"
            " background-color: rgba(0, 0, 0, 0.18); }")
        fg = QColor("#ffffff")
        hover, pressed = QColor(fg), QColor(fg)
        hover.setAlpha(40)
        pressed.setAlpha(70)
        for btn in (self.minBtn, self.maxBtn):
            btn.setNormalColor(fg)
            btn.setHoverColor(fg)
            btn.setPressedColor(fg)
            btn.setHoverBackgroundColor(hover)
            btn.setPressedBackgroundColor(pressed)
        self.closeBtn.setNormalColor(fg)        # hover stays white on Windows red


class TitledWindow(FramelessMainWindow):
    """A QMainWindow without the Windows frame, with :class:`FytaTitleBar` on top.

    ``menuBar()`` returns the bar's menu bar: QMainWindow's own would make a
    second one and put it in the title bar's place."""

    def __init__(self) -> None:
        super().__init__()
        self._title_bar = FytaTitleBar(self)
        self.setTitleBar(self._title_bar)
        self.setMenuWidget(self._title_bar)

    def menuBar(self) -> QMenuBar:  # noqa: N802 (Qt override)
        return self._title_bar.menu_bar

    def event(self, e) -> bool:
        # The first OpenGL view makes Qt rebuild the native window, and the new
        # one has lost the styles the library set: without WS_THICKFRAME /
        # WS_CAPTION Windows will not resize, snap or Win+arrow it. Put them
        # back (and the shadow) on every rebuild. Not updateFrameless(): its
        # setWindowFlags would hide a window that is on screen.
        if e.type() == QEvent.Type.WinIdChange and sys.platform == "win32":
            self._restore_frame()
            QTimer.singleShot(0, self, self._restore_frame)
        return super().event(e)

    def _restore_frame(self) -> None:
        if not self.internalWinId():
            return
        hwnd = self.winId()
        self.windowEffect.addWindowAnimation(hwnd)
        self.windowEffect.addShadowEffect(hwnd)
