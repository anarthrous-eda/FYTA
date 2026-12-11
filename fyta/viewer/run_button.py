"""The window's Run button, pinned at the right-hand end of the tab row.

It goes grey while the results on screen are up to date: nothing has changed
since the last run, so another would give the same answer. A plain click then
does nothing; a Ctrl+click solves again anyway, in case a change went
unnoticed or the last run went wrong in a way the window can't tell.

Grey is drawn as Qt draws a disabled button (text and icon), but the button
stays enabled so the Ctrl+click reaches it.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QPushButton, QStyle, QStyleOptionButton, QStylePainter, QWidget

from fyta.viewer.logo import run_icon


class RunButton(QPushButton):
    """Run; grey (but Ctrl+clickable) while the results are up to date."""

    #: A click that asks for a run. True: a Ctrl+click on up-to-date results.
    runRequested = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(run_icon(), "Run", parent)
        # Half as wide again as the text and icon need, so it stands out in
        # the tab row; the label stays centred.
        self.setFixedWidth(round(self.sizeHint().width() * 1.5))
        self.setEnabled(False)
        self._up_to_date = False
        self.clicked.connect(lambda _checked=False: self.runRequested.emit(self._up_to_date))

    @property
    def up_to_date(self) -> bool:
        return self._up_to_date

    def set_up_to_date(self, on: bool) -> None:
        """Grey the button (*on*) while the results shown are up to date."""
        on = bool(on)
        if on != self._up_to_date:
            self._up_to_date = on
            self.update()

    def paintEvent(self, e) -> None:  # noqa: N802 - Qt override
        if not self._up_to_date or self.isDown():
            super().paintEvent(e)       # as it is; a Ctrl+click shows its press
            return
        p = QStylePainter(self)
        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        opt.state &= ~(QStyle.StateFlag.State_Enabled | QStyle.StateFlag.State_MouseOver)
        p.drawControl(QStyle.ControlElement.CE_PushButton, opt)

    def mousePressEvent(self, e) -> None:  # noqa: N802 - Qt override
        # Grey: only a Ctrl+click goes through (no press, no click otherwise).
        if (self._up_to_date and e.button() == Qt.MouseButton.LeftButton
                and not e.modifiers() & Qt.KeyboardModifier.ControlModifier):
            e.accept()
            return
        super().mousePressEvent(e)
