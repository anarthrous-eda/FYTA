# The two indicator positions and return to base follow FYPA's fypa/viewer/
# whatif_chip.py and whatif_panel.py (github.com/anarthrous-eda/FYPA, b06a78f).
# FYTA labels the Board and the Setup target. AGPL-3.0-or-later, see NOTICE.
"""Identify the Board result in the title bar and just below the canvas controls."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QToolButton, QWidget


class ScenarioIndicator(QFrame):
    """Setup has an editing target. The canvas always refers to the displayed result."""

    def __init__(self, canvas: QWidget) -> None:
        super().__init__()
        self.setObjectName("scenarioIndicator")
        self.setFixedHeight(24)
        row = QHBoxLayout(self)
        row.setContentsMargins(1, 1, 1, 1)
        row.setSpacing(0)
        self.open_button = QToolButton()
        self.base_button = QToolButton()
        self.base_button.setText("×")
        self.base_button.setAccessibleName("Show base design on Board")
        self.base_button.setToolTip("Show base design on Board")
        self.base_button.setFixedWidth(23)
        for button in (self.open_button, self.base_button):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFixedHeight(22)
            row.addWidget(button)
        self.banner = QLabel(canvas)
        self.banner.setTextFormat(Qt.TextFormat.PlainText)
        self.banner.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._state = None
        self.set_result(False, None, False)

    def set_result(self, available: bool, name: str | None, change: bool,
                   scope: str = "Board") -> None:
        """No extra labels until there's a choice of results."""
        state = (available, name, change, scope)
        if state == self._state:
            return
        self._state = state
        self.setVisible(available)
        self.banner.setVisible(available and scope == "Board")
        if not available:
            return

        # The title bar is always copper and the canvas always dark, in both themes.
        active = name is not None
        ink, bg = ("#ffbd80", "#362317") if active else ("#d8e2ed", "#283444")
        self.setStyleSheet(f"""
            QFrame#scenarioIndicator {{ background:{bg}; border:1px solid {ink};
                                        border-radius:4px; }}
            QToolButton {{ color:{ink}; background:transparent; padding:0 6px;
                           border:0; font-weight:600; }}
            QToolButton:hover, QToolButton:focus {{ background:rgba(255,255,255,36); color:white; }}
        """)
        self.banner.setStyleSheet(
            f"QLabel {{ color:{bg}; background:{ink}; font-weight:600;"
            " padding:3px 10px; border-radius:4px; }")
        self.base_button.setVisible(active)
        self._name = (" ".join(name.split()) or "Unnamed scenario") if active else "Base design"
        self._prefix = ("ΔT  ·  " if change else "Scenario  ·  ") if active else ""
        self._suffix = " − base design" if active and change else ""
        back = "Show base design on Board" if scope == "Board" else "Edit base design"
        self.base_button.setAccessibleName(back)
        self.base_button.setToolTip(back)
        title = f"{scope}  ·  " + ("Scenario " if self._suffix else "") + self._prefix
        full = title + self._name + self._suffix
        short = self.open_button.fontMetrics().elidedText(
            self._name, Qt.TextElideMode.ElideRight, 162)
        text = title + short + self._suffix
        self.open_button.setText(text.replace("&", "&&"))
        self.open_button.setAccessibleName(f"{full}. Open Scenarios")
        self.open_button.setToolTip(
            f"{full}\nTemperatures shows the base design. Click to open Scenarios.")
        self.banner.setAccessibleName(full)

    def place_banner(self, left: int, right: int, centre: int, top: int) -> None:
        """Keep the comparison order legible even with a long scenario name."""
        if not self._state or not self._state[0] or self._state[3] != "Board":
            return
        lab = self.banner
        fm = lab.fontMetrics()
        space = right - left - 22 - fm.horizontalAdvance(self._prefix + self._suffix)
        lab.setVisible(space > 12)
        if space <= 12:
            return
        name = fm.elidedText(self._name, Qt.TextElideMode.ElideRight, space)
        lab.setText(self._prefix + name + self._suffix)
        lab.adjustSize()
        lab.move(max(left, min(centre - lab.width() // 2, right - lab.width())), top)
        lab.raise_()
