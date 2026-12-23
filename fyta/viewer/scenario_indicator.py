# The two indicator positions and return to base follow FYPA's fypa/viewer/
# whatif_chip.py and whatif_panel.py (github.com/anarthrous-eda/FYPA, b06a78f).
# FYTA adds a design menu and comparison labels. AGPL-3.0-or-later, see NOTICE.
# Swap and paired captions adapt FYPA's whatif_chip.py on FYPA-scenarios-update
# (working tree based on 71e8517) for FYTA's temperature and other fields.
"""Keep the active scenario visible across tabs and name the comparison on Board."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMenu, QToolButton, QWidget

from fyta.viewer.bench_style import icon
from fyta.viewer.bench_widgets import ChevronButton
from fyta.viewer.plain_text import plain


class ScenarioIndicator(QFrame):
    """The title follows the selection. The canvas also names the displayed quantity."""

    def __init__(self, canvas: QWidget) -> None:
        super().__init__()
        self.setObjectName("scenarioIndicator")
        self.setFixedHeight(24)
        row = QHBoxLayout(self)
        row.setContentsMargins(1, 1, 1, 1)
        row.setSpacing(0)
        self.open_button = ChevronButton()
        self.open_button.setObjectName("scenarioSwitch")
        self.menu = QMenu(self.open_button)
        self.menu.setToolTipsVisible(True)
        self.open_button.setMenu(self.menu)
        self.base_button = QToolButton()
        self.base_button.setText("×")
        self.base_button.setAccessibleName("Switch to base design")
        self.base_button.setToolTip("Switch to base design")
        self.base_button.setFixedWidth(23)
        for button in (self.open_button, self.base_button):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFixedHeight(22)
            row.addWidget(button)
        self.banner = QLabel(canvas)
        self.banner.setTextFormat(Qt.TextFormat.PlainText)
        self.swap_button = QToolButton(self.banner)
        self.swap_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.swap_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.swap_button.setText("Swap")
        self.swap_button.setIconSize(QSize(16, 16))
        self.swap_button.setAccessibleName("Swap the active scenario and comparison reference")
        self.swap_button.hide()
        self._state = None
        self.set_result(False, None, on_board=False)

    def fill_menu(self, scenarios, selected, results, running) -> None:
        """Build the list on opening so a rename or a finished solve is reflected."""
        menu = self.menu
        menu.clear()
        for s in (None, *scenarios):
            name = (" ".join(s.name.split()) or "Unnamed scenario") if s else "Base design"
            suffix = ""
            if s and s.id == running:
                suffix = "  ·  Running…"
            elif s and s.id not in results:
                suffix = "  ·  Not run"
            short = menu.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, 360)
            action = menu.addAction(short.replace("&", "&&") + suffix)
            action.setData(s.id if s else None)
            action.setCheckable(True)
            action.setChecked(s is selected)
            action.setToolTip(plain(name + suffix))

    def set_result(self, available: bool, name: str | None, *, on_board: bool,
                   change: bool = False, swipe: bool = False, pending: str = "",
                   reference: str | None = None, temperature: bool = True) -> None:
        state = (available, name, on_board, change, swipe, pending, reference, temperature)
        if state == self._state:
            return
        self._state = state
        self.setVisible(available)
        self.banner.setVisible(available and on_board)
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
            QToolButton#scenarioSwitch {{ padding-right:20px; }}
            QToolButton::menu-indicator {{ image:none; width:0px; }}
            QToolButton:hover, QToolButton:focus {{ background:rgba(255,255,255,36); color:white; }}
        """)
        self.banner.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, reference is None)
        self.swap_button.setVisible(reference is not None)
        self.swap_button.setIcon(icon("swap", bg))
        self.swap_button.setToolTip("Reverse the difference" if change else "Swap left and right")
        self.swap_button.setStyleSheet(
            f"QToolButton {{ background:transparent; color:{bg}; font-weight:600;"
            " border:0; border-left:1px solid rgba(54,35,23,90); padding:0 6px; }"
            "QToolButton:hover, QToolButton:focus { background:rgba(54,35,23,40); }")
        self._swap_width = self.swap_button.sizeHint().width() if reference else 0
        self.banner.setStyleSheet(
            f"QLabel {{ color:{bg}; background:{ink}; font-weight:600;"
            f" padding:3px {10 + self._swap_width}px 3px 10px; border-radius:4px; }}")
        self.base_button.setVisible(active)
        self._name = (" ".join(name.split()) or "Unnamed scenario") if active else "Base design"
        title = "Scenario  ·  " if active else ""
        self._prefix = title
        self._suffix = ""
        if active and change:
            self._prefix = "ΔT  ·  " if temperature else "Δ  ·  "
            self._suffix = " − base design"
        elif active and swipe:
            self._prefix = "Base design   ⇄   "
        elif pending:
            self._suffix = "  ·  " + pending
        full = title + self._name
        short = self.open_button.fontMetrics().elidedText(
            self._name, Qt.TextElideMode.ElideRight, 162)
        self.open_button.setText((title + short).replace("&", "&&"))
        self.open_button.setAccessibleName(f"{full}. Switch design or scenario")
        self.open_button.setToolTip(plain(f"{full}\nSwitch between the base design and scenarios"))
        if reference:
            self._sides = (self._name, reference) if change else (reference, self._name)
            self._prefix, self._separator = ("Δ = ", " − ") if change else ("", "   |   ")
            self._suffix = ""
            caption = self._prefix + self._separator.join(self._sides) + self._suffix
        else:
            caption = self._prefix + self._name + self._suffix
        self.banner.setAccessibleName(caption)
        self.banner.setToolTip(plain(caption if reference else ""))
        self.banner.setText(plain(caption))

    def place_banner(self, left: int, right: int, centre: int, top: int) -> None:
        """Keep the comparison order legible even with a long scenario name."""
        if not self._state:
            return
        available, _, on_board, change, swipe, pending, reference, temperature = self._state
        if not available or not on_board:
            return
        lab = self.banner
        fm = lab.fontMetrics()
        room = right - left - 22 - self._swap_width
        prefix, suffix = self._prefix, self._suffix
        if reference:
            # Give both names room, sharing spare space from the shorter one.
            first, second = self._sides
            separator = self._separator
            if fm.horizontalAdvance(prefix + separator.join(self._sides)) > room:
                # Spend padding on names first when the side panels are open.
                if change:
                    prefix = "Δ "
                else:
                    separator = " | "
            space = room - fm.horizontalAdvance(prefix + separator)
            lab.setVisible(space >= 28)
            if space < 28:
                return
            width = max(space // 2, space - fm.horizontalAdvance(second))
            first = fm.elidedText(first, Qt.TextElideMode.ElideMiddle, width)
            second = fm.elidedText(second, Qt.TextElideMode.ElideMiddle, space - fm.horizontalAdvance(first))
            lab.setText(plain(prefix + first + separator + second))
            lab.adjustSize()
            self.swap_button.setGeometry(lab.width() - self._swap_width, 0, self._swap_width, lab.height())
            lab.move(max(left, min(centre - lab.width() // 2, right - lab.width())), top)
            lab.raise_()
            return
        # Keep the name readable before spending space on the prompt. The
        # full action and shortcut are also available on the Run button.
        target = min(120, fm.horizontalAdvance(self._name))
        if room < target + fm.horizontalAdvance(prefix + suffix):
            if pending:
                prefix = ""
                if room < target + fm.horizontalAdvance(suffix):
                    suffix = suffix.removesuffix(" (F5)")
            elif swipe:
                prefix = "Base ⇄ "
            elif change:
                prefix, suffix = ("ΔT · " if temperature else "Δ · "), " − base"
            else:
                prefix = ""
        space = room - fm.horizontalAdvance(prefix + suffix)
        lab.setVisible(space > 12)
        if space <= 12:
            return
        name = fm.elidedText(self._name, Qt.TextElideMode.ElideRight, space)
        lab.setText(plain(prefix + name + suffix))
        lab.adjustSize()
        lab.move(max(left, min(centre - lab.width() // 2, right - lab.width())), top)
        lab.raise_()
