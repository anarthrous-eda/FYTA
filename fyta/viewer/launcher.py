# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/launcher.py at commit
# 4999f4b, with names changed for FYTA, What-if removed, shared appearance controls and
# a Help menu with the website, updates and About only. AGPL-3.0-or-later; see NOTICE.
"""The launcher window, shown when FYTA starts with no design.

Laid out like FYPA's (:mod:`fypa.viewer.launcher`): a Home tab with the
collapsible Recent side panel down its left edge
(:mod:`fyta.viewer.recent_panel`) beside the logo and the links to open a
design, and a Settings tab (theme). The open-tab bar is the neutral APP
colour, as on FYPA's launcher; blue marks the setup tabs in the main
window. Picking a design opens the main window
(:class:`fyta.viewer.window.FytaWindow`) and closes the launcher.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from fyta import startup
from fyta.viewer.title_bar import TitledWindow
from fyta.viewer.about import add_website_actions
from fyta.viewer.assets import apply_window_icon, mark_pixmap, wordmark_pixmap
from fyta.viewer.fypa_copies.theme import (
    _T,
    current_theme_mode,
)
from fyta.viewer.live_theme import add_theme_controls, sync_theme_controls
from fyta.viewer.recent_panel import RecentPanel

# As the main window's (fyta.viewer.window.DESIGN_FILTER; not imported, to
# keep the launcher light).
DESIGN_FILTER = ("Designs (*.PrjPcb *.PcbDoc *.kicad_pcb *.kicad_pro *.brd *.fyta *.heta);;"
                 "Altium project or board (*.PrjPcb *.PcbDoc);;"
                 "KiCad board or project (*.kicad_pcb *.kicad_pro);;"
                 "Allegro board (*.brd);;"
                 "FYTA project, Gerber design or sandbox board (*.fyta *.heta)")


def _main_windows(app) -> list:
    startup.finish_loading()
    from fyta.viewer.window import FytaWindow
    return [w for w in app.topLevelWidgets()
            if isinstance(w, (FytaWindow, LauncherWindow)) and w.isVisible()]


#: Launchers shown by File > Close (kept so they aren't collected; each
#: holds the window it opens).
_launchers: list[LauncherWindow] = []


def close_to_launcher(window) -> bool:
    """File > Close: close *window* (a board window, which may ask to save)
    and, when it was the last FYTA window, show the launcher. The
    window's X just closes it, so closing the last one quits, as in FYPA.
    False when the window stays open."""
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        return window.close()
    last = not any(w is not window for w in _main_windows(app))
    # FYPA's Close Project: no window is visible between the close and the
    # launcher showing, which would otherwise quit the app.
    prev_quit = app.quitOnLastWindowClosed()
    app.setQuitOnLastWindowClosed(False)
    try:
        closed = window.close()
        if closed and last:
            lw = LauncherWindow()
            lw.show()
            _launchers.append(lw)
    finally:
        QTimer.singleShot(0, lambda: app.setQuitOnLastWindowClosed(prev_quit))
    return closed


def quit_app() -> bool:
    """File > Exit: close every FYTA window (each may ask to save), then
    quit. False (and nothing quits) when one of them refuses."""
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        return False
    for w in _main_windows(app):
        if not w.close():
            return False
    app.quit()
    return True


class _ClickLabel(QLabel):
    """A label that acts on a left click (a mode card's hero image)."""

    def __init__(self, on_click) -> None:
        super().__init__()
        self._on_click = on_click

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_click()
            return
        super().mousePressEvent(event)


class LauncherWindow(TitledWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("FYTA")
        self.resize(1000, 560)
        self.main_window = None
        self._icon_applied = False
        self.tabs = QTabWidget(self)
        self.tabs.addTab(self._build_home_tab(), "Home")
        self.tabs.addTab(self._build_settings_tab(), "Settings")
        self._style_launcher_tabs()
        self.setCentralWidget(self.tabs)
        self._build_menubar()

    def _style_launcher_tabs(self) -> None:
        """The open-tab bar in the neutral APP-group colour (FYPA's launcher)."""
        self.tabs.setStyleSheet(
            f"QTabBar::tab:selected {{ border-top-color: {_T()['tab_bar_neutral']}; }}")

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._icon_applied:
            self._icon_applied = True
            apply_window_icon(self)

    def _build_menubar(self) -> None:
        m = self.menuBar().addMenu("&File")
        act = QAction("&Open Design…", self)
        act.setShortcut(QKeySequence.StandardKey.Open)
        act.triggered.connect(lambda: self.pick_design(clean=False))
        m.addAction(act)
        act = QAction("Open Design (&Clean)…", self)
        act.setShortcut("Ctrl+Shift+L")
        act.setToolTip("Open as if FYTA had never seen the design: without the extract and "
                       "copper caches, the last run or the setup saved beside it (kept as a "
                       ".bak)")
        act.triggered.connect(lambda: self.pick_design(clean=True))
        m.addAction(act)
        act = QAction("Open &Gerber Design…", self)
        act.setToolTip("Make a design from Gerber and drill files (with X2/X3 attributes and "
                       "a job file when there are)")
        act.triggered.connect(self.import_gerber)
        m.addAction(act)
        act = QAction("New &Sandbox Board…", self)
        act.setToolTip("A board made here, before there is a layout: its size and a standard "
                       "stackup; place parts on it in editor mode")
        act.triggered.connect(self.new_sandbox)
        m.addAction(act)
        from fyta.examples import example_designs
        from fyta.viewer.example_open import open_example
        examples = example_designs()
        if examples:
            ex = m.addMenu("Open &Example")
            for label, path, desc in examples:
                a = QAction(label, self)
                a.setToolTip(desc)
                a.triggered.connect(lambda _c=False, p=path: open_example(self, p))
                ex.addAction(a)
            ex.setToolTipsVisible(True)
        m.setToolTipsVisible(True)
        m.addSeparator()
        act = QAction("E&xit", self)
        act.setShortcut(QKeySequence.StandardKey.Quit)
        act.setToolTip("Quit FYTA")
        act.triggered.connect(quit_app)
        m.addAction(act)

        h = self.menuBar().addMenu("&Help")
        add_website_actions(h, self)
        act = QAction("Check for &updates…", self)
        act.setToolTip("See whether a newer version of FYTA is available")
        act.triggered.connect(self._on_check_updates)
        h.addAction(act)
        act = QAction("&About FYTA", self)
        act.triggered.connect(self._on_about)
        h.addAction(act)

    def _on_check_updates(self) -> None:
        from fyta.viewer.update_ui import update_session
        update_session().check_now(self)

    def _on_about(self) -> None:
        from fyta.viewer.about import show_about
        show_about(self)

    def _build_home_tab(self) -> QWidget:
        t = _T()
        centre = QWidget(self)
        lay = QVBoxLayout(centre)
        lay.setContentsMargins(40, 40, 40, 40)
        lay.addStretch(1)
        mark = mark_pixmap(150)
        if mark is not None:
            lab = QLabel()
            lab.setPixmap(mark)
            lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lay.addWidget(lab)
        word = wordmark_pixmap(50, dark=current_theme_mode() == "dark", text_colour=t["fg"])
        if word is not None:
            lab = QLabel()
            lab.setPixmap(word)
            lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lay.addWidget(lab)
        title = QLabel(f"<h3 style='color:{t['fg']}; text-align:center;'>"
                       "FEM Ψ-parameter Thermal Analyser</h3>")
        title.setTextFormat(Qt.TextFormat.RichText)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(title)
        # Two modes: a board to analyse, and a sandbox board made here before
        # there is a layout (fyta.importers.sandbox).
        cards = QHBoxLayout()
        cards.addStretch(1)
        cards.addWidget(self._mode_card(
            "Design", "modes/mark_board.svg", "modes/hero_board.svg",
            "Analyse an Altium, KiCad or Allegro design: board temperatures, hotspots "
            "and each part's junction margin, in still or moving air.",
            [("Open Design…", "Ctrl+O: an Altium .PrjPcb / .PcbDoc, a KiCad .kicad_pcb / "
              ".kicad_pro or an Allegro .brd", lambda _b: self.pick_design(clean=False)),
             ("Open (Clean)…", "Ctrl+Shift+L: read the design again, without the caches "
              "or the saved setup (kept as a .bak)",
              lambda _b: self.pick_design(clean=True))],
            more=("Try an example board…", "Open one of the small boards that ship with "
                  "FYTA", self._example_menu)))
        cards.addSpacing(18)
        cards.addWidget(self._mode_card(
            "Sandbox", "modes/mark_sandbox.svg", "modes/hero_sandbox.svg",
            "Before there is a layout: a board of your size and stackup with parts placed "
            "by hand, to see how hot they will run.",
            [("New Sandbox Board…", "A board's size and a 2, 4, 6 or 8-layer stackup; then "
              "place parts on it", lambda _b: self.new_sandbox())],
            more=("Try the example sandbox board…", "A 4-layer sandbox board with three parts "
                  "placed and two scenarios", lambda _b: self.open_sandbox_example())))
        cards.addStretch(1)
        lay.addLayout(cards)
        note = QLabel(f"<p style='color:{t['fg_dim']}; font-size:smaller; font-style:italic;"
                      " text-align:center;'>FYTA is a design-aid tool. Treat its results as "
                      "guidance and validate against measurement.</p>")
        note.setTextFormat(Qt.TextFormat.RichText)
        note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(note)
        lay.addStretch(2)
        centre.setStyleSheet(f"background-color: {t['bg']};")

        # FYPA's Home tab: the collapsible Recent panel down the left edge.
        home = QWidget(self)
        row = QHBoxLayout(home)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self._recent_panel = RecentPanel(self, home)
        row.addWidget(self._recent_panel)
        row.addWidget(centre, 1)
        return home

    def _mode_card(self, title: str, mark: str, hero: str, text: str, buttons,
                   more=None) -> QFrame:
        """One mode on the Home tab, as FYPA's mode cards: its mark and name,
        a hero image, one line on what it is for, and its actions. Clicking
        the image does the first action. *more* (label, tip, slot) is a
        quieter action on a row of its own."""
        from fyta.viewer.assets import card_pixmap
        t = _T()
        card = QFrame()
        card.setObjectName("modeCard")
        card.setStyleSheet(
            f"QFrame#modeCard {{ background-color: {t['bg_alt']}; border: 1px solid "
            f"{t['border']}; border-radius: 8px; }}"
            f"QFrame#modeCard:hover {{ border: 2px solid {t['tab_bar_setup']}; }}"
            "QLabel { border: none; background: transparent; }")
        card.setFixedWidth(290)
        v = QVBoxLayout(card)
        v.setContentsMargins(14, 12, 14, 12)
        v.setSpacing(8)
        head = QHBoxLayout()
        pm = card_pixmap(mark)
        if pm is not None:
            ml = QLabel()
            ml.setPixmap(pm)
            head.addWidget(ml)
        name = QLabel(f"<b>{title}</b>")
        name.setStyleSheet(f"QLabel {{ color: {t['fg_strong']}; font-size: 14pt; }}")
        head.addWidget(name, 1)
        v.addLayout(head)
        hp = card_pixmap(hero)
        if hp is not None:
            hl = _ClickLabel(lambda: buttons[0][2](None))
            hl.setPixmap(hp)
            hl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            hl.setCursor(Qt.CursorShape.PointingHandCursor)
            hl.setToolTip(buttons[0][1])
            hl.setObjectName(f"hero{title.replace('-', '')}")
            v.addWidget(hl)
        body = QLabel(text)
        body.setWordWrap(True)
        body.setStyleSheet(f"QLabel {{ color: {t['fg_dim']}; }}")
        v.addWidget(body)
        row = QHBoxLayout()
        for label, tip, slot in buttons:
            b = QPushButton(label)
            b.setToolTip(tip)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _c=False, s=slot, btn=b: s(btn))
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        if more is not None:
            label, tip, slot = more
            b = QPushButton(label)
            b.setObjectName(f"more{title.replace('-', '')}")
            b.setToolTip(tip)
            b.setFlat(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setStyleSheet(f"QPushButton {{ color: {t['accent']}; text-align: left; "
                            "border: none; padding: 2px 0; background: transparent; }"
                            "QPushButton:hover { text-decoration: underline; }")
            b.clicked.connect(lambda _c=False, s=slot, btn=b: s(btn))
            v.addWidget(b)
        return card

    def _example_menu(self, button: QPushButton | None = None) -> None:
        from fyta.examples import example_designs
        examples = example_designs()
        if not examples:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.information(
                self, "Examples", "The example designs (the ExampleDesigns folder) are not "
                "in this copy of FYTA.")
            return
        menu = QMenu(self)
        for label, path, desc in examples:
            a = menu.addAction(label)
            a.setToolTip(desc)
            a.setData(str(path))
        menu.setToolTipsVisible(True)
        pos = button.mapToGlobal(button.rect().bottomLeft()) if button is not None else \
            self.mapToGlobal(self.rect().center())
        chosen = menu.exec(pos)
        if chosen is not None:
            from fyta.viewer.example_open import open_example
            open_example(self, Path(str(chosen.data())))

    def _build_settings_tab(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.theme_combo, self.scheme_combo = add_theme_controls(f)
        from fyta.viewer.update_ui import add_update_controls
        self.update_channel_combo = add_update_controls(f, self)
        return w

    def apply_theme(self) -> None:
        sync_theme_controls(self.theme_combo, self.scheme_combo)
        selected = self.tabs.currentIndex()
        # Rebuild the Home tab: its inline colours and the wordmark follow the theme.
        old = self.tabs.widget(0)
        self.tabs.removeTab(0)
        self.tabs.insertTab(0, self._build_home_tab(), "Home")
        if old is not None:
            old.deleteLater()
        self.tabs.setCurrentIndex(selected)
        self._style_launcher_tabs()

    # --- opening -------------------------------------------------------------------

    def pick_design(self, clean: bool = False) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open Design", "", DESIGN_FILTER)
        if path:
            self.open_design(Path(path), clean=clean)

    def import_gerber(self) -> None:
        """File > Open Gerber Design…: the import window; the saved Gerber
        design opens in the main window."""
        startup.finish_loading()
        from fyta.viewer.gerber_import import import_gerber_dialog
        path = import_gerber_dialog(self)
        if path is not None:
            self.open_design(Path(path))

    def new_sandbox(self) -> None:
        """File > New Sandbox Board… (and the Sandbox card): the board's size
        and stackup, saved where the user says; it opens in the main window."""
        startup.finish_loading()
        from fyta.viewer.sandbox_dialog import new_sandbox_dialog
        path = new_sandbox_dialog(self)
        if path is not None:
            self.open_design(Path(path))

    def open_sandbox_example(self) -> None:
        """The Sandbox card's example (fyta/examples.py), when it is in this
        copy of FYTA."""
        from fyta.examples import example_designs
        for _label, path, _desc in example_designs():
            if path.suffix.lower() == ".fyta" and path.parent.name == "Sandbox_Board":
                from fyta.viewer.example_open import open_example
                open_example(self, path)
                return
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.information(self, "Examples", "The sandbox board example is not in this "
                                "copy of FYTA.")

    def open_design(self, path: Path, clean: bool = False) -> None:
        startup.finish_loading()
        from fyta.viewer.window import FytaWindow
        win = FytaWindow()
        win.show()
        win.open_design(path, clean=clean)
        self.main_window = win
        self.close()
