# The layout, card style and wording pattern follow FYPA
# (github.com/anarthrous-eda/FYPA) fypa/viewer/setup_chooser.py at commit
# 18131a7, with the routes changed for FYTA. AGPL-3.0-or-later; see NOTICE.
"""The "Set up part powers" chooser.

Opens when a design loads with nothing to heat it (no part with a power and
no spread power), and from Help > Set up part powers…. It lays out the four
ways to say what each part dissipates, says when each one fits, and each
card's button takes the user straight into that route:

* **Define in Altium / KiCad** - ``FYTA_*`` parameters (KiCad: symbol
  fields) in the schematic. Opens a short how-to page inside the dialog,
  worded for the design's tool (the user has to leave FYTA for this one).
* **Set on the board** - the board view's Editor mode.
* **Auto setup** - the Auto Setup dialog.
* **Parts table** - the Parts tab.

A Gerber design has no schematic, so the first route is not offered there.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from fyta.importers.design_source import GERBER, KICAD, kind_of_path
from fyta.viewer.fypa_copies.theme import _T

ROUTE_CAD = "cad"
ROUTE_BOARD = "board"
ROUTE_AUTO = "auto"
ROUTE_MANUAL = "manual"
# Not a card: the link under them (File > Import Part Data…).
ROUTE_IMPORT = "import"

# The schematic parameters in full, linked from the how-to page.
_GUIDE_URL = ("https://github.com/anarthrous-eda/FYTA/blob/main/README.md"
              "#setting-up-in-the-schematic-instead")

_STORE_NOTE = ("Saved in the FYTA project beside the design (.fyta) and kept "
               "when the design is reloaded.")
_STORE_NOTE_GERBER = "Saved in the FYTA design file (.fyta)."

# (route, title, badge, body, store note, button label)
_CARDS = (
    (ROUTE_CAD, "Define in Altium",
     "Recommended while the design is still changing",
     "Add <code>FYTA_POWER</code> (and, if you know them, the package and "
     "θ values) to the parts that get warm, then reload the design here.",
     "Lives in the design itself: shared with everyone who opens it and "
     "carried through every re-export.",
     "Show me how…"),
    (ROUTE_BOARD, "Set on the board",
     "Recommended for quick setups and Gerber designs",
     "Turn on <b>Editor mode</b> and click a part to give it a power and a "
     "package, or drag a rectangle to place a part the design doesn't have.",
     _STORE_NOTE,
     "Start editing"),
    (ROUTE_AUTO, "Auto setup",
     "",
     "FYTA reads pin names, nets, part numbers and, optionally, a folder of "
     "data sheets, and proposes each part's supply sinks, regulator losses "
     "and θ values. Nothing is applied until you review it.",
     _STORE_NOTE,
     "Run auto setup…"),
    (ROUTE_MANUAL, "Parts table",
     "",
     "Enter each part's power (one figure, or rail by rail) and package in "
     "the Parts tab, and the small parts as one spread power. Suits working "
     "from a power budget.",
     _STORE_NOTE,
     "Open the table…"),
)

# Why a route is unavailable on a design with no schematic (Gerber import).
_NO_SCHEMATIC_REASON = {
    ROUTE_CAD: "Needs an Altium or KiCad design - this one was made from "
               "Gerber files.",
}


class SetupChooserDialog(QDialog):
    """Four-card chooser. After ``exec()``, :attr:`route` is the picked
    route (one of the ``ROUTE_*`` constants) or ``None`` (Not now / closed),
    and :meth:`dont_show_again` says whether the box was ticked."""

    def __init__(self, parent=None, *, has_schematic: bool = True,
                 on_load: bool = True, tool: str = "Altium") -> None:
        super().__init__(parent)
        # "Altium" or "KiCad": names the schematic route and words its how-to.
        self._tool = tool
        self.setWindowTitle("Set up part powers")
        self.route: str | None = None
        self._has_schematic = bool(has_schematic)
        self._on_load = bool(on_load)
        self._dont_show: QCheckBox | None = None
        self.card_buttons: dict[str, QPushButton] = {}

        t = _T()
        self._stack = QStackedWidget(self)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 14)
        outer.addWidget(self._stack, 1)
        self._stack.addWidget(self._build_choice_page(t))
        self._stack.addWidget(self._build_cad_page(t))
        self.resize(820, self.sizeHint().height())

    # --- pages ---------------------------------------------------------------

    def _build_choice_page(self, t) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        if self._on_load:
            lead = ("No part in this design has a power yet, so nothing heats "
                    "the board.")
        else:
            lead = "FYTA needs to know how much heat each part gives off."
        intro = QLabel(
            f"<h3 style='margin:0 0 4px 0;'>Set up part powers</h3>"
            f"{lead} Choose how to enter them - you can mix methods and "
            f"change them later.")
        intro.setTextFormat(Qt.TextFormat.RichText)
        intro.setWordWrap(True)
        lay.addWidget(intro)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(12)
        for i, card in enumerate(_CARDS):
            grid.addWidget(self._build_card(t, *card), i // 2, i % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)

        # A power budget in a spreadsheet is often the quickest start of all.
        accent = t["accent"]
        imp = QLabel(
            "Have the powers in a spreadsheet already? "
            f"<a href='{ROUTE_IMPORT}' style='color:{accent};'>Import part "
            "data…</a> - Excel, CSV or a pasted block, matched to the parts by "
            "designator.")
        imp.setTextFormat(Qt.TextFormat.RichText)
        imp.setWordWrap(True)
        imp.setStyleSheet(f"color: {t['fg_muted']};")
        imp.linkActivated.connect(self._pick)
        self.import_link = imp
        lay.addWidget(imp)

        foot = QHBoxLayout()
        if self._on_load:
            self._dont_show = QCheckBox("Don't show this again (Settings tab)")
            self._dont_show.setToolTip(
                "Help > Set up part powers… opens this either way.")
            foot.addWidget(self._dont_show)
        foot.addStretch(1)
        not_now = QPushButton("Not now" if self._on_load else "Close")
        not_now.clicked.connect(self.reject)
        foot.addWidget(not_now)
        lay.addLayout(foot)
        return page

    def _build_card(self, t, route, title, badge, body, store,
                    button) -> QFrame:
        reason = None if self._has_schematic else _NO_SCHEMATIC_REASON.get(route)
        if route == ROUTE_CAD and self._has_schematic:
            title = f"Define in {self._tool}"
        # Without a schematic the board is *the* recommendation.
        if not self._has_schematic:
            badge = ("Recommended for this design" if route == ROUTE_BOARD
                     else "")
            if store == _STORE_NOTE:
                store = _STORE_NOTE_GERBER

        frame = QFrame()
        frame.setObjectName("setupCard")
        frame.setStyleSheet(
            f"QFrame#setupCard {{ background-color: {t['bg_alt']};"
            f" border: 1px solid {t['border']}; border-radius: 8px; }}"
            f"QFrame#setupCard QLabel {{ background: transparent; }}")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(6)

        dim = t["fg_dim"]
        head = QLabel(f"<b style='font-size:11pt;'>{title}</b>")
        head.setTextFormat(Qt.TextFormat.RichText)
        if reason:
            head.setStyleSheet(f"color: {dim};")
        lay.addWidget(head)
        if badge:
            tag = QLabel(badge.upper())
            tag.setStyleSheet(
                f"color: {t['ok']}; font-size: 8pt; font-weight: 600;"
                " letter-spacing: 1px;")
            lay.addWidget(tag)

        text = QLabel(body)
        text.setTextFormat(Qt.TextFormat.RichText)
        text.setWordWrap(True)
        text.setStyleSheet(f"color: {dim if reason else t['fg_label']};")
        lay.addWidget(text)

        note = QLabel(reason or store)
        note.setWordWrap(True)
        note.setStyleSheet(
            f"color: {t['warn'] if reason else t['fg_muted']};"
            " font-size: 8.5pt;")
        lay.addWidget(note)
        lay.addStretch(1)

        btn = QPushButton(button)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setEnabled(reason is None)
        btn.clicked.connect(lambda _c=False, r=route: self._pick(r))
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(btn)
        lay.addLayout(row)
        self.card_buttons[route] = btn
        return frame

    def _build_cad_page(self, t) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        code = t["code"]

        def c(s: str) -> str:
            return f"<code style='color:{code};'>{s}</code>"

        def table(rows) -> str:
            cells = "".join(
                f"<tr><td style='padding:1px 14px 1px 0;'>{c(k)}</td>"
                f"<td style='padding:1px 14px 1px 0;'>{c(v)}</td>"
                f"<td style='padding:1px 0;'>{what}</td></tr>"
                for k, v, what in rows)
            return f"<table style='margin:2px 0 8px 18px;'>{cells}</table>"

        if self._tool == "KiCad":
            lead = ("Add these as fields to each symbol in the schematic "
                    "(Symbol Properties, <b>+</b> to add a field - untick "
                    "<i>Show</i> to keep them off the sheet; or on the library "
                    "symbol for parts you reuse).")
            back_in = ("<p style='margin:2px 0;'><b>3. Back in FYTA</b> - in "
                       "KiCad choose <b>Tools &gt; Update PCB from Schematic"
                       "</b> (F8) so the fields reach the board, save the "
                       "board, then choose <b>File &gt; Reload Design</b> "
                       "here.</p>")
        else:
            lead = ("Add these parameters to each part in the schematic (on "
                    "the placed part, or on the library symbol for parts you "
                    "reuse).")
            back_in = ("<p style='margin:2px 0;'><b>3. Back in FYTA</b> - save "
                       "and recompile in Altium, then choose <b>File &gt; "
                       "Reload Design</b>.</p>")
        how = QLabel(
            "<h3 style='margin:0 0 6px 0;'>Define part powers in "
            f"{self._tool}</h3>"
            + lead
            + "<p style='margin:10px 0 2px 0;'><b>1. Each part that gets "
            "warm</b> - an IC, regulator, power resistor or LED:</p>"
            + table([("FYTA_POWER", "750mW", "what the part dissipates")])
            + "<p style='margin:2px 0;'><b>2. Its package</b> (optional - "
            "otherwise guessed from the footprint name):</p>"
            + table([("FYTA_PACKAGE", "SOT-223", "a package from the library"),
                     ("FYTA_THETA_JC", "15 C/W", "junction to the case top"),
                     ("FYTA_THETA_JB", "22 C/W", "junction to the board"),
                     ("FYTA_TJ_MAX", "125C", "maximum junction temperature")])
            + back_in
            + f"<p style='margin:10px 0 2px 0; color:{t['fg_muted']};'>"
            f"A generic {c('Power')} parameter is not read: it is usually a "
            "rating, not what the part dissipates. A value entered in FYTA "
            "wins over the parameter.</p>"
            + f"<p style='margin:6px 0 0 0;'><a href='{_GUIDE_URL}' "
            f"style='color:{t['accent']};'>Full list of parameters…</a></p>")
        how.setTextFormat(Qt.TextFormat.RichText)
        how.setWordWrap(True)
        how.setOpenExternalLinks(True)
        how.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextBrowserInteraction
            | Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(how)
        lay.addStretch(1)

        row = QHBoxLayout()
        back = QPushButton("◀  Back")
        back.clicked.connect(lambda: self._stack.setCurrentIndex(0))
        row.addWidget(back)
        row.addStretch(1)
        close = QPushButton("Close")
        close.setDefault(True)
        # Picking the CAD route only explains it: nothing to run in FYTA.
        close.clicked.connect(self.reject)
        row.addWidget(close)
        lay.addLayout(row)
        return page

    # --- behaviour -----------------------------------------------------------

    def _pick(self, route: str) -> None:
        if route == ROUTE_CAD:
            self._stack.setCurrentIndex(1)
            return
        self.route = route
        self.accept()

    def showing_cad_help(self) -> bool:
        return self._stack.currentIndex() == 1

    def dont_show_again(self) -> bool:
        return self._dont_show is not None and self._dont_show.isChecked()


def _design_kind(window) -> str:
    project = getattr(window, "project", None)
    kind = getattr(project, "source_kind", None)
    return kind or kind_of_path(getattr(window, "design", None))


def needs_setup(window) -> bool:
    """True when the open design has nothing to heat it: no part with a
    power and no spread power."""
    if getattr(window, "board", None) is None:
        return False
    if any(p.dissipates for p in getattr(window, "parts", []) or []):
        return False
    project = getattr(window, "project", None)
    ts = getattr(project, "thermal_settings", None) or {}
    try:
        return float(ts.get("spread_power_w") or 0.0) <= 0.0
    except (TypeError, ValueError):
        return True


def run_setup_route(window, route: str | None) -> None:
    """Take ``window`` (a FytaWindow) into the picked route."""
    if route == ROUTE_BOARD:
        window.tabs.setCurrentWidget(window.board_page)
        if not window.editor_act.isChecked():
            window.editor_act.setChecked(True)
        window.statusBar().showMessage(
            "Editor mode: click a part to give it a power and a package, or "
            "drag a rectangle to place a part. Press Run (F5) when done.",
            20000)
    elif route == ROUTE_AUTO:
        window.tabs.setCurrentWidget(window.parts_tab)
        window.open_autosetup()
    elif route == ROUTE_MANUAL:
        window.tabs.setCurrentWidget(window.parts_tab)
        window.statusBar().showMessage(
            "Parts tab: type each part's power in the Power (W) column, or "
            "paste a block from a spreadsheet (Ctrl+V).", 20000)
    elif route == ROUTE_IMPORT:
        window._on_import_part_data()


def open_setup_chooser(window, *, on_load: bool = False) -> SetupChooserDialog:
    """Show the chooser over ``window`` and run the picked route. With
    ``on_load`` it is the automatic prompt for a design with no powers: it
    offers "Don't show this again". Returns the dialog (for tests)."""
    from fyta.viewer.prefs import save_show_setup_chooser

    kind = _design_kind(window)
    dlg = SetupChooserDialog(window, has_schematic=kind != GERBER,
                             on_load=on_load,
                             tool="KiCad" if kind == KICAD else "Altium")
    dlg.exec()
    if dlg.dont_show_again():
        save_show_setup_chooser(False)
        sync = getattr(window, "setup_chooser_check", None)
        if sync is not None:
            sync.setChecked(False)
    run_setup_route(window, dlg.route)
    return dlg


__all__ = [
    "ROUTE_AUTO", "ROUTE_BOARD", "ROUTE_CAD", "ROUTE_IMPORT", "ROUTE_MANUAL",
    "SetupChooserDialog", "needs_setup", "open_setup_chooser", "run_setup_route",
]
