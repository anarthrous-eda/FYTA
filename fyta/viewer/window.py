# The shell (grouped tab strip, sidebar collapse / resize, toasts, design
# watch, worker-thread loading, launcher return) follows FYSA's
# fysa/viewer/window.py (github.com/anarthrous-eda/FYSA, commit 4999f4b),
# itself laid out as FYPA's viewer. The board picture, tabs and analysis are
# FYTA's. AGPL-3.0-or-later; see NOTICE.
"""The FYTA main window: sidebar, thermal board view and tabbed pages.

Tabs, grouped as FYPA's (PLAN section 6): VIEWS (Board), SETUP (Checklist,
Parts, Stackup, Conditions), RESULTS (Temperatures; the caption says "NOT
RUN YET" or "OUT OF DATE"), APP (Messages, Settings, Help).

Opening a design reads it and triangulates its copper in a worker thread;
Run (F5, the button at the right-hand end of the tab row) builds the thermal
model and solves it in another, which the solve window's Stop cancels between
steps. Run greys while the results are up to date; Ctrl+click runs anyway.
Every edit is saved straight away to the open project file: the one beside
the design (:func:`fyta.project_file.save_beside`), or the version File >
Save Project As… moved to (``project_path``), which keeps runs of its own.
Save a Copy… writes a snapshot and stays put; Save Package… zips the design
with its setup for someone else (:mod:`fyta.package`).

Hotkeys: Ctrl+O open, Ctrl+S save (say where), Ctrl+Shift+S save as, F5 run, Home fit board, 2 / 3 2D / 3D view, 0 reset
the 3D view, B show / hide the sidebar, T cursor tooltip, Ctrl+F find a part
(F3 / Shift+F3 the next / the one before), Esc close Find, then clear the
highlighted part.
"""
from __future__ import annotations

import copy
import logging
import weakref
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (QAction, QColor, QFont, QFontMetrics, QIcon, QKeySequence,
                           QShortcut, QStandardItemModel)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSlider,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from fyta import analysis as an
from fyta import solve_cache
from fyta.board import Board, load_board, project_cache_dir
from fyta.copper import BoardCopper, load_or_build_copper
from fyta.viewer.title_bar import TitledWindow
from fyta.viewer.features import BoardFeatures, load_or_build_features
from fyta.importers.design_source import is_design_path
from fyta.parts import ResolvedPart, resolve_parts
from fyta.placed import placed_parts, with_placed_parts
from fyta.project_file import (
    ProjectFile,
    is_default_project_path,
    is_setup_file,
    load_beside,
    project_path_for,
    save_beside,
    set_aside_beside,
)
from fyta.viewer.setup_chooser import needs_setup
from fyta.viewer.about import add_website_actions
from fyta.viewer.assets import apply_window_icon
from fyta.viewer.board_view import (
    CHANGE_CMAP,
    CHANGE_MODE,
    MODE_CHANGE,
    MODE_COPPER,
    MODE_TEMPERATURE,
    MODE_SWIPE,
    SWIPE_MODE,
    MODES,
    comparable_layers,
    RELIEF_DEFAULT_PCT,
    BoardView,
    prepare_view,
)
from fyta.viewer.checklist_tab import ChecklistTab
from fyta.viewer.colours import BOARD_CMAP
from fyta.viewer.fypa_copies.scale_controls import ScaleController
from fyta.viewer.fypa_copies.tab_strip import GroupedTabWidget, TabGroup, TabStrip
from fyta.viewer.fypa_copies.theme import current_colour_scheme, current_theme_mode
from fyta.viewer.live_theme import (
    add_theme_controls,
    switch_theme,
    sync_theme_controls,
    themed_style,
)
from fyta.viewer.fypa_copies.widgets import HelpBadge, SidebarToggleButton
from fyta.viewer.features_panel import FEATURES_KEY, FeaturesPanel
from fyta.viewer.layers_panel import LayersPanel
from fyta.viewer.plain_text import plain
from fyta.viewer.prefs import add_recent_design
from fyta.viewer.recent_panel import RecentDialog
from fyta.viewer.results_tab import TemperaturesTab
from fyta.viewer.setup_tabs import ConditionsTab, PartsTab, StackupTab

log = logging.getLogger(__name__)

#: The Physical layers panel's state in the project's viewer settings.
LAYERS_KEY = "physical_layers"

DESIGN_FILTER = ("Designs (*.PrjPcb *.PcbDoc *.kicad_pcb *.kicad_pro *.brd *.fyta *.heta);;"
                 "Altium project or board (*.PrjPcb *.PcbDoc);;"
                 "KiCad board or project (*.kicad_pcb *.kicad_pro);;"
                 "Allegro board (*.brd);;"
                 "FYTA project, Gerber design or sandbox board (*.fyta *.heta)")


def _duration(seconds: float) -> str:
    """A run's time: "12.3 s" under a minute, "4 min 12 s" past one."""
    if seconds < 60:
        return f"{seconds:.1f} s"
    m, s = divmod(round(seconds), 60)
    return f"{m} min {s} s"


class SectionTitle(QWidget):
    """A sidebar section's bold title behind a ▾ / ▸ arrow: a click collapses
    or expands the section (*toggled* carries True when expanded)."""

    toggled = Signal(bool)

    def __init__(self, title: str, glyph: str, expanded: bool = True) -> None:
        super().__init__()
        self._glyph = glyph
        self._expanded = bool(expanded)
        self.setAccessibleName(title)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        self.arrow, self.mark = QLabel(), QLabel()
        self.label = QLabel(f"<b>{title}</b>")
        self.arrow.setFixedSize(14, 18)
        self.mark.setFixedSize(18, 18)
        for item in (self.arrow, self.mark, self.label):
            item.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            item.setAlignment(Qt.AlignmentFlag.AlignCenter)
            row.addWidget(item, 0, Qt.AlignmentFlag.AlignVCenter)
        self.setMinimumHeight(23)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.apply_theme()

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        expanded = bool(expanded)
        if expanded == self._expanded:
            return
        self._expanded = expanded
        self.apply_theme()
        self.toggled.emit(expanded)

    def apply_theme(self) -> None:
        from fyta.viewer.bench_style import icon
        from fyta.viewer.fypa_copies.theme import current_theme
        theme = current_theme()
        self.setAccessibleDescription("Expanded" if self._expanded else "Collapsed")
        glyph = "down" if self._expanded else "right"
        self.arrow.setPixmap(icon(glyph, theme["fg_muted"]).pixmap(14, 14))
        self.mark.setPixmap(icon(self._glyph, theme["accent"]).pixmap(16, 16))

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self.set_expanded(not self._expanded)
            event.accept()
            return
        super().mousePressEvent(event)


# --- workers ------------------------------------------------------------------------

class _Loaded:
    def __init__(self, board: Board, project: ProjectFile, copper: BoardCopper,
                 features: BoardFeatures | None = None,
                 restored: solve_cache.Restored | None = None,
                 set_aside: list[Path] | None = None) -> None:
        self.board = board
        self.project = project
        self.copper = copper
        self.features = features
        #: The last solve of this design and variant, saved by a run before.
        self.restored = restored
        #: The project files a clean open renamed to .bak (none otherwise).
        self.set_aside = list(set_aside or ())


class _LoadWorker(QObject):
    """Loads a design; its signals are what FYPA's progress dialog
    (:mod:`fyta.viewer.fypa_copies.solve_progress`) listens to."""

    stage_changed = Signal(str)
    substage_changed = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, path: Path, clean: bool, project_path: Path | None = None,
                 reset_setup: bool = False) -> None:
        super().__init__()
        self.path = path
        self.clean = clean
        #: A project file saved away from the design (None: the one beside it).
        self.project_path = project_path
        #: Open Design (Clean): set the project file beside the design aside
        #: (renamed to .bak) and open with no setup, as FYPA's clean import
        #: does. Reload Design reads the design again but keeps the setup.
        self.reset_setup = reset_setup
        # Set by Cancel on the dialog. The steps can't be interrupted, so the
        # load runs on and its result is dropped.
        self.cancel = False

    def run(self) -> None:
        try:
            self.stage_changed.emit(f"Reading {self.path.name}…")
            set_aside: list[Path] = []
            if self.reset_setup and self.project_path is None:
                set_aside = set_aside_beside(self.path)
                if set_aside:
                    solve_cache.set_aside_runs(project_cache_dir(self.path))
            project = (ProjectFile.load(self.project_path) if self.project_path is not None
                       else load_beside(self.path))
            if not self.clean:
                from fyta.cfd import warmup
                warmup.prepare_restore(project_cache_dir(self.path), project, self.project_path)
            board = load_board(self.path, read_cache=not self.clean, variant=project.variant)
            board.set_stackup_overrides(project.stackup_overrides)
            copper = load_or_build_copper(board, project_cache_dir(self.path),
                                          read_cache=not self.clean,
                                          progress=self.stage_changed.emit)
            board.attach_copper(copper.shapes)
            self.stage_changed.emit("Board features…")
            features = load_or_build_features(board, project_cache_dir(self.path),
                                              read_cache=not self.clean)
            restored = None
            if not self.clean:
                cache_dir, ver = project_cache_dir(self.path), self.project_path
                if solve_cache.cache_path(cache_dir, board, ver).is_file():
                    self.stage_changed.emit("Reading the last solve…")
                restored = solve_cache.load(cache_dir, board, ver)
                if restored is not None:
                    prepare_view(restored.analysis)
            self.done.emit(_Loaded(board, project, copper, features, restored, set_aside))
        except Exception as e:  # noqa: BLE001 - reported to the user
            log.exception("Loading %s failed", self.path)
            self.failed.emit(f"{type(e).__name__}: {e}")


class _SolveWorker(QObject):
    """Runs the analysis; its signals are what FYPA's progress dialog
    (:mod:`fyta.viewer.fypa_copies.solve_progress`) listens to."""

    stage_changed = Signal(str)
    substage_changed = Signal(str)
    total_stages = Signal(int)
    done = Signal(object)
    failed = Signal(str)
    stopped = Signal()

    def __init__(self, board: Board, shapes, project: ProjectFile,
                 version: Path | None = None, air_start=None, *, compare_air: bool = False,
                 board_start=None) -> None:
        super().__init__()
        self.board = board
        #: The last run's solved air, to start this one's from.
        self.air_start = None if compare_air else air_start
        self.board_start = None if compare_air or air_start is not None else board_start
        self.compare_air = compare_air
        self.shapes = shapes
        # A copy: the user may go on editing while the solve runs.
        self.project = copy.deepcopy(project)
        #: The project file version the run is saved for (solve_cache.cache_path).
        self.version = version
        self.cancel = False
        #: The setup this run solves (solve_cache.setup_key), None when it
        #: couldn't be keyed: the window compares later setups against it.
        self.setup: str | None = None

    def run(self) -> None:
        try:
            setup = solve_cache.setup_key(self.board, self.project)
        except Exception as e:  # noqa: BLE001 - the solve goes on, unsaved
            log.warning("Couldn't key the solve's setup (%s); it won't be saved.", e)
            setup = None
        try:
            self.setup = solve_cache.setup_key(self.board, self.project, normalise=True)
        except Exception:  # noqa: BLE001 - out of date at the next change
            self.setup = None
        try:
            if self.compare_air:
                from fyta.thermal.fem import release_kept
                release_kept()
            a = an.run_analysis(self.board, self.shapes, self.project,
                                progress=self.stage_changed.emit,
                                detail=self.substage_changed.emit,
                                stages=self.total_stages.emit,
                                cancelled=lambda: self.cancel,
                                air_start=self.air_start, board_start=self.board_start)
        except an.Cancelled:
            self.stopped.emit()
            return
        except Exception as e:  # noqa: BLE001 - reported to the user
            log.exception("The thermal solve failed")
            self.failed.emit(f"{type(e).__name__}: {e}")
            return
        finally:
            # The previous result need not live through compression.
            self.air_start = self.board_start = None
        # Pickled before the window has the results (and may change them),
        # then compressed and written here, after it shows them.
        packed = None
        try:
            if setup is not None and not self.cancel:
                packed = solve_cache.pack(a, self.board, setup,
                                          project_cache_dir(self.board.path), self.version)
        except Exception as e:  # noqa: BLE001 - the next open just solves again
            log.warning("Couldn't save the solve for next time (%s).", e)
        # After pack (which leaves the mesh's cache out), with the dialog
        # still up, so the first hover doesn't build it on the UI thread.
        if not self.cancel:
            self.substage_changed.emit("preparing the view")
            prepare_view(a)
        # Stop is still available during packing and view preparation.
        # Once the answer is published, let its save finish.
        if self.cancel:
            self.stopped.emit()
            return
        self.done.emit(a)
        if packed is not None:
            solve_cache.write(packed)


class _CloseIsCancel(QObject):
    """On a progress dialog: its title bar's close clicks its button (once;
    later ones do nothing) instead of hiding it, so a run being stopped
    keeps its window until it has stopped."""

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt's name
        if event.type() == QEvent.Type.Close:
            event.ignore()
            btn = obj.findChild(QPushButton)
            if btn is not None and btn.isEnabled():
                btn.click()
            return True
        return False


# --- the window -------------------------------------------------------------------------

class FytaWindow(TitledWindow):
    """The main window. ``open_design`` loads a design in the background;
    ``show_loaded`` puts a loaded design on screen and ``run`` solves it
    (tests call them directly)."""

    _SIDEBAR_DEFAULT_W = 330
    _SIDEBAR_MIN_W = 180
    _SIDEBAR_MAX_W = 520
    _SIDEBAR_SCROLLBAR_W = 18

    loaded = Signal()
    solved = Signal()
    #: A background read of the parts' bodies done: (board generation, cache entries).
    _bodiesRead = Signal(int, object)
    #: How far that read is: (board generation, stage, done, total).
    _bodiesProgress = Signal(int, str, int, int)
    #: A FYPA heat file's read or copy done: (board generation, kind, result, error).
    _fyheatDone = Signal(int, str, object, str)
    #: How far it is: (board generation, what, done, total).
    _fyheatProgress = Signal(int, str, int, int)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("FYTA")
        self.resize(1400, 900)
        self.design: Path | None = None
        #: The open project file when it is not the one beside the design
        #: (File > Save Project As…, or a .fyta opened); None: beside it.
        self.project_path: Path | None = None
        self.board: Board | None = None
        self.design_board: Board | None = None
        self.project: ProjectFile | None = None
        self.copper: BoardCopper | None = None
        self.parts: list[ResolvedPart] = []
        self.analysis: an.Analysis | None = None
        self.outline = None
        self._thread: QThread | None = None
        self._worker: _LoadWorker | None = None
        self._solve_thread: QThread | None = None
        self._solver: _SolveWorker | None = None
        self._stale = False
        #: The setup the results shown were solved for (solve_cache.setup_key)
        #: and what Run said of them: a setup changed back to it makes them
        #: up to date again. None when unknown (always out of date once changed).
        self._results_setup: str | None = None
        self._results_note = ""
        self.last_report: Path | None = None
        #: Every file the last report wrote (Save Package offers them).
        self.last_report_files: list[Path] = []
        #: The report being written, if any (fyta.viewer.report_dialog.ReportJob).
        self._report_job = None
        #: fyta.bodies.preview_bodies' cache: the parts' bodies drawn before a run.
        self._preview_body_cache: dict = {}
        #: Bumped with each design loaded, so a body read for the last one is dropped.
        self._bodies_generation = 0
        #: A read of many parts' bodies is running in the background.
        self._bodies_reading = False
        self._bodiesRead.connect(self._on_bodies_read, Qt.ConnectionType.QueuedConnection)
        self._bodiesProgress.connect(self._on_bodies_progress,
                                     Qt.ConnectionType.QueuedConnection)
        #: The window is closing: a body read stops at its next progress report.
        self._bodies_closing = False
        #: A FYPA heat file is being read or its copper copied (one at a time).
        self._fyheat_busy = False
        #: The Import FYPA Results window last shown (for tests).
        self.fypa_heat_dialog = None
        self._fyheatDone.connect(self._on_fyheat_done, Qt.ConnectionType.QueuedConnection)
        self._fyheatProgress.connect(self._on_fyheat_progress,
                                     Qt.ConnectionType.QueuedConnection)
        #: fyta.thermal.build.place_sinks' cache: the heatsinks drawn before a run.
        self._preview_sink_cache: dict = {}
        #: fyta.analysis.part_outlines' cache: a part's outline kept while it
        #: does not move (a dragged placed part redraws only its own).
        self._outline_cache: dict = {}
        #: A dragged placed part's redraw, merged over the moves queued.
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(0)
        self._preview_timer.timeout.connect(lambda: self._preview_placed_now(parts_only=True))

        from fyta import log_buffer
        log_buffer.install()
        if logging.getLogger().level > logging.INFO or logging.getLogger().level == 0:
            logging.getLogger().setLevel(logging.INFO)

        # The app's units before any field is built (fields follow later changes).
        from fyta import display_units as du
        from fyta.viewer.prefs import load_units
        du.set_units(*load_units())
        from fyta.viewer.scenario_indicator import ScenarioIndicator
        from fyta.viewer.view_toolbar import ViewToolbar
        self._build_menus()
        self._build_ui()
        self.scenario_indicator = ScenarioIndicator(self.view.viewer)
        self._title_bar.add_status_widget(self.scenario_indicator)
        self.scenario_indicator.menu.aboutToShow.connect(self._fill_scenario_menu)
        self.scenario_indicator.menu.triggered.connect(
            lambda action: self._select_scenario(action.data()))
        self.scenario_indicator.base_button.clicked.connect(lambda: self._select_scenario(None))
        self.scenario_indicator.swap_button.clicked.connect(self._swap_board_scenarios)
        self.view_toolbar = ViewToolbar(self)
        self._install_hotkeys()
        # A weak hook: a closed window must not hold itself alive through it.
        ref = weakref.ref(self)

        def units_hook() -> None:
            w = ref()
            if w is None:
                du.remove_listener(units_hook)
                return
            try:
                w._on_units_changed()
            except RuntimeError:        # its widgets are gone
                du.remove_listener(units_hook)
        self._units_hook = units_hook
        du.add_listener(units_hook)

        # Part numbers are read by the Part number heading names: a change to
        # those lists reads them again.
        from fyta.viewer.prefs import (
            add_import_headings_listener,
            remove_import_headings_listener,
            sync_part_number_keys,
        )
        sync_part_number_keys()

        def headings_hook() -> None:
            w = ref()
            if w is None:
                remove_import_headings_listener(headings_hook)
                return
            w._on_part_number_keys_changed()
        self._headings_hook = headings_hook
        add_import_headings_listener(headings_hook)

    # ======================================================================
    # Construction
    # ======================================================================

    def _build_menus(self) -> None:
        mb = self.menuBar()
        m = mb.addMenu("&File")
        act = QAction("&Open Design…", self)
        act.setShortcut(QKeySequence.StandardKey.Open)
        act.triggered.connect(lambda: self._on_open(clean=False))
        m.addAction(act)
        act = QAction("Open Design (&Clean)…", self)
        act.setShortcut("Ctrl+Shift+L")
        act.setToolTip("Open as if FYTA had never seen the design: without the extract and "
                       "copper caches, the last run or the setup saved beside it (kept as a "
                       ".bak)")
        act.triggered.connect(lambda: self._on_open(clean=True))
        m.addAction(act)
        act = QAction("Open &Gerber Design…", self)
        act.setToolTip("Make a design from Gerber and drill files (with X2/X3 attributes and "
                       "a job file when there are)")
        act.triggered.connect(self._on_import_gerber)
        m.addAction(act)
        act = QAction("New &Sandbox Board…", self)
        act.setToolTip("A board made here, before there is a layout: its size and a standard "
                       "stackup; place parts on it in editor mode")
        act.triggered.connect(self._on_new_sandbox)
        m.addAction(act)
        act = QAction("Open &Recent…", self)
        act.triggered.connect(lambda: RecentDialog(self).exec())
        m.addAction(act)
        from fyta.examples import example_designs
        from fyta.viewer.example_open import open_example
        examples = example_designs()
        if examples:
            ex = m.addMenu("Open &Example")
            for label, path, desc in examples:
                act = QAction(label, self)
                act.setToolTip(plain(desc))
                act.triggered.connect(lambda _c=False, p=path: open_example(self, p))
                ex.addAction(act)
            ex.setToolTipsVisible(True)
        m.addSeparator()
        # Changes save as they are made; these choose where, and make copies.
        self.save_acts: list[QAction] = []
        for text, key, tip, slot in (
                ("&Save", QKeySequence.StandardKey.Save,
                 "Changes are saved as you make them; this saves now and says where",
                 self._on_save_now),
                ("Save Project &As…", QKeySequence("Ctrl+Shift+S"),
                 "Save the setup to a .fyta of your choosing and go on working in it: a version "
                 "with its own last run (the design stays where it is)",
                 lambda: self._on_save_as(keep_working=False)),
                ("Save a Cop&y…", None,
                 "Save a copy of the setup to a .fyta of your choosing, and go on working in "
                 "this one",
                 lambda: self._on_save_as(keep_working=True)),
                ("Save Pac&kage…", None,
                 "Save the design, its setup and the files they read (STEP models, "
                 "pick-and-place, BOM, chassis) in one zip, for someone without the design",
                 self._on_save_package)):
            act = QAction(text, self)
            if key is not None:
                act.setShortcut(key)
            act.setToolTip(plain(tip))
            act.triggered.connect(slot)
            act.setEnabled(False)
            m.addAction(act)
            self.save_acts.append(act)
        m.addSeparator()
        imp = m.addMenu("&Import")
        imp.setToolTipsVisible(True)
        #: File > Import, for tests and for enabling with a design open.
        self.import_menu = imp
        self.pnp_act = QAction("&Pick-and-Place…", self)
        self.pnp_act.setToolTip("Add parts from a pick-and-place file (and its BOM) as placed "
                                "parts")
        self.pnp_act.triggered.connect(self._on_import_placement)
        self.pnp_act.setEnabled(False)
        imp.addAction(self.pnp_act)
        self.part_data_act = QAction("Part &Data…", self)
        self.part_data_act.setToolTip(
            "Read each part's power, supply rails and package values from a spreadsheet "
            "or a CSV file; you review the values before they are applied")
        self.part_data_act.triggered.connect(self._on_import_part_data)
        self.part_data_act.setEnabled(False)
        imp.addAction(self.part_data_act)
        self.fypa_heat_act = QAction("&FYPA Results…", self)
        self.fypa_heat_act.setToolTip(
            "Read a heat file FYPA wrote (File > Export > Heat for FYTA…): each part's "
            "power, the heat in the copper, or both")
        self.fypa_heat_act.triggered.connect(self._on_import_fypa_results)
        self.fypa_heat_act.setEnabled(False)
        imp.addAction(self.fypa_heat_act)
        act = QAction("3D &Model…", self)
        act.setToolTip("Read a STEP model of what is around the board (an enclosure, "
                       "brackets, a lid); FYTA finds the board in it or you place it")
        act.triggered.connect(lambda: self.chassis.import_model())
        imp.addAction(act)
        m.addSeparator()
        self.reload_act = QAction("Re&load Design", self)
        self.reload_act.setToolTip("Read the design again, ignoring the caches and the last run; "
                                   "the setup is kept")
        self.reload_act.triggered.connect(lambda: self._reload(clean=True))
        self.reload_act.setEnabled(False)
        m.addAction(self.reload_act)
        self.edit_sandbox_act = QAction("Edit Sandbox &Board…", self)
        self.edit_sandbox_act.setToolTip("The sandbox board's size and stackup")
        self.edit_sandbox_act.triggered.connect(self._on_edit_sandbox)
        self.edit_sandbox_act.setEnabled(False)
        self.edit_sandbox_act.setVisible(False)
        m.addAction(self.edit_sandbox_act)
        m.addSeparator()
        act = QAction("Export &Settings…", self)
        act.setToolTip("Save FYTA's settings to a file, to use them on another computer or "
                       "share them with a team")
        act.triggered.connect(self._on_export_settings)
        m.addAction(act)
        act = QAction("&Import Settings…", self)
        act.setToolTip("Read FYTA's settings from a file exported by Export Settings; you see "
                       "what changes first")
        act.triggered.connect(self._on_import_settings)
        m.addAction(act)
        m.addSeparator()
        act = QAction("&Close Project", self)
        act.setShortcut(QKeySequence.StandardKey.Close)
        act.setToolTip("Close this design and go back to the launcher")
        act.triggered.connect(self._close_to_launcher)
        m.addAction(act)
        m.addSeparator()
        act = QAction("E&xit", self)
        act.setShortcut(QKeySequence.StandardKey.Quit)
        act.triggered.connect(self._quit_app)
        m.addAction(act)

        # View: FYPA's order and labels (fypa/viewer/file_menu.py) - its
        # display entries, a separator, then Fit and Find - with FYTA's own
        # entries in the same blocks or in groups of their own below.
        v = mb.addMenu("&View")
        self.view3d_act = QAction("&3D View", self)
        self.view3d_act.setCheckable(True)
        self.view3d_act.setToolTip("Every layer stacked and pulled apart (keys 2 / 3; 0 resets)")
        self.view3d_act.toggled.connect(self._on_3d)
        v.addAction(self.view3d_act)
        # FYPA's relief entries (fypa/viewer/file_menu.py, e37b443); their
        # text says the current state (_refresh_relief_labels).
        self.relief_act = QAction("Relief View [off] (Z)", self)
        self.relief_act.setToolTip(
            "3D: raise the board by its heatmap value, so a hotspot is a peak. Cycles Off, "
            "Per layer, Ignoring layers. From 2D, switches to 3D with per-layer relief.")
        self.relief_act.triggered.connect(self._hotkey_toggle_relief)
        v.addAction(self.relief_act)
        self.relief_axis_act = QAction("Relief axis [hidden]", self)
        self.relief_axis_act.setToolTip(
            "Ignoring-layers relief: a ruler beside the board reading each height as a "
            "value, from the colour scale's Min to its Max. Remembered.")
        self.relief_axis_act.triggered.connect(lambda: self.relief_axis_box.toggle())
        self.relief_axis_act.setEnabled(False)
        v.addAction(self.relief_axis_act)
        # FYPA's View > Show Mesh (fypa/viewer/file_menu.py): its text says
        # what a click does. Greyed until a run (_set_modes_available).
        self.show_mesh_act = QAction("Show Mesh", self)
        self.show_mesh_act.setToolTip(
            "Overlay the thermal mesh's triangles on the board as a fine dark wireframe - "
            "useful for judging local mesh density. After a run; not in relief.")
        self.show_mesh_act.triggered.connect(
            lambda: self._set_show_mesh(not self.view.show_mesh))
        self.show_mesh_act.setEnabled(False)
        v.addAction(self.show_mesh_act)
        self.bodies_act = QAction("Part &Bodies in 3D", self)
        self.bodies_act.setCheckable(True)
        self.bodies_act.setChecked(True)
        # Shift+Z, as Altium's toggle for 3D bodies (Z alone cycles the relief).
        self.bodies_act.setShortcut("Shift+Z")
        self.bodies_act.setToolTip("3D: draw the parts' bodies, coloured by their temperature "
                                   "(grey before a run)")
        self.bodies_act.toggled.connect(self._on_bodies_shown)
        v.addAction(self.bodies_act)
        from fyta.viewer.prefs import load_model_colours
        self.model_colours_act = QAction("Model &Colours", self)
        self.model_colours_act.setCheckable(True)
        self.model_colours_act.setChecked(load_model_colours())
        self.model_colours_act.setToolTip(
            "3D: draw the parts' STEP models in the colours their files give them. Off: "
            "plain grey. A body coloured by its temperature keeps that colour. Remembered.")
        self.model_colours_act.toggled.connect(self._on_model_colours)
        v.addAction(self.model_colours_act)
        from fyta.viewer.prefs import load_realistic_board
        self.realistic_act = QAction("&Realistic Board", self)
        self.realistic_act.setCheckable(True)
        self.realistic_act.setChecked(load_realistic_board())
        self.realistic_act.setShortcut("R")
        self.realistic_act.setToolTip(
            "Draw the board as it is made: solder mask over the copper, bare copper in its "
            "finish where the mask is open, silkscreen and holes, lit as it catches the "
            "light. Before a run and in the Copper view; in 3D the board is drawn to scale. "
            "The colours are in Settings > Appearance. Remembered.")
        self.realistic_act.toggled.connect(self._on_realistic)
        v.addAction(self.realistic_act)
        self.animate_act = QAction("&Animate Air Flow", self)
        self.animate_act.setCheckable(True)
        self.animate_act.setToolTip("Moving air: particles drift along the flow, coloured by "
                                    "the air's temperature")
        self.animate_act.toggled.connect(lambda on: self.view.set_animate_air(on))
        v.addAction(self.animate_act)
        # FYPA's View > Board origin, last of the display entries as there;
        # the glyph is applied to the viewer once it exists (_build_ui).
        from fyta.viewer.prefs import load_show_board_origin
        self.board_origin_act = QAction(self)
        self.board_origin_act.setToolTip(
            "Mark the board origin (0 mm, 0 mm) - the design's user origin, which every "
            "coordinate shown is measured from - with a circle and cross. Remembered.")
        self.board_origin_act.triggered.connect(
            lambda: self._set_show_board_origin(not self.view.viewer.show_board_origin()))
        self._refresh_board_origin_label(load_show_board_origin())
        v.addAction(self.board_origin_act)
        from fyta.viewer.prefs import load_show_scale_bar
        self.scale_bar_act = QAction(self)
        self.scale_bar_act.setToolTip(
            "Draw a scale bar at the bottom of the 2D board view, a round 1, 2 or 5 mm "
            "(or mil, in) that follows the zoom. Not in 3D. Remembered.")
        self.scale_bar_act.triggered.connect(
            lambda: self._set_show_scale_bar(not self.view.viewer.show_scale_bar()))
        self._refresh_scale_bar_label(load_show_scale_bar())
        v.addAction(self.scale_bar_act)
        v.addSeparator()
        act = QAction("&Fit to board", self)
        act.setShortcut("Home")
        act.triggered.connect(lambda: self.view.viewer.fit_to_data())
        v.addAction(act)
        # Find: on the Board tab with a design open (_sync_find_act), so
        # Ctrl+F does nothing elsewhere.
        self.find_act = QAction("Fi&nd part…", self)
        self.find_act.setShortcut(QKeySequence.StandardKey.Find)
        self.find_act.setToolTip("Find a part on the board by its designator or part number; "
                                 "it is selected as if clicked, and zoomed to if asked")
        self.find_act.triggered.connect(lambda: self.find_bar.open())
        self.find_act.setEnabled(False)
        v.addAction(self.find_act)
        v.addSeparator()
        act = QAction("&Reset 3D View", self)
        act.setShortcut("0")
        act.triggered.connect(lambda: self.view.viewer.reset_3d_view()
                              if self.view3d_act.isChecked() else None)
        v.addAction(act)
        # Standard views: turn the board to face the camera from one side
        # and frame it, animated. From 2D they switch to 3D first.
        sv = v.addMenu("Standard 3D &Views")
        self.standard_view_acts = {}
        for name, label, key in (("top", "&Top", "Ctrl+1"),
                                 ("bottom", "&Bottom", "Ctrl+2"),
                                 ("front", "&Front", "Ctrl+3"),
                                 ("back", "B&ack", "Ctrl+4"),
                                 ("left", "&Left", "Ctrl+5"),
                                 ("right", "&Right", "Ctrl+6"),
                                 ("isometric", "&Isometric", "Ctrl+7")):
            act = QAction(label, self)
            act.setShortcut(key)
            act.triggered.connect(lambda _=False, n=name: self._show_standard_view(n))
            sv.addAction(act)
            self.standard_view_acts[name] = act
        from fyta.viewer.prefs import load_orthographic_3d
        self.ortho_act = QAction("&Orthographic 3D", self)
        self.ortho_act.setCheckable(True)
        self.ortho_act.setChecked(load_orthographic_3d())
        self.ortho_act.setToolTip(
            "3D: draw without perspective, so sizes don't shrink with distance and side "
            "views read as true elevations. Off: perspective. Remembered.")
        self.ortho_act.toggled.connect(self._on_orthographic)
        v.addAction(self.ortho_act)
        v.addSeparator()
        self.tooltip_act = QAction("Cursor &Tooltip", self)
        self.tooltip_act.setCheckable(True)
        self.tooltip_act.setChecked(False)
        self.tooltip_act.setShortcut("T")
        self.tooltip_act.setToolTip("Show the readout beside the cursor as well as under the board")
        v.addAction(self.tooltip_act)
        act = QAction("Show / Hide &Sidebar", self)
        act.setShortcut("B")
        act.triggered.connect(self._toggle_sidebar)
        v.addAction(act)
        self.editor_act = QAction("&Editor Mode", self)
        self.editor_act.setCheckable(True)
        self.editor_act.setShortcut("E")
        self.editor_act.setToolTip("Place parts by hand and give parts STEP models")
        self.editor_act.toggled.connect(lambda on: self.editor.set_active(on))
        v.addAction(self.editor_act)
        # Ctrl+G, as Altium's snap grid: the grid's menu (fyta.viewer.snap_grid).
        # Editor mode only (PartEditor.set_active enables it).
        self.grid_act = QAction("Placement &Grid…", self)
        self.grid_act.setShortcut("Ctrl+G")
        self.grid_act.setToolTip("Editor mode: snap to grid on or off (or G), and its spacing. "
                                 "Parts drawn and moved by hand go to the grid from the board "
                                 "origin.")
        self.grid_act.triggered.connect(lambda: self.editor.open_grid_menu())
        self.grid_act.setEnabled(False)
        v.addAction(self.grid_act)

        d = mb.addMenu("&Design")
        self.setup_chooser_act = QAction("&Set up part powers…", self)
        self.setup_chooser_act.setStatusTip(
            "The ways to say what each part dissipates: in Altium / KiCad, on the "
            "board, Auto setup or the Parts table.")
        self.setup_chooser_act.triggered.connect(self.open_setup_chooser)
        self.setup_chooser_act.setEnabled(False)
        d.addAction(self.setup_chooser_act)
        self.auto_act = QAction("&Auto Setup…", self)
        self.auto_act.setToolTip("Each part's supply rails and thermal values from the design "
                                 "and a folder of data sheets")
        self.auto_act.triggered.connect(self.open_autosetup)
        self.auto_act.setEnabled(False)
        d.addAction(self.auto_act)

        a = mb.addMenu("&Analysis")
        self.run_act = QAction("&Run", self)
        self.run_act.setShortcut("F5")
        self.run_act.triggered.connect(self.run)
        self.run_act.setEnabled(False)
        from fyta.viewer.logo import run_icon
        self.run_act.setIcon(run_icon())
        a.addAction(self.run_act)
        # No Stop here: the solve window is modal, and its Stop button stops.
        a.addSeparator()
        # The air model, here and on the chip beside Run (the same actions):
        # the Conditions tab's Air model page keeps its grid and turbulence.
        from PySide6.QtGui import QActionGroup

        from fyta.settings import AIR_MODEL_LABELS
        self.air_model_group = QActionGroup(self)
        self.air_model_group.setExclusive(True)
        self.air_model_acts: dict[str, QAction] = {}
        tips = {"correlations": "Textbook correlations for each face and part: seconds",
                "solved": "Solve the airflow and temperature on a 3D grid around the board"}
        for key in ("correlations", "solved"):
            act = QAction(f"Air: {AIR_MODEL_LABELS[key]}", self)
            act.setCheckable(True)
            act.setStatusTip(tips[key])
            act.setData(key)
            act.setEnabled(False)
            act.triggered.connect(lambda _c=False, k=key: self.set_air_model(k))
            self.air_model_group.addAction(act)
            self.air_model_acts[key] = act
            a.addAction(act)
        self.air_settings_act = QAction("Air model &settings…", self)
        self.air_settings_act.setStatusTip("The solved air's grid and turbulence, on the "
                                           "Conditions tab")
        self.air_settings_act.triggered.connect(lambda: self._go_to_tab("Conditions", "air"))
        self.air_settings_act.setEnabled(False)
        a.addAction(self.air_settings_act)
        self.air_check_act = QAction("Compare solved-air levels", self)
        self.air_check_act.setStatusTip(
            "Save the tighter air quality, solve from rest and compare with the current temperatures")
        self.air_check_act.triggered.connect(self._check_air_quality)
        self.air_check_act.setVisible(False)
        a.addAction(self.air_check_act)

        r = mb.addMenu("&Reports")
        self.report_act = QAction("&Generate Report…", self)
        self.report_act.setToolTip("Write the design report (HTML, PDF or both) to keep "
                                   "and share")
        self.report_act.triggered.connect(self._on_report)
        self.report_act.setEnabled(False)
        r.addAction(self.report_act)

        h = mb.addMenu("&Help")
        act = QAction("FYTA &Help", self)
        act.setShortcut("F1")
        act.triggered.connect(lambda: self.tabs.setCurrentWidget(self.help_tab))
        h.addAction(act)
        add_website_actions(h, self)
        act = QAction("Check for &updates…", self)
        act.setToolTip("See whether a newer version of FYTA is available")
        act.triggered.connect(self._on_check_updates)
        h.addAction(act)
        act = QAction("&About FYTA", self)
        act.triggered.connect(self._on_about)
        h.addAction(act)

    def _build_ui(self) -> None:
        shell = QWidget(self)
        shell_lay = QVBoxLayout(shell)
        shell_lay.setContentsMargins(0, 0, 0, 0)
        shell_lay.setSpacing(0)
        self.tabs = GroupedTabWidget(shell)
        self._tab_strip = TabStrip(self.tabs, shell)
        self.tabs.strip = self._tab_strip
        # Run: one button for the window, at the right-hand end of the tab
        # row, in the same place whichever tab is open (FYPA's Solve).
        from fyta.viewer.run_button import RunButton
        self.run_btn = RunButton()
        self.run_btn.runRequested.connect(self._on_run_requested)
        #: What the Run button's tooltip says about the last run (or why none).
        self._run_note = "Open a design."
        # The air model chip beside Run: which air the next run solves.
        from fyta.viewer.air_model_chip import AirModelChip
        chip_menu = QMenu(self)
        chip_menu.addActions(self.air_model_group.actions())
        chip_menu.addSeparator()
        chip_menu.addAction(self.air_settings_act)
        chip_menu.addAction(self.air_check_act)
        self.air_chip = AirModelChip(chip_menu)
        self.air_chip.setEnabled(False)
        self.air_chip.setFixedHeight(self.run_btn.sizeHint().height())
        #: The inks the menus' air model icons were last drawn in (a theme
        #: switch draws them again).
        self._air_icon_ink: tuple[int, ...] | None = None
        self._run_corner = QWidget()
        corner_lay = QHBoxLayout(self._run_corner)
        corner_lay.setContentsMargins(0, 0, 0, 0)
        corner_lay.setSpacing(6)
        corner_lay.addWidget(self.air_chip)
        corner_lay.addWidget(self.run_btn)
        self._tab_strip.set_corner_widget(self._run_corner)
        self._refresh_run_button()
        shell_lay.addWidget(self._tab_strip)
        self.editing_scenario = None
        self.setCentralWidget(shell)

        from fyta.viewer.design_watch import DesignWatch
        self.design_watch = DesignWatch(self, lambda: self._reload(clean=False))
        self.view = BoardView()
        self._last_board_side = self.view.viewer.from_bottom
        self.view.clicked.connect(self._on_board_click)
        self.view.barrelsChanged.connect(self._on_barrels_changed)
        self.view.viewer.mouseHoveredAt.connect(self._on_hover_tip)
        # Toasts stack from the board view's corner; FYPA's toast bar looks
        # for this name.
        self._gl_viewer = self.view.viewer
        from fyta import display_units as du
        from fyta.viewer.prefs import load_show_board_origin, load_show_scale_bar
        self.view.viewer.set_show_board_origin(load_show_board_origin())
        self.view.viewer.set_show_scale_bar(load_show_scale_bar())
        self.view.viewer.set_scale_bar_imperial(du.current().distance == du.IMPERIAL)
        self.view.viewer.set_projection(
            "orthographic" if self.ortho_act.isChecked() else "perspective")
        self.view.model_colours = self.model_colours_act.isChecked()
        from fyta.viewer.prefs import load_realistic_look
        self.view.realistic = self.realistic_act.isChecked()
        self.view.look = load_realistic_look()
        from fyta.viewer.prefs import load_air_arrows_3d
        self.view.arrows_3d = load_air_arrows_3d()
        try:
            from fyta.viewer.fypa_copies.spacemouse_nav import SpaceMouseController
            self.spacemouse = SpaceMouseController(self.view.viewer,
                                                   on_fit=self.view.viewer.fit_to_data,
                                                   parent=self)
        except Exception as e:  # noqa: BLE001 - optional hardware
            log.info("SpaceMouse: not started (%s)", e)
            self.spacemouse = None

        self.board_page = QWidget()
        outer = QHBoxLayout(self.board_page)
        outer.setContentsMargins(8, 8, 8, 8)
        side_widget = self._build_sidebar()
        # The colour-scale strip sits on the board view's bottom-left
        # corner, as in FYPA (fypa/viewer/ui_build.py, e37b443): a live child
        # widget, so its Min/Max handles stay draggable (and double-click for
        # a typed value). The ScaleController in the sidebar still owns it
        # (scheme, range);
        # _position_scale_overlay keeps it pinned on every resize.
        self._scale_overlay = self.scale.bar
        self._scale_overlay.setParent(self.view.viewer)
        self._scale_overlay.setVisible(False)
        self._speed_overlay = self.speed_scale.bar
        self._speed_overlay.setParent(self.view.viewer)
        self._speed_overlay.setVisible(False)
        self.view.speedsChanged.connect(self._on_speeds)
        self.view.viewer.installEventFilter(self)
        self._position_scale_overlay()
        from fyta.viewer.part_editor import PartEditor
        self.editor = PartEditor(self)
        self.editor.edited.connect(self._on_editor_edited)
        self.editor.toggle_btn.toggled.connect(self._sync_editor_act)
        from fyta.viewer.find_bar import FindBar
        self.find_bar = FindBar(self)
        self.view.redrawn.connect(self.find_bar.position)
        self.view3d_act.toggled.connect(lambda _on: self.find_bar.sync())
        self.loaded.connect(self.find_bar.refresh)
        self.loaded.connect(self._sync_find_act)
        from fyta.viewer.view_cube import ViewCube
        self.view_cube = ViewCube(self)
        self.view.redrawn.connect(self.view_cube.position)
        side_widget.setFixedWidth(self._SIDEBAR_DEFAULT_W)
        self._sidebar_widget = side_widget
        self._sidebar_requested_w = self._SIDEBAR_DEFAULT_W
        self.sidebar = QScrollArea()
        self.sidebar.setWidget(side_widget)
        self.sidebar.setWidgetResizable(True)
        self.sidebar.setFrameShape(QFrame.Shape.NoFrame)
        self.sidebar.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.sidebar.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.sidebar.setFixedWidth(self._SIDEBAR_DEFAULT_W + self._SIDEBAR_SCROLLBAR_W)
        themed_style(self.sidebar, lambda t: f"QScrollArea {{ background-color: {t['bg']}; }}")
        outer.addWidget(self.sidebar)
        self._sidebar_toggle_btn = SidebarToggleButton()
        self._sidebar_toggle_btn.setToolTip(
            "Drag to resize the side panel · Click to collapse / expand (B)")
        self._sidebar_toggle_btn.clicked.connect(self._toggle_sidebar)
        self._sidebar_toggle_btn.pressed.connect(
            lambda: setattr(self, "_sidebar_drag_start_w", self._sidebar_requested_w))
        self._sidebar_toggle_btn.resizedBy.connect(self._on_sidebar_resized_by)
        outer.addWidget(self._sidebar_toggle_btn)
        outer.addWidget(self.view, 1)

        notify = self.statusBar().showMessage
        self._tab_board = self.tabs.addTab(self.board_page, "Board")
        self.checklist = ChecklistTab(self)
        self.checklist.goTo.connect(self._go_to_tab)
        self.checklist.dismissedChanged.connect(self._on_dismissed)
        self.checklist.counted.connect(self._on_checklist_count)
        self._tab_checklist = self.tabs.addTab(self.checklist, "Checklist")
        self.parts_tab = PartsTab(self, lambda m: notify(m, 6000))
        self.parts_tab.changed.connect(self._on_parts_changed)
        self.parts_tab.partPicked.connect(self.show_part)
        self.parts_tab.autoSetupRequested.connect(self.open_autosetup)
        self.parts_tab.importRequested.connect(self._on_import_part_data)
        self._tab_parts = self.tabs.addTab(self.parts_tab, "Parts")
        self.stackup_tab = StackupTab(self, lambda m: notify(m, 6000))
        self.stackup_tab.changed.connect(self._on_stackup_changed)
        self._tab_stackup = self.tabs.addTab(self.stackup_tab, "Stackup")
        self.conditions_tab = ConditionsTab(self)
        self.conditions_tab.changed.connect(self._on_conditions_changed)
        # The chip beside Run follows the Conditions tab's air model, with
        # results on screen or not.
        self.conditions_tab.air_model.currentIndexChanged.connect(
            lambda _i: self._refresh_air_chip())
        self.conditions_tab.air_quality.currentIndexChanged.connect(
            lambda _i: self._refresh_air_chip())
        self._tab_conditions = self.tabs.addTab(self.conditions_tab, "Conditions")
        self._tab_chassis = self.tabs.addTab(self.chassis.tab, "3D Model")
        self.temps_tab = TemperaturesTab(self, lambda m: notify(m, 6000))
        self.temps_tab.partPicked.connect(self.show_part)
        self.temps_tab.layerPicked.connect(self._on_layer_picked)
        self._tab_temps = self.tabs.addTab(self.temps_tab, "Temperatures")
        from fyta.viewer.scenarios_tab import ScenariosTab
        self.scenarios_tab = ScenariosTab(self, lambda m: notify(m, 6000))
        self._tab_scenarios = self.tabs.addTab(self.scenarios_tab, "Scenarios")
        self.scenarios_tab.resultsChanged.connect(self._refresh_active_result)
        from fyta.viewer.messages_tab import MessagesTab
        self.messages = MessagesTab(
            self, live=True, notify=lambda m: notify(m, 6000),
            file_stem=lambda: self.design.stem if self.design else "design",
            start_dir=lambda: str(self.design.parent) if self.design else "")
        self._tab_messages = self.tabs.addTab(self.messages, "Messages")
        self._tab_settings = self.tabs.addTab(self._build_settings_tab(), "Settings")
        from fyta.viewer.help_tab import HelpTab
        self.help_tab = HelpTab()
        self._tab_help = self.tabs.addTab(self.help_tab, "Help")
        self._tab_strip.rebuild([
            TabGroup([self._tab_board], caption="VIEWS", key="views", tone="accent",
                     tone_end="dim"),
            TabGroup([self._tab_checklist, self._tab_parts, self._tab_stackup,
                      self._tab_conditions, self._tab_chassis], caption="SETUP", key="setup",
                     tone="accent"),
            TabGroup([self._tab_temps, self._tab_scenarios], caption="RESULTS",
                     key="results", tone="dim"),
            TabGroup([self._tab_messages, self._tab_settings, self._tab_help], caption="APP",
                     key="app", tone="neutral"),
        ])
        from fyta.viewer.scenario_setup import SetupEditor
        self.setup_editor = SetupEditor(self, shell_lay)
        self.scenarios_tab.targetChanged.connect(self._refresh_active_result)
        self.scenarios_tab.edited.connect(self._refresh_active_result)
        self.scenarios_tab.computed.connect(self._accept_scenario_base)
        self.scenarios_tab.runningChanged.connect(self._on_scenario_running)
        self.scenarios_tab.stopping.connect(self._solve_dialog_stopping)
        self.scenarios_tab.runEnded.connect(self._on_scenario_ended)
        self._refresh_tab_strip_state()
        self.tabs.currentChanged.connect(lambda _i: self._sync_find_act())
        self._checklist_timer = QTimer(self)
        self._checklist_timer.setSingleShot(True)
        self._checklist_timer.setInterval(150)
        self._checklist_timer.timeout.connect(self.checklist.refresh)
        # The Physical layers panel's state is saved shortly after the last
        # change, so a run of clicks writes the project file once (FYSA's).
        self._layers_save_timer = QTimer(self)
        self._layers_save_timer.setSingleShot(True)
        self._layers_save_timer.setInterval(500)
        self._layers_save_timer.timeout.connect(self._save_project)

    @staticmethod
    def _section_header(title: str, help_text: str) -> QHBoxLayout:
        """Bold sidebar section title with an "ⓘ" help badge (FYPA's)."""
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 6, 0)
        head.setSpacing(3)
        label = QLabel(f"<b>{title}</b>")
        head.addWidget(label, 0, Qt.AlignmentFlag.AlignBottom)
        head.addStretch(1)
        badge = HelpBadge(help_text)
        bold = QFont(label.font())
        bold.setBold(True)
        badge.set_baseline_lift(QFontMetrics(bold).descent() + 1)
        head.addWidget(badge, 0, Qt.AlignmentFlag.AlignBottom)
        return head

    def _collapsible_section(self, side: QVBoxLayout, key: str, title: str,
                             help_text: str, body: QWidget) -> SectionTitle:
        """Add a sidebar section whose title collapses or expands *body*,
        remembered across launches under *key*."""
        from fyta.viewer.prefs import (load_sidebar_section_collapsed,
                                       save_sidebar_section_collapsed)
        expanded = not load_sidebar_section_collapsed(key)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 6, 0)
        head.setSpacing(3)
        glyphs = {"layers": "stack", "features": "pins", "surroundings": "air", "models": "cube"}
        toggle = SectionTitle(title, glyphs[key], expanded)
        head.addWidget(toggle, 0, Qt.AlignmentFlag.AlignVCenter)
        head.addStretch(1)
        badge = HelpBadge(help_text)
        badge.set_baseline_lift(0)
        head.addWidget(badge, 0, Qt.AlignmentFlag.AlignVCenter)
        side.addLayout(head)
        side.addWidget(body)
        body.setVisible(expanded)

        def on_toggled(on: bool) -> None:
            body.setVisible(on)
            save_sidebar_section_collapsed(key, not on)

        toggle.toggled.connect(on_toggled)
        return toggle

    def _build_sidebar(self) -> QWidget:
        w = QWidget()
        side = QVBoxLayout(w)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(6)

        self.layers_panel = LayersPanel()
        self.layers_panel.activeChanged.connect(self._on_layer)
        self.layers_panel.changed.connect(self._on_layers_changed)
        self.layers_section = self._collapsible_section(
            side, "layers", "Physical layers",
            "Copper per layer. The eye shows or hides the layer (Shift+click: only this "
            "layer; again: the rest); the transparency and wire-mesh / solid buttons style "
            "it. Click a row to make that layer the active one (showing it if hidden; "
            "hiding the active layer leaves none active): "
            "drawn on top, and after a "
            "run the layer whose temperatures the 2D view colours (the other shown layers "
            "as outlines in their colours); in 3D it carries the outlines and the hotspot. "
            "The All layers row sets every layer at once.", self.layers_panel)

        side.addSpacing(8)
        self.features_panel = FeaturesPanel()
        self.features_panel.changed.connect(self._on_features_changed)
        self.view.preparingFeatures.connect(self._prepare_features)
        self.view.realisticBuilding.connect(self._on_realistic_building)
        self.view.realisticReady.connect(self._on_realistic_ready)
        self.features_section = self._collapsible_section(
            side, "features", "Board Features",
            "What else the board carries: pads, the overlay (silkscreen), designators, "
            "vias, plated and non-plated holes, the board outline, the copper outline "
            "(the edges of the active layer's copper over the results; on a dense board "
            "hide it, or fade it with its transparency, to see the colours when zoomed "
            "out) and the component outline (each part's outline, hatched, in its status "
            "colour; hidden, only a picked part's shows). In Realistic Board the rows "
            "apply to the visible faces and have their own settings. Hide Solder mask to see the underlying copper and laminate. "
            "In the layer and result views the eye shows a "
            "feature where the Physical layers show their copper (a Top or Bottom feature "
            "while that side's layer is shown; a via or hole where it reaches a shown "
            "layer; the outline and mounting holes whenever on). The swatch picks its colour, the "
            "transparency and wire / solid buttons style it, and the split button gives "
            "the Top and Bottom sides rows of their own. With more than one kind of via "
            "the Vias row lists them; a shown scenario's added vias have a row of their "
            "own. Only the vias and holes and the board, copper and component outlines "
            "show in the relief view.", self.features_panel)

        side.addSpacing(8)
        from fyta.viewer.surroundings_panel import SurroundingsPanel
        self.surroundings_panel = SurroundingsPanel()
        self.surroundings_panel.changed.connect(self._on_surroundings_changed)
        self.surroundings_section = self._collapsible_section(
            side, "surroundings", "Surroundings",
            "What is round the board rather than on it. The air region is the box of air "
            "round the board: the enclosure's inside (Conditions: Enclosure), or in open "
            "air how far round the board the air is solved. In editor mode click one of its "
            "walls to select it and set its clearances, size and faces, or drag a wall "
            "(snapping to the grid; Alt drags freely). Gravity shows which way is down. After "
            "a run with solved air, the air slice shows its temperature on a level plane and "
            "air velocity its movement as arrows on a plane you pick. The "
            "eye shows or hides a row; the swatch, transparency and wire / solid buttons "
            "style it. Click the sliders beside Air velocity to set arrow spacing.",
            self.surroundings_panel)

        side.addSpacing(8)
        from fyta.viewer.chassis_ui import ChassisController
        self.chassis = ChassisController(self)
        self.models_section = self._collapsible_section(
            side, "models", "3D models",
            "Every solid drawn in 3D: an imported model's parts (Import 3D Model…), the "
            "parts' bodies and the heatsinks. The eye shows or hides one (Shift+click: only "
            "this one; again: the rest); the transparency button fades it; a group's buttons "
            "act on every row under it. Click a row to pick the solid out on the board; "
            "double-click to zoom to it. Right-click a model part for its role, material and "
            "properties. After a run each row shows its temperature.", self.chassis.panel)
        # The window as the timer's context: a deleted window drops the call.
        self.view3d_act.toggled.connect(
            lambda _on: QTimer.singleShot(0, self, self.chassis.refresh))

        #: The selected run. A selected but unsolved scenario has no result yet.
        self._pending_parts = []
        self._pending_key = None
        self._shown = None
        self._board_reference_id = None
        #: The colour scheme of the absolute views and of the change view.
        self._cmaps = {"abs": BOARD_CMAP, "change": CHANGE_CMAP}
        # Share one mode model between the canvas menu and the M / Shift+M shortcuts.
        self.mode_combo = QComboBox(w)
        self.mode_combo.hide()
        for key, label, _title, _unit in MODES:
            self.mode_combo.addItem(label, key)
        self._set_modes_available(False)     # before the signal: nothing to redraw yet
        self.mode_combo.currentIndexChanged.connect(self._on_mode)
        self.copper_only = QCheckBox("Copper only")
        self.copper_only.toggled.connect(self._on_copper_only)
        side.addWidget(self.copper_only)
        # Layer spacing (FYPA's fypa/viewer/ui_build.py): 3D only, and not
        # in the ignoring-layers relief (one base: nothing to separate).
        # Dragging stretches the drawn stack (one uniform); the stack is
        # rebuilt once the drag settles, so the part bodies keep their height.
        self.layer_spacing_label = QLabel(f"Layer spacing: {self.view.layer_spacing}×")
        side.addWidget(self.layer_spacing_label)
        self.layer_spacing_slider = QSlider(Qt.Orientation.Horizontal)
        self.layer_spacing_slider.setRange(1, 100)
        self.layer_spacing_slider.setValue(self.view.layer_spacing)
        self.layer_spacing_slider.setToolTip(
            "3D only. 1× draws the board as thick as its stackup; each step adds that "
            "thickness again (1× at start), the copper layers evenly spaced through it. "
            "It is for the eye only: the air region, the 3D models and every result stay "
            "at the stackup's true size.")
        self.layer_spacing_slider.valueChanged.connect(self._on_layer_spacing)
        side.addWidget(self.layer_spacing_slider)
        self._spacing_timer = QTimer(self)
        self._spacing_timer.setSingleShot(True)
        self._spacing_timer.setInterval(60)
        self._spacing_timer.timeout.connect(
            lambda: self.view.set_layer_spacing(self.layer_spacing_slider.value()))
        # Relief view (FYPA's fypa/viewer/ui_build.py, e37b443): 3D only; the
        # height slider only while a relief is on, the axis box only in the
        # ignoring-layers relief.
        self.relief_row = QWidget()
        rl = QHBoxLayout(self.relief_row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(QLabel("Relief (Z):"))
        self.relief_combo = QComboBox()
        self.relief_combo.addItems(["Off", "Per layer", "Ignoring layers"])
        self.relief_combo.setItemData(
            1, "Each layer is raised from its own plane by its value, so the layers keep "
            "their stackup order.", Qt.ItemDataRole.ToolTipRole)
        self.relief_combo.setItemData(
            2, "Every layer is raised from the same base, so a hotter point is always "
            "drawn higher whatever layer it is on.", Qt.ItemDataRole.ToolTipRole)
        self.relief_combo.setToolTip(
            "3D only. Raise each point of the board by its value on the colour scale, so "
            "a hotspot is a peak and the slopes show how fast heat spreads. Height follows "
            "the colour bar: values clamped by the scale's Min / Max clamp the height "
            "too.\n\nPer layer: each layer rises from its own plane.\nIgnoring layers: all "
            "layers rise from one base, so height is the value alone.")
        self.relief_combo.currentIndexChanged.connect(self._on_relief_mode)
        rl.addWidget(self.relief_combo, 1)
        side.addWidget(self.relief_row)
        self.relief_height_label = QLabel(f"Relief height: {self.view.relief_pct}%")
        height_row = QHBoxLayout()
        height_row.addWidget(self.relief_height_label, 1)
        self.relief_height_reset = QPushButton(f"Reset to {RELIEF_DEFAULT_PCT}%")
        self.relief_height_reset.setAccessibleName(
            f"Reset relief height to {RELIEF_DEFAULT_PCT}%")
        self.relief_height_reset.setEnabled(self.view.relief_pct != RELIEF_DEFAULT_PCT)
        themed_style(self.relief_height_reset, lambda t: (
            f"QPushButton {{ background: transparent; color: {t['accent']};"
            " border: 1px solid transparent; padding: 1px 5px; border-radius: 3px; }"
            f"QPushButton:hover {{ background: {t['bg_hover']}; }}"
            f"QPushButton:focus {{ border-color: {t['accent']}; }}"
            f"QPushButton:disabled {{ color: {t['fg_muted']}; }}"))
        height_row.addWidget(self.relief_height_reset)
        side.addLayout(height_row)
        self.relief_height_slider = QSlider(Qt.Orientation.Horizontal)
        self.relief_height_slider.setRange(1, 100)
        self.relief_height_slider.setValue(self.view.relief_pct)
        self.relief_height_slider.setToolTip(
            "Height of the top of the colour scale above the bottom, as a percentage of "
            "the board's larger side.")
        self.relief_height_slider.valueChanged.connect(self._on_relief_height)
        self.relief_height_reset.clicked.connect(
            lambda: self.relief_height_slider.setValue(RELIEF_DEFAULT_PCT))
        side.addWidget(self.relief_height_slider)
        from fyta.viewer.prefs import load_show_relief_axis
        self.relief_axis_box = QCheckBox("Show relief axis")
        self.relief_axis_box.setChecked(load_show_relief_axis())
        self.view.relief_axis_on = self.relief_axis_box.isChecked()
        self.relief_axis_box.setToolTip(
            "Stand a ruler beside the board that shows what value each height is. It runs "
            "from the colour scale's Min to its Max in the colour bar's unit, and moves to "
            "whichever corner keeps it clear of the board as you turn it. Ignoring layers "
            "relief only. Remembered across launches.")
        self.relief_axis_box.toggled.connect(self._on_relief_axis)
        side.addWidget(self.relief_axis_box)
        self._marker_timer = QTimer(self)
        self._marker_timer.setSingleShot(True)
        self._marker_timer.setInterval(120)
        self._marker_timer.timeout.connect(self.view.push_markers)
        self._sync_relief_controls()

        side.addSpacing(8)
        self.scale = ScaleController()
        self.scale.setLogVisible(False)
        self.scale.setColormap(self._cmaps["abs"])
        self.scale.rangeChanged.connect(self._on_scale_range)
        self.scale.colormapChanged.connect(self._on_cmap)
        side.addWidget(self.scale)
        # The solved air's velocity arrows have their own scale, shown with
        # them (Surroundings: Air velocity).
        self.speed_scale = ScaleController()
        self.speed_scale.title_label.setText("<b>Air speed</b>")
        self.speed_scale.setLogVisible(False)
        self.speed_scale.setColormap(self.view.speed_cmap)
        self.speed_scale.cmap_combo.setToolTip("Colour scheme for the air velocity arrows")
        self.speed_scale.bar.setToolTip("The air velocity arrows' colours and lengths: drag "
                                        "an end handle to narrow the range, or double-click "
                                        "it to type a value.")
        self.speed_scale.rangeChanged.connect(self._on_speed_range)
        self.speed_scale.colormapChanged.connect(self._on_speed_cmap)
        self.speed_scale.setVisible(False)
        side.addWidget(self.speed_scale)
        self._apply_canvas_colours()

        # Keep spare height below the controls so each heading stays with its panel.
        side.addStretch(1)
        return w

    def _build_settings_tab(self) -> QWidget:
        """The app's settings: pages behind a list on the left, as the
        Conditions tab, each row saying how its page is set."""
        from fyta.viewer.page_list import PagedTab
        from fyta.viewer.prefs import load_show_setup_chooser, save_show_setup_chooser
        tab = PagedTab()

        lay = tab.add_page("appearance", "Appearance")
        f = self.appearance_form = QFormLayout()
        lay.addLayout(f)
        self.theme_combo, self.scheme_combo = add_theme_controls(f)
        from fyta.viewer.prefs import load_air_arrows_3d
        self.arrow_style_combo = QComboBox()
        self.arrow_style_combo.addItems(["Flat", "3D"])
        self.arrow_style_combo.setCurrentIndex(1 if load_air_arrows_3d() else 0)
        self.arrow_style_combo.setToolTip(
            "How the 3D view draws the air velocity arrows (Surroundings: Air velocity). "
            "Flat: each arrow as lines. 3D: solid, a cylinder for its shaft and a cone for "
            "its head, shaded so it reads from any angle. The plan view draws them flat. "
            "Remembered across launches.")
        self.arrow_style_combo.currentIndexChanged.connect(self._on_arrow_style)
        f.addRow("Air velocity arrows", self.arrow_style_combo)
        # The realistic board's colours (View > Realistic Board).
        from fyta.viewer import realistic as rl
        from fyta.viewer.prefs import load_realistic_look
        look = load_realistic_look()
        self.realistic_combos = {}
        for attr, label, table, tip in (
                ("mask", "Solder mask", rl.MASK_COLOURS,
                 "The realistic board's solder mask colour (View > Realistic Board)."),
                ("finish", "Surface finish", rl.FINISHES,
                 "How bare copper is finished where the mask is open, on the realistic "
                 "board: ENIG gold, HASL silver or bare copper."),
                ("silk", "Silkscreen", rl.SILK_COLOURS,
                 "The realistic board's silkscreen colour.")):
            combo = QComboBox()
            for key, text, _c in table:
                combo.addItem(text, key)
            combo.setCurrentIndex(max(0, combo.findData(getattr(look, attr))))
            combo.setToolTip(plain(tip + " Remembered across launches."))
            combo.currentIndexChanged.connect(lambda _i: self._on_realistic_look())
            self.realistic_combos[attr] = combo
            f.addRow(label, combo)
        lay.addStretch(1)

        lay = tab.add_page("units", "Units")
        self._build_units_form(lay)
        lay.addStretch(1)

        lay = tab.add_page("startup", "Start-up")
        self.setup_chooser_check = QCheckBox(
            "Show the setup chooser when a design has no part powers")
        self.setup_chooser_check.setChecked(load_show_setup_chooser())
        self.setup_chooser_check.setToolTip(
            "When checked, opening a design in which no part has a power opens the "
            "chooser of ways to enter them. Design > Set up part powers… opens it either "
            "way. Persists across launches.")
        self.setup_chooser_check.toggled.connect(
            lambda on: save_show_setup_chooser(bool(on)))
        self.setup_chooser_check.toggled.connect(lambda _on: self._show_settings_status())
        lay.addWidget(self.setup_chooser_check)
        lay.addStretch(1)

        lay = tab.add_page("tips", "Help tips")
        self._build_help_tips_page(lay)
        lay.addStretch(1)

        lay = tab.add_page("variant", "Assembly variant")
        f = QFormLayout()
        lay.addLayout(f)
        self.variant_combo = QComboBox()
        self.variant_combo.activated.connect(self._on_variant)
        f.addRow("Variant", self.variant_combo)
        note = QLabel("Which of the design's assembly variants is fitted: parts it leaves "
                      "out carry no power and no body. Kept in the design's project file, "
                      "not for the app; empty while no design is open.")
        note.setWordWrap(True)
        themed_style(note, lambda t: f"QLabel {{ color: {t['fg_label']}; }}")
        f.addRow(note)
        lay.addStretch(1)

        lay = tab.add_page("import", "Part import")
        lay.addWidget(self._build_ic_designators_box())
        lay.addWidget(self._build_spread_names_box())
        lay.addWidget(self._build_import_headings_box())
        lay.addStretch(1)

        lay = tab.add_page("share", "Share settings")
        self._build_settings_file_form(lay)
        lay.addStretch(1)

        from fyta.viewer.update_ui import add_update_controls
        lay = tab.add_page("updates", "Updates")
        f = QFormLayout()
        lay.addLayout(f)
        self.update_channel_combo = add_update_controls(f, self)
        self.update_channel_combo.currentIndexChanged.connect(
            lambda _i: self._show_settings_status())
        lay.addStretch(1)

        # Another window may have changed a setting: look again when shown.
        self.tabs.currentChanged.connect(
            lambda _i: self.tabs.currentWidget() is tab and self.help_tips_changed())
        self.settings_tab = tab
        self._show_settings_status()
        return tab

    def _show_settings_status(self) -> None:
        """A word beside each Settings page's name on how it is set."""
        tab = getattr(self, "settings_tab", None)
        if tab is None:
            return
        from fyta import display_units as du
        from fyta.viewer.update_ui import update_settings_status
        u = du.current()
        variant = ""
        if self.project is not None and self.variant_combo.count():
            value = self.variant_combo.currentData()
            variant = ("design default" if value is None else
                       "none" if value == "" else str(value))
        tab.set_status({
            "appearance": current_theme_mode()
                          + (", blue" if current_colour_scheme() == "blue" else "")
                          + ("" if self.view.arrows_3d else ", flat arrows"),
            "units": ("imperial" if u.distance == du.IMPERIAL else "metric")
                     + ", " + self.temperature_units.currentText(),
            "startup": "chooser " + ("on" if self.setup_chooser_check.isChecked() else "off"),
            "tips": self._help_tips_status(),
            "variant": variant,
            "import": "edited" if self._import_lists_edited() else "defaults",
            "updates": update_settings_status(),
        })

    def _build_help_tips_page(self, lay: QVBoxLayout) -> None:
        """Settings > Help tips: tips on or off, and the hidden ones, each
        with Show again (fyta.viewer.help_tips)."""
        from fyta.viewer import help_tips as ht
        from fyta.viewer.toggle_switch import ToggleSwitch
        self.help_tips_switch = ToggleSwitch("Show help tips")
        self.help_tips_switch.setChecked(ht.tips_on())
        self.help_tips_switch.toggled.connect(lambda on: ht.set_tips_on(self, on))
        lay.addWidget(self.help_tips_switch, 0, Qt.AlignmentFlag.AlignLeft)
        note = QLabel("Notes on how to use FYTA, shown as you reach each part of it. Off, "
                      "no tips show; status messages and errors still do. Kept for the "
                      "app, not the project.")
        note.setWordWrap(True)
        themed_style(note, lambda t: f"QLabel {{ color: {t['fg_label']}; }}")
        lay.addWidget(note)
        lay.addSpacing(6)
        self.hidden_tips_title = QLabel("Hidden tips")
        lay.addWidget(self.hidden_tips_title)
        self.hidden_tips_box = QFrame()
        self.hidden_tips_box.setObjectName("hiddenTips")
        themed_style(self.hidden_tips_box, lambda t: (
            f"QFrame#hiddenTips {{ background: {t['bg_input']}; "
            f"border: 1px solid {t['border']}; border-radius: 4px; }}"))
        self._hidden_tips_rows = QVBoxLayout(self.hidden_tips_box)
        self._hidden_tips_rows.setContentsMargins(10, 6, 6, 6)
        self._hidden_tips_rows.setSpacing(4)
        lay.addWidget(self.hidden_tips_box)
        self.show_all_tips_btn = QPushButton("Show all tips again")
        self.show_all_tips_btn.setToolTip("Show every hidden tip again")
        self.show_all_tips_btn.clicked.connect(lambda: ht.unhide_all(self))
        lay.addWidget(self.show_all_tips_btn, 0, Qt.AlignmentFlag.AlignLeft)
        self._fill_hidden_tips()

    def _fill_hidden_tips(self) -> None:
        from fyta.viewer import help_tips as ht
        from fyta.viewer.prefs import load_hidden_tips
        rows = self._hidden_tips_rows
        while rows.count():
            item = rows.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.hide()
                w.deleteLater()     # its Show again button may be the caller
        keys = ht.hidden_tips()
        self.hidden_tips_title.setText(f"Hidden tips ({len(keys)})" if keys else "Hidden tips")
        if not keys:
            none = QLabel("No tip is hidden.")
            themed_style(none, lambda t: f"QLabel {{ color: {t['fg_dim']}; border: none; }}")
            rows.addWidget(none)
        for key in keys:
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(12)
            text = QLabel(ht.TIPS[key].text)
            text.setWordWrap(True)
            text.setStyleSheet("QLabel { border: none; background: transparent; }")
            h.addWidget(text, 1)
            again = QPushButton("Show again")
            again.setObjectName(f"showTip_{key}")
            again.clicked.connect(lambda _c=False, k=key: ht.unhide_tip(self, k))
            h.addWidget(again, 0, Qt.AlignmentFlag.AlignVCenter)
            rows.addWidget(row)
        self.show_all_tips_btn.setEnabled(bool(load_hidden_tips()))

    def help_tips_changed(self) -> None:
        """Bring Settings > Help tips up to date with the saved tip settings
        (a tip hidden from its card, or another window)."""
        from fyta.viewer import help_tips as ht
        switch = getattr(self, "help_tips_switch", None)
        if switch is not None:
            switch.blockSignals(True)
            switch.setChecked(ht.tips_on())
            switch.blockSignals(False)
            switch.update()
            self._fill_hidden_tips()
        self._show_settings_status()

    @staticmethod
    def _help_tips_status() -> str:
        from fyta.viewer import help_tips as ht
        if not ht.tips_on():
            return "off"
        n = len(ht.hidden_tips())
        return f"on, {n} hidden" if n else "on"

    @staticmethod
    def _import_lists_edited() -> bool:
        """True when an IC designator, spread row or heading list is not the
        built-in one."""
        from fyta.importers.part_data import clean_headings, default_headings
        from fyta.viewer.prefs import (
            DEFAULT_IC_DESIGNATORS,
            default_spread_names,
            load_ic_designators,
            load_import_headings,
            load_spread_names,
        )
        if load_ic_designators() != list(DEFAULT_IC_DESIGNATORS):
            return True
        if [k.lower() for k in load_spread_names()] != \
                [d.lower() for d in default_spread_names()]:
            return True
        return clean_headings(load_import_headings()) != clean_headings(default_headings())

    def _build_settings_file_form(self, lay: QVBoxLayout) -> None:
        """Export Settings / Import Settings, to share the other settings with
        another computer or user (also on the File menu)."""
        note = QLabel("Save these settings to a file, or read them from one, to use the same "
                      "settings on another computer or across a team. Theme, units, table "
                      "export, 3D view options, IC designators, spread power rows and import "
                      "heading names; not recent designs or the assembly variant. You see "
                      "what an import changes before it does.")
        note.setWordWrap(True)
        themed_style(note, lambda t: f"QLabel {{ color: {t['fg_label']}; }}")
        lay.addWidget(note)
        row = QHBoxLayout()
        btn = QPushButton("Export Settings…")
        btn.clicked.connect(self._on_export_settings)
        row.addWidget(btn)
        btn = QPushButton("Import Settings…")
        btn.clicked.connect(self._on_import_settings)
        row.addWidget(btn)
        row.addStretch(1)
        lay.addLayout(row)

    def _settings_start_dir(self) -> str:
        return str(self.design.parent) if self.design else ""

    def _on_export_settings(self) -> None:
        from fyta.viewer.settings_file_dialog import export_settings_interactive
        path = export_settings_interactive(self, self._settings_start_dir())
        if path is not None:
            self.statusBar().showMessage(f"Settings exported to {path}", 6000)
            log.info("Settings exported to %s", path)

    def _on_import_settings(self) -> None:
        from fyta.viewer.settings_file_dialog import import_settings_interactive
        done = import_settings_interactive(self, self._settings_start_dir())
        if done is None:
            return
        self.apply_saved_prefs()
        self.statusBar().showMessage(f"Imported {len(done)} setting(s)", 6000)
        log.info("Imported %d setting(s): %s", len(done), ", ".join(done))

    def apply_saved_prefs(self) -> None:
        """Show the saved preferences again after they changed underneath
        (Import Settings). Units and the import headings follow by themselves."""
        from fyta.viewer.prefs import (
            load_colour_scheme,
            load_theme_mode,
            load_air_arrows_3d,
            load_ic_designators,
            load_model_colours,
            load_orthographic_3d,
            load_show_board_origin,
            load_show_relief_axis,
            load_show_scale_bar,
            load_show_setup_chooser,
        )
        mode, scheme = load_theme_mode(), load_colour_scheme()
        if (mode, scheme) != (current_theme_mode(), current_colour_scheme()):
            switch_theme(mode, scheme)
            sync_theme_controls(self.theme_combo, self.scheme_combo)
        from fyta.viewer.prefs import load_toolbar_captions
        self.view_toolbar.labels.setChecked(load_toolbar_captions())
        self.ortho_act.setChecked(load_orthographic_3d())
        self.model_colours_act.setChecked(load_model_colours())
        self.arrow_style_combo.setCurrentIndex(1 if load_air_arrows_3d() else 0)
        self.relief_axis_box.setChecked(load_show_relief_axis())
        self._set_show_board_origin(load_show_board_origin())
        self._set_show_scale_bar(load_show_scale_bar())
        self.editor.grid.reload()
        check = getattr(self, "setup_chooser_check", None)
        if check is not None:
            check.blockSignals(True)
            check.setChecked(load_show_setup_chooser())
            check.blockSignals(False)
        self.help_tips_changed()
        editor = getattr(self, "ic_designators_editor", None)
        if editor is not None:
            editor.blockSignals(True)
            editor.set_items(load_ic_designators())
            editor.blockSignals(False)
        editor = getattr(self, "spread_names_editor", None)
        if editor is not None:
            from fyta.viewer.prefs import load_spread_names
            editor.blockSignals(True)
            editor.set_items(load_spread_names())
            editor.blockSignals(False)
        self._show_settings_status()

    def _build_units_form(self, lay: QVBoxLayout) -> None:
        """What numbers are shown and typed in, for the app (the project file
        stays SI). Every field, table, the colour scale and the report follow."""
        from fyta import display_units as du
        f = QFormLayout()
        lay.addLayout(f)
        self.distance_units = QComboBox()
        self.distance_units.addItem("Metric (mm, µm, m/s, m³/h, Pa)", du.METRIC)
        self.distance_units.addItem("Imperial (mil, in, LFM, CFM, inH2O)", du.IMPERIAL)
        self.distance_units.setToolTip(
            "Lengths and air. Imperial: features, coordinates and thicknesses in mil; "
            "boxes, ducts, heatsinks and channels in inches; air speed in LFM (ft/min), "
            "flow in CFM, pressure in inH2O. A value typed with its unit (10mil, 0.5in, "
            "1oz, 200 LFM) is read in that unit whatever is shown.")
        self.temperature_units = QComboBox()
        self.temperature_units.addItem("°C", du.CELSIUS)
        self.temperature_units.addItem("°F", du.FAHRENHEIT)
        self.temperature_units.addItem("K", du.KELVIN)
        self.temperature_units.setToolTip(
            "Temperatures; rises and changes follow (K with °C or K, °F with °F), and so "
            "do thermal resistances (°C/W, °F/W, K/W). A value typed with its unit (77F, "
            "300 K) is read in that unit.")
        u = du.current()
        self.distance_units.setCurrentIndex(max(self.distance_units.findData(u.distance), 0))
        self.temperature_units.setCurrentIndex(
            max(self.temperature_units.findData(u.temperature), 0))
        self.distance_units.currentIndexChanged.connect(self._on_units_picked)
        self.temperature_units.currentIndexChanged.connect(self._on_units_picked)
        f.addRow("Distance", self.distance_units)
        f.addRow("Temperature", self.temperature_units)
        note = QLabel("For FYTA, not the project: project files keep SI values (mm, °C).")
        note.setWordWrap(True)
        themed_style(note, lambda t: f"QLabel {{ color: {t['fg_label']}; }}")
        f.addRow(note)

    def _on_units_picked(self, _index: int = 0) -> None:
        from fyta import display_units as du
        from fyta.viewer.prefs import save_units
        d = str(self.distance_units.currentData())
        t = str(self.temperature_units.currentData())
        save_units(d, t)
        du.set_units(d, t)          # -> every window's _on_units_changed

    def _on_units_changed(self) -> None:
        """The units changed (here or in another window): show everything in
        the new ones. Fields follow by themselves; tables and texts refill."""
        from fyta import display_units as du
        u = du.current()
        for combo, val in ((self.distance_units, u.distance),
                           (self.temperature_units, u.temperature)):
            k = combo.findData(val)
            if k >= 0 and k != combo.currentIndex():
                combo.blockSignals(True)
                combo.setCurrentIndex(k)
                combo.blockSignals(False)
        self._show_settings_status()
        self.view.viewer.set_scale_bar_imperial(u.distance == du.IMPERIAL)
        self.view.units_changed()
        self._update_scale(reset=True)
        self._on_speeds(*self.view.speeds_shown)
        if self.project is None:
            return
        self.setup_editor.reload()
        self.scenarios_tab.units_changed()
        if self.view.analysis is not None:
            self.temps_tab.show_analysis(self.view.analysis)
        if self.analysis is not None:
            self._results_note = self._run_summary(self.analysis)   # in the new units
            if not self._stale:
                self._refresh_run_button(self._results_note)
        self._fill_part_list()
        if getattr(self, "editor", None) is not None:
            self.editor.units_changed()

    def _build_ic_designators_box(self) -> QGroupBox:
        """Which designators the Parts tab's "ICs only" filter keeps, as FYPA's
        Capacitor part number box. Saved for the app straight away."""
        from fyta.viewer.fypa_copies.string_list_editor import StringListEditor
        from fyta.viewer.prefs import (
            DEFAULT_IC_DESIGNATORS,
            load_ic_designators,
            save_ic_designators,
        )
        g = QGroupBox("IC designators")
        lay = QVBoxLayout(g)
        note = QLabel("Designators the Parts tab's \"ICs only\" filter keeps. Case "
                      "insensitive; ? stands for the number (U? is U1, U12 ...), * for "
                      "any text.")
        note.setWordWrap(True)
        themed_style(note, lambda t: f"QLabel {{ color: {t['fg_label']}; }}")
        lay.addWidget(note)
        editor = StringListEditor(load_ic_designators(), defaults=DEFAULT_IC_DESIGNATORS,
                                  placeholder="Designator, e.g. Q?", parent=g)
        editor.list.setMinimumHeight(110)
        editor.list.setMaximumHeight(180)
        # Back on the defaults: forget the saved list so a later change to the
        # built-in list reaches this user too.
        editor.changed.connect(lambda keys: save_ic_designators(
            None if list(keys) == list(DEFAULT_IC_DESIGNATORS) else keys))
        editor.changed.connect(lambda _keys: self._show_settings_status())
        self.ic_designators_editor = editor
        lay.addWidget(editor, 0, Qt.AlignmentFlag.AlignLeft)
        return g

    def _build_spread_names_box(self) -> QGroupBox:
        """Which designator cells Import Part Data (and a paste into the
        Parts tab) reads as the spread power. Saved for the app straight
        away."""
        from fyta.viewer.fypa_copies.string_list_editor import StringListEditor
        from fyta.viewer.prefs import default_spread_names, load_spread_names, save_spread_names
        g = QGroupBox("Spread power rows")
        lay = QVBoxLayout(g)
        note = QLabel("Rows of an imported sheet whose designator is one of these are not a "
                      "part: their power, added up, is the spread power (the low-power parts' "
                      "heat as one figure, spread over the board). Case, spaces and "
                      "punctuation are ignored.")
        note.setWordWrap(True)
        themed_style(note, lambda t: f"QLabel {{ color: {t['fg_label']}; }}")
        lay.addWidget(note)
        defaults = default_spread_names()
        editor = StringListEditor(load_spread_names(), defaults=defaults,
                                  placeholder="Row name, e.g. PASSIVES", parent=g)
        editor.list.setMinimumHeight(110)
        editor.list.setMaximumHeight(180)
        editor.changed.connect(lambda keys: save_spread_names(
            None if [k.lower() for k in keys] == [d.lower() for d in defaults] else keys))
        editor.changed.connect(lambda _keys: self._show_settings_status())
        self.spread_names_editor = editor
        lay.addWidget(editor, 0, Qt.AlignmentFlag.AlignLeft)
        return g

    def _build_import_headings_box(self) -> QGroupBox:
        """The headings Import Part Data reads a sheet by. Saved for the app
        straight away; the import window opens the same lists."""
        from fyta.viewer.import_headings import HELP_TEXT, HeadingNamesEditor
        g = QGroupBox("Import heading names")
        lay = QVBoxLayout(g)
        note = QLabel(HELP_TEXT)
        note.setWordWrap(True)
        themed_style(note, lambda t: f"QLabel {{ color: {t['fg_label']}; }}")
        lay.addWidget(note)
        self.import_headings_editor = HeadingNamesEditor(g)
        self.import_headings_editor.changed.connect(self._show_settings_status)
        lay.addWidget(self.import_headings_editor)
        return g

    def _install_hotkeys(self) -> None:
        self._shortcuts = []
        for key, slot in (("2", lambda: self.view3d_act.setChecked(False)),
                          ("3", lambda: self.view3d_act.setChecked(True)),
                          ("Z", self._hotkey_toggle_relief),
                          ("P", lambda: self.editor.arm_place()),
                          ("C", lambda: self.editor.arm_copper()),
                          ("G", lambda: self.editor.toggle_grid()),
                          ("Shift+B", lambda: self.editor.toggle_panel()),
                          ("M", lambda: self._cycle_mode(+1)),
                          ("Shift+M", lambda: self._cycle_mode(-1)),
                          ("F3", lambda: self._find_step(+1)),
                          ("Shift+F3", lambda: self._find_step(-1)),
                          ("Escape", self._on_escape)):
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(slot)
            self._shortcuts.append(sc)

    def _cycle_mode(self, step: int) -> None:
        """The next (*step* +1) or previous (-1) Mode, wrapping (FYPA's),
        passing over the greyed-out ones."""
        c = self.mode_combo
        count = c.count()
        if not count or not c.isEnabled():
            return
        i = c.findData(self.view.field_mode)
        comparing = self.view.mode in (MODE_SWIPE, MODE_CHANGE)
        for _ in range(count - 1):
            i = (i + step) % count
            field = c.itemData(i)
            if field not in (MODE_SWIPE, MODE_CHANGE) and self._mode_enabled(i):
                self._choose_board_mode(field, self.view.mode if comparing and field != MODE_COPPER else "")
                return

    # --- sidebar collapse / resize (FYPA's) -------------------------------------------

    def _toggle_sidebar(self) -> None:
        was_visible = self.sidebar.isVisible()
        self.sidebar.setVisible(not was_visible)
        self._sidebar_toggle_btn.setCollapsed(was_visible)

    def _on_sidebar_resized_by(self, delta_px: int) -> None:
        start = getattr(self, "_sidebar_drag_start_w", self._SIDEBAR_DEFAULT_W)
        w = max(self._SIDEBAR_MIN_W, min(self._SIDEBAR_MAX_W, start + int(delta_px)))
        self._sidebar_requested_w = w
        self._sidebar_widget.setFixedWidth(w)
        self.sidebar.setFixedWidth(w + self._SIDEBAR_SCROLLBAR_W)

    # --- tab strip state ----------------------------------------------------------------

    def _refresh_tab_strip_state(self) -> None:
        strip = getattr(self, "_tab_strip", None)
        if strip is None:
            return
        # The results say which air model made them: from the run, not the
        # setting, so a run that fell back to the correlations says so.
        analysis = self.view.analysis
        if analysis is None:
            caption = ("RESULTS - NOT RUN YET", "dim")
        else:
            quality = analysis.air_quality
            # The strip spans two tabs. Give warnings room at small widths.
            if not quality:
                caption = (("RESULTS (CORRELATIONS) - OUT OF DATE", "warn") if self._stale
                           else ("RESULTS (CORRELATIONS)", "ok"))
            elif self._stale:
                caption = (f"{quality.upper()} AIR · OUT OF DATE", "warn")
            elif analysis.air_unresolved:
                caption = (f"{quality.upper()} · NO PCB CELLS", "warn")
            elif analysis.air_unsettled or not analysis.result.converged:
                caption = (f"{quality.upper()} AIR · UNSETTLED", "warn")
            elif quality == "draft":
                caption = ("DRAFT · REDUCED ACCURACY", "warn")
            else:
                caption = (f"RESULTS ({quality.upper()} AIR)", "ok")
        strip.set_group_caption("results", *caption)
        strip.set_group_caption("views", "VIEWS", "accent", caption[1])
        strip.set_tab_pending(self._tab_temps, analysis is None)
        self.temps_tab.set_stale(analysis is not None and self._stale)
        if analysis is None:
            strip.set_tab_state(self._tab_temps, "", "Not run yet: press Run (F5).")
        elif self._stale:
            strip.set_tab_state(self._tab_temps, "stale", "Shows results from before a setup "
                                "change (parts, stackup or conditions): run again.")
        else:
            strip.set_tab_state(self._tab_temps, "", "\n".join(analysis.air_warnings))

    def _mark_stale(self) -> None:
        """After a setup change: the results are out of date, unless the
        setup is back to the one they were solved for (an air model chosen
        and then chosen back, say), when they are up to date again."""
        if self.analysis is not None:
            same = False
            if self._results_setup is not None:
                try:
                    same = (solve_cache.setup_key(self.board, self.project, normalise=True)
                            == self._results_setup)
                except Exception as e:  # noqa: BLE001 - out of date, to be safe
                    log.warning("Couldn't compare the setup with the run's (%s).", e)
            self._stale = not same
            self._refresh_run_button(
                self._results_note if same
                else "The setup changed: the results are out of date.")
        else:
            self._refresh_air_chip()        # a 3D model switched on or off
        self.scenarios_tab.clear_results()
        if self.editing_scenario is not None:
            self.setup_editor.reload()
        self._refresh_tab_strip_state()
        self._checklist_timer.start()

    def _on_checklist_count(self, n: int) -> None:
        self.tabs.setTabText(self._tab_checklist, f"Checklist ({n})" if n else "Checklist")
        self._tab_strip.set_tab_state(
            self._tab_checklist, "",
            f"{n} item(s) of high or medium priority open: results rest on defaults until "
            "they are set." if n else "Every result has what it needs.")

    def _go_to_tab(self, name: str, page: str = "") -> None:
        """Show the tab called *name*; *page*, for a tab with pages
        (Conditions), the page of it to open."""
        tabs = {"Board": self.board_page, "Parts": self.parts_tab,
                "Stackup": self.stackup_tab, "Conditions": self.conditions_tab,
                "Temperatures": self.temps_tab, "Scenarios": self.scenarios_tab,
                "3D Model": self.chassis.tab}
        tab = tabs.get(name)
        if tab is not None:
            self.tabs.setCurrentWidget(tab)
        if page and tab is self.conditions_tab:
            self.conditions_tab.show_page(page)

    # ======================================================================
    # Opening a design
    # ======================================================================

    def _on_open(self, clean: bool = False) -> None:
        start = str(self._project_file().parent) if self.design else ""
        path, _ = QFileDialog.getOpenFileName(self, "Open Design", start, DESIGN_FILTER)
        if path:
            self.open_design(Path(path), clean=clean)

    def _reload(self, clean: bool) -> None:
        """Reload Design (*clean*) and the design watch: the setup is kept."""
        if self.design is not None:
            self.open_design(self.design, clean=clean, project_path=self.project_path,
                             reset_setup=False)

    def _quit_app(self) -> None:
        from fyta.viewer.launcher import quit_app
        quit_app()

    def _close_to_launcher(self) -> None:
        from fyta.viewer.launcher import close_to_launcher
        close_to_launcher(self)

    def open_design(self, path: Path, clean: bool = False,
                    project_path: Path | None = None,
                    reset_setup: bool | None = None) -> None:
        """Open a design, or a project file (``.fyta``) saved anywhere: then
        its design, with that file as the project file. *project_path*: a
        project file for *path* other than the one beside it.

        *clean* reads the design again without the caches and the last run.
        *reset_setup* (by default the same as *clean*: Open Design (Clean))
        also sets the project file beside the design aside as a ``.bak``, so
        the design opens with no setup. A project file saved elsewhere, or a
        Gerber design (its own project file), is kept."""
        if reset_setup is None:
            reset_setup = clean
        path = Path(path)
        if not self._shares_allowed(path, project_path):
            return
        if project_path is None and path.is_file() and is_setup_file(path):
            design = self._design_for_setup_file(path)
            if design is None:
                return
            path, project_path = design, path
        if project_path is not None and is_default_project_path(path, project_path):
            project_path = None
        if not is_design_path(path) or not path.exists():
            QMessageBox.warning(self, "FYTA", plain(f"Not a design FYTA can open:\n{path}"))
            return
        if self._thread is not None:
            self.statusBar().showMessage("Still loading the previous design…", 4000)
            return
        self.stop()
        self._flush_layers_save()
        thread = QThread(self)
        worker = _LoadWorker(path, clean, project_path, reset_setup=reset_setup)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.done.connect(self._on_load_done)
        worker.failed.connect(self._on_load_failed)
        worker.done.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(self._on_load_thread_finished)
        self._thread, self._worker = thread, worker
        self._pending_path = path
        self._pending_project_path = project_path
        self._open_load_dialog(worker, path, clean)
        thread.start()

    def _shares_allowed(self, path: Path, project_path: Path | None) -> bool:
        """Ask before a setup's links make Windows sign in to a server, once
        for each server's share. False: don't open the design."""
        from fyta.project_file import fallback_path_for, legacy_project_path_for, other_shares
        from fyta.safe_paths import allow_share
        from fyta.viewer.prefs import load_allowed_shares, save_allowed_share
        for share in load_allowed_shares():
            allow_share(share)
        if project_path is not None:
            files = [project_path]
        else:
            files = [project_path_for(path), legacy_project_path_for(path),
                     fallback_path_for(path)]
        for file in files:
            for share in other_shares(file):
                if QMessageBox.question(
                        self, "Files on another computer",
                        plain(f"{file.name} names files on this server:\n\n{share}\n\n"
                              "Windows signs in to it with your account when the design "
                              "opens. Open the design only if you know this server.\n\n"
                              "Open it, and don't ask about this server again?"),
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                        QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                    return False
                allow_share(share)
                save_allowed_share(share)
        return True

    def _design_for_setup_file(self, setup: Path) -> Path | None:
        """The design a project file saved anywhere belongs to. When it is
        not where the file says (a file someone sent), ask where it is and
        note the answer in the file. None: not opened."""
        from fyta.project_file import design_of
        try:
            design = design_of(setup)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "FYTA", plain(f"Could not read {setup.name}: {e}"))
            return None
        if design is not None and design.is_file():
            return design
        named = f"names {design.name}, which is not at\n{design.parent}" if design else \
            "doesn't name its design"
        box = QMessageBox(QMessageBox.Icon.Question, "Find the Design",
                          plain(f"{setup.name} {named}.\n\nFind the design it belongs to?"),
                          QMessageBox.StandardButton.Open | QMessageBox.StandardButton.Cancel,
                          self)
        if box.exec() != QMessageBox.StandardButton.Open:
            return None
        start = str(setup.parent)
        filt = ("Designs (*.PrjPcb *.PcbDoc *.kicad_pcb *.kicad_pro *.brd);;"
                + (f"{design.name} ({design.name})" if design else "All files (*)"))
        picked, _ = QFileDialog.getOpenFileName(self, f"Find the Design for {setup.name}",
                                                start, filt)
        if not picked:
            return None
        picked_path = Path(picked)
        try:
            pf = ProjectFile.load(setup)
            pf.design_path = str(picked_path.resolve())
            pf.save(setup)
        except (OSError, ValueError) as e:
            log.warning("Couldn't note the design's new place in %s (%s).", setup, e)
        return picked_path

    def _open_load_dialog(self, worker: _LoadWorker, path: Path, clean: bool) -> None:
        """FYPA's import dialog (fypa/viewer/project_open.py, 'Loading project'):
        the stage with its time, the total elapsed time and Cancel."""
        from fyta.viewer.fypa_copies.solve_progress import _SolveProgressUpdater
        title = "Loading project (clean)" if clean else "Loading project"
        text = (f"Loading {path.name} (ignoring cache)…" if clean
                else f"Loading {path.name}…")
        dlg = self._progress_dialog(title, text, self._cancel_load)
        self._load_dialog = dlg
        self._load_updater = _SolveProgressUpdater(dlg, worker, self)

    def _close_load_dialog(self) -> None:
        dlg = getattr(self, "_load_dialog", None)
        upd = getattr(self, "_load_updater", None)
        self._load_dialog = self._load_updater = None
        if upd is not None:
            upd.stop()
            upd.deleteLater()
        if dlg is not None:
            dlg.canceled.disconnect(self._cancel_load)
            dlg.hide()
            dlg.deleteLater()

    def _cancel_load(self) -> None:
        """Cancel on the loading dialog: forget the load (it finishes in the
        background, and its result is dropped)."""
        if self._worker is not None:
            self._worker.cancel = True
        self._close_load_dialog()
        log.info("Loading %s cancelled", getattr(self, "_pending_path", "?"))

    def wait_loaded(self, timeout_ms: int = 300000) -> bool:
        """Block (processing events) until a load finishes. For tests."""
        return self._wait(lambda: self._thread is None, timeout_ms)

    def wait_solved(self, timeout_ms: int = 300000) -> bool:
        """Block (processing events) until a run finishes. For tests."""
        return self._wait(lambda: self._solve_thread is None, timeout_ms)

    @staticmethod
    def _wait(done, timeout_ms: int) -> bool:
        import time
        end = time.monotonic() + timeout_ms / 1000
        while not done() and time.monotonic() < end:
            QApplication.processEvents()
            time.sleep(0.01)
        return done()

    def _on_load_thread_finished(self) -> None:
        self._close_load_dialog()
        if self._thread is not None:
            self._thread.deleteLater()
        if self._worker is not None:
            self._worker.deleteLater()
        self._thread = None
        self._worker = None

    def _on_load_failed(self, msg: str) -> None:
        self._close_load_dialog()
        path = getattr(self, "_pending_path", None)
        log.error("Could not open %s: %s", path or "?", msg)
        if self._worker is not None and self._worker.cancel:
            return
        box = QMessageBox(QMessageBox.Icon.Critical, "Loading project",
                          plain(f"Could not open {path.name if path else 'the design'}.\n\n{msg}"
                          "\n\nMessages has the details."),
                          QMessageBox.StandardButton.Ok, self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    def _on_load_done(self, res: _Loaded) -> None:
        if self._worker is not None and self._worker.cancel:
            return
        self.show_loaded(self._pending_path, res.board, res.project, res.copper,
                         res.features, res.restored,
                         project_path=getattr(self, "_pending_project_path", None),
                         set_aside=res.set_aside)
        self._close_load_dialog()

    def show_loaded(self, path: Path, board: Board, project: ProjectFile,
                    copper: BoardCopper, features: BoardFeatures | None = None,
                    restored: solve_cache.Restored | None = None,
                    project_path: Path | None = None,
                    set_aside: list[Path] | None = None) -> None:
        from fyta.thermal.build import board_outline
        self._flush_layers_save()
        if self.design != path:
            self.last_report_files = []     # another design's reports
            from fyta.thermal.fem import release_kept
            release_kept()                  # and its solve's factorisation
        self.editing_scenario = None
        self.design = path
        self.project_path = project_path
        board.attach_copper(copper.shapes)
        self.design_board = board
        self.project = project
        self.board = with_placed_parts(board, placed_parts(project.placed_parts))
        board = self.board
        self.copper = copper
        if features is None:
            from fyta.viewer.features import build_features
            features = build_features(self.design_board)
        #: The design's Board Features geometry (pads, silkscreen, holes, texts).
        self.features = features
        self.pnp_act.setEnabled(True)
        self.part_data_act.setEnabled(True)
        self.fypa_heat_act.setEnabled(True)
        self.analysis = None
        self._shown = None
        self._board_reference_id = None
        self._pending_key = None
        self._pending_parts = []
        self._preview_body_cache = {}
        self._bodies_generation += 1
        self._preview_sink_cache = {}
        self._outline_cache = {}
        self._set_change_mode_offered(False)
        self._set_modes_available(False)
        self._stale = False
        self._results_setup = None
        self._refresh_title()
        self.reload_act.setEnabled(True)
        is_sandbox = board.kind == "sandbox"
        self.edit_sandbox_act.setEnabled(is_sandbox)
        self.edit_sandbox_act.setVisible(is_sandbox)
        if not is_sandbox:
            self.editor.copper_btn.setChecked(False)
        self.editor.copper_btn.setVisible(self.editor.active and is_sandbox)
        self.editor.position()
        self.report_act.setEnabled(True)
        self.auto_act.setEnabled(True)
        self.setup_chooser_act.setEnabled(True)
        for act in self.save_acts:
            act.setEnabled(True)
        self.design_watch.record(path)
        add_recent_design(str((project_path or path).resolve()))
        try:
            self.outline = board_outline(board)
        except ValueError as e:
            self.outline = None
            log.warning("%s", e)
        layers = [(c.layer_id, c.name) for c in board.stackup.copper]
        self.layers_panel.set_layers([name for _lid, name in layers])
        if self.project is not None:
            self.layers_panel.set_state(self.project.viewer_settings.get(LAYERS_KEY))
        self.view.layer_index = self.layers_panel.active
        self._push_layer_style()
        fp = self.features_panel
        fp.reset_state()
        fp.set_board(self.features, has_outline=self.outline is not None,
                     has_copper=bool(layers))
        fp.set_state(self.project.viewer_settings.get(FEATURES_KEY)
                     if self.project is not None else None)
        self.view.features = self.features
        self.view.feature_styles = fp.styles()
        from fyta.viewer.surroundings_panel import SURROUNDINGS_KEY
        sp = self.surroundings_panel
        sp.reset_state()
        sp.set_state(self.project.viewer_settings.get(SURROUNDINGS_KEY)
                     if self.project is not None else None)
        self.view.surround_styles = sp.styles()
        self.view.air_region = None
        self.view.set_board(board, copper.shapes, self.outline, layers,
                            meshes=copper.layers, barrels=self._design_barrels())
        self.editor.region.sync_on_open()
        self.temps_tab.clear()
        self._update_scale(reset=True)
        # Selecting the new project's base refills all three setup tabs together.
        self._resolve_parts(fill_table=False)
        self.scenarios_tab.set_design(select_base=True)
        self._fill_variants()
        self._refresh_tab_strip_state()
        hot = [p for p in self.parts if p.dissipates]
        self._refresh_run_button(f"Not run yet. {len(hot)} part(s) with a power.")
        msg = (f"Opened {path.name}: {len(board.stackup.copper)} layers, "
               f"{len(board.components)} parts, {len(hot)} with a power")
        if board.variant is not None and board.variant.variant is not None:
            msg += f", variant {board.variant.label}"
        log.info(msg)
        self.statusBar().showMessage(msg, 8000)
        if set_aside:
            # A clean open: say where the setup went and how to get it back.
            names = " and ".join(p.name for p in set_aside)
            note = (f"Clean open: the saved setup was set aside as {names}. To bring it back, "
                    "take the .bak off its name and use File > Reload Design.")
            log.info(note)
            self.statusBar().showMessage(note, 15000)
        for note in board.stackup.notes:
            log.warning("Stackup: %s", note)
        if restored is not None:
            self._restore_solve(restored)
        self.checklist.refresh()
        n = self.checklist.open_count()
        if n:
            items = "item" if n == 1 else "items"
            self.notify(f"Checklist: {n} {items} to set to improve the results "
                        "(Checklist tab).", 12000)
        self.loaded.emit()
        if needs_setup(self):
            # After the load dialog has closed (show_loaded runs before
            # _close_load_dialog), and only if this design is still the open one.
            QTimer.singleShot(0, lambda p=path: self._offer_setup_chooser(p))

    def _offer_setup_chooser(self, path: Path) -> None:
        """The setup chooser for a design that loaded with nothing to heat it
        (switched off in Settings: a help tip says where it is)."""
        from fyta.viewer.prefs import load_show_setup_chooser
        if self.design != path or not needs_setup(self):
            return
        if self.board is not None and self.board.kind == "sandbox" \
                and self.project is not None and not self.project.placed_parts:
            # A new sandbox board has no parts to set up: there is one way
            # on, placing them, so editor mode opens instead of the chooser.
            from fyta.viewer.setup_chooser import ROUTE_BOARD, run_setup_route
            run_setup_route(self, ROUTE_BOARD)
            return
        if load_show_setup_chooser():
            self.open_setup_chooser(on_load=True)
        else:
            from fyta.viewer.help_tips import show_tip
            show_tip(self, "set_up_powers")

    def open_setup_chooser(self, on_load: bool = False):
        """Design > Set up part powers…: the four ways to enter part powers."""
        if self.board is None or self.project is None:
            return None
        from fyta.viewer.setup_chooser import open_setup_chooser
        return open_setup_chooser(self, on_load=on_load)

    # ======================================================================
    # Setup changes
    # ======================================================================

    def _save_project(self) -> Path | None:
        """Save the setup to the open project file; returns where (None when
        nothing was saved)."""
        if self.project is None or self.design is None:
            return None
        try:
            if self.project_path is not None:
                self.project.save(self.project_path)
                return self.project_path
            self._beside_written = save_beside(self.project, self.design)
            return self._beside_written
        except OSError as e:
            log.error("Could not save the project file: %s", e)
            self.statusBar().showMessage(f"Could not save the project file: {e}", 8000)
            return None

    def _project_file(self) -> Path:
        """The open project file: the version saved elsewhere, else the one
        beside the design (or its per-user copy, when that is where it went)."""
        assert self.design is not None, "no design open"
        if self.project_path is not None:
            return self.project_path
        written = getattr(self, "_beside_written", None)
        if written is not None and self.design is not None \
                and is_default_project_path(self.design, written):
            return written
        return project_path_for(self.design)

    def _refresh_title(self) -> None:
        if self.design is None:
            self.setWindowTitle("FYTA")
            return
        title = f"FYTA -- {self.design.stem}"
        if self.project_path is not None:
            title += f" -- {self.project_path.name}"
        self.setWindowTitle(title)

    # --- File > Save… --------------------------------------------------------------

    def _on_save_now(self) -> None:
        """File > Save (Ctrl+S): changes are already saved; save now and say where."""
        self._flush_layers_save()
        where = self._save_project()
        if where is not None:
            self.statusBar().showMessage(f"Saved to {where}", 6000)

    def _on_save_as(self, keep_working: bool) -> Path | None:
        """File > Save Project As… (*keep_working* False: go on in the new
        file, a version with its own last run) or Save a Copy… (True: a
        snapshot; go on in this one). Returns the file written."""
        if self.project is None or self.design is None:
            return None
        from fyta.project_file import PROJECT_FILE_SUFFIX
        self._flush_layers_save()
        self._save_project()
        current = self._project_file()
        title = "Save a Copy" if keep_working else "Save Project As"
        suggested = current.with_name(f"{current.stem}_copy{PROJECT_FILE_SUFFIX}")
        picked, _ = QFileDialog.getSaveFileName(self, title, str(suggested),
                                                "FYTA project (*.fyta)")
        if not picked:
            return None
        return self.save_project_as(Path(picked), keep_working=keep_working)

    def save_project_as(self, target: Path, keep_working: bool = False) -> Path | None:
        """Write the setup to *target* (see :meth:`_on_save_as`); tests call it
        directly. The saved runs go with it: the setup is the same."""
        from fyta.project_file import is_project_design, save_copy
        title = "Save a Copy" if keep_working else "Save Project As"
        if self.project is None or self.design is None:
            return None
        try:
            written = save_copy(self.project, self.design, target)
        except ValueError as e:
            QMessageBox.warning(self, title, plain(str(e)))
            return None
        except OSError as e:
            QMessageBox.warning(self, title, plain(f"Could not write {target.name}: "
                                             f"{e.strerror or e}."))
            return None
        gerber = is_project_design(self.design)
        same = (written.resolve() == self._project_file().resolve())
        if same:
            self.statusBar().showMessage(f"Saved to {written}", 6000)
            return written
        if not gerber:
            to = None if is_default_project_path(self.design, written) else written
            solve_cache.copy_runs(project_cache_dir(self.design), self.project_path, to)
        if keep_working:
            self.notify(f"Saved a copy to {written}; still working in "
                        f"{self._project_file().name}.", 10000)
        elif gerber:
            # A Gerber design's copy is a design of its own: open it.
            self.notify(f"Saved {written.name}; opening it.", 8000)
            self.open_design(written)
        else:
            self.project_path = None if is_default_project_path(self.design, written) \
                else written
            self._refresh_title()
            add_recent_design(str(written.resolve()))
            self.notify(f"Now working in {written} (the design stays at "
                        f"{self.design}).", 10000)
        log.info("%s: %s", title, written)
        return written

    def _on_save_package(self) -> None:
        """File > Save Package…: the design and its setup in one zip."""
        if self.project is None or self.design is None:
            return
        self._flush_layers_save()
        self._save_project()
        from fyta.viewer.package_dialog import save_package_interactive
        save_package_interactive(self)

    def preview_placed_parts(self, parts_only: bool = False) -> None:
        """Rebuild the board with the project's placed parts and redraw the
        part outlines (no save, results untouched): a part being dragged.
        *parts_only*: each move of a drag. Only the parts are redrawn, not
        the field, and once the mouse events already queued are through:
        moves coming faster than the board redraws are merged into one at
        the latest position (each was drawn in turn and the part lagged
        behind the mouse). The drop redraws everything at once."""
        if parts_only:
            self._preview_timer.start()
            return
        self._preview_timer.stop()
        self._preview_placed_now()

    def _preview_placed_now(self, parts_only: bool = False) -> None:
        if self.design_board is None or self.project is None:
            return
        self.board = with_placed_parts(self.design_board,
                                       placed_parts(self.project.placed_parts))
        self.view.replace_board(self.board)
        self._update_part_bodies(parts_only=parts_only)

    def _on_editor_edited(self) -> None:
        """Editor mode changed placed parts or part setups."""
        self.preview_placed_parts()
        self._save_project()
        if self.board is not None and self.board.kind == "sandbox":
            # Its placed parts stand on copper of their own: built again.
            self.refresh_sandbox_board()
        self._resolve_parts()
        self._mark_stale()
        self.checklist.refresh()

    def _sync_editor_act(self, on: bool) -> None:
        if self.editor_act.isChecked() != on:
            self.editor_act.setChecked(on)

    def _on_bodies_shown(self, on: bool) -> None:
        self.view.show_bodies = on
        self._update_preview_bodies()
        self.view.redraw()

    def _on_import_gerber(self) -> None:
        from fyta.viewer.gerber_import import import_gerber_dialog
        start = str(self.design.parent) if self.design else ""
        path = import_gerber_dialog(self, start)
        if path is not None:
            self.open_design(Path(path))

    def refresh_sandbox_board(self) -> bool:
        """A sandbox board read again from its (saved) project, its copper
        built again and drawn, in place: what its copper is made from (the
        placed parts, the pours) changed. The selection, the view and the
        last run stay (the run marked out of date by the caller). Quick: a
        sandbox board's copper is a few polygons. False when nothing was
        done (not a sandbox board, or it can't be read)."""
        from fyta.thermal.build import board_outline
        if self.design is None or self.project is None or self.design_board is None \
                or self.design_board.kind != "sandbox":
            return False
        try:
            board = load_board(self.design)
        except (OSError, ValueError) as e:
            log.warning("Couldn't read the sandbox board again: %s", e)
            self.notify(f"Couldn't rebuild the board: {e}", 10000)
            return False
        board.set_stackup_overrides(self.project.stackup_overrides)
        copper = load_or_build_copper(board, project_cache_dir(self.design))
        board.attach_copper(copper.shapes)
        self.design_board = board
        self.copper = copper
        self.board = with_placed_parts(board, placed_parts(self.project.placed_parts))
        try:
            self.outline = board_outline(self.board)
        except ValueError as e:
            self.outline = None
            log.warning("%s", e)
        layers = [(c.layer_id, c.name) for c in self.board.stackup.copper]
        active = self.view.active_layer
        self.view.set_board(self.board, copper.shapes, self.outline, layers,
                            meshes=copper.layers, barrels=self._design_barrels())
        self.view.active_layer = active
        if self.analysis is not None and self.editing_scenario is None:
            self.view.set_analysis(self.analysis)
        self._update_part_bodies()
        sel = getattr(self.editor, "selected", None)
        if sel:
            self.view.set_selected(sel)
        self.view.redraw()
        return True

    def add_sandbox_pour(self, layer: str, x0: float, y0: float, x1: float,
                         y1: float) -> bool:
        """Editor mode's Place Copper on a sandbox board: a copper rectangle
        on *layer*, saved in the board and drawn at once. False when it
        can't be (off the board, not a sandbox board)."""
        from fyta.importers import sandbox as sb
        if self.project is None or self.board is None or self.board.kind != "sandbox":
            return False
        try:
            board = sb.SandboxBoard.from_dict(self.project.sandbox)
        except ValueError:
            return False
        pour = sb.SandboxPour(layer=layer, x_mm=round(min(x0, x1), 4),
                              y_mm=round(min(y0, y1), 4), w_mm=round(abs(x1 - x0), 4),
                              h_mm=round(abs(y1 - y0), 4))
        new = board.with_pour(pour)
        bad = new.problems()
        if bad:
            self.notify(" ".join(bad), 8000)
            return False
        self.project.sandbox = new.to_dict()
        self._save_project()
        self.refresh_sandbox_board()
        self._mark_stale()
        self.checklist.refresh()
        self.notify(f"Copper {pour.w_mm:g} x {pour.h_mm:g} mm on {layer}; File > Edit Sandbox "
                    "Board… lists the pours.", 8000)
        return True

    def _on_new_sandbox(self) -> None:
        """File > New Sandbox Board…: its size and stackup, then where to
        save it; it opens here."""
        from fyta.viewer.sandbox_dialog import new_sandbox_dialog
        start = str(self.design.parent) if self.design else ""
        path = new_sandbox_dialog(self, start)
        if path is not None:
            self.open_design(Path(path))

    def _on_edit_sandbox(self) -> None:
        """File > Edit Sandbox Board…: the open sandbox board's size and
        stackup. The Stackup tab's thickness changes are written into the
        board; parts, settings and scenarios stay. The board is read again."""
        if self.project is None or self.design is None or self.board is None \
                or self.board.kind != "sandbox":
            return
        from fyta.importers import sandbox as sb
        from fyta.viewer.sandbox_dialog import edit_sandbox_board
        try:
            new = edit_sandbox_board(self, self.project.sandbox, self.project.stackup_overrides,
                                     self.project.placed_parts, self.design.stem)
        except ValueError as e:
            QMessageBox.warning(self, "Edit Sandbox Board", plain(str(e)))
            return
        if new is None:
            return
        old = sb.SandboxBoard.from_dict(self.project.sandbox)
        names = {n for n, _i, _k in old.ply_names()} | {sb.MASK_TOP, sb.MASK_BOTTOM}
        self.project.stackup_overrides = {k: v for k, v in
                                          self.project.stackup_overrides.items()
                                          if k not in names}
        self.project.sandbox = new.to_dict()
        if self._save_project() is None:
            return
        log.info("Sandbox board changed: %s", new.describe())
        self._reload(clean=False)

    def _on_import_placement(self) -> None:
        """Ask for a pick-and-place file and, optionally, its BOM."""
        if self.design_board is None or self.project is None:
            return
        start = str(self.design.parent) if self.design else ""
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Pick-and-Place", start,
            "Pick-and-place files (*.csv *.txt *.pos *.mnt *.mnb *.tsv);;All files (*)")
        if not path:
            return
        bom_path, _ = QFileDialog.getOpenFileName(
            self, "Its BOM (optional: Cancel to skip)", str(Path(path).parent),
            "BOM files (*.csv *.txt *.tsv);;All files (*)")
        self.import_placement(Path(path), Path(bom_path) if bom_path else None)

    def import_placement(self, path: Path, bom_path: Path | None = None):
        """Add *path*'s placements (with *bom_path*'s values and part
        numbers) as placed parts; returns the result (for tests)."""
        from fyta.importers.bom import read_bom
        from fyta.importers.placement import read_placement
        from fyta.importers.placement_parts import merge_placed, placed_from_placement
        if self.design_board is None or self.project is None or self.outline is None:
            return None
        try:
            read = read_placement(path)
            bom = read_bom(bom_path) if bom_path else None
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Import Pick-and-Place", plain(str(e)))
            return None
        res = placed_from_placement(self.design_board, self.outline, read, bom,
                                    origin=path.name)
        self.project.placed_parts = merge_placed(self.project.placed_parts, res.parts)
        self.project.placement_file = str(path.resolve())
        self.project.bom_file = str(bom_path.resolve()) if bom_path else None
        for note in res.notes:
            log.info("Pick-and-place: %s", note)
        msg = (f"Placed {len(res.parts)} part(s) from {path.name}"
               + (f"; {len(res.in_design)} already in the design" if res.in_design else "")
               + f" ({res.frame}).")
        log.info(msg)
        self.notify(msg + " Messages has the notes.")
        self._on_editor_edited()
        return res

    def _on_import_part_data(self) -> None:
        """File > Import > Part Data… and the Parts tab's Import…: ask for the
        file."""
        from fyta.importers.tables import FILE_FILTER
        if self.board is None or self.project is None:
            return
        start = str(self.design.parent) if self.design else ""
        path, _ = QFileDialog.getOpenFileName(self, "Import Part Data", start, FILE_FILTER)
        if path:
            self.open_part_import(Path(path))

    def open_part_import(self, path: Path | None = None, *, table=None, cmap=None,
                         review: bool = False):
        """The Import Part Data window on a file (*path*) or a table already
        read (a pasted block, with *cmap* when its columns are known). With
        *review* it opens on the review when the columns need no answer.
        Returned (shown modal) for tests; None when the file cannot be read."""
        if self.board is None or self.project is None:
            return None
        from fyta.importers.tables import read_table
        from fyta.viewer.part_import_dialog import PartImportDialog
        if table is None:
            if path is None:
                return None
            try:
                table = read_table(path)
            except (OSError, ValueError) as e:
                QMessageBox.warning(self, "Import Part Data", plain(str(e)))
                return None
            if not table.rows:
                QMessageBox.warning(self, "Import Part Data", plain(f"{path.name} is empty."))
                return None
        if self.editing_scenario is not None:
            self.scenarios_tab.select(None)
        self.tabs.setCurrentWidget(self.parts_tab)
        dlg = PartImportDialog(self, table, path=path, cmap=cmap, review=review)
        dlg.setModal(True)
        dlg.show()
        return dlg

    def _on_part_number_keys_changed(self) -> None:
        """The Part number heading names changed: show each part's number as
        they now read it."""
        if self.board is None or self.project is None:
            return
        self._resolve_parts()
        if getattr(self, "editor", None) is not None:
            self.editor.reselect()

    def _resolve_parts(self, *, fill_table: bool = True) -> None:
        if self.board is None or self.project is None:
            self.parts = []
            return
        self.parts = resolve_parts(self.board, self.project.parts)
        if fill_table:
            self.parts_tab.fill(self.parts)
        self.editor.refresh_spread()
        self._update_part_bodies()
        self._fill_part_list()
        self.editor.refresh_view()
        if fill_table and self.view.analysis is None:
            self.chassis.refresh()

    def set_spread(self, values: dict) -> None:
        """Write the spread power's settings (ThermalSettings keys: from the
        Parts tab, the board editor or an import) and show them everywhere."""
        if self.project is None:
            return
        ts = {**self.project.thermal_settings, **values}
        if ts == self.project.thermal_settings:
            return
        self.project.thermal_settings = ts
        self._save_project()
        self.refresh_spread()
        self._mark_stale()
        self.checklist.refresh()

    # --- FYPA results ----------------------------------------------------------------

    def _on_import_fypa_results(self) -> None:
        """File > Import > FYPA Results…: ask for the heat file."""
        from fyta.importers.fyheat import FILE_FILTER
        if self.board is None or self.project is None:
            return
        start = str(self.design.parent) if self.design else ""
        path, _ = QFileDialog.getOpenFileName(self, "Import FYPA Results", start, FILE_FILTER)
        if path:
            self.open_fypa_heat(Path(path))

    #: The toast key of a FYPA heat file's progress card.
    _FYHEAT_TOAST = "fyheat"
    #: A read or copy that ends sooner than this shows no card.
    _FYHEAT_TOAST_DELAY_MS = 300
    #: Fewest seconds between progress reports sent from the worker.
    _FYHEAT_PROGRESS_S = 0.1

    def open_fypa_heat(self, path: Path) -> bool:
        """Read the FYPA heat file at *path* on a worker thread, with a
        progress card, then show the Import FYPA Results window on it
        (:meth:`_on_fyheat_done`; its Import takes in what is ticked,
        :meth:`take_fypa_heat`). False when nothing was started."""
        if self.board is None or self.project is None:
            return False
        from fyta.importers import fyheat
        board = self.board

        def work(report):
            heat = fyheat.read(path, report)
            report("Checking it is this board", 1, 1)
            return heat, fyheat.design_warnings(heat, board)

        return self._start_fyheat_job("read", work, f"Reading {path.name}")

    def take_fypa_heat(self, heat, parts: bool, copper: bool):
        """Take in *heat*'s copper heating (copied beside the project on a
        worker thread, :meth:`set_copper_heat`) and/or open Import Part Data
        on its part power. Returns that window, if opened."""
        if self.board is None or self.project is None:
            return None
        if copper and heat.copper is not None:
            self.set_copper_heat(heat)
        if parts:
            from fyta.importers.fyheat import parts_table
            got = parts_table(heat)
            if got is not None:
                table, cmap = got
                return self.open_part_import(table=table, cmap=cmap, review=True)
        return None

    def set_copper_heat(self, heat) -> bool:
        """Keep *heat*'s copper heating with the project: a copy beside the
        project file (else in the design's cache folder), written on a worker
        thread; when it lands it is named in the project's ``copper_heat``
        entry, on. False when nothing was started."""
        if self.project is None or self.design is None or heat.copper is None:
            return False
        from fyta.importers import fyheat
        target = fyheat.copper_copy_path(self._project_file())
        fallback = project_cache_dir(self.design) / target.name

        def work(report):
            try:
                written = fyheat.write_copper(heat, target, report)
            except OSError:
                fallback.parent.mkdir(parents=True, exist_ok=True)
                written = fyheat.write_copper(heat, fallback, report)
            return heat, written

        return self._start_fyheat_job("keep", work, "Saving the copper heating")

    def _start_fyheat_job(self, kind: str, work, text: str) -> bool:
        """Run *work(report)* on a worker thread with a progress card; its
        result lands in :meth:`_on_fyheat_done`. One job at a time."""
        if self._fyheat_busy:
            self.notify("A FYPA heat file is still being read; try again when it is done.")
            return False
        import threading
        import time

        from fyta.importers.fyheat import HeatFileError
        self._fyheat_busy = True
        generation = self._bodies_generation
        told, relay = self._fyheatProgress, self._fyheatDone
        last = [0.0]

        def report(what: str, done: int, total: int) -> None:
            now = time.monotonic()
            if done in (0, total) or now - last[0] >= self._FYHEAT_PROGRESS_S:
                last[0] = now
                try:
                    told.emit(generation, what, done, total)
                except RuntimeError:        # the window has gone
                    pass

        def run() -> None:
            result, error = None, ""
            try:
                result = work(report)
            except HeatFileError as e:
                error = str(e)
            except OSError as e:
                error = f"{e.strerror or e}" + (f": {e.filename}" if e.filename else "")
            except Exception as e:  # noqa: BLE001 - said to the user, logged in full
                log.exception("FYPA heat file")
                error = f"Could not read it: {e}"
            try:
                relay.emit(generation, kind, result, error)
            except RuntimeError:            # the window has gone
                pass

        threading.Thread(target=run, name=f"fyta-fyheat-{kind}", daemon=True).start()
        self.statusBar().progress(self._FYHEAT_TOAST, text,
                                  delay_ms=self._FYHEAT_TOAST_DELAY_MS)
        return True

    def _on_fyheat_progress(self, generation: int, what: str, done: int, total: int) -> None:
        if not self._fyheat_busy or generation != self._bodies_generation:
            return
        self.statusBar().progress(self._FYHEAT_TOAST, what, done if total else None,
                                  total or None, delay_ms=self._FYHEAT_TOAST_DELAY_MS)

    def _on_fyheat_done(self, generation: int, kind: str, result, error: str) -> None:
        """A FYPA heat file's read or copy landed: show the window on what
        was read, or keep the copy. Dropped when another design has been
        opened since."""
        self._fyheat_busy = False
        bar = self.statusBar()
        if generation != self._bodies_generation or self.project is None:
            bar.end_progress(self._FYHEAT_TOAST)
            return
        title = "Import FYPA Results"
        if error:
            bar.end_progress(self._FYHEAT_TOAST)
            QMessageBox.warning(self, title, plain(error if kind == "read" else
                                f"Could not keep a copy of the copper heating: {error}"))
            return
        if kind == "keep":
            heat, written = result
            c = heat.copper
            self.project.copper_heat = {
                "file": str(written), "on": True,
                "source": heat.path.name if heat.path is not None else "",
                "producer": heat.producer, "run": heat.run, "design": heat.design_name,
                "created": heat.created, "planes_w": c.planes_w, "vias_w": c.vias_w,
                "copper_temperature_c": heat.copper_temperature_c,
                "design_sha256": heat.design_sha256 or "",
            }
            self._copper_heat_changed()
            bar.end_progress(self._FYHEAT_TOAST,
                             f"Copper heating from FYPA taken in: {c.total_w:.3g} W.",
                             always=True)
            return
        bar.end_progress(self._FYHEAT_TOAST)
        heat, warnings = result
        if heat.parts_csv is None and heat.copper is None:
            name = heat.path.name if heat.path is not None else "The file"
            QMessageBox.warning(self, title,
                                plain(f"{name} holds neither part power nor copper heating."))
            return
        from fyta.viewer.fypa_heat import FypaHeatDialog
        dlg = FypaHeatDialog(self, heat, warnings)
        dlg.setModal(True)
        dlg.accepted.connect(lambda: self.take_fypa_heat(heat, *dlg.choice()))
        self.fypa_heat_dialog = dlg
        dlg.show()

    def wait_fypa_heat(self, timeout_ms: int = 60000) -> bool:
        """Block (processing events) until a FYPA heat file's read or copy
        lands. For tests."""
        import time
        end = time.monotonic() + timeout_ms / 1000
        while self._fyheat_busy and time.monotonic() < end:
            QApplication.processEvents()
            time.sleep(0.01)
        QApplication.processEvents()
        return not self._fyheat_busy

    def set_copper_heat_on(self, on: bool) -> None:
        """Switch the project's copper heating on or off."""
        if self.project is None or not self.project.copper_heat:
            return
        if bool(self.project.copper_heat.get("on", True)) == on:
            return
        self.project.copper_heat = {**self.project.copper_heat, "on": on}
        self._copper_heat_changed()

    def remove_copper_heat(self) -> None:
        """Drop the project's copper heating and FYTA's copy of it."""
        if self.project is None or not self.project.copper_heat:
            return
        copy = self.project.copper_heat.get("file")
        self.project.copper_heat = {}
        if copy:
            try:
                Path(copy).unlink(missing_ok=True)
            except OSError as e:
                log.warning("Could not delete %s: %s", copy, e)
        self._copper_heat_changed()

    def _copper_heat_changed(self) -> None:
        self._save_project()
        self.refresh_spread()
        self._mark_stale()
        self.checklist.refresh()

    def refresh_spread(self) -> None:
        """Show the project's spread power on the Parts tab and in the board
        editor's panel."""
        self.parts_tab.show_summary(self.parts)
        self.editor.refresh_spread()

    def open_autosetup(self):
        """The Auto Setup dialog (returned, for tests; shown modeless)."""
        if self.board is None or self.project is None:
            return None
        from fyta.viewer.autosetup_dialog import AutoSetupDialog
        dlg = AutoSetupDialog(self)
        dlg.setModal(True)
        dlg.show()
        return dlg

    def _on_parts_changed(self) -> None:
        self._save_project()
        self._resolve_parts()
        self._mark_stale()

    def _on_stackup_changed(self) -> None:
        self._save_project()
        self.stackup_tab.fill()
        self._mark_stale()

    def _on_conditions_changed(self) -> None:
        # A box size or standoff typed in moves the air region (and the
        # orientation turns its gravity) before the project is saved.
        self.editor.region.follow_conditions()
        self._save_project()
        self.stackup_tab.fill()     # the default dielectric and copper show there
        self.view.set_barrels(self._design_barrels())   # their plating and fill
        self._mark_stale()

    def _design_barrels(self) -> list:
        """The design's vias and plated holes as the conditions now make
        them (:func:`fyta.thermal.barrels.board_barrels`), for the board view
        before a run."""
        if self.board is None:
            return []
        from fyta.settings import ThermalSettings
        from fyta.thermal.barrels import board_barrels
        try:
            settings = ThermalSettings.from_dict(
                self.project.thermal_settings if self.project is not None else None)
            return board_barrels(self.board, [c.layer_id for c in self.board.stackup.copper],
                                 settings)
        except Exception:  # noqa: BLE001 - a picture, not a result
            log.exception("Vias for the board view")
            return []

    def _on_dismissed(self) -> None:
        if self.project is not None:
            self.project.dismissed_gaps = [g.id for g in self.checklist.gaps if g.dismissed]
        self._save_project()

    def _fill_variants(self) -> None:
        self.variant_combo.clear()
        self._show_settings_status()
        if self.design is None or self.project is None:
            return
        from fyta.importers.altium.variants import read_variants
        pv = read_variants(self.design)
        kind = self.board.kind if self.board is not None else ""
        tool = {"kicad": "KiCad", "sandbox": "Sandbox"}.get(kind, "Altium")
        self.variant_combo.addItem(f"{tool} default: {pv.current or '[No Variations]'}", None)
        self.variant_combo.addItem("[No Variations]", "")
        for name in pv.names:
            self.variant_combo.addItem(name, name)
        idx = self.variant_combo.findData(self.project.variant)
        self.variant_combo.setCurrentIndex(max(idx, 0) if self.project.variant is not None
                                           else 0)
        self._show_settings_status()

    def _on_variant(self, index: int) -> None:
        if self.project is None:
            return
        value = self.variant_combo.itemData(index)
        if value == self.project.variant:
            return
        self.project.variant = value
        self._show_settings_status()
        self._save_project()
        self._reload(clean=False)

    def _apply_canvas_colours(self) -> None:
        """Set the fallback canvas colour and the dark scale backgrounds."""
        blue = current_colour_scheme() == "blue"
        viewer = self.view.viewer
        colour = QColor("#0d1520" if blue else "#1f1f1f")
        viewer._bg_normal = colour.redF(), colour.greenF(), colour.blueF()
        viewer._bg_r, viewer._bg_g, viewer._bg_b = viewer._bg_normal
        for bar in (self.scale.bar, self.speed_scale.bar):
            bar._CHIP_BG = QColor("#131e2c") if blue else type(bar)._CHIP_BG
            bar._CHIP_BORDER = QColor("#405069") if blue else type(bar)._CHIP_BORDER
            bar.update()
        viewer.update()

    def _on_realistic(self, on: bool) -> None:
        """View > Realistic Board: persist and apply."""
        from fyta.viewer.prefs import save_realistic_board
        save_realistic_board(on)
        self.view.set_realistic(on)
        self._on_realistic_ready()

    _REALISTIC_BUILDING = "Building the realistic board…"

    def _on_realistic_building(self) -> None:
        """A large board's realistic geometry takes seconds, built in the
        background: say so unless it is done at once."""
        def tell() -> None:
            if self.view.realistic_building() and self.view.realistic:
                self.statusBar().showMessage(self._REALISTIC_BUILDING)
        QTimer.singleShot(400, self, tell)

    def _on_realistic_ready(self) -> None:
        """The controls that depend on the realistic board being drawn."""
        if self.statusBar().currentMessage() == self._REALISTIC_BUILDING:
            self.statusBar().clearMessage()
        if hasattr(self, "relief_combo"):
            self._sync_relief_controls()
        tb = getattr(self, "view_toolbar", None)
        if tb is not None:
            tb.sync()

    def _on_realistic_look(self) -> None:
        """Settings > Appearance: the realistic board's colours."""
        from fyta.viewer.prefs import save_realistic_look
        from fyta.viewer.realistic import RealisticLook
        look = RealisticLook(**{k: str(c.currentData())
                                for k, c in self.realistic_combos.items()})
        save_realistic_look(look)
        self.view.set_look(look)
        self._show_settings_status()

    def _on_arrow_style(self, index: int) -> None:
        """Settings > Appearance > Air velocity arrows: persist and apply."""
        from fyta.viewer.prefs import save_air_arrows_3d
        save_air_arrows_3d(index == 1)
        self.view.set_arrows_3d(index == 1)
        self._show_settings_status()

    def apply_theme(self) -> None:
        """After a theme switch (:mod:`fyta.viewer.live_theme`): refill what
        holds the theme's colours in its items, as a units change does."""
        sync_theme_controls(self.theme_combo, self.scheme_combo)
        self._apply_canvas_colours()
        self._refresh_tab_strip_state()
        self._show_settings_status()
        self._refresh_air_chip()        # its icons in the theme's ink
        if self.project is None:
            return
        self.setup_editor.reload()
        if self.view.analysis is not None:
            self.temps_tab.show_analysis(self.view.analysis)
        self._fill_part_list()

    # ======================================================================
    # Running
    # ======================================================================

    def _results_up_to_date(self) -> bool:
        """True when the results shown come from the setup as it is now, so
        another run would give the same answer."""
        return self.analysis is not None and not self._stale

    def _run_target(self):
        return getattr(self, "editing_scenario", None)

    def _refresh_run_button(self, note: str | None = None) -> None:
        """Run's state: off with no design or while a run is going, grey while
        the results are up to date (Ctrl+click still runs, and Analysis > Run
        and F5 are off), green otherwise. *note* replaces what the tooltip
        says about the last run."""
        if note is not None:
            self._run_note = note
        loaded = self.board is not None
        tab = getattr(self, "scenarios_tab", None)
        idle = self._solve_thread is None and (tab is None or tab._thread is None)
        target = self._run_target()
        if target is not None:
            fresh = target.id in self.scenarios_tab.results
        else:
            fresh = loaded and self._results_up_to_date()
        title = "Run Scenario" if target else "Run"
        if self.run_btn.text() != title:
            self.run_btn.setText(title)
            self.run_btn.setFixedWidth(max(120, self.run_btn.sizeHint().width() + 16))
            self.run_act.setText("&" + title)
        self.run_btn.setEnabled(loaded and idle)
        self.run_btn.set_up_to_date(fresh)
        self.run_act.setEnabled(loaded and idle and not fresh)
        self._refresh_air_chip()
        if fresh:
            hint = ("Up to date: nothing has changed since this run, so another would give "
                    "the same answer. Ctrl+click to solve again anyway.")
        elif loaded:
            hint = ("Run (F5): build the thermal model of the board (copper, laminate, "
                    "vias, parts) and solve it for the steady state with the Conditions "
                    "tab's air and radiation.")
        else:
            hint = ""
        if target is not None:
            self.run_btn.setToolTip(plain(f"Run Scenario · {target.name}\n" +
                                    (hint if fresh else "Compare with the base design (F5)")))
            return
        self.run_btn.setToolTip(plain(f"{self._run_note}\n\n{hint}" if hint else self._run_note))

    def _refresh_air_chip(self) -> None:
        """The air model chip and the Analysis menu's air items: the air
        model the setup asks for, on while a design is open and no run is
        going; a warning mark when a 3D model will make the run use the
        correlations instead."""
        loaded = self.board is not None and self.project is not None
        from fyta.scenarios import scenario_settings
        from fyta.settings import ThermalSettings
        target = self._run_target()
        data = self.project.thermal_settings if self.project is not None else None
        settings = scenario_settings(data, target) if target else ThermalSettings.from_dict(data)
        tab = getattr(self, "scenarios_tab", None)
        idle = self._solve_thread is None and (tab is None or tab._thread is None)
        model = settings.air_model
        overridden = False
        if loaded:
            from fyta.checklist import solved_air_overridden
            try:
                overridden = solved_air_overridden(settings, self.project)
            except Exception:  # noqa: BLE001 - a mark, not a result
                log.exception("Air model chip: the 3D model's state")
        self.air_chip.set_model(model, overridden, settings.air_quality)
        if loaded and idle and model == "solved" and not overridden:
            from fyta.cfd import warmup
            warmup.start(settings)
        self.air_chip.setEnabled(loaded and idle)
        # The menus' items carry the same icons, in the menu's own ink.
        # The current choice sits on an accent tile, its name in bold.
        from fyta.viewer.air_model_chip import air_model_icon, menu_icon_colours
        cols = menu_icon_colours(self.air_chip.menu())
        inks = (cols["ink"].rgba(), cols["selected"].rgba(),
                *(c.rgba() for c in cols["checked"]))
        for key, act in self.air_model_acts.items():
            if self._air_icon_ink != inks:
                act.setIcon(air_model_icon(key, cols["ink"], selected=cols["selected"],
                                           checked=cols["checked"]))
            act.setChecked(key == model)
            font = act.font()
            font.setBold(key == model)
            act.setFont(font)
            act.setEnabled(loaded and idle)
        self._air_icon_ink = inks
        self.air_settings_act.setEnabled(loaded)
        from fyta.cfd.check import NEXT_LEVEL
        tighter = NEXT_LEVEL.get(settings.air_quality)
        can_check = bool(not target and tighter and loaded and model == "solved" and not overridden
                         and self._results_up_to_date() and self.analysis is not None
                         and self.analysis.air_quality == settings.air_quality)
        self.air_check_act.setVisible(can_check)
        self.air_check_act.setEnabled(can_check and idle)
        if tighter:
            self.air_check_act.setText(f"Switch to {tighter.title()} and compare")

    def _check_air_quality(self) -> None:
        """Advance one level using the same Conditions control as a manual change."""
        from fyta.cfd.check import NEXT_LEVEL
        if self.analysis is None or not self.air_check_act.isEnabled():
            return
        if self.editing_scenario is not None:
            self.scenarios_tab.select(None)
        level = NEXT_LEVEL.get(self.analysis.air_quality or "")
        combo = self.conditions_tab.air_quality
        if level and combo.findData(level) >= 0:
            combo.setCurrentIndex(combo.findData(level))
            self.run(compare_air=True)

    def set_air_model(self, model: str) -> None:
        """Choose the air model for the next run (the chip and the Analysis
        menu): set on the Conditions tab, which saves it and marks the
        results out of date."""
        combo = self.conditions_tab.air_model
        i = combo.findData(model)
        if i >= 0 and i != combo.currentIndex():
            combo.setCurrentIndex(i)
            log.info("Air model: %s", model)
        self._refresh_air_chip()

    def _on_run_requested(self, forced: bool) -> None:
        """A click on Run (*forced*: a Ctrl+click on up-to-date results)."""
        if forced:
            log.info("Run: Ctrl+click, solving again though nothing has changed")
        self.run()

    def run(self, *, compare_air: bool = False) -> None:
        if self.board is None or self.project is None or self.copper is None:
            return
        if self._solve_thread is not None or self.scenarios_tab._thread is not None:
            self.statusBar().showMessage("Already running…", 3000)
            return
        target = self._run_target()
        if target and not compare_air:
            focused = self.focusWidget()
            if focused is not None:
                focused.clearFocus()  # F5 must include a pending spin box or table edit.
            if self.tabs.currentWidget() not in (self.board_page, self.temps_tab):
                self.tabs.setCurrentWidget(self.scenarios_tab)
            self.scenarios_tab.run()
            return
        if not any(p.dissipates for p in self.parts):
            QMessageBox.information(
                self, "Run", "No part has a power yet. Enter the power of the parts that get "
                "warm on the Parts tab (or give them a FYTA_POWER parameter in the design).")
            self.tabs.setCurrentWidget(self.parts_tab)
            return
        thread = QThread(self)
        worker = _SolveWorker(self.board, self.copper.shapes, self.project, self.project_path,
                              air_start=getattr(self.analysis, "air", None), compare_air=compare_air,
                              board_start=self.analysis)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.done.connect(self._on_solved)
        worker.failed.connect(self._on_solve_failed)
        worker.stopped.connect(self._on_solve_stopped)
        for sig in (worker.done, worker.failed, worker.stopped):
            sig.connect(thread.quit)
        thread.finished.connect(self._on_solve_thread_finished)
        self._solve_thread, self._solver = thread, worker
        self._stale_at_start = False
        self._refresh_run_button()
        self.scenarios_tab.run_btn.setEnabled(False)
        self._open_solve_dialog(worker)
        thread.start()

    def _open_solve_dialog(self, worker, scenario: str = "") -> None:
        """FYPA's solve dialog (fypa/viewer/file_menu.py, 'Solving'): modal,
        the stage with its time and a "Currently:" line, the total elapsed
        time, a bar that fills stage by stage, and Stop (the window's only
        one: the run stops after the step it is on). *scenario*: the name of
        the scenario *worker* solves, empty for the base design."""
        from fyta.viewer.fypa_copies.solve_progress import _SolveProgressUpdater
        name = self.design.name if self.design is not None else "the board"
        from fyta.settings import AIR_MODEL_LABELS
        # The air model this run will use (a 3D model makes solved air the
        # correlations), so a minutes-long solve says why.
        model = "correlations" if self.air_chip.overridden else self.air_chip.model
        label = AIR_MODEL_LABELS.get(model, model)
        if model == "solved":
            label += f" · {self.conditions_tab.air_quality.currentText()}"
        from fyta.viewer.logo import stop_icon
        what = f"scenario {scenario}" if scenario else name
        dlg = self._progress_dialog(f"Solving {scenario} - {label}" if scenario
                                    else f"Solving - {label}",
                                    f"Starting the thermal solve of {what}…",
                                    self.scenarios_tab.stop if scenario else self.stop,
                                    button="Stop",
                                    icon=stop_icon())   # the red square, as the old Stop
        self._solve_dialog = dlg
        self._solve_updater = _SolveProgressUpdater(dlg, worker, self)

    def _progress_dialog(self, title: str, text: str, on_cancel,
                         button: str = "Cancel",
                         icon: QIcon | None = None) -> QProgressDialog:
        """FYPA's progress dialog: application-modal, barber pole until the
        worker says how many stages, a *button* that calls *on_cancel*, 44 %
        wider than Qt's own size."""
        dlg = QProgressDialog(plain(text), button, 0, 0, self)
        dlg.setWindowTitle(title)
        dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setWindowFlags(dlg.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint)
        # Qt's own cancel() hides the dialog and empties its bar, and the
        # next stage's setValue() shows it again: off, so the button only
        # calls *on_cancel* and the dialog stays as it was until we close it.
        dlg.canceled.disconnect(dlg.cancel)
        dlg.canceled.connect(on_cancel)
        # The title bar's close presses the button rather than hiding the
        # dialog (closed by hide(), which doesn't come through here).
        dlg.installEventFilter(_CloseIsCancel(dlg))
        # Before the size is fixed: the dialog only sizes its button when it is
        # laid out, so an icon added later would cut the button's text off.
        btn = dlg.findChild(QPushButton)
        if icon is not None and btn is not None:
            btn.setIcon(icon)
        # Size for two lines (stage + "Currently:") before fixing the size,
        # so the second line is not clipped once it appears. The second line
        # is blank: the dialog paints during processEvents, and a copy of the
        # text there would show the message twice.
        dlg.setLabelText(plain(f"{text}\n "))
        dlg.show()
        QApplication.processEvents()
        size = dlg.sizeHint().expandedTo(dlg.size())
        dlg.setFixedSize(int(size.width() * 1.44), size.height())
        dlg.setLabelText(plain(text))
        return dlg

    def _close_solve_dialog(self) -> None:
        dlg = getattr(self, "_solve_dialog", None)
        upd = getattr(self, "_solve_updater", None)
        self._solve_dialog = self._solve_updater = None
        if upd is not None:
            upd.stop()
            upd.deleteLater()
        if dlg is not None:
            dlg.canceled.disconnect()
            dlg.hide()
            dlg.deleteLater()

    def stop(self) -> None:
        if self._solver is not None:
            self._solver.cancel = True
            self._solve_dialog_stopping()

    def _solve_dialog_stopping(self) -> None:
        dlg = getattr(self, "_solve_dialog", None)
        if dlg is not None:
            self._progress_stopping(dlg)
            upd = getattr(self, "_solve_updater", None)
            if upd is not None:
                upd.stopping("Stopping…")

    def _on_scenario_running(self) -> None:
        """A scenario's run shows the base run's dialog."""
        worker = self.scenarios_tab._worker
        if worker is None:
            self._close_solve_dialog()
        else:
            self._open_solve_dialog(worker, worker.scenario.name or "scenario")

    def _on_scenario_ended(self, outcome: str, msg: str) -> None:
        self._close_solve_dialog()
        if outcome == "failed":
            self._show_run_failed(msg)
        elif outcome == "stopped":
            self.statusBar().showMessage("Run stopped.", 8000)

    @staticmethod
    def _progress_stopping(dlg: QProgressDialog) -> None:
        """A progress dialog once its button is pressed: "Stopping…" and the
        button greyed until the worker stops (kept, not removed, so the bar
        and the elapsed time stay where they were)."""
        dlg.setLabelText("Stopping…")
        btn = dlg.findChild(QPushButton)
        if btn is not None:
            btn.setEnabled(False)

    def _on_solve_thread_finished(self) -> None:
        self._close_solve_dialog()
        if self._solve_thread is not None:
            self._solve_thread.deleteLater()
        if self._solver is not None:
            self._solver.deleteLater()
        self._solve_thread = None
        self._solver = None
        self._refresh_run_button()
        self.scenarios_tab._update_controls()

    def _on_solve_failed(self, msg: str) -> None:
        self._close_solve_dialog()
        self._refresh_run_button(f"The last run failed: {msg}")
        self._show_run_failed(msg)

    def _show_run_failed(self, msg: str) -> None:
        box = QMessageBox(QMessageBox.Icon.Warning, "Solving",
                          plain(f"The run failed.\n\n{msg}\n\nMessages has the details."),
                          QMessageBox.StandardButton.Ok, self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    def _on_solve_stopped(self) -> None:
        self._close_solve_dialog()
        older = " The results shown are from the run before." if self.analysis else ""
        self.statusBar().showMessage("Run stopped." + older, 8000)
        # The note on the results shown stays, unless there are none.
        if self.analysis is None:
            self._refresh_run_button("Stopped before the first run finished.")

    @staticmethod
    def _run_summary(a: an.Analysis) -> str:
        """One line on a run: its air model, its time, the hottest point and
        the parts' margins."""
        from fyta import display_units as du
        c = a.counts
        fell_back = (" (solved air was set; the 3D model makes it the correlations)"
                     if a.air_fell_back else "")
        device = getattr(a.air, "device", None)
        where = f" on {device.upper()}" if device else ""
        limit = "Air iteration limit reached before temperatures settled. " if a.air_unsettled else ""
        if a.air_unresolved:
            limit += "Air grid missed the board. Refine the smallest cell and rerun. "
        if span := getattr(a.air, "settling", None):
            from fyta.cfd.quality import settling_note
            limit += settling_note(span) + " "
        return (f"{a.air_result_label}{where}{fell_back}: solved in {_duration(a.elapsed_s)}. "
                f"{limit}"
                f"Hottest {du.fmt(a.result.t_max_c, du.TEMP)}; "
                f"{c[an.FAIL]} over limit, {c[an.WARN]} over 85 %, "
                f"{c[an.UNCHECKED]} unchecked.")

    def _on_solved(self, a: an.Analysis) -> None:
        self._close_solve_dialog()
        comparison = ""
        note = self._run_summary(a)
        if self.analysis is not None and getattr(self._solver, "compare_air", False):
            from fyta.cfd.check import describe
            comparison = describe(self.analysis, a)
            log.info("Solved-air comparison. %s", comparison)
            note += "\n" + comparison
        self._show_analysis(a, note, setup=getattr(self._solver, "setup", None))
        if a.air_unresolved:
            from fyta.cfd.quality import MISSING_BOARD
            self.notify(MISSING_BOARD, 20000)
        elif not a.result.converged:
            self.notify("The convection / radiation iteration did not converge: the results "
                        "are approximate (see Messages).", 15000)
        elif a.air_unsettled:
            self.notify("The air reached its iteration limit before board temperatures settled. "
                        "Allow more iterations under Conditions → Air model.", 15000)
        elif comparison:
            self.notify(comparison, 20000)

    def _restore_solve(self, restored: solve_cache.Restored) -> None:
        """Show the solve a run before saved for this design and variant
        (:mod:`fyta.solve_cache`): as it was when the setup is the same,
        out of date when the setup or a STEP file it read has changed."""
        import datetime as dt
        a = restored.analysis
        when = dt.datetime.fromtimestamp(restored.saved_at).strftime("%d %b %Y %H:%M")
        try:
            same_setup = solve_cache.setup_key(self.board, self.project) == restored.setup
        except Exception as e:  # noqa: BLE001 - shown, but as out of date
            log.warning("Couldn't compare the saved solve's setup (%s).", e)
            same_setup = False
        changed = restored.changed_files()
        # The setup to compare later changes with: today's when it is the
        # run's; none when it isn't, or a STEP model changed since.
        current = None
        if same_setup and not changed:
            try:
                current = solve_cache.setup_key(self.board, self.project, normalise=True)
            except Exception:  # noqa: BLE001 - out of date at the next change
                pass
        self._show_analysis(a, f"Restored the run of {when}. {self._run_summary(a)}",
                            setup=current)
        if same_setup and not changed:
            log.info("Showing the saved solve of %s: nothing has changed since.", when)
            self.statusBar().showMessage(
                f"Showing the last run ({when}): nothing has changed since.", 8000)
            return
        why = ("the setup has changed" if not same_setup else
               "a STEP model it read has changed: " + ", ".join(Path(p).name for p in changed))
        log.info("Showing the saved solve of %s as out of date: %s since.", when, why)
        self._stale = True
        self._refresh_run_button(f"Restored the run of {when}, but {why} since: the "
                                 "results are out of date.")
        self._refresh_tab_strip_state()
        self.statusBar().showMessage(
            f"Showing the last run ({when}), out of date: {why} since. Run again.", 12000)

    def _show_analysis(self, a: an.Analysis, note: str, setup: str | None = None) -> None:
        """Put the design's results *a* on screen, up to date; *note* is
        what the Run button says about them, *setup* the setup they were
        solved for (solve_cache.setup_key)."""
        self.analysis = a
        self._stale = False
        self._results_setup = setup
        self._results_note = note
        self._refresh_run_button(note)
        self._refresh_active_result()
        self.scenarios_tab.refresh_overview()
        self._refresh_tab_strip_state()
        self.checklist.refresh()
        self.solved.emit()

    # ======================================================================
    # Board view
    # ======================================================================

    def _shown_analysis(self) -> tuple[an.Analysis | None, list[ResolvedPart]]:
        """The analysis on the board (a scenario's or the design's) and its parts."""
        if self._shown is not None:
            return self._shown.analysis, self._shown.analysis.parts
        if self.editing_scenario is not None:
            return None, self._pending_parts
        return self.analysis, self.parts

    def _update_part_bodies(self, parts_only: bool = False) -> None:
        if self.board is not None:
            a, parts = self._shown_analysis()
            self._update_preview_bodies(redraw=False)     # set_parts redraws
            # Every part, in editor mode or not: the board draws each one's
            # outline (Board Features: Component outline), a part without a
            # power in grey.
            self.view.set_parts(
                an.part_outlines(self.board, parts, a, every=True, cache=self._outline_cache),
                power={p.designator: float(p.power_w or 0.0) for p in parts if p.dissipates},
                heatsinks={p.designator: tuple(getattr(p.heatsink, "also_on", None) or ())
                           for p in parts
                           if p.heatsink is not None and p.fitted and not p.excluded},
                parts_only=parts_only)
        else:
            self._update_preview_bodies()

    def _update_preview_bodies(self, redraw: bool = True) -> None:
        """Before a run, the parts' bodies for the 3D view (grey): read only
        while they would be drawn, and again only for parts that changed;
        and their heatsinks, placed as a run would place them, in 2D and 3D."""
        a, parts = self._shown_analysis()
        if self.board is None or a is not None:
            self.view.set_preview_bodies({}, redraw)
            return
        bodies: dict = {}
        if self.view.three_d and self.view.show_bodies:
            bodies = self._read_preview_bodies()
        sinks: dict = {}
        if any(p.heatsink is not None for p in parts):
            from fyta.thermal.build import place_sinks
            try:
                # The bodies' heights set a case-mounted sink's base; without
                # them (2D) the parts' entered heights do, as in a run without.
                sinks, _skipped = place_sinks(self.board, parts,
                                              {d: b for d, (b, _bot) in bodies.items()},
                                              self._preview_sink_cache)
            except Exception:  # noqa: BLE001 - a picture, not a result
                log.exception("Heatsinks before a run")
                sinks = {}
        self.view.set_preview_bodies(bodies, redraw, sinks=sinks)

    #: Up to this many parts' bodies are read at once (a placed part dragged,
    #: a model assigned), so the body follows the change; more (a design's
    #: first 3D view) are read in the background.
    _BODIES_AT_ONCE = 16
    #: The toast key of a background body read's progress card.
    _BODIES_TOAST = "bodies"
    #: A background body read that lands sooner than this shows no card.
    _BODIES_TOAST_DELAY_MS = 400
    #: Fewest seconds between progress reports sent from the read.
    _BODIES_PROGRESS_S = 0.1

    def _read_preview_bodies(self) -> dict:
        """The bodies to draw now: those read before, and those of a few
        changed parts read here; many more start a background read and are
        drawn when it lands (:meth:`_on_bodies_read`)."""
        from fyta.bodies import preview_from_cache, preview_plan, preview_read
        assert self.board is not None
        project_dir = (Path(self.project.design_path).parent
                       if self.project is not None and self.project.design_path else None)
        cache = self._preview_body_cache
        try:
            _, parts = self._shown_analysis()
            keys, missing = preview_plan(self.board, parts, cache, project_dir=project_dir)
            if len(missing) > self._BODIES_AT_ONCE:
                self._start_bodies_read(missing, keys, project_dir)
            elif missing:
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try:
                    cache.update(preview_read(self.board, missing, keys,
                                              project_dir=project_dir))
                finally:
                    QApplication.restoreOverrideCursor()
            return preview_from_cache(keys, cache)
        except Exception:  # noqa: BLE001 - a picture, not a result
            log.exception("Part bodies for the 3D view")
            return {}

    def _start_bodies_read(self, parts: list, keys: dict, project_dir: Path | None) -> None:
        """Read *parts*' bodies on a worker thread, with a progress card. One
        read at a time: a change made meanwhile is read when this one lands.
        A read for a design no longer open, or with the window closing,
        stops at its next progress report (closing then does not wait for
        every model to convert)."""
        if self._bodies_reading:
            return
        import threading
        import time

        from fyta.bodies import Cancelled, preview_read, progress_text
        self._bodies_reading = True
        board, generation, relay = self.board, self._bodies_generation, self._bodiesRead
        told = self._bodiesProgress
        last = [0.0]

        def report(stage: str, done: int, total: int) -> None:
            try:
                stale = self._bodies_closing or generation != self._bodies_generation
            except RuntimeError:            # the window has gone
                stale = True
            if stale:
                raise Cancelled
            now = time.monotonic()
            if done in (0, total) or now - last[0] >= self._BODIES_PROGRESS_S:
                last[0] = now
                try:
                    told.emit(generation, stage, done, total)
                except RuntimeError:        # the window has gone
                    raise Cancelled from None

        def work() -> None:
            try:
                got = preview_read(board, parts, keys, project_dir=project_dir,
                                   progress=report)
            except Cancelled:
                got = {}                    # not wanted: the landing drops it
            except Exception:  # noqa: BLE001 - a picture, not a result
                log.exception("Part bodies for the 3D view")
                # Kept as bodiless, so the landing does not start the read again.
                got = {keys[p.designator]: None for p in parts}
            try:
                relay.emit(generation, got)
            except RuntimeError:            # the window has gone
                pass

        threading.Thread(target=work, name="fyta-part-bodies", daemon=True).start()
        self.statusBar().progress(self._BODIES_TOAST, progress_text("", 0, 0),
                                  delay_ms=self._BODIES_TOAST_DELAY_MS)

    def _on_bodies_progress(self, generation: int, stage: str, done: int, total: int) -> None:
        if not self._bodies_reading or generation != self._bodies_generation:
            return
        from fyta.bodies import progress_text
        self.statusBar().progress(self._BODIES_TOAST, progress_text(stage, done, total),
                                  done, total, delay_ms=self._BODIES_TOAST_DELAY_MS)

    def _on_bodies_read(self, generation: int, got: dict) -> None:
        """A background read landed: keep its bodies (unless another design
        has been opened since) and draw what the parts are now."""
        from fyta.bodies import done_text
        self._bodies_reading = False
        if generation == self._bodies_generation:
            # Entries are keyed by all a body is made from, so those of parts
            # changed meanwhile are simply not used (and dropped next time).
            self._preview_body_cache.update(got)
            self.statusBar().end_progress(self._BODIES_TOAST, done_text(got))
        else:
            self.statusBar().end_progress(self._BODIES_TOAST)
        if self.board is not None:
            self._update_preview_bodies()
            if self.view.three_d:
                self.chassis.refresh()          # the 3D models panel's body rows

    def wait_part_bodies(self, timeout_ms: int = 120000) -> bool:
        """Block (processing events) until a background body read lands. For tests."""
        import time
        end = time.monotonic() + timeout_ms / 1000
        while self._bodies_reading and time.monotonic() < end:
            QApplication.processEvents()
            time.sleep(0.01)
        return not self._bodies_reading

    # --- what the board shows: the design or a scenario ---------------------------------

    def _fill_scenario_menu(self) -> None:
        tab = self.scenarios_tab
        running = tab._worker.scenario.id if tab._worker else None
        self.scenario_indicator.fill_menu(tab.scenarios, tab.current(), tab.results, running)

    def _select_scenario(self, scenario_id: str | None) -> None:
        # Finish editing the old setup before we put another one in its controls.
        focused = self.focusWidget()
        if focused is not None:
            focused.clearFocus()
        self.scenarios_tab.select(scenario_id)

    def _board_reference_options(self):
        """Solved alternatives for Board only. Scenario tables always use the design."""
        tab = self.scenarios_tab
        s = self.editing_scenario
        if s is None or s.id not in tab.results:
            return []
        active = tab.results[s.id]
        running = tab._worker.scenario.id if tab._worker else None
        return [other for other in tab.scenarios
                if other.id not in (s.id, running) and other.id in tab.results
                and comparable_layers(active.analysis, tab.results[other.id].analysis)]

    def _board_reference_scenario(self):
        if self._board_reference_id is None:
            return None
        return next((s for s in self._board_reference_options() if s.id == self._board_reference_id), None)

    def _set_board_reference(self, sid: str | None) -> None:
        if sid is not None and not any(s.id == sid for s in self._board_reference_options()):
            return
        self._board_reference_id = sid
        self._refresh_active_result()

    def _swap_board_scenarios(self) -> None:
        ref = self._board_reference_scenario()
        if ref:
            self._select_scenario(ref.id)

    def _update_scenario_indicator(self) -> None:
        s = self.editing_scenario
        tab = self.scenarios_tab
        board = self.tabs.currentWidget() is self.board_page
        pending = ""
        if s and s.id not in tab.results:
            running = tab._worker and tab._worker.scenario.id == s.id
            pending = "Running…" if running else "Run Scenario (F5)"
            self.temps_tab.headline.setText("Running…" if running else
                                            "Run Scenario (F5) to see temperatures.")
        self.scenario_indicator.set_result(
            bool(tab.scenarios), s.name if s else None, on_board=board,
            change=self.view.mode == MODE_CHANGE, swipe=self.view.mode == MODE_SWIPE,
            pending=pending, temperature=self.view.temperature_field,
            reference=self.view.reference_name if self.view.mode in (MODE_SWIPE, MODE_CHANGE) else None)
        self.view_toolbar.defer()

    def _accept_scenario_base(self) -> None:
        # Running a scenario can also solve a missing or outdated base. Keep
        # that actual result available when the user switches back to it.
        if self._results_up_to_date():
            return
        base = self.scenarios_tab._base_analysis()
        if base is None:
            return
        self.analysis = base
        self._stale = False
        self._results_note = self._run_summary(base)
        self._results_setup = None
        try:
            self._results_setup = solve_cache.setup_key(self.board, self.project, normalise=True)
        except Exception as e:  # noqa: BLE001 - mark stale on the next change
            log.warning("Couldn't identify the scenario's base setup (%s).", e)
        self._refresh_run_button(self._results_note)
        self.checklist.refresh()

    def _refresh_active_result(self) -> None:
        """The selected scenario drives every tab, even before it has a result."""
        tab = self.scenarios_tab
        s = self.editing_scenario
        res = tab.results.get(s.id) if s else None
        if s or self._shown is not None or self._pending_key is not None:
            self.editor.region.follow_selection()

        # The copper preview may show power labels before a solve. Only
        # re-resolve the parts when the selection or its power inputs change.
        key = None
        if s and res is None:
            key = (s.id, id(self.parts), s.power_scale, copy.deepcopy(s.parts))
            if self._pending_key != key:
                from fyta.scenarios import scenario_part_setups
                assert self.project is not None
                setups = scenario_part_setups(self.project.parts, s)
                self._pending_parts = resolve_parts(self.board, setups)
                for part in self._pending_parts:
                    if part.power_w is not None:
                        part.power_w *= s.power_scale
        pending_changed = key != self._pending_key
        self._pending_key = key
        if key is None:
            self._pending_parts = []
        analysis = res.analysis if res else None if s else self.analysis
        # Choosing the left scenario in the title bar or table also swaps the pair.
        if s and s.id == self._board_reference_id and self._shown is not None:
            self._board_reference_id = self._shown.scenario.id
        ref = self._board_reference_scenario()
        self._board_reference_id = ref.id if ref else None
        base = tab.results[ref.id].analysis if ref else res.base if res else None
        reference_name = ref.name if ref else None
        if pending_changed or res is not self._shown or self.view.analysis is not analysis:
            self._show_source(res, analysis, base, reference_name)
        else:
            self.view.source_label = f"Scenario: {s.name}" if s else ""
            if self.view.base is not base or self.view.reference_name != reference_name:
                self.view.set_reference(base, reference_name)
                if self.view.mode in (MODE_SWIPE, MODE_CHANGE):
                    self._update_scale(reset=True)
            self._update_scenario_indicator()

    def show_scenario_on_board(self, scenario_id: str, *, compare: bool = False) -> bool:
        res = self.scenarios_tab.results.get(scenario_id)
        if res is None or (compare and not comparable_layers(res.analysis, res.base)):
            return False
        if self.editing_scenario is None or self.editing_scenario.id != scenario_id:
            self.scenarios_tab.select(scenario_id)
        if self._shown is not res:
            return False
        self._choose_board_mode(MODE_TEMPERATURE, MODE_SWIPE if compare else "")
        self.tabs.setCurrentWidget(self.board_page)
        if compare:
            self.view.swipe.setFocus()
        return True

    def _show_source(self, res, analysis, base, reference_name: str | None) -> None:
        self._shown = res
        self._set_change_mode_offered(res is not None and comparable_layers(analysis, base))
        c = self.mode_combo
        if analysis is not None and c.currentData() == MODE_COPPER:
            c.blockSignals(True)
            c.setCurrentIndex(c.findData(MODE_TEMPERATURE))
            c.blockSignals(False)
        self.view.mode = str(c.currentData()) if analysis is not None else MODE_COPPER
        self.view.readout.clear()
        self._sync_cmap()
        s = self.editing_scenario
        self.view.set_analysis(analysis, base=base, reference_name=reference_name,
                               label=f"Scenario: {s.name}" if s else "")
        self._set_modes_available(analysis is not None)
        if analysis is None:
            self.temps_tab.clear()
        else:
            self.temps_tab.show_analysis(analysis)
        self._update_scenario_indicator()
        self._update_part_bodies()
        self._update_scale(reset=True)
        self._fill_part_list()
        self.editor.refresh_view()
        self.chassis.refresh()
        self._refresh_tab_strip_state()

    def _set_change_mode_offered(self, on: bool) -> None:
        c = self.mode_combo
        c.blockSignals(True)
        if not on and c.currentData() in (MODE_SWIPE, MODE_CHANGE):
            c.setCurrentIndex(c.findData(self.view.field_mode))
        for pos, (key, label, _title, _unit) in enumerate((SWIPE_MODE, CHANGE_MODE), start=1):
            k = c.findData(key)
            if on and k < 0:
                c.insertItem(pos, label, key)
            elif not on and k >= 0:
                c.removeItem(k)
        c.blockSignals(False)

    def _set_modes_available(self, solved: bool) -> None:
        """Before a run only Copper has anything to show: the other modes stay
        listed but greyed out, and the combo is put on Copper. Signals are
        held: the caller redraws (on load, set_board does)."""
        c = self.mode_combo
        model = c.model()
        assert isinstance(model, QStandardItemModel)
        # The board before a run is not the thermal mesh: nothing to show.
        self.show_mesh_act.setEnabled(solved)
        # Nor has it a heatmap to raise: the relief controls come and go (the
        # sidebar's, the View menu's and the toolbar's button).
        if getattr(self, "relief_row", None) is not None:
            self._sync_relief_controls()
        if getattr(self, "view_toolbar", None) is not None:
            self.view_toolbar.sync()
        for i in range(c.count()):
            on = solved or c.itemData(i) == MODE_COPPER
            item = model.item(i)
            if item is not None:
                item.setEnabled(on)
            c.setItemData(i, None if on else "Run first (F5): nothing to show until then",
                          Qt.ItemDataRole.ToolTipRole)
        if not solved:
            c.blockSignals(True)
            c.setCurrentIndex(max(c.findData(MODE_COPPER), 0))
            c.blockSignals(False)
            # No _sync_cmap: Copper draws flat, and the first result's switch
            # to Temperature fires _on_mode, which syncs it.
            self.view.mode = MODE_COPPER
            self.view.levels = None

    def _mode_enabled(self, i: int) -> bool:
        model = self.mode_combo.model()
        return bool(model.flags(model.index(i, 0)) & Qt.ItemFlag.ItemIsEnabled)

    def _sync_cmap(self) -> None:
        name = self._cmaps["change" if self.view.mode == MODE_CHANGE else "abs"]
        self.view.cmap = name
        self.scale.setColormap(name)

    def _fill_part_list(self) -> None:
        if hasattr(self, "view_toolbar"):
            self.view_toolbar.refresh()

    def show_part(self, designator: str | None, switch: bool = True,
                  frame: bool = True, details: bool = False) -> None:
        """Highlight a part on the board (None clears) and, with *frame*,
        zoom to it. With *details* (a part clicked on the board), out of
        editor mode, its values are shown read only in the editor's panel;
        the panel, once up, follows the highlight, and closes with it."""
        self.view.highlight = designator
        ed = getattr(self, "editor", None)
        if ed is not None and not ed.active and (details or ed.viewing is not None
                                                 or (designator is not None
                                                     and ed.region.selected)):
            ed.view_part(designator)
        body = self.view.part_bodies.get(designator) if designator else None
        if body is not None:
            li, geom, _s = body
            if li != self.view.active_layer:
                self._set_layer(li)
            self.view.redraw()
            if frame:
                self._frame_part(geom)
            if switch:
                self.tabs.setCurrentWidget(self.board_page)
        else:
            self.view.redraw()

    def _frame_part(self, geom) -> None:
        """Zoom the 2D view to a part's body (the 3D view is left as it is)."""
        if not self.view3d_act.isChecked():
            self.view.zoom_to(geom, margin=max(5.0, 2 * max(
                geom.bounds[2] - geom.bounds[0], geom.bounds[3] - geom.bounds[1])))

    # --- find (fyta.viewer.find_bar) ------------------------------------------------------

    def _sync_find_act(self) -> None:
        """Find is the Board tab's, with a design open."""
        self.find_act.setEnabled(self.board is not None
                                 and self.tabs.currentWidget() is self.board_page)

    def _find_step(self, direction: int) -> None:
        """F3 / Shift+F3: the next match or the one before; with the bar
        closed, open it."""
        if not self.find_act.isEnabled():
            return
        if self.find_bar.isVisible():
            self.find_bar.step(direction)
        else:
            self.find_bar.open()

    def find_candidates(self) -> list[tuple[str, str]]:
        """What Find searches: ``(designator, part number)`` of every part
        drawn on the board."""
        numbers = {p.designator: p.part_number for p in self._shown_analysis()[1]}
        return [(des, numbers.get(des) or "") for des in self.view.part_bodies]

    def find_part(self, designator: str, zoom: bool = True) -> bool:
        """Find's hit: as a click on the part, on whichever side of the board
        it is, and with *zoom* framed as well (2D only). In editor mode the
        part becomes the selection, after the Unsaved Changes question when
        the form holds edits not applied. False when that was cancelled, or
        the part is not on the board: nothing changed."""
        body = self.view.part_bodies.get(designator)
        if body is None:
            return False
        ed = self.editor
        if not ed.active:
            self.show_part(designator, switch=False, frame=zoom, details=True)
            self.select_in_part_list(designator)
            return True
        ed.select(designator)
        if ed.selected != designator or ed.multi:
            return False                     # Unsaved Changes: Cancel
        li, geom, _status = body
        if li != self.view.parts_layer():
            # The other side: a click could not have reached it.
            self._set_layer(li)
        if zoom:
            self._frame_part(geom)
        return True

    def _set_layer(self, row: int) -> None:
        """Make *row* the active layer, in the panel and on the board."""
        self.layers_panel.set_active(row)
        self._push_layer_style()                         # it may have shown the layer
        self._on_layer(row)

    def _push_layer_style(self) -> None:
        p = self.layers_panel
        self.view.layer_visible = p.visible()
        self.view.layer_alpha = p.opacity()
        self.view.layer_solid = p.solid()
        self.view.layer_colours = list(p.colours)

    def _on_layers_changed(self) -> None:
        before = self.view.layer_index
        self._push_layer_style()
        if self.view.layer_index != before:
            # No active layer: the view follows the nearest shown layer,
            # which an eye just changed.
            self.view.levels = None
            self.view.redraw()
            self._update_scale(reset=True)
        else:
            self.view.redraw()
        self._remember_layers()

    def _remember_layers(self) -> None:
        """Keep the Physical layers panel's state in the project's viewer
        settings and save it shortly."""
        if self.project is None or not self.layers_panel.names:
            return
        state = self.layers_panel.state()
        if self.project.viewer_settings.get(LAYERS_KEY) != state:
            self.project.viewer_settings[LAYERS_KEY] = state
            self._layers_save_timer.start()

    def _on_barrels_changed(self) -> None:
        """The board view shows other barrels: the Board Features panel's via
        rows follow (the view redraws next, with the new styles)."""
        self.features_panel.set_barrels(*self.view.barrel_counts())
        self.view.feature_styles = self.features_panel.styles()

    def _prepare_features(self) -> None:
        """Keep the sidebar and renderer in the same mode, including automatic changes."""
        look = self.view.look if self.view.realistic_shown() else None
        if self.features_panel.set_look(look):
            self.view.feature_styles = self.features_panel.styles()

    def _on_features_changed(self) -> None:
        self.view.set_feature_styles(self.features_panel.styles())
        if self.project is None:
            return
        import copy
        state = copy.deepcopy(self.features_panel.state())
        if self.project.viewer_settings.get(FEATURES_KEY) != state:
            self.project.viewer_settings[FEATURES_KEY] = state
            self._layers_save_timer.start()

    def _on_surroundings_changed(self) -> None:
        from fyta.viewer.surroundings_panel import SURROUNDINGS_KEY
        state = self.surroundings_panel.state()
        self.view.set_surround_styles(self.surroundings_panel.styles())
        if self.project is not None and self.project.viewer_settings.get(SURROUNDINGS_KEY) \
                != state:
            self.project.viewer_settings[SURROUNDINGS_KEY] = state
            self._layers_save_timer.start()

    def _flush_layers_save(self) -> None:
        """Write a pending layer-panel save now (before the design changes
        or the window closes)."""
        if self._layers_save_timer.isActive():
            self._layers_save_timer.stop()
            self._save_project()

    def _on_layer(self, row: int) -> None:
        """The active layer changed; *row* < 0: none is active."""
        self.view.layer_index = row if row >= 0 else None
        self.view.readout.clear()
        self.view.levels = None
        self.view.redraw()
        self._update_scale(reset=True)
        self._remember_layers()

    def _on_layer_picked(self, row: int) -> None:
        self._set_layer(row)
        self.tabs.setCurrentWidget(self.board_page)

    def _choose_board_mode(self, field: str, comparison: str) -> None:
        """Apply a grid cell as one change, even when only the field changes."""
        if self.view.mode == (comparison or field) and self.view.field_mode == field:
            return
        index = self.mode_combo.findData(comparison or field)
        if index < 0 or not self._mode_enabled(index):
            return
        if comparison:
            self.view.set_comparison_field(field)
        if self.mode_combo.currentIndex() == index:
            self._on_mode(index)
        else:
            self.mode_combo.setCurrentIndex(index)

    def _on_mode(self, _index: int) -> None:
        previous = self.view.mode
        previous_field = self.view.field_mode
        self.view.mode = str(self.mode_combo.currentData())
        self.view.readout.clear()
        keep_scale = ({previous, self.view.mode} == {previous_field, MODE_SWIPE}
                      and self.view.field_mode == previous_field
                      and self.view.levels is not None
                      and self.scale.selectedRange() != self.scale.bar.dataRange())
        if self.view.mode == MODE_SWIPE and self.view.three_d:
            self.view3d_act.setChecked(False)
        self._update_scenario_indicator()
        self.view.levels = None
        self._sync_cmap()
        self.view.redraw()
        self._update_scale(reset=not keep_scale)
        if self.view.mode == MODE_SWIPE and self.tabs.currentWidget() is self.board_page:
            self.view.swipe.setFocus()
        if hasattr(self, "layer_spacing_slider") and hasattr(self, "relief_axis_box"):
            self._sync_relief_controls()      # the realistic board hides the spacing

    def _on_copper_only(self, on: bool) -> None:
        self.view.copper_only = on
        self.view.redraw()

    def flip_board(self) -> None:
        """Turn over the board without changing layer visibility or zoom."""
        self.view.viewer.flip_board()
        self._follow_board_face()
        self.view.redraw()
        self._update_scale()

    def _follow_board_face(self) -> None:
        view = self.view
        self._last_board_side = view.viewer.from_bottom
        # The outer layer supplies the parts, field and hover readout on
        # that face. Keep an inner selection and never open a hidden eye.
        last = len(view.layers) - 1
        near = last if view.viewer.from_bottom else 0
        if (last > 0 and view.active_layer in (0, last)
                and view.layer_shown(near) and view.layer_shown(last - near)):
            self.layers_panel.set_active(near)
            view.active_layer = near
        view.readout.clear()
        view._last_pick = None

    def _on_3d(self, on: bool) -> None:
        if on and self.view.mode == MODE_SWIPE:
            self.mode_combo.setCurrentIndex(self.mode_combo.findData(self.view.field_mode))
        self.view.three_d = on
        self.view.levels = None
        # The redraw below draws the new bodies, once and in the new mode.
        self._update_preview_bodies(redraw=False)
        # The view mode first: the relief (and the star on it) is only in 3D.
        self.view.viewer.set_view_mode("3d" if on else "2d")
        if on:
            self._last_board_side = self.view.viewer.from_bottom
        elif self.view.viewer.from_bottom != self._last_board_side:
            # Orbiting or clicking the cube can also change the viewed face.
            self._follow_board_face()
        self.view.redraw()
        if on:
            # Open at the board view's tilted default (BoardView), not
            # looking straight down; 0 resets to the same pose.
            self.view.viewer.fit_3d_view()
        self._sync_relief_controls()
        self._update_scale(reset=True)

    # --- relief view (FYPA's, fypa/viewer/viewport.py at e37b443) ------------------------

    def _sync_relief_controls(self) -> None:
        """Relief list in 3D only, and only once there are results (before a
        run the board has no heatmap to raise; the View menu's entry is off
        too); the height slider while a relief is on; the axis box in the
        ignoring-layers relief only."""
        in_3d = self.view3d_act.isChecked()
        solved = self.view.analysis is not None
        mode = self.relief_combo.currentIndex() if in_3d and solved else 0
        self.relief_row.setVisible(in_3d and solved)
        self.relief_act.setEnabled(solved)
        # The realistic board is drawn to scale: no spacing to set.
        show_spacing = in_3d and mode != 2 and not self.view.realistic_shown()
        self.layer_spacing_label.setVisible(show_spacing)
        self.layer_spacing_slider.setVisible(show_spacing)
        self.relief_height_label.setVisible(mode != 0)
        self.relief_height_reset.setVisible(mode != 0)
        self.relief_height_slider.setVisible(mode != 0)
        self.relief_axis_box.setVisible(mode == 2)
        self.relief_act.setText(f"Relief View [{('off', 'per layer', 'ignoring layers')[mode]}] (Z)")
        self.relief_axis_act.setText("Relief axis [shown]" if self.relief_axis_box.isChecked()
                                     else "Relief axis [hidden]")
        self.relief_axis_act.setEnabled(mode == 2)

    def _on_relief_mode(self, index: int) -> None:
        self.view.relief_mode = index
        self._sync_relief_controls()
        if self.view3d_act.isChecked():
            self.view.redraw()

    def _on_layer_spacing(self, value: int) -> None:
        """Live drag: the stack is rebuilt at most every 60 ms and once more
        when the slider rests. (No stretch of the whole view meanwhile: that
        would stretch the air region and the models with the layers.)"""
        self.layer_spacing_label.setText(f"Layer spacing: {value}×")
        if not self._spacing_timer.isActive():
            self._spacing_timer.start()

    def _on_relief_height(self, value: int) -> None:
        """Live drag: one uniform for the mesh; the star (which carries its
        own z) is re-seated once the drag settles."""
        self.relief_height_label.setText(f"Relief height: {value}%")
        self.relief_height_reset.setEnabled(value != RELIEF_DEFAULT_PCT)
        self.view.relief_pct = value
        if self.view.relief_active():
            self.view.apply_relief()
            self._marker_timer.start()

    def _refresh_board_origin_label(self, on: bool) -> None:
        self.board_origin_act.setText(
            "Board origin (0, 0) [shown]" if on else "Board origin (0, 0) [hidden]")

    def _show_standard_view(self, name: str) -> None:
        """View > Standard 3D Views: switch to 3D if needed, then turn the
        camera to *name* and frame the board."""
        if not self.view3d_act.isChecked():
            self.view3d_act.setChecked(True)
        self.view.viewer.set_standard_view(name)

    def _on_orthographic(self, on: bool) -> None:
        """View > Orthographic 3D: persist and apply the projection."""
        from fyta.viewer.prefs import save_orthographic_3d
        save_orthographic_3d(on)
        self.view.viewer.set_projection("orthographic" if on else "perspective")

    def _on_model_colours(self, on: bool) -> None:
        """View > Model Colours: persist and apply."""
        from fyta.viewer.prefs import save_model_colours
        save_model_colours(on)
        self.view.set_model_colours(on)

    def _set_show_board_origin(self, on: bool) -> None:
        """View > Board origin: persist and apply the origin glyph."""
        from fyta.viewer.prefs import save_show_board_origin
        on = bool(on)
        save_show_board_origin(on)
        self.view.viewer.set_show_board_origin(on)
        self._refresh_board_origin_label(on)

    def _set_show_mesh(self, on: bool) -> None:
        """View > Show Mesh / Hide Mesh, as FYPA's (not remembered)."""
        self.view.set_show_mesh(on)
        self.show_mesh_act.setText("Hide Mesh" if on else "Show Mesh")

    def _refresh_scale_bar_label(self, on: bool) -> None:
        self.scale_bar_act.setText("Scale bar [shown]" if on else "Scale bar [hidden]")

    def _set_show_scale_bar(self, on: bool) -> None:
        """View > Scale bar: persist and apply the 2D scale bar."""
        from fyta.viewer.prefs import save_show_scale_bar
        on = bool(on)
        save_show_scale_bar(on)
        self.view.viewer.set_show_scale_bar(on)
        self._refresh_scale_bar_label(on)

    def _on_relief_axis(self, on: bool) -> None:
        from fyta.viewer.prefs import save_show_relief_axis
        save_show_relief_axis(on)
        self.view.relief_axis_on = on
        self.view.push_relief_axis()
        self._sync_relief_controls()

    def _hotkey_toggle_relief(self) -> None:
        """Z / View menu: cycle Off, Per layer, Ignoring layers. From 2D it
        switches to 3D with per-layer relief (FYPA's). Nothing before a run:
        there is no heatmap to raise."""
        if self.view.analysis is None:
            self.statusBar().showMessage(
                "Relief raises the board by its heatmap: run first (F5).", 5000)
            return
        if not self.view3d_act.isChecked():
            self.relief_combo.setCurrentIndex(1)
            self.view3d_act.setChecked(True)
            return
        self.relief_combo.setCurrentIndex((self.relief_combo.currentIndex() + 1) % 3)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt override)
        if obj is self.view.viewer and event.type() == QEvent.Type.Resize:
            self._position_scale_overlay()
            if getattr(self, "editor", None) is not None:
                self.editor.position()
            if getattr(self, "view_toolbar", None) is not None:
                self.view_toolbar.defer()
            if getattr(self, "find_bar", None) is not None:
                self.find_bar.position()
            if getattr(self, "view_cube", None) is not None:
                self.view_cube.position()
        return super().eventFilter(obj, event)

    def _position_scale_overlay(self) -> None:
        """Pin the colour-scale strip to the board view's bottom-left corner
        (FYPA's ``_position_scale_overlay``, fypa/viewer/probes.py)."""
        bar = getattr(self, "_scale_overlay", None)
        if bar is None:
            return
        gl = self.view.viewer
        margin = 12
        bar.move(margin, max(margin, gl.height() - bar.height() - margin))
        bar.raise_()
        speed = getattr(self, "_speed_overlay", None)
        if speed is not None:
            # the Air speed strip over the colour scale's (or in its place)
            below = bar.y() if bar.isVisibleTo(gl) else gl.height() - margin
            speed.move(margin, max(margin, below - speed.height() - 6))
            speed.raise_()
        # The 2D scale bar keeps clear of the strip while it shows.
        gl.set_bottom_left_inset(bar.x() + bar.width() if bar.isVisibleTo(gl) else 0.0)

    def _update_scale(self, reset: bool = False) -> None:
        mode = self.view.mode
        title, unit = self.view.mode_label()
        a = self.view.analysis
        if a is not None and title and mode != MODE_SWIPE:
            # The air model that made the colours, so a screenshot keeps it.
            model = "solved air" if a.air_model == "solved" else "correlations"
            if a.air_quality == "draft":
                model = "Draft air, reduced accuracy"
            elif a.air_quality == "fine":
                model = "Fine air"
            title = f"{title} ({model})"
        self.scale.setLabelUnit(title, unit)
        shown = self.view.analysis is not None and mode != MODE_COPPER
        self.scale.setVisible(shown)
        self._scale_overlay.setVisible(shown)
        self._position_scale_overlay()    # also tells the scale bar where it is
        if not shown:
            return
        lo, hi = self.view.data_range()
        hi = hi if hi > lo else lo + 1e-9
        sel_hi = hi
        if mode not in (MODE_TEMPERATURE, MODE_SWIPE, MODE_CHANGE):
            # Heat flow and power density span decades, peaking in a few
            # triangles: start the scale at the 99th percentile (FYPA's
            # outlier window); the slider still reaches the peak.
            sel_hi = min(hi, max(self.view.percentile(99.0), lo + 1e-9))
        sel_lo = lo
        if not reset:
            # A manual window in Swipe can lie entirely outside the scenario range.
            low, high = self.scale.selectedRange()
            if max(low, lo) < min(high, hi):
                sel_lo, sel_hi = max(low, lo), min(high, hi)
        self.scale.setRange(lo, hi, sel_min=sel_lo, sel_max=sel_hi)
        self._on_scale_range(*self.scale.selectedRange())

    def _on_speeds(self, fastest: float, shown: bool, spacing: str = "") -> None:
        """The velocity arrows' speeds changed (a run, the plane moved, the
        row shown or hidden): the Air speed scale follows, from still to
        the fastest arrow; its title gives the arrows' spacing."""
        from fyta import display_units as du
        self.speed_scale.setLabelUnit("Air speed", du.unit(du.SPEED))
        self.speed_scale.title_label.setText(
            "<b>Air speed</b>" + (f": arrows every {spacing}" if spacing else ""))
        self.speed_scale.setVisible(shown)
        self._speed_overlay.setVisible(shown)
        if shown:
            hi = max(du.to_display(fastest, du.SPEED), 1e-9)
            self.speed_scale.setRange(0.0, hi, reset_selection=True)
            self.view.speed_levels = None
        self._position_scale_overlay()

    def _on_speed_range(self, lo: float, hi: float) -> None:
        from fyta import display_units as du
        self.view.speed_levels = (du.from_display(lo, du.SPEED),
                                  du.from_display(hi, du.SPEED))
        self.view.push_air_arrows()

    def _on_speed_cmap(self, name: str) -> None:
        self.view.speed_cmap = name
        self.view.push_air_arrows()

    def _on_scale_range(self, lo: float, hi: float) -> None:
        self.view.levels = (lo, hi)
        self.view.viewer.set_levels(lo, hi if hi > lo else lo + 1e-9)
        self.view.levels_changed()

    def _on_cmap(self, name: str) -> None:
        self._cmaps["change" if self.view.mode == MODE_CHANGE else "abs"] = name
        self.view.cmap = name
        self.view.redraw()

    def _on_escape(self) -> None:
        if self.view_toolbar.flow_controls.isVisible():
            self.view_toolbar.flow_controls.hide()
            return
        if self.find_bar.isVisible():
            self.find_bar.close_bar()        # the part it found stays selected
            return
        ed = self.editor
        if ed.active and (ed.selected or ed.multi or ed.place_btn.isChecked()
                          or ed.contact_btn.isChecked() or ed.coin_btn.isChecked()):
            ed.place_btn.setChecked(False)
            ed.contact_btn.setChecked(False)
            ed.coin_btn.setChecked(False)
            self.editor.select(None)
            return
        if ed.region.selected:
            ed.region.select(False)
            return
        self.show_part(None)

    def _on_board_click(self, x: float, y: float) -> None:
        # Editor mode's click, or out of it the air region's (selected, its
        # values read only).
        if self.editor.click(x, y):
            return
        # A part clicked is highlighted where it is (no zoom) and its values
        # shown read only in the panel; a click off every part clears both.
        des = self.view.part_at(x, y)
        self.show_part(des, switch=False, frame=False, details=True)
        self.select_in_part_list(des)

    def select_in_part_list(self, des: str | None) -> None:
        """Keep the Parts bar in sync without changing the board selection."""
        self.view_toolbar.results.select(des)

    def _on_hover_tip(self, _x: float, _y: float, inside: bool) -> None:
        if not self.tooltip_act.isChecked() or not inside:
            QToolTip.hideText()
            return
        from PySide6.QtGui import QCursor
        QToolTip.showText(QCursor.pos(), self.view.readout.text().replace("   ·   ", "\n"),
                          self.view.viewer)

    # ======================================================================
    # Reports, about, window events
    # ======================================================================

    def _on_report(self) -> None:
        """Reports > Generate Report…: the settings, where to save, then the
        build in the background (fyta.viewer.report_dialog)."""
        from fyta.viewer.report_dialog import generate_report
        generate_report(self)

    def _on_check_updates(self) -> None:
        from fyta.viewer.update_ui import update_session
        update_session().check_now(self)

    def _on_about(self) -> None:
        from fyta.viewer.about import show_about
        show_about(self)

    def showEvent(self, ev) -> None:  # noqa: N802 (Qt override)
        super().showEvent(ev)
        if not getattr(self, "_icon_applied", False):
            self._icon_applied = True
            apply_window_icon(self)

    def resizeEvent(self, e) -> None:  # noqa: N802 (Qt override)
        super().resizeEvent(e)
        watch = getattr(self, "design_watch", None)
        if watch is not None:
            watch.position()

    def statusBar(self):  # noqa: N802 (Qt override)
        """Messages show as toasts (FYPA's :mod:`toast`), not a status bar."""
        bar = getattr(self, "_toast_bar", None)
        if bar is None:
            from fyta.viewer.fypa_copies.toast import ToastBar
            bar = self._toast_bar = ToastBar(self)
        return bar

    def notify(self, text: str, timeout_ms: int = 15000) -> None:
        self.statusBar().notify(text, timeout_ms)

    def closeEvent(self, ev) -> None:  # noqa: N802 (Qt override)
        editor = getattr(self, "editor", None)
        if editor is not None and not editor.confirm_leave():
            ev.ignore()
            return
        self.scenarios_tab.stop()
        if not self.scenarios_tab.wait(5.0):
            # A worker still owns the base mesh and may be using MKL.
            ev.ignore()
            return
        if self.spacemouse is not None:
            self.spacemouse.shutdown()
        self._bodies_closing = True
        self.stop()
        self._flush_layers_save()
        if self._report_job is not None:
            self._report_job.worker.cancel = True
        report_thread = self._report_job.worker_thread if self._report_job is not None else None
        for th in (self._thread, self._solve_thread, report_thread):
            if th is not None:
                th.quit()
                th.wait(5000)
        from fyta.thermal.fem import release_kept
        release_kept()
        super().closeEvent(ev)


__all__ = ["DESIGN_FILTER", "FytaWindow"]
