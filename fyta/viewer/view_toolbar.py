"""Canvas controls and part readings for FYTA's board view."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QSize, Qt, QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QCheckBox, QFrame, QHBoxLayout, QMenu, QToolButton

from fyta import display_units as du
from fyta.viewer import prefs
from fyta.viewer.fypa_copies import theme
from fyta.viewer.bench_overlay import Annotations, Backdrop
from fyta.viewer.bench_style import (
    BOARD_ICONS,
    DEFAULT_BOARD_ICONS,
    MODE_ICONS,
    icon,
    sheet,
    style_tabs,
)
from fyta.viewer.bench_widgets import (
    BoardIconDialog,
    ModeButton,
    Pin,
    ResultStrip,
    ShareBar,
    tool,
)


_RELIEF_NAMES = ("off", "per layer", "ignoring layers")


class StateButton(QToolButton):
    """Display the current state of a view action, including all three relief modes."""

    def __init__(self, labels, images):
        super().__init__()
        self.labels = labels
        self.images = images
        self.setObjectName("benchAction")
        self.set_state(0)

    def set_state(self, state):
        self.state = state
        self.setText(self.labels[state])
        self.setAccessibleName(self.labels[state])
        self.apply_theme()

    def apply_theme(self):
        colour = theme.current_theme()["accent" if self.state else "fg_muted"]
        self.setIcon(icon(self.images[self.state], colour))


class ViewToolbar(QFrame):
    """Switch between a floating row and a docked toolbar without losing view state."""

    def __init__(self, win):
        super().__init__(win.view)
        self.win = win
        self.setObjectName("benchBar")
        self._key = None
        self._part = None
        self._scheduled = False
        win.view.layout().insertWidget(0, self)
        win.view.layout().setSpacing(4)
        win.board_page.layout().setContentsMargins(9, 4, 7, 5)

        win._sidebar_widget.layout().setContentsMargins(1, 2, 3, 4)
        bar = self.row = QHBoxLayout(self)
        bar.setContentsMargins(5, 4, 5, 4)
        self.backdrop = Backdrop(win.view.viewer)
        self.icon_dialog = None
        self.pair = prefs._load_choice("bench/boardIcons", (DEFAULT_BOARD_ICONS, *BOARD_ICONS))
        self.mode = ModeButton()
        menu = QMenu(self.mode)
        menu.aboutToShow.connect(self.mode_menu)
        self.mode.setMenu(menu)
        bar.addWidget(self.mode)
        self.more = tool("More", "More canvas controls")
        self.more.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.more.setMenu(QMenu(self.more))
        self.more.menu().aboutToShow.connect(self.controls_menu)
        self.more.hide()
        bar.addWidget(self.more)
        self.tools = QFrame()
        bar.addWidget(self.tools, 1)
        bar = self.tool_row = QHBoxLayout(self.tools)
        bar.setContentsMargins(0, 0, 0, 0)
        self.set_control_spacing(3)

        def button(labels, images):
            btn = StateButton(labels, images)
            bar.addWidget(btn)
            return btn

        self.view3d_btn = button(("2D", "3D"), ("square", "cube"))
        self.iso = tool("Isotherms", "Show isotherms")
        self.tags = tool("Callouts", "Label up to twelve visible heat loads")
        for toggle in (self.iso, self.tags):
            toggle.setCheckable(True)
            toggle.setChecked(True)
            bar.addWidget(toggle)
        self.overlay = Annotations(win.view, self.iso, self.tags)
        bar.addStretch()

        self.style_btn = button(("Layers", "Realistic"), BOARD_ICONS[self.pair][1:])
        self.docked_style_index = bar.indexOf(self.style_btn)
        self.relief_btn = button(
            ("Relief off", "Layer relief", "Full relief"),
            ("relief_flat", "relief_layers", "relief_shared"),
        )
        self.bodies_btn = button(("Bodies off", "Bodies on"), ("chip_hidden", "chip"))
        self.ortho_btn = button(("Perspective", "Orthographic"), ("focus_fan", "focus_parallel"))
        self.fit = tool("Fit", "Fit the board in the viewport", self.fit_board)
        bar.addWidget(self.fit)

        self.pin = Pin(win)
        self.results = ResultStrip(win)
        for table in (win.temps_tab.parts, win.temps_tab.routes):
            table.setItemDelegateForColumn(2, ShareBar(table, budget=table is win.temps_tab.parts))
        win.view.layout().addWidget(self.results)
        self.options = win.menuBar().addMenu("&Bench")
        self.floating = self.options.addAction("Float canvas controls")
        self.floating.setCheckable(True)
        self.floating.toggled.connect(self.place_controls)
        self.labels = QCheckBox("Show toolbar captions")
        self.labels.setChecked(prefs.load_toolbar_captions())
        self.labels.setToolTip("Show names beside the canvas icons when there is enough room.")
        row, _ = win.appearance_form.getWidgetPosition(win.scheme_combo)
        win.appearance_form.insertRow(row + 1, "Canvas", self.labels)
        self.labels.toggled.connect(prefs.save_toolbar_captions)
        self.labels.toggled.connect(self.update_bar)
        self.large = self.option("Large toolbar icons", "large", True)
        self.compact = self.option("Compact spacing", "compact", False)
        self.summary = self.option("Part summary", "summary", True)
        self.tracking = self.option("Track cursor on colour scale", "tracking", True)
        self.pin.set_tracking(self.tracking.isChecked())
        self.iso.toggled.connect(self.update_bar)
        self.tags.toggled.connect(self.update_bar)
        self.large.toggled.connect(self.update_bar)
        self.compact.toggled.connect(self.apply_theme)
        self.summary.toggled.connect(self.refresh)
        self.tracking.toggled.connect(self.pin.set_tracking)
        self.options.addAction("Board style icons…", self.choose_icons)
        self.options.addAction("Release scale pin", self.pin.clear)

        # Click: drive the action / list. The buttons' states follow them
        # back (sync), so a click never leaves a button out of step.
        self.view3d_btn.clicked.connect(lambda _on: win.view3d_act.toggle())
        self.style_btn.clicked.connect(lambda _on: win.realistic_act.toggle())
        self.bodies_btn.clicked.connect(lambda _on: win.bodies_act.toggle())
        self.ortho_btn.clicked.connect(lambda _on: win.ortho_act.toggle())
        self.relief_btn.clicked.connect(lambda _on: self._cycle_relief())
        win.view3d_act.toggled.connect(lambda _on: self.sync())
        win.realistic_act.toggled.connect(lambda _on: self.sync())
        win.bodies_act.toggled.connect(lambda _on: self.sync())
        win.ortho_act.toggled.connect(lambda _on: self.sync())
        win.relief_combo.currentIndexChanged.connect(lambda _i: self.sync())
        # Loads and scenario changes can set the mode with combo signals blocked.
        win.view.redrawn.connect(self._sync_style)

        for signal in (
            win.view.redrawn,
            win.loaded,
            win.solved,
            win.view.clicked,
            win.mode_combo.currentIndexChanged,
            win.relief_combo.currentIndexChanged,
            win.source_combo.currentIndexChanged,
            win.temperature_units.currentIndexChanged,
            win.tabs.currentChanged,
        ):
            signal.connect(self.defer)
        win._tab_strip.tab_button(win._tab_temps).installEventFilter(self)
        win._sidebar_widget.installEventFilter(self)

        win.loaded.connect(self.refresh)
        win.solved.connect(self.refresh)
        self.floating.setChecked(prefs._load_bool("bench/floating", True))
        self.floating.toggled.connect(lambda on: prefs._save("bench/floating", on))
        self.sync()
        self.restyle()

    def _sync_style(self) -> None:
        """Keep the saved choice when the drawing has no board style to switch."""
        available = self.win.view.realistic_available()
        self.win.realistic_act.setVisible(available)
        self.win.realistic_act.setEnabled(available)
        self.style_btn.setVisible(available)

    def _cycle_relief(self) -> None:
        """As Z: Off, Per layer, Ignoring layers in turn."""
        self.win._hotkey_toggle_relief()
        self.sync()

    def sync(self) -> None:
        """States and tooltips from the window's state; in 2D only the
        2D / 3D switch, in 3D the 3D-only buttons as well. Relief only once
        there are results: before a run the board has no heatmap to raise."""
        w = self.win
        in_3d = w.view3d_act.isChecked()
        solved = getattr(w, "analysis", None) is not None
        bodies = w.bodies_act.isChecked()
        ortho = w.ortho_act.isChecked()
        relief = max(0, w.relief_combo.currentIndex())
        realistic = w.realistic_act.isChecked()
        self.view3d_btn.set_state(int(in_3d))
        self.style_btn.set_state(int(realistic))
        self.relief_btn.set_state(relief)
        self.bodies_btn.set_state(int(bodies))
        self.ortho_btn.set_state(int(ortho))
        self.view3d_btn.setToolTip(
            f"View (2 / 3): {'3D' if in_3d else '2D'}. Click for {'2D' if in_3d else '3D'}. "
            "3D shows every layer stacked and pulled apart.")
        self.style_btn.setToolTip(
            f"Board style (R): {'realistic' if realistic else 'layers'}. Click for "
            + ("the layers, each in its own colour." if realistic else
               "the realistic board: solder mask, bare copper in its finish, silkscreen "
               "and holes, as it is made.")
            + " The realistic board shows before a run and in the Copper view.")
        self.relief_btn.setToolTip(
            f"Relief (Z): {_RELIEF_NAMES[min(relief, 2)]}. Click for the next: Off, Per layer, "
            "Ignoring layers. Raises the board by its heatmap value, so a hotspot is a peak.")
        self.bodies_btn.setToolTip(
            f"Part bodies in 3D (Shift+Z): {'shown' if bodies else 'hidden'}. Click to "
            f"{'hide' if bodies else 'show'} the parts' bodies, coloured by their temperature "
            "(grey before a run).")
        self.ortho_btn.setToolTip(
            f"Projection: {'orthographic' if ortho else 'perspective'}. Click for "
            f"{'perspective' if ortho else 'orthographic'}, which "
            + ("shrinks sizes with distance, as the eye sees them." if ortho else
               "has no perspective, so sizes don't shrink with distance and side views "
               "read as true elevations."))
        self.relief_btn.setVisible(in_3d and solved)
        self.bodies_btn.setVisible(in_3d)
        self.ortho_btn.setVisible(in_3d)
        self._sync_style()
        self.update_bar()


    def option(self, label, key, default):
        action = self.options.addAction(label)
        action.setCheckable(True)
        path = f"bench/{key}"
        action.setChecked(prefs._load_bool(path, default))
        action.toggled.connect(lambda on: prefs._save(path, on))
        return action

    def choose_icons(self):
        if self.icon_dialog is None:
            self.icon_dialog = BoardIconDialog(self.win, self.pair, self.set_icons)
            self.icon_dialog.finished.connect(lambda _: setattr(self, "icon_dialog", None))
        self.icon_dialog.show()
        self.icon_dialog.raise_()
        self.icon_dialog.activateWindow()

    def set_icons(self, pair):
        self.pair = pair
        prefs._save("bench/boardIcons", pair)
        self.style_btn.images = BOARD_ICONS[pair][1:]
        self.style_btn.apply_theme()


    def fit_board(self):
        v = self.win.view.viewer
        if self.win.view.three_d:
            v.fit_3d_view()
            v._cam_distance *= 1.16
            v.update()
        else:
            v.fit_to_data(padding=1.28)

    def mode_menu(self):
        menu = self.mode.menu()
        menu.clear()
        combo = self.win.mode_combo
        for i in range(combo.count()):
            action = QAction(combo.itemText(i), menu)
            action.setCheckable(True)
            action.setChecked(i == combo.currentIndex())
            action.setEnabled(self.win._mode_enabled(i))
            action.triggered.connect(lambda checked=False, n=i: combo.setCurrentIndex(n))
            menu.addAction(action)

    def controls_menu(self):
        """Keep the same commands within reach when the part panel leaves little space."""
        menu = self.more.menu()
        menu.clear()
        layout = self.tool_row
        for index in range(layout.count()):
            item = layout.itemAt(index)
            button = item.widget() if item else None
            if isinstance(button, QToolButton) and not button.isHidden():
                action = menu.addAction(button.icon(), button.text())
                action.setEnabled(button.isEnabled())
                action.setCheckable(button.isCheckable())
                action.setChecked(button.isChecked())
                action.triggered.connect(button.click)

    def set_control_spacing(self, gap):
        self.tool_row.setSpacing(gap)
        self.row.setSpacing(3 * gap)

    def place_controls(self, floating):
        view = self.win.view
        bar = self.row
        self.setObjectName("benchFloating" if floating else "benchBar")
        self.set_control_spacing(4 if floating else 3)
        self.mode.setProperty("floating", floating)
        self.overlay.floating = floating
        self.overlay.refresh()
        # Board style occupies the isotherm position in Copper.
        index = 1 if floating else self.docked_style_index
        self.tool_row.insertWidget(index, self.style_btn)
        for widget in (view.viewer, self.win.editor.panel, self.win.editor.handle):
            if floating:
                widget.installEventFilter(self)
            else:
                widget.removeEventFilter(self)
        if floating:
            view.layout().removeWidget(self)
            bar.removeWidget(self.mode)
            self.mode.setParent(view.viewer)
            self.setParent(view.viewer)
            bar.setContentsMargins(0, 0, 0, 0)
        else:
            self.setParent(view)
            bar.insertWidget(0, self.mode)
            view.layout().insertWidget(0, self)
            bar.setContentsMargins(5, 4, 5, 4)
            self.tools.show()
            self.more.hide()
        self.mode.show()
        self.show()
        self.update_bar()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Resize and obj is self.win._sidebar_widget:
            self.layer_values()
        elif event.type() in (
            QEvent.Type.Resize,
            QEvent.Type.Show,
            QEvent.Type.Hide,
            QEvent.Type.DynamicPropertyChange,
        ):
            self.defer()
        return False

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self.floating.isChecked():
            self.update_bar()

    def update_bar(self):
        t = theme.current_theme()
        w = self.win
        size = 22 if self.large.isChecked() else 16
        for button in (self.mode, self.more, *self.tools.findChildren(QToolButton, "benchAction")):
            if button.iconSize().width() != size:
                button.setIconSize(QSize(size, size))
        self.mode.setText(w.mode_combo.currentText())
        self.mode.setIcon(icon(MODE_ICONS[w.view.mode], t["accent"]))
        self.mode.setAccessibleName(w.mode_combo.currentText())
        self.mode.setEnabled(w.mode_combo.isEnabled())
        self.more.setIcon(icon("more", t["fg_muted"]))
        self.fit.setIcon(icon("fit", t["fg_muted"]))
        for button, glyph in ((self.iso, "contours"), (self.tags, "tag")):
            if button.isChecked():
                button.setIcon(icon(glyph, t["accent"]))
            else:
                button.setIcon(icon(glyph + "_off", t["fg_muted"]))
        floating = self.floating.isChecked()
        viewer = w.view.viewer
        width = viewer.width() - int(viewer._legend_right_inset)
        available = width if floating else self.width()
        show = self.labels.isChecked() and available >= (890 if w.view.three_d else 690)
        text = Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        image = Qt.ToolButtonStyle.ToolButtonIconOnly
        self.iso.setToolButtonStyle(text if show else image)
        self.tags.setToolButtonStyle(text if show else image)
        self.fit.setToolButtonStyle(text if show else image)
        self.mode.setToolButtonStyle(text if floating or available >= 490 else image)

        self.view3d_btn.setToolButtonStyle(image)
        for button in (self.style_btn, self.relief_btn, self.bodies_btn, self.ortho_btn):
            button.setToolButtonStyle(text if show else image)
        self.style_btn.setMinimumWidth(self.iso.sizeHint().width() if floating and show else 0)
        if floating:
            self.centre_controls(width)

    def centre_controls(self, width):
        """Keep the editor at the left and the clickable legend at the right clear."""
        viewer = self.win.view.viewer
        edit = self.win.editor.toggle_btn.geometry()
        gap = self.row.spacing()
        mode_x = edit.right() + 1 + gap
        legend = viewer._overlay_top_right_legend
        right = width - 8
        if legend:
            longest = max(viewer.fontMetrics().horizontalAdvance(row.label) for row in legend)
            right -= longest + 2 * viewer._LEGEND_PAD_X + viewer._LEGEND_SWATCH_W
            right -= viewer._LEGEND_LABEL_GAP + 8
        # Shorten the mode label before it can displace the central buttons.
        icon_only = Qt.ToolButtonStyle.ToolButtonIconOnly
        label_width = self.mode.sizeHint().width()
        tools_width = self.tools.sizeHint().width()
        target = min((width - tools_width) // 2, int(right) - tools_width)
        if mode_x + label_width + gap > target:
            self.mode.setToolButtonStyle(icon_only)
        left = mode_x + self.mode.sizeHint().width() + gap
        room = int(right) - left
        if self.tools.sizeHint().width() > room:
            for button in self.tools.findChildren(QToolButton, "benchAction"):
                button.setToolButtonStyle(icon_only)
            self.style_btn.setMinimumWidth(0)
        overflow = self.tools.sizeHint().width() > room
        self.tools.setVisible(not overflow)
        self.more.setVisible(overflow)
        # Qt otherwise propagates a changed button caption to the outer layout one event later.
        self.tool_row.activate()
        self.row.invalidate()
        self.row.activate()
        self.resize(self.sizeHint())
        x = max(left, min((width - self.width()) // 2, int(right) - self.width()))
        y = edit.y()
        if x + self.width() > right:
            # With the editor fully extended, stack More below the mode dropdown.
            x, y = mode_x, edit.bottom() + 1 + gap
        self.move(x, y)
        self.raise_()

        limit = x - gap if y == edit.y() else right
        if mode_x + label_width <= limit:
            self.mode.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.mode.setGeometry(mode_x, edit.y(), self.mode.sizeHint().width(), edit.height())
        self.mode.raise_()

    def apply_theme(self):
        # Retheme the strip after its own apply_theme has restored the standard geometry.
        QTimer.singleShot(0, self, self.restyle)

    def restyle(self):
        w = self.win
        t = theme.current_theme()
        compact = self.compact.isChecked()
        from fyta.viewer import kpi

        kpi.STATUS_COLOUR.update({kpi.PASS: t["ok"], kpi.WARN: t["warn"], kpi.FAIL: t["err"]})
        w.setStyleSheet(sheet(t, compact))
        self.mode.menu().setStyleSheet(f"QMenu::item:disabled {{ color: {t['fg_dim']}; }}")
        w.run_btn.setStyleSheet(f"""
            QPushButton {{background:{t["accent_btn"]};color:#ffffff; padding:5px;
                          border:0; border-radius:5px; font-weight:600;}}
            QPushButton:hover {{background:{t["accent_btn_hov"]};}}
            QPushButton:disabled {{background:{t["bg_header"]};color:{t["fg_dim"]};}}
        """)
        w._sidebar_widget.layout().setSpacing(3 if compact else 6)
        style_tabs(w, compact)
        for title in (w.layers_section, w.features_section, w.surroundings_section, w.models_section):
            title.setMinimumHeight(18 if compact else 23)

        for panel in (w.layers_panel, w.features_panel, w.surroundings_panel):
            panel.list.setStyleSheet(f"""
                QListWidget {{background:{t["bg"]}; alternate-background-color:{t["bg_alt"]};
                             color:{t["fg"]};border:1px solid {t["border"]};border-radius:5px;
                             padding:2px;}}
                QListWidget::item:hover {{background:{t["bg_hover"]};}}
            """)

        w.view.viewer.update()
        self.refresh()

    def layer_values(self):
        w = self.win
        a = w.view.analysis
        for i, label in enumerate(w.layers_panel.peaks):
            visible = (
                a and i < len(a.layer_rows) and not w._stale and w._sidebar_widget.width() >= 266
            )
            label.setVisible(bool(visible))
            if visible:
                label.setText(du.fmt(a.layer_rows[i].t_max_c, du.TEMP))

    def key(self):
        w = self.win
        return (
            id(w.view.analysis),
            id(w.parts),
            w._stale,
            du.current().temperature,
            w.view.mode,
            w.view.layer_index,
            w.view.three_d,
            w.view.copper_only,
            w.view._layer_filled(w.view.layer_index),
            w.view.editing,
            w.view.layer_shown(w.view.layer_index),
        )

    def refresh(self):
        self._key = self.key()
        w = self.win
        self.pin.clear()
        self.overlay.refresh()
        self.update_bar()
        self.layer_values()
        self.results.refresh()
        self._part = w.view.highlight
        if not self.summary.isChecked():
            self.results.hide()
        if w.analysis is not None:
            w._tab_strip.tab_button(w._tab_temps).setIcon(
                icon("temp", theme.current_theme()["accent"])
            )

    def defer(self):
        if not self._scheduled:
            self._scheduled = True
            QTimer.singleShot(0, self, self.sync_results)

    def sync_results(self):
        self._scheduled = False
        if self.key() != self._key:
            self.refresh()
        else:
            self.update_bar()
            if self._part != self.win.view.highlight:
                self._part = self.win.view.highlight
                self.results.select(self._part)
