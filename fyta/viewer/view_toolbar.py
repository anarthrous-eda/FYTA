"""Canvas controls and part readings for FYTA's board view."""

from __future__ import annotations

from dataclasses import asdict, replace

from PySide6.QtCore import QEvent, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import QCheckBox, QFrame, QHBoxLayout, QMenu, QToolButton

from fyta import display_units as du
from fyta.viewer import prefs
from fyta.viewer.airflow import FlowStyle
from fyta.viewer.board_mode_menu import ComparisonGrid
from fyta.viewer.board_view import MODE_CHANGE, MODE_SWIPE
from fyta.viewer.fypa_copies import theme
from fyta.viewer.fypa_copies.flow_controls import FlowCog, FlowControls
from fyta.viewer.surroundings_panel import AIR_VELOCITY
from fyta.viewer.bench_overlay import Annotations, Backdrop
from fyta.viewer.bench_style import (
    BOARD_STYLE_ICONS,
    MODE_ICONS,
    icon,
    sheet,
    style_tabs,
)
from fyta.viewer.bench_widgets import (
    ModeButton,
    Pin,
    ResultStrip,
    ShareBar,
    tool,
)
from fyta.viewer.plain_text import plain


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
    """Canvas controls floating over the board view, clear of the editor and legend."""

    def __init__(self, win):
        super().__init__(win.view)
        self.win = win
        self.setObjectName("benchFloating")
        self._key = None
        self._part = None
        self._scheduled = False
        win.view.layout().setSpacing(4)
        win.board_page.layout().setContentsMargins(9, 4, 7, 5)

        win._sidebar_widget.layout().setContentsMargins(1, 2, 3, 4)
        bar = self.row = QHBoxLayout(self)
        bar.setContentsMargins(0, 0, 0, 0)
        self.backdrop = Backdrop(win.view.viewer)
        self.mode = ModeButton()
        menu = QMenu(self.mode)
        menu.setToolTipsVisible(True)
        menu.aboutToShow.connect(self.mode_menu)
        self.mode.setMenu(menu)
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
        self.set_control_spacing(4)

        def button(labels, images):
            btn = StateButton(labels, images)
            bar.addWidget(btn)
            return btn

        self.view3d_btn = button(("2D", "3D"), ("square", "cube"))
        self.iso = tool("Isotherms", "Show isotherms")
        self.style_btn = button(("Layers", "Realistic"), BOARD_STYLE_ICONS)
        self.tags = tool("Callouts", "Label up to twelve visible heat loads")
        for toggle in (self.iso, self.tags):
            toggle.setCheckable(True)
            toggle.setChecked(True)
            bar.addWidget(toggle)
        self.overlay = Annotations(win.view, self.iso, self.tags)
        self.arrows = tool("Air velocity", "Air velocity (A) · Use the cog below for settings")
        self.arrows.setCheckable(True)
        self.arrows.clicked.connect(self.toggle_velocity)
        self.arrows.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.arrows.customContextMenuRequested.connect(self.flow_menu)
        bar.addWidget(self.arrows)
        self.flow_controls = FlowControls(win.view.viewer)
        self.flow_cog = FlowCog(win.view.viewer, self.arrows)
        self.flow_cog.clicked.connect(self.open_flow_settings)
        self.flow_controls.changed.connect(self.apply_flow_settings)
        self._velocity_shortcut = QShortcut(QKeySequence("A"), self)
        self._velocity_shortcut.activated.connect(self.arrows.click)
        win.surroundings_panel.changed.connect(self.update_bar)
        bar.addStretch()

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
        temps = win.temps_tab
        for table in (temps.parts, temps.routes):
            table.setItemDelegateForColumn(2, ShareBar(
                table, budget=table is temps.parts, stale=lambda: temps.stale))
        win.view.layout().addWidget(self.results)
        self.labels = QCheckBox("Show toolbar captions")
        self.labels.setChecked(prefs.load_toolbar_captions())
        self.labels.setToolTip("Show names beside the canvas icons when there is enough room.")
        row, _ = win.appearance_form.getWidgetPosition(win.scheme_combo)
        win.appearance_form.insertRow(row + 1, "Canvas", self.labels)
        self.labels.toggled.connect(prefs.save_toolbar_captions)
        self.labels.toggled.connect(self.update_bar)
        self.iso.toggled.connect(self.update_bar)
        self.tags.toggled.connect(self.update_bar)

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
            win.temperature_units.currentIndexChanged,
            win.tabs.currentChanged,
        ):
            signal.connect(self.defer)
        win._tab_strip.tab_button(win._tab_temps).installEventFilter(self)
        win._sidebar_widget.installEventFilter(self)

        win.loaded.connect(self.refresh)
        win.solved.connect(self.refresh)
        self.place_controls()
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
        solved = w.view.analysis is not None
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
            plain(f"View (2 / 3): {'3D' if in_3d else '2D'}. Click for {'2D' if in_3d else '3D'}. "
            "3D shows every layer stacked and pulled apart."))
        self.style_btn.setToolTip(
            plain(f"Board style (R): {'realistic' if realistic else 'layers'}. Click for "
            + ("the layers, each in its own colour." if realistic else
               "the realistic board: solder mask, bare copper in its finish, silkscreen "
               "and holes, as it is made.")
            + " The realistic board shows before a run and in the Copper view."))
        self.relief_btn.setToolTip(
            plain(f"Relief (Z): {_RELIEF_NAMES[min(relief, 2)]}. Click for the next: Off, Per layer, "
            "Ignoring layers. Raises the board by its heatmap value, so a hotspot is a peak."))
        self.bodies_btn.setToolTip(
            plain(f"Part bodies in 3D (Shift+Z): {'shown' if bodies else 'hidden'}. Click to "
            f"{'hide' if bodies else 'show'} the parts' bodies, coloured by their temperature "
            "(grey before a run)."))
        self.ortho_btn.setToolTip(
            plain(f"Projection: {'orthographic' if ortho else 'perspective'}. Click for "
            f"{'perspective' if ortho else 'orthographic'}, which "
            + ("shrinks sizes with distance, as the eye sees them." if ortho else
               "has no perspective, so sizes don't shrink with distance and side views "
               "read as true elevations.")))
        self.relief_btn.setVisible(in_3d and solved)
        self.bodies_btn.setVisible(in_3d)
        self.ortho_btn.setVisible(in_3d)
        self._sync_style()
        self.update_bar()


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
        if combo.findData(MODE_SWIPE) >= 0:
            grid = ComparisonGrid(menu, self.win)
            grid.chosen.connect(self.win._choose_board_mode)
            return
        accent = theme.current_theme()["accent"]
        for i in range(combo.count()):
            image = icon(MODE_ICONS[combo.itemData(i)], accent)
            action = QAction(image, combo.itemText(i), menu)
            action.setIconVisibleInMenu(True)
            tip = combo.itemData(i, Qt.ItemDataRole.ToolTipRole)
            if tip:
                action.setToolTip(plain(tip))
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
                if button is self.arrows:
                    settings = menu.addAction(icon("gear", theme.current_theme()["accent"]),
                                              "Air velocity settings…")
                    settings.triggered.connect(self.open_flow_settings)

    def toggle_velocity(self, shown):
        self.win.surroundings_panel.set_velocity(shown)

    def open_flow_settings(self):
        self.flow_cog.hide()
        panel = self.win.surroundings_panel
        if not panel.st[AIR_VELOCITY]["shown"]:
            panel.set_velocity(True)
        self.flow_controls.restore(asdict(panel.styles()[AIR_VELOCITY].flow))
        anchor = self.more if self.tools.isHidden() else self.arrows
        self.flow_controls.show_at(anchor)

    def apply_flow_settings(self):
        panel = self.win.surroundings_panel
        panel.set_velocity(panel.velocity_eye.isVisibleState(), self.flow_controls.options())

    def flow_menu(self, point):
        panel = self.win.surroundings_panel
        sub = panel.st[AIR_VELOCITY]
        flow = FlowStyle.load(sub.get("flow"))
        menu = QMenu(self.arrows)
        for mode in ("Grid", "Adaptive", "Streamlines"):
            action = menu.addAction(mode)
            action.setCheckable(True)
            action.setChecked(sub["shown"] and mode == flow.mode)
        menu.addSeparator()
        settings = menu.addAction("Air velocity settings…")
        choice = menu.exec(self.arrows.mapToGlobal(point))
        if choice is settings:
            self.open_flow_settings()
        elif choice is not None:
            panel.set_velocity(True, replace(flow, mode=choice.text()))
        menu.deleteLater()

    def set_control_spacing(self, gap):
        self.tool_row.setSpacing(gap)
        self.row.setSpacing(3 * gap)

    def place_controls(self):
        """Float the mode selector and the controls over the board view."""
        view = self.win.view
        self.mode.setProperty("floating", True)
        self.overlay.floating = True
        self.overlay.refresh()
        for widget in (view.viewer, self.win.editor.panel, self.win.editor.handle):
            widget.installEventFilter(self)
        self.mode.setParent(view.viewer)
        self.setParent(view.viewer)
        self.mode.show()
        self.show()
        self.update_bar()

    def eventFilter(self, obj, event):
        if obj is self.win.view.viewer and event.type() == QEvent.Type.Hide:
            self.flow_controls.hide()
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

    def update_bar(self):
        t = theme.current_theme()
        w = self.win
        size = 22
        for button in (self.mode, self.more, *self.tools.findChildren(QToolButton, "benchAction")):
            if button.iconSize().width() != size:
                button.setIconSize(QSize(size, size))
        field = w.view.field_mode
        name = w.mode_combo.itemText(w.mode_combo.findData(field))
        self.mode.setText(name)
        self.mode.setIcon(icon(MODE_ICONS[field], t["accent"]))
        comparing = w.view.mode in (MODE_SWIPE, MODE_CHANGE)
        self.mode.set_comparison_icon(icon(MODE_ICONS[w.view.mode], t["accent"]) if comparing else None)
        if comparing:
            how = "Swipe" if w.view.mode == MODE_SWIPE else "Change"
            name = f"{name} · {how} against {w.view.reference_name or 'Base design'}"
        self.mode.setAccessibleName(name)
        self.mode.setToolTip(plain(f"{name}\nChoose what the board colours show (M / Shift+M)"))
        self.mode.setEnabled(w.mode_combo.isEnabled())
        self.more.setIcon(icon("more", t["fg_muted"]))
        self.fit.setIcon(icon("fit", t["fg_muted"]))
        available = w.view.has_air_velocity() and not w.view.editing
        self.arrows.setVisible(available)
        self._velocity_shortcut.setEnabled(available)
        shown = w.surroundings_panel.st[AIR_VELOCITY]["shown"]
        self.arrows.setChecked(shown)
        self.arrows.setIcon(icon("arrows", t["accent" if shown else "fg_muted"]))
        if not (available and shown):
            self.flow_controls.hide()
        for button, glyph in ((self.iso, "contours"), (self.tags, "tag")):
            if button.isChecked():
                button.setIcon(icon(glyph, t["accent"]))
            else:
                button.setIcon(icon(glyph + "_off", t["fg_muted"]))
        viewer = w.view.viewer
        width = viewer.width() - int(viewer._legend_right_inset)
        show = self.labels.isChecked() and width >= (890 if w.view.three_d else 690)
        text = Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        image = Qt.ToolButtonStyle.ToolButtonIconOnly
        self.iso.setToolButtonStyle(text if show else image)
        self.tags.setToolButtonStyle(text if show else image)
        self.arrows.setToolButtonStyle(text if show else image)
        self.fit.setToolButtonStyle(text if show else image)
        self.mode.setToolButtonStyle(text)

        self.view3d_btn.setToolButtonStyle(image)
        for button in (self.style_btn, self.relief_btn, self.bodies_btn, self.ortho_btn):
            button.setToolButtonStyle(text if show else image)
        self.style_btn.setMinimumWidth(self.iso.sizeHint().width() if show else 0)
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
        if self.flow_cog.isVisible():
            self.flow_cog.place()

        limit = x - gap if y == edit.y() else right
        if mode_x + label_width <= limit:
            self.mode.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.mode.setGeometry(mode_x, edit.y(), self.mode.sizeHint().width(), edit.height())
        self.mode.raise_()
        top = max(edit.bottom(), self.geometry().bottom()) + 1 + 6
        self.win.scenario_indicator.place_banner(mode_x, int(right), width // 2, top)
        self.win.find_bar.position()

    def apply_theme(self):
        # Retheme the strip after its own apply_theme has restored the standard geometry.
        QTimer.singleShot(0, self, self.restyle)

    def restyle(self):
        w = self.win
        t = theme.current_theme()
        w.setStyleSheet(sheet(t))
        self.flow_cog.apply_theme()
        self.mode.menu().setStyleSheet(f"QMenu::item:disabled {{ color: {t['fg_dim']}; }}")
        w.run_btn.setStyleSheet(f"""
            QPushButton {{background:{t["accent_btn"]};color:#ffffff; padding:5px;
                          border:0; border-radius:5px; font-weight:600;}}
            QPushButton:hover {{background:{t["accent_btn_hov"]};}}
            QPushButton:disabled {{background:{t["bg_header"]};color:{t["fg_dim"]};}}
        """)
        w._sidebar_widget.layout().setSpacing(6)
        style_tabs(w)
        for title in (w.layers_section, w.features_section, w.surroundings_section, w.models_section):
            title.setMinimumHeight(23)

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
                peak = du.fmt(a.layer_rows[i].t_max_c, du.TEMP)
                tip = "Peak board temperature on this layer"
                if w.view.mode == MODE_SWIPE and w.view.base is not None:
                    before = w.view.base.layer_rows[i].t_max_c
                    pair = f"{du.number(before, du.TEMP)} → {peak}"
                    sides = "left → right" if w.view.reference_name else "base → scenario"
                    tip = f"Layer peaks, {sides} · {pair}"
                    if w._sidebar_widget.width() >= 310:
                        peak = pair
                label.setText(peak)
                label.setToolTip(plain(tip))

    def key(self):
        w = self.win
        return (
            id(w.view.analysis),
            id(w.view.base),
            w.view.reference_name,
            w.view.field_mode,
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
        if w.view.analysis is not None:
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
