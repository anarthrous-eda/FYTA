"""The shared Setup target and field-level changes from the base design."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from fyta import display_units as du
from fyta.coins import KIND_PEDESTAL, Coin
from fyta.scenarios import CONDITION_KINDS, CONDITION_LABELS, Scenario, scenario_settings
from fyta.settings import ThermalSettings
from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.live_theme import themed_style
from fyta.viewer.plain_text import plain


def editing(window) -> Scenario | None:
    return getattr(window, "editing_scenario", None)


def editing_settings(window) -> ThermalSettings:
    data = window.project.thermal_settings if window.project else None
    s = editing(window)
    return scenario_settings(data, s) if s is not None else ThermalSettings.from_dict(data)


def part_value(p, key: str):
    if p is None:
        return None
    if key == "package":
        return p.package.name if p.package else None
    if key == "heatsink":
        return p.heatsink.to_dict() if p.heatsink else None
    if key == "sinks":
        return [rail.to_dict() for rail in p.sinks]
    return getattr(p, key, None)


def _shown(value: Any, kind: str | None = None, suffix: str = "") -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, bool):
        return "On" if value else "Off"
    if isinstance(value, (float, int)):
        return du.fmt_g(value, kind) if kind else f"{value:g}{suffix}"
    if isinstance(value, list):
        return du.plural(len(value), "item")
    return str(value)


def part_text(key: str, value: Any) -> str:
    if key == "heatsink":
        from fyta.heatsinks import Heatsink
        hs = Heatsink.from_dict(value) if value else None
        return hs.describe() if hs else "None"
    kind = du.TRES if key.startswith("theta_") else du.TEMP if key == "tj_max_c" else None
    return _shown(value, kind, " W" if key == "power_w" else "")


def mark_cell(item, base: str) -> None:
    item.setForeground(QColor(_T()["warn"]))
    item.setToolTip(plain(f"Base design · {base}\nReset in Changes from base"))


def mark_field(widget: QWidget, changed: bool) -> None:
    # A local rule also works on UnitSpinBox and leaves the popup list alone.
    if changed == bool(widget.property("scenarioChange")):
        return
    widget.setProperty("scenarioChange", changed)
    widget.setStyleSheet('*[scenarioChange="true"] { border-left: 3px solid #e28c42; }'
                          if changed else "")


@dataclass(frozen=True)
class Change:
    tab: str
    key: str
    label: str
    detail: str
    name: str = ""

    def reset(self, s: Scenario) -> None:
        if self.key == "power_scale":
            s.power_scale = 1.0
        elif self.key == "filled_layers":
            s.filled_layers.remove(self.name)
        elif self.key == "via_arrays":
            del s.via_arrays[int(self.name)]
        elif self.key == "coins" and self.tab == "Scenarios":
            # The coins it adds. Its own Conditions list has the same key.
            del s.coins[int(self.name)]
        elif self.tab == "Stackup":
            getattr(s, self.key).pop(self.name, None)
        elif self.tab == "Parts" and self.name:
            s.set_part(self.name, self.key, None)
        else:
            s.conditions.pop(self.key, None)


def changes(window, s: Scenario) -> list[Change]:
    """Pair each saved override with its inherited value and its normal editor."""
    out = []
    base = ThermalSettings.from_dict(window.project.thermal_settings)
    for key, value in s.conditions.items():
        label = CONDITION_LABELS.get(key, key)
        kind = CONDITION_KINDS.get(key)
        tab = "Parts" if key.startswith("spread_") else "Conditions"
        field = window.conditions_tab.fields.get(key)
        before = getattr(base, key, None)
        if key == "h_mode":
            names = {"natural": "Natural", "forced": "Forced", "fixed": "Fixed h"}
            old, new = names.get(before, str(before)), names.get(value, str(value))
        elif isinstance(field, QComboBox):
            old = field.itemText(field.findData(before)) or str(before)
            new = field.itemText(field.findData(value)) or str(value)
        else:
            unit = " W" if key == "spread_power_w" else ""
            old, new = _shown(before, kind, unit), _shown(value, kind, unit)
        if key == "air_speed_m_s" and (base.h_mode != "forced" or base.air_input != "speed"):
            old = "Not used"
        if kind or key == "spread_power_w":
            label = label.split(" (")[0]
        out.append(Change(tab, key, label.capitalize(), f"{old}  →  {new}"))
    if s.power_scale != 1:
        out.append(Change("Parts", "power_scale", "Power multiplier", f"×1  →  ×{s.power_scale:g}"))
    labels = {"power_w": "Power", "theta_jc": "θJC", "theta_jb": "θJB", "theta_jc_bot": "θJC bot",
              "tj_max_c": "Tj max", "sinks": "Supply rails", "excluded": "Exclude"}
    for des, fields in sorted(s.parts.items()):
        p = window.parts_tab._base_parts.get(des)
        for key, val in fields.items():
            old = part_text(key, part_value(p, key))
            new = part_text(key, val)
            name = labels.get(key, key.replace("_", " ").capitalize())
            out.append(Change("Parts", key, f"{des} · {name}", f"{old}  →  {new}", des))
    for name, values in s.stackup.items():
        old = _shown(window.stackup_tab._design_mm.get(name), du.LENGTH)
        new = _shown(values["thickness_mm"], du.LENGTH)
        out.append(Change("Stackup", "stackup", name, f"{old}  →  {new}", name))
    for name, mat in s.ply_materials.items():
        old = window.project.ply_materials.get(name, "Default")
        out.append(Change("Stackup", "ply_materials", name, f"{old}  →  {mat}", name))
    for name in s.filled_layers:
        out.append(Change("Scenarios", "filled_layers", name, "Solid copper", name))
    for i, array in enumerate(s.via_arrays):
        out.append(Change("Scenarios", "via_arrays", "Thermal vias", array.describe(), str(i)))
    for i, d in enumerate(s.coins):
        coin = Coin.from_dict(d)
        label = "Pedestal" if coin.kind == KIND_PEDESTAL else "Copper coin"
        out.append(Change("Scenarios", "coins", label, coin.describe(), str(i)))
    return out


class SetupEditor:
    """One selector shared by the three Setup tabs. Board has its own result selector."""

    def __init__(self, window, layout: QVBoxLayout) -> None:
        self.win = window
        self.tab = window.scenarios_tab
        self.pages = (window.parts_tab, window.stackup_tab, window.conditions_tab)
        self.bar = QFrame()
        row = QHBoxLayout(self.bar)
        row.setContentsMargins(10, 5, 10, 5)
        row.addWidget(QLabel("<b>Editing</b>"))
        self.selector = QComboBox()
        self.selector.setAccessibleName("Editing")
        self.selector.setFixedWidth(218)
        self.selector.currentIndexChanged.connect(self._switch)
        row.addWidget(self.selector)
        add = QPushButton("+  New scenario…")
        add.clicked.connect(self.tab.ask_create)
        row.addWidget(add)
        self.scale_label = QLabel("Power multiplier")
        self.scale = QDoubleSpinBox()
        self.scale.setRange(0, 100)
        self.scale.setKeyboardTracking(False)
        self.scale.setSingleStep(0.1)
        self.scale.setPrefix("× ")
        self.scale.setToolTip("Multiply part and spread power by this factor. Imported copper "
                              "heating scales with its square.")
        self.scale.valueChanged.connect(self._scale)
        row.addWidget(self.scale_label)
        row.addWidget(self.scale)
        row.addStretch()
        self.toggle = QPushButton()
        self.toggle.setCheckable(True)
        self.toggle.setChecked(True)
        self.toggle.toggled.connect(self.show_context)
        row.addWidget(self.toggle)
        self.manage = QPushButton("Scenarios  →")
        self.manage.clicked.connect(lambda: window.tabs.setCurrentWidget(self.tab))
        row.addWidget(self.manage)
        layout.addWidget(self.bar)
        body = QHBoxLayout()
        # QTabWidget otherwise asks for the widest hidden tab plus the changes
        # panel. A switch to a scenario must not enlarge the entire window.
        window.tabs.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        window.tabs.setMinimumWidth(730)
        body.addWidget(window.tabs, 1)
        layout.addLayout(body, 1)

        self.panel = QFrame()
        self.panel.setObjectName("setupChanges")
        self.panel.setFixedWidth(260)
        themed_style(self.panel, lambda t: (
            f"QFrame#setupChanges {{background:{t['bg_header']};"
            f" border-left:1px solid {t['border']};}}"))
        side = QVBoxLayout(self.panel)
        head = QHBoxLayout()
        head.addWidget(QLabel("<b>Changes from base</b>"), 1)
        self.reset_all = QPushButton("Reset all")
        self.reset_all.clicked.connect(self._reset_all)
        head.addWidget(self.reset_all)
        side.addLayout(head)
        self.scroll = QScrollArea()
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side.addWidget(self.scroll, 1)
        self.compare = QPushButton("Compare on Board")
        self.compare.clicked.connect(self.tab._compare_on_board)
        side.addWidget(self.compare)
        self.show_board = QPushButton("Show on Board")
        self.show_board.clicked.connect(self.tab._show_on_board)
        side.addWidget(self.show_board)
        body.addWidget(self.panel)
        self.bar.hide()
        self.panel.hide()
        self.items: list[Change] = []
        self.tab.targetChanged.connect(self.select)
        self.tab.edited.connect(self.refresh)
        self.tab.runningChanged.connect(self.show_context)
        self.tab.resultsChanged.connect(self.show_context)
        window.tabs.currentChanged.connect(self.show_context)

    def _switch(self, index: int) -> None:
        if index >= 0:
            self.tab.select(self.selector.itemData(index))

    def _scale(self, value: float) -> None:
        s = editing(self.win)
        if s is not None:
            s.power_scale = value
            self.win.parts_tab.show_summary()
            self.tab._save(s)

    def select(self) -> None:
        w = self.win
        if w.project is None or w.board is None:
            return
        s = self.tab.current()
        self.selector.blockSignals(True)
        self.selector.clear()
        self.selector.addItem("Base design", None)
        for scenario in self.tab.scenarios:
            self.selector.addItem(scenario.name, scenario.id)
        self.selector.setCurrentIndex(self.selector.findData(s.id) if s else 0)
        self.selector.setToolTip(plain(s.name if s else "Base design"))
        self.selector.blockSignals(False)
        mark_field(self.selector, s is not None)
        w.editing_scenario = s
        self.reload()

    def reload(self) -> None:
        w = self.win
        w.parts_tab.fill(w.parts)
        w.stackup_tab.fill()
        w.conditions_tab.fill()
        self.refresh()

    def in_setup(self) -> bool:
        return self.win.tabs.currentWidget() in self.pages

    def active(self) -> bool:
        return self.in_setup() or self.win.tabs.currentWidget() is self.tab

    def show_context(self) -> None:
        w = self.win
        if not hasattr(w, "scenario_indicator"):
            return
        s = editing(w)
        parts = w.tabs.currentWidget() is w.parts_tab
        self.bar.setVisible(self.in_setup() and w.project is not None)
        self.toggle.setVisible(s is not None)
        base_actions = (w.part_data_act, w.fypa_heat_act, w.auto_act, w.setup_chooser_act,
                        w.pnp_act, w.editor_act, w.editor.toggle_btn, w.report_act)
        for action in base_actions:
            action.setEnabled(w.board is not None and s is None)
        w.edit_sandbox_act.setEnabled(s is None and w.board is not None and w.board.kind == "sandbox")
        self.scale.setVisible(s is not None and parts)
        self.scale_label.setVisible(s is not None and parts)
        self.panel.setVisible(s is not None and self.active()
                              and (self.toggle.isChecked() or not self.in_setup()))
        self.show_board.setVisible(self.in_setup() and s is not None)
        self.compare.setVisible(self.in_setup() and self.tab.can_compare())
        w._update_scenario_indicator()
        w._refresh_run_button()

    def refresh(self) -> None:
        w = self.win
        s = editing(w)
        self.scale.blockSignals(True)
        self.scale.setValue(s.power_scale if s else 1.0)
        self.scale.blockSignals(False)
        self.items = changes(w, s) if s else []
        self.toggle.setText(du.plural(len(self.items), "change"))
        self.toggle.setToolTip("Show or hide changes from the base design")
        self.reset_all.setEnabled(bool(self.items))
        for page, title in zip(self.pages, ("Parts", "Stackup", "Conditions"), strict=True):
            text = title + ("  •" if any(c.tab == title for c in self.items) else "")
            index = w.tabs.indexOf(page)
            if w.tabs.tabText(index) != text:
                w.tabs.setTabText(index, text)
        previous = self.scroll.verticalScrollBar().value()
        old = self.scroll.takeWidget()
        if old is not None:
            old.deleteLater()
        content = QWidget()
        rows = QVBoxLayout(content)
        rows.setContentsMargins(3, 4, 3, 4)
        for entry in self.items:
            row = QHBoxLayout()
            jump = QPushButton()
            jump.setFlat(True)
            jump.setCursor(Qt.CursorShape.PointingHandCursor)
            label = f"{entry.tab} · {entry.label}"
            jump.setToolTip(plain(f"{label}\n{entry.detail}"))
            fm = jump.fontMetrics()
            clip = Qt.TextElideMode.ElideRight
            jump.setText((fm.elidedText(label, clip, 176) + "\n"
                          + fm.elidedText(entry.detail, clip, 176)).replace("&", "&&"))
            jump.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            jump.setMinimumHeight(48)
            themed_style(jump, lambda t: (
                f"QPushButton {{ text-align:left; padding:4px; background:transparent;"
                f" border:none; border-bottom:1px solid {t['border']}; border-radius:0; }}"
                f"QPushButton:hover, QPushButton:focus {{ background:{t['bg_hover']}; }}"))
            jump.clicked.connect(lambda checked=False, item=entry: self.focus(item))
            row.addWidget(jump, 1)
            undo = QToolButton()
            undo.setText("↺")
            undo.setAutoRaise(True)
            undo.setToolTip(plain(f"Reset {entry.label} to the base design"))
            undo.setAccessibleName(undo.toolTip())
            undo.clicked.connect(lambda checked=False, item=entry: self.reset(item))
            row.addWidget(undo)
            rows.addLayout(row)
        rows.addStretch()
        self.scroll.setWidget(content)
        self.scroll.verticalScrollBar().setValue(previous)
        self.show_context()

    def focus(self, change: Change) -> None:
        w = self.win
        w._go_to_tab(change.tab)
        key = change.key
        if change.tab == "Scenarios":
            self.tab.geometry_dialog.open()
        elif change.tab == "Stackup":
            tab = w.stackup_tab
            for i, ply in enumerate(tab._plies):
                if ply.name == change.name:
                    tab.table_select(i)
                    tab.table.scrollToItem(tab.table.item(i, tab.C_TH))
                    break
        elif change.tab == "Parts":
            parts = w.parts_tab
            if change.name:
                parts.focus_part(change.name, parts.SCENARIO_COLUMNS.get(key, parts.C_DES),
                                 reveal=True)
            elif key == "power_scale":
                self.scale.setFocus()
            else:
                getattr(parts.spread, key.removeprefix("spread_").removesuffix("_w")).setFocus()
        else:
            conditions = w.conditions_tab
            if key in conditions.field_pages:
                conditions.pages.setCurrentRow(conditions.field_pages[key])
                field = conditions.fields[key]
                field.setFocus()
                scroll = conditions.stack.currentWidget().findChild(QScrollArea)
                if scroll:
                    scroll.ensureWidgetVisible(field)

    def reset(self, change: Change) -> None:
        s = editing(self.win)
        if s is not None and change in self.items:
            change.reset(s)
            self.tab._save(s)
            self.reload()

    def _reset_all(self) -> None:
        s = editing(self.win)
        if s is None or not self.items:
            return
        if QMessageBox.question(self.win, "Reset all changes",
                                plain(f"Reset all changes in “{s.name}” to the base design?"),
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        # Delete numbered via arrays and coins from the end so indices stay valid.
        for entry in reversed(self.items):
            entry.reset(s)
        self.tab._save(s)
        self.reload()
