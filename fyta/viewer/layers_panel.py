# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/panels.py (LayersPanel,
# style_list) and fysa/viewer/model.py (layer_colour) at commit 4999f4b, adapted for FYTA.
# FYTA adds the layer swatches and peak temperatures beside each layer name.
# AGPL-3.0-or-later; see NOTICE.
"""The sidebar's Physical layers control, as FYSA's (which follows FYPA's
fypa/viewer/panels/layers.py): an "All layers" row whose controls apply to
every layer, then one row per copper layer: eye, swatch, name,
transparency, wire / solid. Shift+click an eye to show only that layer;
Shift+click it again to show the rest.

FYTA's changes: rows are keyed by stackup index (the board view's
``layer_index``); the active layer is the one the 2D view shows and the
3D view outlines, and clicking the active row clears it, as in FYPA (the
view then follows the topmost shown layer). The active layer is always
shown: clicking a hidden layer's row shows it, and hiding the active layer
clears it; wire means the layer's copper outline in its colour instead of the
filled field.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.live_theme import themed_style
from fyta.viewer.fypa_copies.widgets import (
    EyeButton,
    FillToggleButton,
    TransparencyButton,
    _transparency_alpha,
)

#: Board colours follow stackup order from the top face.
TOP_COLOUR = "#cd8057"
BOTTOM_COLOUR = "#7699e7"
INNER_CYCLE = (
    "#dbb762", "#62b7b3", "#bd96d4", "#82b78d", "#ed9291", "#90c9ea", "#cd95ad",
)


def layer_colour(rank: int, n_layers: int) -> str:
    """Colour of the copper layer at stackup position *rank* (0 = top)."""
    if rank == 0:
        return TOP_COLOUR
    if rank == n_layers - 1:
        return BOTTOM_COLOUR
    return INNER_CYCLE[(rank - 1) % len(INNER_CYCLE)]


def style_list(lst: QListWidget) -> None:
    """FYPA's sidebar list look (fypa/viewer/ui_build.py): themed background,
    a 1 px border, alternating rows, a hover tint, no selection or focus
    frame."""
    lst.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    themed_style(lst, lambda t: (
        f"QListWidget {{ background-color: {t['bg']}; color: {t['fg']};"
        f"              border: 1px solid {t['border']}; padding: 2px;"
        f"              alternate-background-color: {t['bg_alt']}; }}"
        f"QListWidget::item:hover {{ background-color: {t['bg_hover']}; }}"))
    lst.setAlternatingRowColors(True)


def _row_item(lst: QListWidget, row: QWidget) -> QListWidgetItem:
    item = QListWidgetItem()
    item.setFlags(Qt.ItemFlag.ItemIsEnabled)
    lst.addItem(item)
    item.setSizeHint(row.sizeHint())
    lst.setItemWidget(item, row)
    return item


class LayersPanel(QWidget):
    """Copper layer visibility, transparency and style, and the active layer."""

    #: Visibility, transparency or wire / solid changed.
    changed = Signal()
    #: The active layer (stackup index) changed by a click; -1: cleared.
    activeChanged = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        style_list(self.list)
        self.list.itemClicked.connect(self._on_item_clicked)
        lay.addWidget(self.list)
        self.names: list[str] = []
        self.colours: list[str] = []
        self.eyes: dict[int, EyeButton] = {}
        self.transp: dict[int, TransparencyButton] = {}
        self.fills: dict[int, FillToggleButton] = {}
        self.items: dict[int, QListWidgetItem] = {}
        self.peaks: list[QLabel] = []
        self.active: int | None = 0
        self._isolated_key: int | None = None
        self._all_eye: EyeButton | None = None
        self._all_transp: TransparencyButton | None = None
        self._all_fill: FillToggleButton | None = None

    def set_layers(self, names: list[str], active: int | None = 0) -> None:
        """``names`` top to bottom; every layer shown, opaque and solid."""
        self.names = list(names)
        n = len(names)
        self.colours = [layer_colour(k, n) for k in range(n)]
        self.list.clear()
        self.eyes.clear()
        self.transp.clear()
        self.fills.clear()
        self.items.clear()
        self.peaks.clear()
        self._isolated_key = None
        self.active = None if active is None else min(max(active, 0), max(n - 1, 0))
        self._all_eye = EyeButton(visible=True, tip_show="Show every layer",
                                  tip_hide="Hide every layer")
        self._all_eye.toggled_visible.connect(self._on_all_eye)
        self._all_transp = TransparencyButton(step=0)
        self._all_transp.toggled_transparency.connect(self._on_all_transp)
        self._all_fill = FillToggleButton(solid=True)
        self._all_fill.toggled_fill.connect(self._on_all_fill)
        _row_item(self.list, self._row(self._all_eye, None, "All layers", True,
                                       self._all_transp, self._all_fill))
        for k, name in enumerate(names):
            eye = EyeButton(visible=True, tip_show="Show this layer",
                            tip_hide="Hide this layer", shift_isolatable=True)
            eye.toggled_visible.connect(self._on_eye)
            eye.shift_clicked.connect(lambda k=k: self._isolate(k))
            tr = TransparencyButton(step=0)
            tr.toggled_transparency.connect(lambda _s: self.changed.emit())
            fill = FillToggleButton(solid=True)
            fill.toggled_fill.connect(lambda _s: self._sync_all())
            row = self._row(eye, self.colours[k], name, False, tr, fill)
            self.items[k] = _row_item(self.list, row)
            self.eyes[k], self.transp[k], self.fills[k] = eye, tr, fill
        rows = n + 1
        self.list.setFixedHeight(min(rows, 18) * (self.list.sizeHintForRow(0) or 24) + 6)
        self._highlight()

    def _row(self, eye: EyeButton, colour: str | None, text: str, bold: bool,
             transp: TransparencyButton, fill: FillToggleButton) -> QWidget:
        w = QWidget()
        w.setObjectName("layerRow")
        w.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        h = QHBoxLayout(w)
        h.setContentsMargins(2, 1, 6, 1)
        h.setSpacing(6)
        h.addWidget(eye)
        sw = QLabel()
        sw.setFixedSize(14, 14)
        if colour is not None:
            from fyta.viewer.bench_style import swatch
            sw.setPixmap(swatch(colour))
        h.addWidget(sw)
        name = QLabel(text)
        weight = " font-weight: bold;" if bold else ""
        themed_style(name, lambda t: f"QLabel {{ color: {t['fg']};{weight} }}")
        h.addWidget(name)
        h.addStretch(1)
        if colour is not None:
            peak = QLabel()
            peak.setToolTip("Peak board temperature on this layer")
            peak.setStyleSheet("font: 12px Consolas")
            peak.hide()
            self.peaks.append(peak)
            h.addWidget(peak)
        h.addWidget(transp)
        h.addWidget(fill)
        return w

    # --- state -------------------------------------------------------------------

    def visible(self) -> list[bool]:
        return [self.eyes[k].isVisibleState() for k in range(len(self.names))]

    def opacity(self) -> list[float]:
        return [_transparency_alpha(self.transp[k].step()) for k in range(len(self.names))]

    def solid(self) -> list[bool]:
        return [self.fills[k].isSolid() for k in range(len(self.names))]

    def state(self) -> dict:
        """The panel as saved in the project's viewer settings, keyed by
        layer name (FYSA keys by layer id; names survive a stackup edit and
        read plainly in the file)."""
        names = self.names
        return {"hidden": [names[k] for k, on in enumerate(self.visible()) if not on],
                "steps": {names[k]: t.step() for k, t in self.transp.items() if t.step()},
                "wire": [names[k] for k, f in self.fills.items() if not f.isSolid()],
                "active": names[self.active] if names and self.active is not None
                else None}

    def set_state(self, st: dict | None) -> None:
        """Restore :meth:`state` (no signals). Names the stackup no longer
        has are ignored."""
        if not st or not self.names:
            return
        index = {n: k for k, n in enumerate(self.names)}
        hidden = set(st.get("hidden") or ())
        wire = set(st.get("wire") or ())
        steps = st.get("steps") or {}
        for name, k in index.items():
            self.eyes[k].setVisibleState(name not in hidden, emit=False)
            self.fills[k].setSolid(name not in wire, emit=False)
            try:
                self.transp[k].setStep(int(steps.get(name, 0)), emit=False)
            except (TypeError, ValueError):
                pass
        if st.get("active") in index:
            self.active = index[st["active"]]
        elif "active" in st and st["active"] is None:
            self.active = None
        self._drop_hidden_active()
        if self._all_eye is not None:
            self._all_eye.setVisibleState(any(self.visible()), emit=False)
        if self._all_fill is not None:
            self._all_fill.setSolid(all(self.solid()), emit=False)
        self._highlight()

    # --- handlers ----------------------------------------------------------------

    def _drop_hidden_active(self) -> bool:
        """A hidden layer is never the active one: clear it if its eye is
        off. True if it was cleared."""
        k = self.active
        if k is None or k not in self.eyes or self.eyes[k].isVisibleState():
            return False
        self.active = None
        self._highlight()
        return True

    def _emit_visibility(self) -> None:
        """A visibility change: the styles, then the active layer if hiding
        it cleared it."""
        dropped = self._drop_hidden_active()
        self.changed.emit()
        if dropped:
            self.activeChanged.emit(-1)

    def _sync_all(self) -> None:
        if self._all_eye is not None:
            self._all_eye.setVisibleState(any(e.isVisibleState() for e in self.eyes.values()),
                                          emit=False)
        if self._all_fill is not None and self.fills:
            self._all_fill.setSolid(all(f.isSolid() for f in self.fills.values()), emit=False)
        self._emit_visibility()

    def _on_eye(self, _on: bool) -> None:
        self._isolated_key = None
        self._sync_all()

    def _on_all_eye(self, on: bool) -> None:
        for e in self.eyes.values():
            e.setVisibleState(on, emit=False)
        self._isolated_key = None
        self._emit_visibility()

    def _on_all_transp(self, step: int) -> None:
        for t in self.transp.values():
            t.setStep(step, emit=False)
        self.changed.emit()

    def _on_all_fill(self, solid: bool) -> None:
        for f in self.fills.values():
            f.setSolid(solid, emit=False)
        self.changed.emit()

    def _isolate(self, k: int) -> None:
        """Show only layer *k*; the same Shift+click again inverts (FYPA's
        ``_apply_isolate_or_invert``)."""
        shown = {j for j, on in enumerate(self.visible()) if on}
        invert = shown == {k} and self._isolated_key == k
        if invert and len(self.eyes) == 1:
            return
        for j, e in self.eyes.items():
            e.setVisibleState((j == k) != invert, emit=False)
        self._isolated_key = None if invert else k
        self._sync_all()

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        k = next((j for j, it in self.items.items() if it is item), None)
        if k is None:
            return
        # Clicking the active row again clears it (FYPA's
        # ``_on_layer_item_clicked``); a click on a hidden layer's row
        # selects it and shows it (the active layer is always shown).
        self.active = None if k == self.active else k
        self._highlight()
        if not self.eyes[k].isVisibleState():
            self.eyes[k].setVisibleState(True, emit=False)
            self._isolated_key = None
            self._sync_all()
        self.activeChanged.emit(-1 if self.active is None else k)

    def set_active(self, k: int | None) -> None:
        """Make layer *k* the active one, None for none, showing it if it
        was hidden (no signal)."""
        if k is None or k in self.items:
            self.active = k
            if k is not None and not self.eyes[k].isVisibleState():
                self.eyes[k].setVisibleState(True, emit=False)
                self._isolated_key = None
                if self._all_eye is not None:
                    self._all_eye.setVisibleState(True, emit=False)
            self._highlight()

    def apply_theme(self) -> None:
        """The active row's tint is the theme's selection colour."""
        self._highlight()

    def _highlight(self) -> None:
        bg = _T()["bg_selection"]
        for k, item in self.items.items():
            w = self.list.itemWidget(item)
            if w is not None:
                w.setStyleSheet(f"QWidget#layerRow {{ background-color: {bg}; }}"
                                if k == self.active else "")
