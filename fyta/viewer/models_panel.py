"""The sidebar's 3D models control: every solid drawn in 3D, listed.

One row per solid, grouped: the imported model's parts (with a sub-group
for the parts the design replaces, hidden unless asked for), the parts'
bodies, the heatsinks. Each row has an eye (Shift+click: only this one;
again: the rest back), a transparency button and, after a run, its
temperature; a model part's row also its role. A group's eye and
transparency apply to every row under it, as the Physical layers panel's
All layers row does. Clicking a row selects the solid (tinted on the
board). Right-click: show only, show all, zoom to, transparency, and for a
model part its role, material and properties.

Keys: ``model:<path>``, ``body:<designator>``, ``sink:<designator>``.
"""
from __future__ import annotations

import html
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fyta.viewer.live_theme import themed_style
from fyta.viewer.fypa_copies.widgets import EyeButton, TransparencyButton, _transparency_alpha
from fyta.viewer.plain_text import plain

_KEY = Qt.ItemDataRole.UserRole
_GROUP = Qt.ItemDataRole.UserRole + 1
_STEPS = 9          # TransparencyButton's steps (0 .. 100 % by 12.5 %)

G_MODEL, G_REPLACED, G_BODIES, G_SINKS = "group:model", "group:replaced", "group:bodies", \
    "group:sinks"


def _step_of(alpha: float) -> int:
    return int(round((1.0 - alpha) * (_STEPS - 1)))


class _Row(QWidget):
    def __init__(self, text: str, visible: bool, step: int, bold: bool = False,
                 tip: str = "") -> None:
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.eye = EyeButton(visible=visible, tip_show="Show", tip_hide="Hide",
                             shift_isolatable=True)
        self.transp = TransparencyButton(step=step)
        self.label = QLabel(f"<b>{html.escape(text)}</b>" if bold else plain(text))
        self.label.setToolTip(plain(tip or text))
        lay.addWidget(self.eye)
        lay.addWidget(self.transp)
        lay.addWidget(self.label, 1)


class ModelsPanel(QWidget):
    """See the module doc."""

    #: Visibility or transparency changed.
    styleChanged = Signal()
    #: The selected solid (key) or None.
    selectedChanged = Signal(object)
    importRequested = Signal()
    removeRequested = Signal()
    #: ``(path, role)`` and ``(path, material)`` for a model part.
    roleChosen = Signal(str, str)
    materialChosen = Signal(str, str)
    propertiesRequested = Signal(str)
    zoomRequested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["Solid", "Role", "°C"])
        self.tree.setRootIsDecorated(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setMinimumHeight(140)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        self.tree.itemSelectionChanged.connect(self._on_select)
        self.tree.itemDoubleClicked.connect(self._on_double)
        self.tree.itemExpanded.connect(self._on_expanded)
        themed_style(self.tree, lambda t: f"QTreeWidget {{ border: 1px solid {t['border']}; }}")
        lay.addWidget(self.tree)
        row = QHBoxLayout()
        self.import_btn = QPushButton("Import 3D Model…")
        self.import_btn.setToolTip("Read a STEP model of what is around the board (an "
                                   "enclosure, brackets, a lid); FYTA looks for the board in it")
        self.import_btn.clicked.connect(self.importRequested)
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.setToolTip("Take the 3D model away (the board's own parts stay)")
        self.remove_btn.clicked.connect(self.removeRequested)
        row.addWidget(self.import_btn)
        row.addWidget(self.remove_btn)
        row.addStretch(1)
        lay.addLayout(row)
        # Each row's state is held here, not in its widgets: a board's
        # thousands of part bodies would take seconds to give widgets, so a
        # row gets them (_rows) only once its group is expanded.
        self._rows: dict[str, _Row] = {}
        self._items: dict[str, QTreeWidgetItem] = {}
        self._vis: dict[str, bool] = {}
        self._partial: dict[str, bool] = {}
        self._steps: dict[str, int] = {}
        self._labels: dict[str, tuple[str, bool, str]] = {}
        self._contents: tuple | None = None
        self._isolated: str | None = None
        self._before_isolate: set[str] | None = None
        self.roles: tuple[str, ...] = ()
        self.materials: list[str] = []
        self._model_paths: set[str] = set()
        self.set_items(None, [], [], [])

    # --- contents -------------------------------------------------------------------

    def set_items(self, model_name: str | None, parts: list[tuple[str, str, str, bool]],
                  bodies: list[str], sinks: list[str],
                  state: dict | None = None) -> None:
        """*parts*: ``(key, label, role, replaced)``. *state*: a saved
        :meth:`state` to apply (else the current one is kept). The same
        solids as before (the 3D view switched on again) keep their rows:
        only *state* is applied to them."""
        contents = (model_name, tuple(parts), tuple(bodies), tuple(sinks))
        if contents == self._contents:
            if state is not None:
                self._apply_state(state)
            return
        self._contents = contents
        keep = state if state is not None else self.state()
        hidden = set(keep.get("hidden", []))
        alpha = dict(keep.get("alpha", {}))
        shown_replaced = set(keep.get("shown_replaced", []))
        sel = self.selected()
        self.tree.blockSignals(True)
        self.tree.clear()
        self._rows.clear()
        self._items.clear()
        self._vis.clear()
        self._partial.clear()
        self._steps.clear()
        self._labels.clear()
        self._model_paths = {k[6:] for k, _l, _r, _rep in parts}

        def add(parent, key: str, text: str, role: str = "", visible: bool = True,
                bold: bool = False, tip: str = "") -> QTreeWidgetItem:
            it = QTreeWidgetItem(parent if parent is not None else self.tree)
            it.setData(0, _KEY, key)
            it.setText(1, role)
            self._items[key] = it
            self._vis[key] = visible
            self._steps[key] = _step_of(alpha.get(key, 1.0))
            self._labels[key] = (text, bold, tip)
            return it

        if model_name:
            g = add(None, G_MODEL, model_name, bold=True, tip="The imported 3D model",
                    visible=not all(k in hidden for k, *_ in parts if not _[2]))
            rep = None
            for key, label, role, replaced in parts:
                if replaced:
                    if rep is None:
                        rep = add(g, G_REPLACED, "Replaced by the design",
                                  visible=bool(shown_replaced), bold=False,
                                  tip="The model's own board and parts: the design is "
                                      "used in their place (shown ghosted when on)")
                    add(rep, key, label, role, visible=key in shown_replaced)
                else:
                    add(g, key, label, role, visible=key not in hidden)
            g.setExpanded(True)
        if bodies:
            g = add(None, G_BODIES, "Part bodies", bold=True,
                    visible=not all(f"body:{d}" in hidden for d in bodies))
            for d in bodies:
                add(g, f"body:{d}", d, visible=f"body:{d}" not in hidden)
        if sinks:
            g = add(None, G_SINKS, "Heatsinks", bold=True,
                    visible=not all(f"sink:{d}" in hidden for d in sinks))
            for d in sinks:
                add(g, f"sink:{d}", d, visible=f"sink:{d}" not in hidden)
        for i in range(self.tree.topLevelItemCount()):
            self._materialise_shown(self.tree.topLevelItem(i))
        self.tree.resizeColumnToContents(1)
        self.tree.setColumnWidth(0, max(self.tree.columnWidth(0), 170))
        self.remove_btn.setEnabled(bool(model_name))
        if sel in self._items:
            self._items[sel].setSelected(True)
        self.tree.blockSignals(False)

    def _materialise(self, key: str) -> None:
        """Give row *key* its eye, transparency button and label."""
        if key in self._rows or key not in self._items:
            return
        text, bold, tip = self._labels[key]
        r = _Row(text, self._vis[key], self._steps[key], bold, tip)
        if self._partial.get(key):
            r.eye.setVisibleState(self._vis[key], partial=True, emit=False)
        self.tree.setItemWidget(self._items[key], 0, r)
        r.eye.toggled_visible.connect(lambda on, k=key: self._on_eye(k, on))
        r.eye.shift_clicked.connect(lambda k=key: self._isolate(k))
        r.transp.toggled_transparency.connect(lambda s, k=key: self._on_transp(k, s))
        self._rows[key] = r

    def _materialise_shown(self, item: QTreeWidgetItem | None) -> None:
        """*item* and every row under it that its expanded groups show."""
        if item is None:
            return
        self._materialise(item.data(0, _KEY))
        if item.isExpanded():
            for i in range(item.childCount()):
                self._materialise_shown(item.child(i))

    def _on_expanded(self, item: QTreeWidgetItem) -> None:
        for i in range(item.childCount()):
            self._materialise_shown(item.child(i))

    def _set_vis(self, key: str, on: bool, partial: bool = False) -> None:
        self._vis[key] = on
        self._partial[key] = partial
        r = self._rows.get(key)
        if r is not None:
            r.eye.setVisibleState(on, partial=partial, emit=False)

    def _set_step(self, key: str, step: int) -> None:
        self._steps[key] = step
        r = self._rows.get(key)
        if r is not None:
            r.transp.setStep(step, emit=False)

    def _apply_state(self, state: dict) -> None:
        """A saved :meth:`state` on the rows there are."""
        hidden = set(state.get("hidden", []))
        alpha = dict(state.get("alpha", {}))
        shown_replaced = set(state.get("shown_replaced", []))
        rep = self._replaced_keys()
        for k in self._leaf_keys():
            self._set_vis(k, k in shown_replaced if k in rep else k not in hidden)
            self._set_step(k, _step_of(alpha.get(k, 1.0)))
        self._sync_groups()

    def set_temps(self, temps: dict[str, str]) -> None:
        for key, it in self._items.items():
            it.setText(2, temps.get(key, ""))
        self.tree.resizeColumnToContents(2)

    # --- state ----------------------------------------------------------------------

    def _leaf_keys(self, key: str | None = None) -> list[str]:
        """The rows under *key* (a group), or every leaf."""
        out = []
        roots = [self._items[key]] if key is not None else [
            self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]

        def walk(it):
            k = it.data(0, _KEY)
            if it.childCount() == 0 and not str(k).startswith("group:"):
                out.append(k)
            for i in range(it.childCount()):
                walk(it.child(i))
        for r in roots:
            walk(r)
        return out

    def _replaced_keys(self) -> set[str]:
        rep = self._items.get(G_REPLACED)
        return set(self._leaf_keys(G_REPLACED)) if rep is not None else set()

    def hidden(self) -> set[str]:
        rep = self._replaced_keys()
        return {k for k, on in self._vis.items()
                if not k.startswith("group:") and k not in rep and not on}

    def shown_replaced(self) -> set[str]:
        return {k for k in self._replaced_keys() if self._vis[k]}

    def alpha(self) -> dict[str, float]:
        return {k: _transparency_alpha(s) for k, s in self._steps.items()
                if not k.startswith("group:") and s != 0}

    def selected(self) -> str | None:
        items = self.tree.selectedItems() if hasattr(self, "tree") else []
        if not items:
            return None
        k = items[0].data(0, _KEY)
        return None if str(k).startswith("group:") else k

    def state(self) -> dict:
        if not hasattr(self, "_rows"):
            return {}
        return {"hidden": sorted(self.hidden()), "alpha": self.alpha(),
                "shown_replaced": sorted(self.shown_replaced())}

    # --- reactions ------------------------------------------------------------------

    def _on_eye(self, key: str, on: bool) -> None:
        self._set_vis(key, on)
        if key.startswith("group:"):
            for k in self._leaf_keys(key):
                self._set_vis(k, on)
        self._isolated = None
        self._sync_groups()
        self.styleChanged.emit()

    def _on_transp(self, key: str, step: int) -> None:
        self._set_step(key, step)
        if key.startswith("group:"):
            for k in self._leaf_keys(key):
                self._set_step(k, step)
        self.styleChanged.emit()

    def _sync_groups(self) -> None:
        for g in (G_MODEL, G_REPLACED, G_BODIES, G_SINKS):
            if g in self._items:
                on = [self._vis[k] for k in self._leaf_keys(g)]
                self._set_vis(g, any(on), partial=any(on) and not all(on))

    def _isolate(self, key: str) -> None:
        """Shift+click: only this one; again: the rest back as they were."""
        rep = self._replaced_keys()
        leaves = [k for k in self._leaf_keys() if k not in rep]
        if self._isolated == key and self._before_isolate is not None:
            for k in leaves:
                self._set_vis(k, k not in self._before_isolate)
            self._isolated = None
        else:
            self._before_isolate = self.hidden()
            mine = set(self._leaf_keys(key)) if key.startswith("group:") else {key}
            for k in leaves:
                self._set_vis(k, k in mine)
            self._isolated = key
        self._sync_groups()
        self.styleChanged.emit()

    def show_all(self) -> None:
        rep = self._replaced_keys()
        for k in self._leaf_keys():
            if k not in rep:
                self._set_vis(k, True)
        self._isolated = None
        self._sync_groups()
        self.styleChanged.emit()

    def _on_select(self) -> None:
        self.selectedChanged.emit(self.selected())

    def _on_double(self, item, _col) -> None:
        k = item.data(0, _KEY)
        if not str(k).startswith("group:"):
            self.zoomRequested.emit(k)

    def _menu(self, pos) -> None:
        it = self.tree.itemAt(pos)
        if it is None:
            m = QMenu(self)
            m.addAction("Import 3D Model…", self.importRequested.emit)
            m.exec(self.tree.viewport().mapToGlobal(pos))
            return
        key = str(it.data(0, _KEY))
        m = QMenu(self)
        m.addAction("Show Only This", lambda: self._isolate(key))
        m.addAction("Show All", self.show_all)
        if not key.startswith("group:"):
            m.addAction("Zoom To", lambda: self.zoomRequested.emit(key))
        tm = m.addMenu("Transparency")
        for pct in (0, 25, 50, 75, 90):
            step = int(round(pct / 100 * (_STEPS - 1)))
            tm.addAction(f"{pct} %", lambda s=step: self._on_transp(key, s))
        path = key[6:] if key.startswith("model:") else None
        if path is not None and path in self._model_paths and key not in self._replaced_keys():
            m.addSeparator()
            rm = m.addMenu("Role")
            cur = it.text(1)
            for role in self.roles:
                a = QAction(role, rm)
                a.setCheckable(True)
                a.setChecked(role == cur)
                a.triggered.connect(lambda _c=False, r=role: self.roleChosen.emit(path, r))
                rm.addAction(a)
            mm = m.addMenu("Material")
            for mat in self.materials:
                mm.addAction(mat, lambda x=mat: self.materialChosen.emit(path, x))
            m.addAction("Properties…", lambda: self.propertiesRequested.emit(path))
        if key == G_MODEL:
            m.addSeparator()
            m.addAction("Remove 3D Model", self.removeRequested.emit)
        m.exec(self.tree.viewport().mapToGlobal(pos))
