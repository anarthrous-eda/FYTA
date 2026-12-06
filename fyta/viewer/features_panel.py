# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/panels.py (FeaturesPanel)
# at commit 8a00653, adapted for FYTA: the "selected signals only" eye is "follows the
# layers", there is no Components row, the Vias row has a sub-row for the vias a
# scenario adds, rows the board has nothing for are left out, and the panel hands the
# board view a style per row (styles()) instead of canvas draws. AGPL-3.0-or-later;
# see NOTICE.
"""The sidebar's Board Features control, as FYPA's (fypa/viewer/panels/
overlays.py) by way of FYSA: a row per board feature with two eyes (follows
the layers / everywhere), a colour swatch, the name, a Top / Bottom split
button on the side features, transparency and wire / solid. The Vias row
folds out a sub-row per via kind when the board has more than one, and shows
a sub-row for the vias a scenario adds while there are any.
"""
from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from fyta.viewer.features import (
    ADDED,
    ADDED_LABEL,
    ALL,
    BOTH,
    BOTTOM,
    DEFAULT_ADDED_COLOUR,
    DEFAULT_BOTTOM_COLOURS,
    DEFAULT_COLOURS,
    DEFAULT_VISIBLE,
    FEATURE_ROWS,
    LAYERS,
    NO_FILL_ROWS,
    NO_LAYER_ROWS,
    TOP,
    WIRE_BY_DEFAULT,
    BoardFeatures,
    FeatureStyle,
)
from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.fypa_copies.via_kinds import BOARD_VIA_KINDS, VIA_KIND_LABELS
from fyta.viewer.fypa_copies.widgets import (
    EyeButton,
    FillToggleButton,
    OverlayColorButton,
    SplitButton,
    TransparencyButton,
    _transparency_alpha,
)
from fyta.viewer.layers_panel import _row_item, style_list

#: The project's viewer-settings key for this panel's state.
FEATURES_KEY = "board_features"


def _spacer(cls: type[QWidget]) -> QWidget:
    """A hidden *cls* button that keeps its room, so the columns line up
    where a row has no such control."""
    w = cls()
    pol = w.sizePolicy()
    pol.setRetainSizeWhenHidden(True)
    w.setSizePolicy(pol)
    w.hide()
    return w


def _default_row(key: str) -> dict:
    return {"vis": DEFAULT_VISIBLE.get(key), "solid": key not in WIRE_BY_DEFAULT,
            "alpha_step": 0}


class FeaturesPanel(QWidget):
    """Pads, silkscreen, designators, vias, holes, the board outline."""

    #: Anything changed: visibility, colour, transparency, style, split.
    changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        style_list(self.list)
        lay.addWidget(self.list)
        self.features: BoardFeatures | None = None
        #: Via kind -> count among the shown barrels (a scenario's added ones apart).
        self.kind_counts: dict[str, int] = {}
        self.added_count = 0
        self.pth_count = 0
        self.has_outline = False
        self.st: dict[str, dict] = {}
        self.colours: dict[str, tuple[float, float, float]] = dict(DEFAULT_COLOURS)
        self.bottom_colours: dict[str, tuple[float, float, float]] = dict(DEFAULT_BOTTOM_COLOURS)
        self.kind_colours: dict[str, tuple[float, float, float]] = {}
        self.reset_state()

    def reset_state(self) -> None:
        """Every row as a design opens with no saved state."""
        self.st = {}
        for key, _label, sides in FEATURE_ROWS:
            entry: dict = {"split": False, BOTH: _default_row(key)}
            if sides:
                entry[TOP] = _default_row(key)
                entry[BOTTOM] = _default_row(key)
            if key == "vias":
                entry["kinds"] = {}
                entry["kinds_open"] = False
            self.st[key] = entry
        self.colours = dict(DEFAULT_COLOURS)
        self.bottom_colours = dict(DEFAULT_BOTTOM_COLOURS)
        self.kind_colours = {}

    def set_board(self, features: BoardFeatures | None, *, has_outline: bool) -> None:
        """A design opened (``None``: closed): its features and whether it
        has a board outline."""
        self.features = features
        self.has_outline = has_outline
        self.rebuild()

    def set_barrels(self, kind_counts: dict[str, int], added: int, pths: int) -> None:
        """The shown barrels changed (a design opened, a scenario shown):
        the vias by kind, the vias a scenario adds and the plated holes."""
        new = ({k: v for k, v in kind_counts.items() if v}, int(added), int(pths))
        if new == (self.kind_counts, self.added_count, self.pth_count):
            return
        self.kind_counts, self.added_count, self.pth_count = new
        self.rebuild()

    # --- persistence -------------------------------------------------------------

    def state(self) -> dict:
        return {"rows": self.st,
                "colours": {k: list(v) for k, v in self.colours.items()},
                "bottom_colours": {k: list(v) for k, v in self.bottom_colours.items()},
                "kind_colours": {k: list(v) for k, v in self.kind_colours.items()}}

    def set_state(self, d: dict | None) -> None:
        """Restore :meth:`state` (what the project saved); unknown keys and
        bad values are ignored."""
        if not d:
            self.rebuild()
            return
        for key, entry in (d.get("rows") or {}).items():
            if key in self.st and isinstance(entry, dict):
                for k, v in entry.items():
                    if k not in self.st[key]:
                        continue
                    if isinstance(self.st[key][k], dict) and isinstance(v, dict):
                        self.st[key][k].update(v)
                    else:
                        self.st[key][k] = v
        for name, target in (("colours", self.colours), ("bottom_colours", self.bottom_colours),
                             ("kind_colours", self.kind_colours)):
            for k, v in (d.get(name) or {}).items():
                try:
                    target[k] = (float(v[0]), float(v[1]), float(v[2]))
                except (TypeError, ValueError, IndexError):
                    continue
        self.rebuild()

    # --- rows --------------------------------------------------------------------

    def via_kinds(self) -> dict[str, int]:
        """The board's via kinds with their counts, in FYPA's order."""
        return {k: self.kind_counts[k] for k in BOARD_VIA_KINDS if self.kind_counts.get(k)}

    def _sub_kinds(self) -> list[str]:
        """The Vias row's sub-rows that apply: the kinds (more than one) and
        the added vias."""
        kinds = list(self.via_kinds()) if len(self.via_kinds()) > 1 else []
        return kinds + ([ADDED] if self.added_count else [])

    def row_shown(self, key: str) -> bool:
        """Whether the board has anything for the row *key*."""
        if key == "vias":
            return bool(self.kind_counts or self.added_count)
        if key == "pths":
            return self.pth_count > 0
        if key == "board_outline":
            return self.has_outline
        return self.features is not None and self.features.has(key)

    def rebuild(self) -> None:
        self.list.clear()
        n = 0
        for key, label, sides in FEATURE_ROWS:
            if not self.row_shown(key):
                continue
            if sides and self.st[key]["split"]:
                _row_item(self.list, self._row(key, TOP, f"Top {label}", splittable=True))
                _row_item(self.list, self._row(key, BOTTOM, f"Bottom {label}",
                                               splittable=False))
                n += 2
            else:
                _row_item(self.list, self._row(key, BOTH, label, splittable=sides))
                n += 1
            if key == "vias":
                kinds = self.via_kinds()
                if len(kinds) > 1 and self.st[key].get("kinds_open"):
                    for kind, count in kinds.items():
                        _row_item(self.list, self._kind_row(kind, count))
                        n += 1
                if self.added_count:
                    _row_item(self.list, self._kind_row(ADDED, self.added_count))
                    n += 1
        # Every row whole, no scroll bar: the rows' own heights (polished, so
        # the theme's are counted), the frame and the list's 2 px padding.
        total = 0
        for i in range(self.list.count()):
            item = self.list.item(i)
            row = self.list.itemWidget(item)
            row.ensurePolished()
            item.setSizeHint(row.sizeHint())
            total += row.sizeHint().height()
        self.list.setFixedHeight(total + 2 * self.list.frameWidth() + 6 if n else 0)
        self.list.setVisible(n > 0)

    def _eye_pair(self, current: str | None, follows: bool, what: str,
                  on_change: Callable[[str | None], None]) -> tuple[QWidget, EyeButton]:
        """``(layers eye or a spacer, everywhere eye)``: at most one is on."""
        all_eye = EyeButton(visible=current == ALL, tip_show=f"Show {what} everywhere",
                            tip_hide=f"Hide {what} (shown everywhere)")
        layers_eye: EyeButton | None = None
        if follows:
            layers_eye = EyeButton(
                visible=current == LAYERS,
                tip_show=f"Show {what} where the Physical layers show their copper",
                tip_hide=f"Hide {what} (shown where the Physical layers show their copper)")
            slot: QWidget = layers_eye
        else:
            slot = _spacer(EyeButton)

        def flip(scope: str, on: bool) -> None:
            other = layers_eye if scope == ALL else all_eye
            if on:
                if other is not None:
                    other.setVisibleState(False, emit=False)
                on_change(scope)
            else:
                on_change(None)

        all_eye.toggled_visible.connect(lambda on: flip(ALL, on))
        if layers_eye is not None:
            layers_eye.toggled_visible.connect(lambda on: flip(LAYERS, on))
        return slot, all_eye

    def _row(self, key: str, variant: str, text: str, *, splittable: bool) -> QWidget:
        sub = self.st[key][variant]
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(2, 1, 6, 1)
        h.setSpacing(4)
        # With more than one via kind the Vias row stands for its sub-rows
        # (half-open eyes when they differ); with one, for that kind alone.
        subs = self._sub_kinds() if key == "vias" and len(self.via_kinds()) > 1 else []
        mixed = len({self._kind_vis(k) for k in subs}) > 1

        def set_vis(v: str | None) -> None:
            sub["vis"] = v
            if key == "vias":
                had = bool(self.st["vias"]["kinds"])
                self.st["vias"]["kinds"] = {}
                if had:
                    QTimer.singleShot(0, self.rebuild)
            self.changed.emit()

        slot, all_eye = self._eye_pair(sub["vis"], key not in NO_LAYER_ROWS,
                                       text.lower(), set_vis)
        if mixed:
            kv = {self._kind_vis(k) for k in subs}
            all_eye.setVisibleState(ALL in kv, partial=ALL in kv, emit=False)
            if isinstance(slot, EyeButton):
                slot.setVisibleState(LAYERS in kv, partial=LAYERS in kv, emit=False)
        h.addWidget(slot)
        h.addWidget(all_eye)
        colour = OverlayColorButton(rgb=self._swatch(key, variant))
        colour.setToolTip(f"Colour of the {text.lower()}")
        colour.colorChanged.connect(lambda rgb: self._on_colour(key, variant, rgb))
        h.addWidget(colour)
        name = QLabel(text)
        name.setStyleSheet(f"QLabel {{ color: {_T()['fg']}; }}")
        h.addWidget(name)
        if key == "vias" and len(self.via_kinds()) > 1:
            fold = QToolButton()
            fold.setAutoRaise(True)
            is_open = bool(self.st["vias"].get("kinds_open"))
            fold.setText("▾" if is_open else "▸")
            fold.setToolTip("Hide the via types" if is_open
                            else "List the via types (through, blind, buried, micro)")
            fold.clicked.connect(self._toggle_kinds)
            h.addWidget(fold)
        h.addStretch(1)
        if splittable:
            sp = SplitButton(split=self.st[key]["split"])
            sp.toggled_split.connect(lambda on: self._on_split(key, on))
            h.addWidget(sp)
        else:
            h.addWidget(_spacer(SplitButton))
        tr = TransparencyButton(step=int(sub.get("alpha_step", 0) or 0))
        tr.toggled_transparency.connect(lambda s: self._set(sub, "alpha_step", s))
        h.addWidget(tr)
        if key in NO_FILL_ROWS:
            h.addWidget(_spacer(FillToggleButton))
        else:
            fill = FillToggleButton(solid=bool(sub.get("solid", True)))
            fill.toggled_fill.connect(lambda s: self._set(sub, "solid", s))
            h.addWidget(fill)
        return w

    def _kind_row(self, kind: str, count: int) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(2, 1, 6, 1)
        h.setSpacing(4)
        ind = QLabel()
        ind.setFixedWidth(14)
        h.addWidget(ind)
        label = ADDED_LABEL if kind == ADDED else VIA_KIND_LABELS[kind]
        what = "the vias the scenario adds" if kind == ADDED else f"{label.lower()} vias"

        def set_vis(v: str | None) -> None:
            st = self.st["vias"]
            st["kinds"][kind] = v
            # Every sub-row alike again (and, with one via kind, like the
            # Vias row that stands for it): back to the Vias row's state.
            states = {self._kind_vis(k) for k in self._sub_kinds()}
            if len(self.via_kinds()) <= 1:
                states.add(st[BOTH]["vis"])
            if len(states) == 1:
                st[BOTH]["vis"] = states.pop()
                st["kinds"] = {}
            QTimer.singleShot(0, self.rebuild)
            self.changed.emit()

        slot, all_eye = self._eye_pair(self._kind_vis(kind), True, what, set_vis)
        h.addWidget(slot)
        h.addWidget(all_eye)
        colour = OverlayColorButton(rgb=self._kind_colour(kind))
        colour.setToolTip(f"Colour of {what}")
        colour.colorChanged.connect(lambda rgb: self._on_kind_colour(kind, rgb))
        h.addWidget(colour)
        name = QLabel(f"{label} ({count})")
        name.setStyleSheet(f"QLabel {{ color: {_T()['fg']}; }}")
        h.addWidget(name)
        h.addStretch(1)
        return w

    def _kind_vis(self, kind: str) -> str | None:
        st = self.st["vias"]
        return st["kinds"][kind] if kind in st["kinds"] else st[BOTH]["vis"]

    def _kind_colour(self, kind: str) -> tuple[float, float, float]:
        if kind in self.kind_colours:
            return self.kind_colours[kind]
        return DEFAULT_ADDED_COLOUR if kind == ADDED else self.colours["vias"]

    def _set(self, sub: dict, k: str, v) -> None:
        sub[k] = v
        self.changed.emit()

    def _toggle_kinds(self) -> None:
        self.st["vias"]["kinds_open"] = not self.st["vias"].get("kinds_open")
        QTimer.singleShot(0, self.rebuild)

    def _on_split(self, key: str, split: bool) -> None:
        e = self.st[key]
        if split:
            # Both sides start as the merged row was.
            e[TOP] = dict(e[BOTH])
            e[BOTTOM] = dict(e[BOTH])
        else:
            e[BOTH] = dict(e[TOP])
        e["split"] = split
        QTimer.singleShot(0, self.rebuild)
        self.changed.emit()

    def _swatch(self, key: str, variant: str) -> tuple[float, float, float]:
        if variant == BOTTOM:
            return self.bottom_colours.get(key, self.colours[key])
        return self.colours[key]

    def _on_colour(self, key: str, variant: str, rgb) -> None:
        if variant == BOTTOM:
            self.bottom_colours[key] = tuple(rgb)
        else:
            self.colours[key] = tuple(rgb)
        self.changed.emit()

    def _on_kind_colour(self, kind: str, rgb) -> None:
        self.kind_colours[kind] = tuple(rgb)
        self.changed.emit()

    # --- what to draw ------------------------------------------------------------

    def _side_state(self, key: str, side: str) -> dict:
        e = self.st[key]
        if side in (TOP, BOTTOM) and e.get("split"):
            return e[side]
        return e[BOTH]

    def styles(self) -> dict[tuple[str, str], FeatureStyle]:
        """How the board view draws each row: ``(key, TOP | BOTTOM)`` for the
        side features (a merged row's bottom side takes the bottom colour, as
        FYPA), ``("vias", kind)`` per via kind and ``("vias", ADDED)``, and
        ``(key, "")`` for the other through features. Rows the board has
        nothing for are hidden."""
        out: dict[tuple[str, str], FeatureStyle] = {}
        for key, _label, sides in FEATURE_ROWS:
            shown = self.row_shown(key)
            if sides:
                for side in (TOP, BOTTOM):
                    sub = self._side_state(key, side)
                    out[(key, side)] = FeatureStyle(
                        vis=sub["vis"] if shown else None,
                        rgb=self._swatch(key, side),
                        alpha=_transparency_alpha(int(sub.get("alpha_step", 0) or 0)),
                        solid=key in NO_FILL_ROWS or bool(sub.get("solid", True)))
                continue
            sub = self.st[key][BOTH]
            alpha = _transparency_alpha(int(sub.get("alpha_step", 0) or 0))
            if key == "vias":
                for kind in (*BOARD_VIA_KINDS, ADDED):
                    out[(key, kind)] = FeatureStyle(
                        vis=self._kind_vis(kind) if shown else None,
                        rgb=self._kind_colour(kind), alpha=alpha)
                continue
            out[(key, "")] = FeatureStyle(
                vis=sub["vis"] if shown else None, rgb=self.colours[key], alpha=alpha,
                solid=key in NO_FILL_ROWS or bool(sub.get("solid", True)))
        return out
