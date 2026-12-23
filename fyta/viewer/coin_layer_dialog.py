"""Coins From Layer: pick the design's drawing layer (or a Gerber file) that
carries the coins' outlines, and the coins' metal and bond
(:mod:`fyta.coin_layers`)."""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QWidget,
)

from fyta.coin_layers import GERBER, coin_layers, coins_from_shapes, describe_shapes, \
    layer_shapes
from fyta.coins import BOND_LABELS, BONDS, Coin
from fyta.thermal import materials as mt
from fyta.viewer.plain_text import plain

log = logging.getLogger(__name__)

_GERBER_ITEM = "__gerber__"


class CoinLayerDialog(QDialog):
    def __init__(self, parent: QWidget | None, board) -> None:
        super().__init__(parent)
        self.setWindowTitle("Coins From Layer")
        self.board = board
        self.shapes: list = []
        self.origin = ""
        f = QFormLayout(self)
        self.layer = QComboBox()
        for lay in coin_layers(board):
            self.layer.addItem(f"{lay.name} ({lay.n_shapes})", lay.key)
        self.layer.addItem("Gerber file…", _GERBER_ITEM)
        self.layer.setToolTip("The layer the coins are drawn on, as the fab notes name it. "
                              "A line drawn round a coin is taken along its middle; a shape "
                              "covering most of the board (its outline) is left out")
        self.layer.currentIndexChanged.connect(self._on_layer)
        f.addRow("Layer", self.layer)
        self.found = QLabel("")
        f.addRow("Found", self.found)
        self.material = QComboBox()
        for name, m in mt.coin_materials().items():
            self.material.addItem(f"{name} ({m.k:g} W/m·K)", name)
        f.addRow("Metal", self.material)
        self.bond = QComboBox()
        for b in BONDS:
            self.bond.addItem(BOND_LABELS[b], b)
        f.addRow("Bond", self.bond)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                        | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        f.addRow(self.buttons)
        if self.layer.count() > 1:
            self._on_layer(0)
        else:
            self.found.setText("no drawing layer with closed shapes: pick a Gerber file")
            self._ok(False)

    def _ok(self, on: bool) -> None:
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(on)

    def _on_layer(self, _i: int) -> None:
        key = self.layer.currentData()
        self.shapes = []
        if key == _GERBER_ITEM:
            path, _ = QFileDialog.getOpenFileName(self, "Gerber File With the Coins")
            if not path:
                self.found.setText("no file picked")
                self._ok(False)
                return
            key = f"{GERBER}:{path}"
            self.origin = Path(path).name
        else:
            self.origin = self.layer.currentText().rsplit(" (", 1)[0]
        try:
            self.shapes = layer_shapes(self.board, str(key))
        except Exception as e:  # noqa: BLE001 - a bad file is said, not raised
            log.warning("Could not read coins from %s", key, exc_info=True)
            self.found.setText(f"could not read it ({type(e).__name__})")
            self._ok(False)
            return
        self.found.setText(plain(describe_shapes(self.shapes)))
        self._ok(bool(self.shapes))

    def coins(self, start: int) -> list[Coin]:
        return coins_from_shapes(self.shapes, self.origin, start,
                                 material=str(self.material.currentData()),
                                 bond=str(self.bond.currentData()))


def pick_coins(parent: QWidget | None, board, start: int = 1) -> list[Coin]:
    """Ask for the layer; the coins on it (none when cancelled)."""
    dlg = CoinLayerDialog(parent, board)
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return []
    return dlg.coins(start)
