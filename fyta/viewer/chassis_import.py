"""Importing a 3D model: where is the board in it?

:class:`ImportModelDialog` reads the STEP file (:func:`fyta.chassis.
importer.propose`) and shows what it found:

* the parts that could be the board, best first, with how well each
  outline matches (pick one, or *The board is not in this file*);
* a plan of the model seen from above in the board's frame, the design's
  outline drawn over it where it will go, so a wrong turn or flip shows;
* the model's parts the design will replace (its board and the parts
  paired with the design's, by designator), each with a tick: untick one
  to keep the model's part (a shield the design does not have);
* placing by hand, when the board is not in the file (or to correct it): a
  quarter turn at a time, upside down, and where the board's centre goes;
* whether the model is the board's enclosure.

Accepting makes the :class:`fyta.chassis.setup.ChassisSetup`.
"""
from __future__ import annotations

import html
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fyta.chassis.detect import board_outline
from fyta.chassis.importer import Proposal, manual_placement, pairing, setup_for
from fyta.chassis.setup import ChassisSetup
from fyta.viewer.plain_text import plain


class PlanPreview(QWidget):
    """The model from above in the board's frame, the board's outline over it."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 260)
        self._parts: list = []          # (outline polygon, kind)
        self._board = None

    def set_scene(self, parts: list, board) -> None:
        self._parts = parts
        self._board = board
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#1d2128"))
        geoms = [g for g, _k in self._parts if g is not None and not g.is_empty]
        if self._board is not None:
            geoms.append(self._board)
        if not geoms:
            return
        import shapely
        x0, y0, x1, y1 = shapely.union_all(geoms).bounds
        w, h = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
        r = QRectF(self.rect()).adjusted(10, 10, -10, -10)
        s = min(r.width() / w, r.height() / h)
        ox = r.left() + (r.width() - w * s) / 2
        oy = r.top() + (r.height() - h * s) / 2

        def path(g) -> QPainterPath:
            pp = QPainterPath()
            for poly in shapely.get_parts(g):
                if not hasattr(poly, "exterior"):
                    continue
                for ring in [poly.exterior, *poly.interiors]:
                    pts = [QPointF(ox + (x - x0) * s, oy + (y1 - y) * s) for x, y in ring.coords]
                    pp.addPolygon(QPolygonF(pts))
            return pp

        styles = {"board": ("#e2a33c", 0.55), "part": ("#9fb0c4", 0.25),
                  "replaced": ("#c9a77a", 0.30)}
        for g, kind in self._parts:
            if g is None or g.is_empty:
                continue
            col, a = styles.get(kind, styles["part"])
            c = QColor(col)
            c.setAlphaF(a)
            p.setBrush(QBrush(c))
            p.setPen(QPen(QColor(col), 1))
            p.drawPath(path(g))
        if self._board is not None:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#6fdc8c"), 2))
            p.drawPath(path(self._board))
            p.setPen(QColor("#6fdc8c"))
            p.drawText(self.rect().adjusted(8, 4, -8, -4),
                       Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight,
                       "green: the design's outline")


class ImportModelDialog(QDialog):
    """See the module doc. ``setup`` holds the result after ``exec()``."""

    def __init__(self, parent, proposal: Proposal, board, enclosure_default: bool = True) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import 3D Model")
        self.resize(900, 640)
        self.proposal = proposal
        self.board = board
        self.setup: ChassisSetup | None = None
        self._outline = board_outline(board)
        self._placement = proposal.placement
        self._paired = proposal.paired
        mf = proposal.model
        lay = QVBoxLayout(self)
        n = len(mf.parts)
        found = proposal.found
        head = (f"<b>{html.escape(mf.path)}</b>: {n} parts. "
                + (f"The board is in it: <b>{html.escape(found.part)}</b>, its outline {found.score:.1%} the "
                   "design's. Its parts are paired with the design's below; the design is "
                   "used in their place."
                   if found else
                   "The design's board was not found in it: place the board by hand."))
        lab = QLabel(head)
        lab.setWordWrap(True)
        lay.addWidget(lab)
        body = QHBoxLayout()
        lay.addLayout(body, 1)

        left = QVBoxLayout()
        body.addLayout(left, 1)
        g = QGroupBox("The board in the model")
        gv = QVBoxLayout(g)
        self.cands = QListWidget()
        for m in proposal.matches:
            it = QListWidgetItem(m.describe())
            it.setData(Qt.ItemDataRole.UserRole, m)
            self.cands.addItem(it)
        it = QListWidgetItem("The board is not in this file: place it by hand")
        it.setData(Qt.ItemDataRole.UserRole, None)
        self.cands.addItem(it)
        self.cands.setCurrentRow(0)
        self.cands.currentRowChanged.connect(self._on_candidate)
        self.cands.setMaximumHeight(110)
        gv.addWidget(self.cands)
        left.addWidget(g)

        g = QGroupBox("Place by hand")
        f = QFormLayout(g)
        self.turn = QComboBox()
        for d in (0, 90, 180, 270):
            self.turn.addItem(f"{d}°", float(d))
        self.flip = QCheckBox("Upside down (the board's bottom face up)")
        lo, hi = mf.bounds
        self.off = []
        row = QHBoxLayout()
        for k, axis in enumerate("xyz"):
            sb = QDoubleSpinBox()
            sb.setRange(-1e5, 1e5)
            sb.setDecimals(2)
            sb.setSuffix(" mm")
            sb.setValue(float(0.5 * (lo[k] + hi[k])))
            sb.setToolTip(plain(f"Where the board's centre goes in the model, {axis}; z is its top face"))
            sb.valueChanged.connect(self._on_manual)
            self.off.append(sb)
            row.addWidget(QLabel(axis))
            row.addWidget(sb)
        self.turn.currentIndexChanged.connect(self._on_manual)
        self.flip.toggled.connect(self._on_manual)
        f.addRow("Turned", self.turn)
        f.addRow(self.flip)
        f.addRow("Centre at", row)
        self.manual_box = g
        left.addWidget(g)

        g = QGroupBox("Parts the design replaces")
        gv = QVBoxLayout(g)
        self.pairs = QTableWidget(0, 2)
        self.pairs.setHorizontalHeaderLabels(["Design part", "Model part (ticked: left out)"])
        self.pairs.horizontalHeader().setStretchLastSection(True)
        self.pairs.verticalHeader().setVisible(False)
        gv.addWidget(self.pairs)
        self.unpaired = QLabel("")
        self.unpaired.setWordWrap(True)
        gv.addWidget(self.unpaired)
        left.addWidget(g, 1)

        right = QVBoxLayout()
        body.addLayout(right, 1)
        self.preview = PlanPreview()
        right.addWidget(self.preview, 1)
        self.enclosure = QCheckBox("The model is the board's enclosure (its inside air found "
                                   "from its own heat balance)")
        self.enclosure.setChecked(enclosure_default)
        self.enclosure.setToolTip("Its inward faces see the air inside the model, its outward "
                                  "faces the room. Leave off for brackets or a heat spreader in "
                                  "the open air.")
        right.addWidget(self.enclosure)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Import")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self._on_candidate(0)

    # --- choices ----------------------------------------------------------------

    def _match(self):
        it = self.cands.currentItem()
        return it.data(Qt.ItemDataRole.UserRole) if it is not None else None

    def _on_candidate(self, _row: int) -> None:
        m = self._match()
        self.manual_box.setEnabled(m is None)
        if m is not None:
            self._placement, self._paired = pairing(self.proposal, self.board, m)
        else:
            self._paired = None
            self._on_manual()
            return
        self._fill_pairs()
        self._redraw()

    def _on_manual(self, *_a) -> None:
        if self._match() is not None:
            return
        ox, oy, oz = (float(sb.value()) for sb in self.off)
        self._placement = manual_placement(
            self.proposal.model, self.board, turn_deg=float(self.turn.currentData()),
            flipped=self.flip.isChecked(), offset=(ox, oy, oz))
        self._fill_pairs()
        self._redraw()

    def _fill_pairs(self) -> None:
        t = self.pairs
        t.setRowCount(0)
        pm = self._paired
        m = self._match()
        rows = []
        if m is not None:
            rows.append(("(the board)", m.part))
        if pm is not None:
            rows += sorted(pm.paired.items())
        for des, path in rows:
            r = t.rowCount()
            t.insertRow(r)
            t.setItem(r, 0, QTableWidgetItem(des))
            it = QTableWidgetItem(path)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked)
            if des == "(the board)":
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
            t.setItem(r, 1, it)
        t.resizeColumnsToContents()
        un = pm.unpaired if pm is not None else []
        self.unpaired.setText(
            plain(("On the board but not the design's (kept as solids): " + ", ".join(un))
            if un else ""))

    def _kept(self) -> set[str]:
        out = set()
        for r in range(self.pairs.rowCount()):
            it = self.pairs.item(r, 1)
            if it is not None and it.checkState() != Qt.CheckState.Checked:
                out.add(it.text())
        return out

    def _redraw(self) -> None:
        if self._placement is None:
            return
        inv = np.linalg.inv(self._placement)
        m = self._match()
        left = set()
        if self._paired is not None:
            left = set(self._paired.paired.values())
        parts = []
        for p in self.proposal.model.parts:
            bp = p.transformed(inv)
            kind = ("board" if m is not None and p.path == m.part else
                    "replaced" if p.path in left else "part")
            try:
                parts.append((bp.outline(2), kind))
            except Exception:  # noqa: BLE001 - a picture
                continue
        # Parts first (big ones under small ones), the board on top.
        parts.sort(key=lambda x: (x[1] == "board", -(x[0].area if x[0] is not None else 0)))
        self.preview.set_scene(parts, self._outline)

    def _accept(self) -> None:
        m = self._match()
        if self._placement is None:
            return
        self.setup = setup_for(self.proposal.model, self._placement,
                               board_part=m.part if m is not None else None,
                               paired=self._paired, keep=self._kept())
        self.setup.enclosure = self.enclosure.isChecked()
        self.accept()
