"""The 3D Model tab: the imported model's parts, their roles and materials,
the contacts between them and the board, and after a run their
temperatures and the heat through each contact."""
from __future__ import annotations

import html
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fyta.chassis.setup import ROLES, ContactChoice, materials
from fyta.viewer.plain_text import plain


def _ro(text: str) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return it


class ChassisTab(QWidget):
    PART_COLS = ["Part", "Role", "Material", "Heat it makes (W)", "Emissivity", "Result"]
    CONTACT_COLS = ["On", "Between", "and", "Area (mm²)", "Gap (mm)",
                    "Interface (K·cm²/W)", "Heat (W)"]

    def __init__(self, controller) -> None:
        super().__init__()
        self.c = controller
        self._filling = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        inner = QWidget()
        scroll.setWidget(inner)
        lay = QVBoxLayout(inner)

        g = QGroupBox("3D model")
        v = QVBoxLayout(g)
        self.file_label = QLabel("No 3D model. Import a STEP model of what is around the "
                                 "board: an enclosure, brackets, a lid, a heat spreader.")
        self.file_label.setWordWrap(True)
        v.addWidget(self.file_label)
        row = QHBoxLayout()
        self.import_btn = QPushButton("Import 3D Model…")
        self.import_btn.clicked.connect(controller.import_model)
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.clicked.connect(controller.remove_model)
        row.addWidget(self.import_btn)
        row.addWidget(self.remove_btn)
        row.addStretch(1)
        v.addLayout(row)
        self.active = QCheckBox("Solve it with the board")
        self.active.setToolTip("Off: the model is kept and drawn, but the board solves alone")
        self.active.toggled.connect(self._on_opts)
        self.enclosure = QCheckBox("It is the board's enclosure (its inside air from its own "
                                   "heat balance; its outsides see the room)")
        self.enclosure.toggled.connect(self._on_opts)
        v.addWidget(self.active)
        v.addWidget(self.enclosure)
        row = QHBoxLayout()
        row.addWidget(QLabel("Voxels for conducting parts"))
        self.voxel = QDoubleSpinBox()
        self.voxel.setRange(0.0, 50.0)
        self.voxel.setDecimals(2)
        self.voxel.setSingleStep(0.25)
        self.voxel.setSuffix(" mm")
        self.voxel.setSpecialValueText("automatic (half the wall)")
        self.voxel.setToolTip("The side of the voxels heat conducts through in a conducting "
                              "part; automatic is half its wall thickness, coarser for a big "
                              "part")
        self.voxel.valueChanged.connect(self._on_opts)
        row.addWidget(self.voxel)
        row.addStretch(1)
        v.addLayout(row)
        lay.addWidget(g)

        g = QGroupBox("Parts")
        v = QVBoxLayout(g)
        v.addWidget(QLabel(
            "<b>One temperature</b>: the part as one node (like a heatsink): right for a thick "
            "metal part. <b>Conducting</b>: heat spreads through it on a voxel grid: for steel "
            "or plastic walls and big parts. <b>Shown only</b>: drawn, not solved. "
            "<b>Left out</b>: neither."))
        self.parts = QTableWidget(0, len(self.PART_COLS))
        self.parts.setHorizontalHeaderLabels(self.PART_COLS)
        self.parts.verticalHeader().setVisible(False)
        self.parts.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.parts.itemChanged.connect(self._on_part_item)
        self.parts.setMinimumHeight(200)
        v.addWidget(self.parts)
        self.checks = QLabel("")
        self.checks.setWordWrap(True)
        self.checks.setStyleSheet("color: #e2a33c;")
        v.addWidget(self.checks)
        lay.addWidget(g)

        g = QGroupBox("Contacts")
        v = QVBoxLayout(g)
        v.addWidget(QLabel(
            "Faces that touch or come within 2 mm of each other, found from the geometry each "
            "run. Blank interface: still air across a gap, or a dry metal joint (3 K·cm²/W) "
            "where they touch; enter a gap pad's or grease's area resistance from its data "
            "sheet."))
        self.contacts = QTableWidget(0, len(self.CONTACT_COLS))
        self.contacts.setHorizontalHeaderLabels(self.CONTACT_COLS)
        self.contacts.verticalHeader().setVisible(False)
        self.contacts.itemChanged.connect(self._on_contact_item)
        self.contacts.setMinimumHeight(200)
        v.addWidget(self.contacts)
        row = QHBoxLayout()
        b = QPushButton("Find Contacts Again")
        b.clicked.connect(self.fill)
        row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        lay.addWidget(g)
        self.results = QLabel("")
        self.results.setWordWrap(True)
        lay.addWidget(self.results)
        lay.addStretch(1)

    # --- filling ------------------------------------------------------------------

    def fill(self) -> None:
        from fyta import display_units as du
        self._filling = True
        try:
            s = self.c.setup()
            mf = self.c.model_file(s) if s.placed else None
            has = mf is not None
            self.remove_btn.setEnabled(bool(s.file))
            for w in (self.active, self.enclosure, self.voxel):
                w.setEnabled(has)
            if not has:
                self.file_label.setText(
                    "No 3D model. Import a STEP model of what is around the board: an "
                    "enclosure, brackets, a lid, a heat spreader." if not s.file else
                    f"{s.file}: not placed or not readable.")
                self.parts.setRowCount(0)
                self.contacts.setRowCount(0)
                self.checks.setText("")
                self.results.setText("")
                return
            board = (f"the board found in it ({html.escape(s.board_part)}) and {len(s.board_parts)} "
                     "part(s) replaced by the design" if s.board_part
                     else "the board placed by hand")
            self.file_label.setText(f"<b>{html.escape(Path(s.file).name)}</b>: {len(mf.parts)} parts, "
                                    f"{board}.")
            self.active.setChecked(s.active)
            self.enclosure.setChecked(s.enclosure)
            self.voxel.setValue(s.voxel_mm or 0.0)
            cres = self.c._result()
            left = s.left_out()
            rows = [p for p in mf.parts if p.path not in left]
            t = self.parts
            t.setRowCount(len(rows))
            mats = list(materials())
            for r, p in enumerate(rows):
                ss = s.solid(p.path)
                t.setItem(r, 0, _ro(p.path))
                role = QComboBox()
                role.addItems(ROLES)
                role.setCurrentText(ss.role)
                role.currentTextChanged.connect(lambda v, path=p.path: self.c.set_role(path, v))
                t.setCellWidget(r, 1, role)
                mat = QComboBox()
                mat.addItems(mats)
                mat.setCurrentText(ss.material)
                mat.currentTextChanged.connect(
                    lambda v, path=p.path: self.c.set_material(path, v))
                t.setCellWidget(r, 2, mat)
                pw = QTableWidgetItem(f"{ss.power_w:g}" if ss.power_w else "")
                pw.setData(Qt.ItemDataRole.UserRole, p.path)
                t.setItem(r, 3, pw)
                eps = QTableWidgetItem("" if ss.emissivity is None else f"{ss.emissivity:g}")
                eps.setData(Qt.ItemDataRole.UserRole, p.path)
                eps.setToolTip(plain(f"Blank: the material's ({ss.eps():g})"))
                t.setItem(r, 4, eps)
                res = ""
                sr = cres.solids.get(p.path) if cres is not None else None
                if sr is not None:
                    res = (du.fmt(sr.t_c, du.TEMP) if sr.t_voxels is None else
                           f"{du.fmt(sr.t_min_c, du.TEMP)} – {du.fmt(sr.t_max_c, du.TEMP)}")
                    res += f"; {sr.conv_w + sr.rad_w:.3g} W to the air"
                t.setItem(r, 5, _ro(res))
            t.resizeColumnsToContents()
            self.checks.setText(plain("\n".join(self.c.checks())))
            # Contacts.
            cs = self.c.contacts()
            heat = {c.key: c.heat_w for c in (cres.contacts if cres is not None else [])}
            ct = self.contacts
            ct.setRowCount(len(cs))
            for r, c in enumerate(cs):
                ch = s.contact(c.key)
                on = QTableWidgetItem("")
                on.setFlags(on.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                on.setCheckState(Qt.CheckState.Checked if ch.on else Qt.CheckState.Unchecked)
                on.setData(Qt.ItemDataRole.UserRole, c.key)
                ct.setItem(r, 0, on)
                ct.setItem(r, 1, _ro(c.lower))
                ct.setItem(r, 2, _ro(c.upper))
                ct.setItem(r, 3, _ro(f"{c.area_mm2:.1f}"))
                ct.setItem(r, 4, _ro("touching" if c.gap_mm < 0.01 else f"{c.gap_mm:.2f}"))
                ri = QTableWidgetItem("" if ch.r_k_cm2_w is None else f"{ch.r_k_cm2_w:g}")
                ri.setData(Qt.ItemDataRole.UserRole, c.key)
                ct.setItem(r, 5, ri)
                ct.setItem(r, 6, _ro(f"{heat[c.key]:.3g}" if c.key in heat else ""))
            ct.resizeColumnsToContents()
            ch = self.c.main.view.analysis.chassis if self.c.main.view.analysis is not None \
                else None
            enc = getattr(ch, "enclosure", None)
            self.results.setText(plain(enc.describe() if enc is not None else ""))
        finally:
            self._filling = False

    # --- edits --------------------------------------------------------------------

    def _on_opts(self, *_a) -> None:
        if self._filling:
            return

        def apply(s):
            s.active = self.active.isChecked()
            s.enclosure = self.enclosure.isChecked()
            s.voxel_mm = self.voxel.value() or None
        self.c._change(apply)

    def _on_part_item(self, item: QTableWidgetItem) -> None:
        if self._filling or item.column() not in (3, 4):
            return
        path = item.data(Qt.ItemDataRole.UserRole)
        txt = item.text().strip()
        try:
            val = float(txt) if txt else None
        except ValueError:
            val = None

        power = item.column() == 3
        if val is not None and (val < 0 or (not power and val > 1)):
            limit = ("Minimum power is 0 W" if power else
                     "Maximum emissivity is 1" if val > 1 else "Minimum emissivity is 0")
            self.c.main.statusBar().showMessage(f"{path}: {limit}. The old value is kept.", 7000)
            # After the edit is over: this refills the table it came from.
            QTimer.singleShot(0, self.fill)
            return

        def apply(s):
            ss = s.solid(path)
            if power:
                ss.power_w = val or 0.0
            else:
                ss.emissivity = val
        self.c._change(apply)

    def _on_contact_item(self, item: QTableWidgetItem) -> None:
        if self._filling or item.column() not in (0, 5):
            return
        key = item.data(Qt.ItemDataRole.UserRole)

        def apply(s):
            cur = s.contacts.get(key, ContactChoice())
            if item.column() == 0:
                cur.on = item.checkState() == Qt.CheckState.Checked
            else:
                try:
                    cur.r_k_cm2_w = max(float(item.text()), 0.0) if item.text().strip() \
                        else None
                except ValueError:
                    cur.r_k_cm2_w = None
            s.contacts[key] = cur
        self.c._change(apply)
