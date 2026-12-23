"""The window's side of a 3D model around the board: importing it, the
sidebar's 3D models panel, the 3D Model tab and what the board view draws.

:class:`ChassisController` keeps the model's file read once, the setup in
the project's thermal settings (``chassis``, so a run and a scenario see
it), and the panel's styling in the project's viewer settings
(``models_panel``). It follows the window's ``loaded`` and ``solved``
signals; the window only places its widgets.
"""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QMessageBox,
)

from fyta.chassis.setup import ROLES, ChassisSetup, materials
from fyta.viewer.plain_text import plain

log = logging.getLogger(__name__)

PANEL_KEY = "models_panel"


class ChassisController(QObject):
    def __init__(self, main) -> None:
        super().__init__(main)
        from fyta.viewer.chassis_tab import ChassisTab
        from fyta.viewer.models_panel import ModelsPanel
        self.main = main
        self.panel = ModelsPanel()
        self.panel.roles = ROLES
        self.panel.materials = list(materials())
        self.tab = ChassisTab(self)
        self._file = None                  # ModelFile
        self._file_path = ""
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(800)
        self._save_timer.timeout.connect(self._save_panel)
        p = self.panel
        p.styleChanged.connect(self._push_style)
        p.selectedChanged.connect(lambda _k: self._push_style(save=False))
        p.importRequested.connect(self.import_model)
        p.removeRequested.connect(self.remove_model)
        p.roleChosen.connect(self.set_role)
        p.materialChosen.connect(self.set_material)
        p.propertiesRequested.connect(self.edit_properties)
        p.zoomRequested.connect(self.zoom_to)
        main.loaded.connect(self.refresh)
        main.solved.connect(self.refresh)

    # --- the setup --------------------------------------------------------------

    def design_dir(self) -> Path | None:
        d = self.main.design
        return Path(d).parent if d else None

    def setup(self) -> ChassisSetup:
        pr = self.main.project
        d = pr.thermal_settings.get("chassis") if pr is not None else None
        return ChassisSetup.from_dict(d or {}, self.design_dir())

    def save_setup(self, s: ChassisSetup | None) -> None:
        pr = self.main.project
        if pr is None:
            return
        ts = dict(pr.thermal_settings)
        ts["chassis"] = s.to_dict(self.design_dir()) if s is not None else {}
        pr.thermal_settings = ts
        self.main._on_conditions_changed()

    def model_file(self, s: ChassisSetup | None = None):
        s = s or self.setup()
        if not s.file:
            return None
        if self._file is None or self._file_path != s.file:
            from fyta.chassis.model import read_model
            try:
                self._file = read_model(s.file)
                self._file_path = s.file
            except Exception as e:  # noqa: BLE001 - the board goes on without it
                log.warning("3D model %s not read: %s", s.file, e)
                self.main.notify(f"The 3D model {Path(s.file).name} could not be read: {e}")
                self._file, self._file_path = None, ""
        return self._file

    # --- drawing and listing ----------------------------------------------------

    def _result(self):
        a = self.main.view.analysis
        return a.result.extras.get("chassis") if a is not None else None

    def _body_names(self) -> list[str]:
        """The model list can open in 2D before any STEP files have been read."""
        main = self.main
        v = main.view
        if v.analysis is not None:
            return sorted(v.analysis.bodies)
        if main.board is None:
            return []
        if v.three_d and v.show_bodies and not main._bodies_reading:
            return sorted(v.preview_bodies)

        # Keep the expensive geometry read lazy. List only fitted parts with
        # a body source, using the same choices as fyta.bodies._one_body.
        x = main.board.extract
        supplied = {x.pcb_components[r.component_index].designator
                    for r in x.component_bodies
                    if 0 <= r.component_index < len(x.pcb_components)
                    and (r.model or (r.z_top_mm > 0 and len(r.outline) >= 3))}
        _, parts = main._shown_analysis()
        return sorted(p.designator for p in parts if p.fitted and not p.excluded
                      and (p.designator in supplied or p.step_model
                           or ((p.body_height_mm or p.two_resistor)
                               and p.designator in v.part_bodies)))

    def refresh(self) -> None:
        """The panel's rows, the tab and the board view, from the setup and
        the shown run."""
        from fyta.chassis.view import drawn_parts, hidden_by_role
        main = self.main
        s = self.setup()
        mf = self.model_file(s) if s.placed else None
        parts = drawn_parts(s, mf, self._result()) if mf is not None else []
        self._parts = {d.key: d for d in parts}
        main.view.models = parts
        bodies = self._body_names()
        sinks = sorted(main.view.sink_places())
        rows = [(d.key, d.path, d.role, d.replaced) for d in parts]
        state = main.project.viewer_settings.get(PANEL_KEY) if main.project else None
        if state is not None:
            state = dict(state)
            state["hidden"] = sorted(set(state.get("hidden", [])) | hidden_by_role(parts))
        self.panel.set_items(Path(s.file).name if mf is not None else None, rows, bodies,
                             sinks, state=state)
        self._push_temps()
        self._push_style(save=False)
        self.tab.fill()

    def _push_temps(self) -> None:
        from fyta import display_units as du
        a = self.main.view.analysis
        temps: dict[str, str] = {}
        if a is not None:
            for d, t in a.result.bodies_c.items():
                temps[f"body:{d}"] = du.number(t, du.TEMP, ".1f")
            for d, sr in a.result.sinks.items():
                temps[f"sink:{d}"] = du.number(sr.t_c, du.TEMP, ".1f")
        cres = self._result()
        if cres is not None:
            for path, sr in cres.solids.items():
                txt = (du.number(sr.t_c, du.TEMP, ".1f") if sr.t_voxels is None else
                       f"{du.number(sr.t_min_c, du.TEMP, '.0f')}–"
                       f"{du.number(sr.t_max_c, du.TEMP, '.0f')}")
                temps[f"model:{path}"] = txt
        self.panel.set_temps(temps)

    def _push_style(self, save: bool = True) -> None:
        v = self.main.view
        v.shown_replaced = self.panel.shown_replaced()
        v.set_solid_style(self.panel.hidden(), self.panel.alpha(), self.panel.selected())
        if save:
            self._save_timer.start()

    def _save_panel(self) -> None:
        pr = self.main.project
        if pr is None:
            return
        st = self.panel.state()
        if pr.viewer_settings.get(PANEL_KEY) != st:
            pr.viewer_settings[PANEL_KEY] = st
            self.main._save_project()

    def zoom_to(self, key: str) -> None:
        v = self.main.view
        b = None
        d = getattr(self, "_parts", {}).get(key)
        if d is not None:
            xy = d.tris.reshape(-1, 3)[:, :2]
            b = (*xy.min(axis=0), *xy.max(axis=0))
        elif key.startswith("body:"):
            body = (v.analysis.bodies if v.analysis is not None else {}).get(key[5:])
            if body is None and key[5:] in v.preview_bodies:
                body = v.preview_bodies[key[5:]][0]
            if body is not None:
                b = body.outline.bounds
            elif key[5:] in v.part_bodies:
                b = v.part_bodies[key[5:]][1].bounds
        if b is not None:
            pad = max(b[2] - b[0], b[3] - b[1]) * 0.6 + 2.0
            v.viewer.fit_to_bounds(b[0] - pad, b[2] + pad, b[1] - pad, b[3] + pad)

    # --- actions ----------------------------------------------------------------

    def import_model(self) -> None:
        main = self.main
        if main.board is None or main.project is None:
            main.notify("Open a design first.")
            return
        start = str(main.design.parent) if main.design else ""
        path, _f = QFileDialog.getOpenFileName(main, "Import 3D Model", start,
                                               "STEP models (*.step *.stp *.STEP *.STP)")
        if not path:
            return
        from fyta.chassis.importer import propose
        from fyta.viewer.chassis_import import ImportModelDialog
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            bodies = self._bodies()
            proposal = propose(path, main.board, bodies)
        except Exception as e:  # noqa: BLE001 - a bad file
            QGuiApplication.restoreOverrideCursor()
            QMessageBox.warning(main, "Import 3D Model", plain(f"Could not read {path}:\n{e}"))
            return
        QGuiApplication.restoreOverrideCursor()
        dlg = ImportModelDialog(main, proposal, main.board)
        if dlg.exec() != QDialog.DialogCode.Accepted or dlg.setup is None:
            return
        self._file, self._file_path = proposal.model, dlg.setup.file
        self.save_setup(dlg.setup)
        if not main.view3d_act.isChecked():
            main.view3d_act.setChecked(True)
        self.refresh()
        n = len(dlg.setup.solids)
        main.notify(f"3D model imported: {n} part(s) around the board.")
        from fyta.viewer.help_tips import show_tip
        show_tip(main, "model_roles")

    def _bodies(self) -> dict:
        main = self.main
        v = main.view
        if v.analysis is not None and getattr(v.analysis, "bodies", None):
            return v.analysis.bodies
        if v.preview_bodies:
            return {d: b for d, (b, _bot) in v.preview_bodies.items()}
        from fyta.bodies import part_bodies
        try:
            return part_bodies(main.board, [p for p in main.parts if p.fitted])[0]
        except Exception:  # noqa: BLE001 - detection works without
            return {}

    def remove_model(self) -> None:
        s = self.setup()
        if not s.file:
            return
        if QMessageBox.question(self.main, "Remove 3D Model",
                                plain(f"Take {Path(s.file).name} away? Its roles, materials and "
                                "contact choices go with it.")) \
                != QMessageBox.StandardButton.Yes:
            return
        self.save_setup(None)
        self._file, self._file_path = None, ""
        self.refresh()

    def _change(self, fn) -> None:
        s = self.setup()
        if not s.file:
            return
        fn(s)
        self.save_setup(s)
        self.refresh()

    def set_role(self, path: str, role: str) -> None:
        self._change(lambda s: setattr(s.solid(path), "role", role))

    def set_material(self, path: str, material: str) -> None:
        self._change(lambda s: setattr(s.solid(path), "material", material))

    def edit_properties(self, path: str) -> None:
        s = self.setup()
        ss = s.solid(path)
        dlg = QDialog(self.main)
        dlg.setWindowTitle(f"Properties: {path}")
        f = QFormLayout(dlg)
        role = QComboBox()
        role.addItems(ROLES)
        role.setCurrentText(ss.role)
        mat = QComboBox()
        mat.addItems(list(materials()))
        mat.setCurrentText(ss.material)
        eps = QDoubleSpinBox()
        eps.setRange(0.0, 1.0)
        eps.setSingleStep(0.05)
        eps.setSpecialValueText("the material's")
        eps.setValue(ss.emissivity or 0.0)
        k = QDoubleSpinBox()
        k.setRange(0.0, 5000.0)
        k.setDecimals(3)
        k.setSuffix(" W/m·K")
        k.setSpecialValueText("the material's")
        k.setValue(ss.k or 0.0)
        pw = QDoubleSpinBox()
        pw.setRange(0.0, 1e4)
        pw.setDecimals(3)
        pw.setSuffix(" W")
        pw.setValue(ss.power_w)
        f.addRow("Role", role)
        f.addRow("Material", mat)
        f.addRow("Emissivity", eps)
        f.addRow("Conductivity", k)
        f.addRow("Heat it makes", pw)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        f.addRow(bb)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        def apply(s2: ChassisSetup) -> None:
            x = s2.solid(path)
            x.role = role.currentText()
            x.material = mat.currentText()
            x.emissivity = eps.value() or None
            x.k = k.value() or None
            x.power_w = pw.value()
        self._change(apply)

    # --- contacts for the tab ------------------------------------------------------

    def contacts(self):
        """The contacts the solve would use now (the tab lists them)."""
        from fyta.chassis.contacts import board_targets, body_targets, find_contacts
        from fyta.chassis.detect import board_outline
        from fyta.chassis.setup import SOLVED
        s = self.setup()
        mf = self.model_file(s) if s.placed else None
        if mf is None or self.main.board is None:
            return []
        tb = s.to_board()
        left = s.left_out()
        parts = {p.path: p.transformed(tb) for p in mf.parts
                 if p.path not in left and s.solid(p.path).role in SOLVED}
        t = float(self.main.board.stackup.total_thickness_mm)
        try:
            return find_contacts(parts, board_targets(board_outline(self.main.board), t)
                                 + body_targets(self._bodies(), t))
        except Exception:  # noqa: BLE001 - a list, not a result
            log.exception("Contacts of the 3D model")
            return []

    def checks(self) -> list[str]:
        """The one-temperature warnings, before a run."""
        from fyta.chassis.setup import ROLE_SOLID
        from fyta.chassis.thermal import one_temperature_check
        s = self.setup()
        mf = self.model_file(s) if s.placed else None
        if mf is None:
            return []
        left = s.left_out()
        out = []
        for p in mf.parts:
            ss = s.solids.get(p.path)
            if p.path in left or ss is None or ss.role != ROLE_SOLID:
                continue
            msg = one_temperature_check(p, ss)
            if msg:
                out.append(msg)
        return out
