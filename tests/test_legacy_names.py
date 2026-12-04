"""FYTA was called HETA: the old project files and design parameters still work."""
from __future__ import annotations

from fyta import project_file as pf
from fyta.importers.design_source import GERBER, kind_of_path
from fyta.parts import PARAM_POWER, _param


def test_heta_parameters_are_read():
    assert _param({"HETA_POWER": "1W"}, PARAM_POWER) == "1W"
    # A FYTA_ parameter wins over the old name.
    assert _param({"HETA_POWER": "1W", "FYTA_POWER": "2W"}, PARAM_POWER) == "2W"


def test_heta_project_file_beside_design_is_loaded(tmp_path):
    design = tmp_path / "board.kicad_pcb"
    design.write_text("")
    pf.ProjectFile(design_path=str(design)).save(tmp_path / "board.heta")
    got = pf.load_beside(design)
    assert got.design_path == str(design.resolve())
    # The next save writes the new name.
    assert pf.save_beside(got, design) == tmp_path / "board.fyta"


def test_heta_gerber_design_is_its_own_project(tmp_path):
    design = tmp_path / "board.heta"
    assert kind_of_path(design) == GERBER
    assert pf.project_path_for(design) == design
