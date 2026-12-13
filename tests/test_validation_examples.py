"""The validation boards as shipped examples (tools/make_validation_examples.py):
each listed, opening from its KiCad file and project as the study's board
built in code (correlations, the same junction to 0.1 K)."""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "ExampleDesigns"


def test_the_validation_boards_are_listed():
    from fyta.examples import example_designs
    labels = [label for label, _p, _d in example_designs()]
    for want in ("Validation: PQFP on the SEMI test board", "Validation: PQFP in a wind tunnel",
                 "Validation: fifteen PQFPs", "Validation: vented multi-board module",
                 "Validation: JEDEC test board"):
        assert want in labels


@pytest.mark.parametrize("name", ["semi", "jedec"])
def test_an_example_is_the_studys_board(name):
    from fyta.analysis import run_analysis
    from fyta.board import load_board
    from fyta.copper import build_copper
    from fyta.project_file import ProjectFile
    from fyta.settings import ThermalSettings
    if name == "semi":
        from studies.eveloy_semi import case as c
        rel, code, setups = "Validation_SEMI_PQFP/SEMI_PQFP.kicad_pcb", c.board(), None
    else:
        from tests.jedec_board import jedec_board
        rel, code, setups = ("Validation_JEDEC_PowerPAD/JEDEC_PowerPAD.kicad_pcb",
                             jedec_board("HTSSOP-16 PowerPAD"), None)
    p = ROOT / rel
    pf = ProjectFile.load(p.with_suffix(".fyta"))
    st = ThermalSettings.from_dict({**pf.thermal_settings, "air_model": "correlations"})
    kb = load_board(p, use_cache=False)
    a1 = run_analysis(kb, build_copper(kb).shapes, pf, settings=st, detail=lambda _t: None)
    a2 = run_analysis(code, build_copper(code).shapes, None, settings=st,
                      part_setups=setups or pf.parts, detail=lambda _t: None)
    (r1,), (r2,) = a1.part_rows, a2.part_rows
    assert r1.t_junction_c == pytest.approx(r2.t_junction_c, abs=0.1)
    if name == "semi":
        assert r1.t_junction_c == pytest.approx(80.6, abs=0.5)    # as measured, still air
