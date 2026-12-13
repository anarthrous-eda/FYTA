"""The QFN 10 W example (ExampleDesigns/QFN_10W) and its KiCad twin
(ExampleDesigns/KiCad_QFN_10W), both written by tools/make_thermal_example.py:
what they are made of reads back through each importer, the two are the same
board, and they run to the same answer."""
from __future__ import annotations

import io
import json
from contextlib import redirect_stdout

import pytest
from shapely import affinity

from fyta.board import load_board
from fyta.bodies import part_bodies, resolve_model_path
from fyta.cli import main
from fyta.examples import example_designs
from fyta.geometry.altium_geometry import build_net_layer_shapes
from fyta.parts import FROM_DESIGN, resolve_parts
from fyta.thermal.build import board_outline
from tests.conftest import REPO

ALTIUM = REPO / "ExampleDesigns" / "QFN_10W" / "QFN_10W.PrjPcb"
KICAD = REPO / "ExampleDesigns" / "KiCad_QFN_10W" / "KiCad_QFN_10W.kicad_pcb"
BOTH = pytest.mark.parametrize("path", [ALTIUM, KICAD], ids=["altium", "kicad"])


@pytest.fixture(scope="module")
def boards():
    return {p: load_board(p, use_cache=False) for p in (ALTIUM, KICAD)}


def test_the_examples_offered():
    offered = [p for _label, p, _desc in example_designs()]
    assert offered[:2] == [ALTIUM, KICAD]
    # then the sandbox board example and the validation boards; FYPA's
    # sandboxes (ExampleDesigns/Sandbox, KiCad_Sandbox) are test boards only
    assert offered[2].name == "Sandbox_Board.fyta"
    assert all(p.parent.name.startswith("Validation_") for p in offered[3:])
    assert not any(p.parent.name in ("Sandbox", "KiCad_Sandbox") for p in offered)


@BOTH
def test_board_and_stackup(boards, path):
    board = boards[path]
    x0, y0, x1, y1 = board_outline(board).bounds
    assert (x1 - x0, y1 - y0) == pytest.approx((100.0, 100.0))
    st = board.stackup
    assert len(st.copper) == 4
    assert all(c.thickness_mm == pytest.approx(0.035) for c in st.copper)
    # 4 x 35 um copper, 2 x 0.2 mm prepreg, 1.06 mm core, and the solder masks.
    assert st.total_thickness_mm == pytest.approx(1.62, abs=0.005)
    assert len(board.extract.vias) == 25 + 8 + 8 + 96
    assert set(board.nets) >= {"GND", "VCC"}
    assert not st.notes


@BOTH
def test_u1_is_10w_from_its_parameters(boards, path):
    parts = {p.designator: p for p in resolve_parts(boards[path], {})}
    assert sorted(parts) == ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "U1"]
    u1 = parts["U1"]
    assert u1.side.upper() == "TOP"
    assert u1.power_w == pytest.approx(10.0)
    assert (u1.theta_jc, u1.theta_jb, u1.tj_max_c) == pytest.approx((5.0, 3.0, 125.0))
    assert u1.power_from == FROM_DESIGN and u1.tj_max_from == FROM_DESIGN


@BOTH
def test_bodies_from_the_design(boards, path):
    board = boards[path]
    bodies, notes = part_bodies(board, resolve_parts(board, {}), need={"U1", "C1"})
    assert not notes
    assert bodies["U1"].height_mm == pytest.approx(0.9, abs=1e-4)
    assert bodies["U1"].top_area_mm2 == pytest.approx(100.0, rel=1e-3)
    assert bodies["C1"].height_mm == pytest.approx(0.55, abs=1e-4)


def _copper(board):
    x0, y0, *_ = board_outline(board).bounds
    ids = [c.layer_id for c in board.stackup.copper]
    out = {}
    for (lid, ni), g in build_net_layer_shapes(board.extract, ids, include_vias=True).items():
        if g is None or g.is_empty:
            continue
        key = (ids.index(lid), board.net_name(ni) if ni >= 0 else "")
        g = affinity.translate(g, -x0, -y0)
        out[key] = out[key].union(g) if key in out else g
    return out


def test_the_twins_are_the_same_board(boards):
    a, k = boards[ALTIUM], boards[KICAD]

    def placed(board):
        x0, y0, *_ = board_outline(board).bounds
        return {c.designator: (round(c.center.x - x0, 4), round(c.center.y - y0, 4),
                               round(c.rotation_deg % 360, 4))
                for c in board.extract.pcb_components}

    assert placed(a) == placed(k)
    ca, ck = _copper(a), _copper(k)
    assert set(ca) == set(ck)
    for key in ca:
        assert ca[key].symmetric_difference(ck[key]).area < 0.01, key
    assert sum(g.area for g in ca.values()) > 4 * 9600   # four nearly full layers


def test_kicad_model_found_from_a_relative_design_folder(monkeypatch):
    # ${KIPRJMOD} used to expand to the relative folder and be joined on twice.
    monkeypatch.chdir(REPO)
    rel = KICAD.parent.relative_to(REPO)
    found = resolve_model_path("${KIPRJMOD}/3dmodels/C_0402_body.step", rel)
    assert found is not None and found.is_file()


@pytest.fixture(scope="module")
def runs():
    """Each board's ``run --json`` document and exit code (one solve each)."""
    out = {}
    for path in (ALTIUM, KICAD):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["run", str(path), "--json", "--mesh-area", "4", "--fail-exit"])
        out[path] = (json.loads(buf.getvalue()), code)
    return out


@BOTH
def test_runs_and_u1_is_over_its_limit_in_still_air(runs, path):
    doc, code = runs[path]
    assert code == 1
    assert doc["power_w"] == pytest.approx(10.0)
    assert abs(doc["solver"]["balance_error_w"]) < 1e-4
    (u1,) = [p for p in doc["parts"] if p["designator"] == "U1"]
    assert u1["status"] == "fail" and u1["t_junction_c"] > 125


def test_the_twins_run_to_the_same_answer(runs):
    def tj(path):
        return next(p["t_junction_c"] for p in runs[path][0]["parts"]
                    if p["designator"] == "U1")
    assert tj(ALTIUM) == pytest.approx(tj(KICAD), abs=0.05)
