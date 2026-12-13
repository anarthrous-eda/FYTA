"""The command line on the internal test designs: output, JSON and exit codes."""
from __future__ import annotations

import json

import pytest

from fyta.cli import main
from tests.conftest import KICAD_INTERNAL_TEST_DESIGN, INTERNAL_TEST_DESIGN


def test_missing_design_exits_2(capsys, tmp_path):
    assert main(["summary", str(tmp_path / "nope.PrjPcb")]) == 2
    assert "not found" in capsys.readouterr().err


def test_bad_arguments_exit_2():
    with pytest.raises(SystemExit) as e:
        main(["run"])
    assert e.value.code == 2


def test_summary(capsys):
    assert main(["summary", str(INTERNAL_TEST_DESIGN)]) == 0
    out = capsys.readouterr().out
    assert "240.0 x 130.0 mm" in out
    assert "Copper layers: 4" in out


def test_gaps_json_and_fail_exit(capsys):
    assert main(["gaps", str(INTERNAL_TEST_DESIGN), "--json", "--fail-exit"]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["command"] == "gaps"
    assert doc["verdict"] == "FAIL"
    assert "no-power" in {g["id"] for g in doc["gaps"]}


def test_run_json(capsys):
    code = main(["run", str(KICAD_INTERNAL_TEST_DESIGN), "--json", "--power", "U1=500mW",
                 "--mesh-area", "4", "--fail-exit"])
    doc = json.loads(capsys.readouterr().out)
    assert code == 0  # U1 has no junction model: unchecked, not a failure
    assert doc["verdict"] == "WARN"
    assert doc["power_w"] == pytest.approx(0.5)
    assert abs(doc["solver"]["balance_error_w"]) < 1e-4
    (u1,) = [p for p in doc["parts"] if p["designator"] == "U1"]
    assert u1["status"] == "unchecked" and u1["t_junction_c"] is None
    assert doc["t_max_c"] > doc["ambient_c"]
    assert sum(doc["heat_routes_w"].values()) == pytest.approx(0.5, rel=1e-3)
    assert doc["assumptions"]


def test_run_fail_exit_on_hot_part(capsys):
    # 3 W in a SOT-223 (the library example's Tj max is 150 C): far over its limit.
    code = main(["run", str(KICAD_INTERNAL_TEST_DESIGN), "--power", "U1=3", "--package", "U1=SOT-223",
                 "--mesh-area", "4", "--fail-exit"])
    out = capsys.readouterr().out
    assert code == 1
    assert "fail" in out


def test_report_html_and_json(tmp_path, capsys):
    import shutil
    for f in KICAD_INTERNAL_TEST_DESIGN.parent.iterdir():
        if f.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(f, tmp_path / f.name)
    design = tmp_path / KICAD_INTERNAL_TEST_DESIGN.name
    # The setup comes from the project file beside the design.
    from fyta.project_file import load_beside, save_beside
    pf = load_beside(design)
    pf.parts["U1"] = {"power_w": 0.5, "package": "SOT-223"}
    pf.thermal_settings = {"mesh_max_area_mm2": 4.0}
    save_beside(pf, design)
    out = tmp_path / "r.html"
    assert main(["report", str(design), "-o", str(out), "--json"]) == 0
    assert "wrote" in capsys.readouterr().out
    doc = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert doc["verdict"]["severity"] in ("PASS", "WARN")
    (u1,) = doc["parts"]
    assert u1["designator"] == "U1" and u1["level"] == "FEM + 2R"
    assert "Temperature maps" in out.read_text(encoding="utf-8")


def test_import_placement_then_run(tmp_path, capsys):
    """import-placement adds a pick-and-place file's parts to the project file;
    run then solves with them (on a private copy of the KiCad internal test design)."""
    import shutil

    from fyta.board import load_board
    from fyta.copper import build_copper
    for f in KICAD_INTERNAL_TEST_DESIGN.parent.iterdir():
        if f.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(f, tmp_path / f.name)
    design = tmp_path / KICAD_INTERNAL_TEST_DESIGN.name
    board = load_board(design, use_cache=False)
    best = max((p for (lid, _n), g in build_copper(board).shapes.items() if lid == 1
                for p in getattr(g, "geoms", [g])), key=lambda g: g.area)
    inner = best.buffer(-3.0)
    c = (inner if not inner.is_empty else best).representative_point()
    pnp = tmp_path / "pnp.csv"
    pnp.write_text("Designator,Mid X,Mid Y,Rotation,Layer,Footprint\n"
                   f"PX1,{c.x:.3f}mm,{c.y:.3f}mm,0,T,SOT-223\n", encoding="utf-8")
    assert main(["import-placement", str(design), str(pnp)]) == 0
    assert "Placed 1 part(s)" in capsys.readouterr().out
    code = main(["run", str(design), "--json", "--power", "PX1=1", "--mesh-area", "4"])
    doc = json.loads(capsys.readouterr().out)
    assert code == 0
    assert any(p["designator"] == "PX1" for p in doc["parts"])


def test_run_with_heatsink_and_air(capsys):
    """A rated heatsink on the SOT-223 and moving air that warms: cooler than
    without, and the sink and the air are in the JSON."""
    base = ["run", str(KICAD_INTERNAL_TEST_DESIGN), "--json", "--power", "U1=1.5", "--package",
            "U1=SOT-223", "--mesh-area", "4", "--h-mode", "forced", "--air-speed", "1"]
    assert main(base) == 0
    bare = json.loads(capsys.readouterr().out)
    assert main([*base, "--heatsink", "U1=6:0.5", "--flow-angle", "90",
                 "--air-heating", "15", "--altitude", "1000"]) == 0
    sunk = json.loads(capsys.readouterr().out)
    t = {d["parts"][0]["designator"]: d["parts"][0]["t_junction_c"] for d in (bare, sunk)}
    assert sunk["parts"][0]["t_junction_c"] < bare["parts"][0]["t_junction_c"] - 3.0, t
    (hs,) = sunk["heatsinks"]
    assert hs["designator"] == "U1" and hs["theta_sa"] == pytest.approx(6.0, rel=1e-6)
    assert sunk["air"]["top"]["t_max_c"] > sunk["ambient_c"]
    assert abs(sunk["solver"]["balance_error_w"]) < 1e-3
    with pytest.raises(SystemExit):
        main([*base, "--heatsink", "U1=lots"])
