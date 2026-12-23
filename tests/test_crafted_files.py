# Adapted from FYPA (github.com/anarthrous-eda/FYPA) tests/test_crafted_files.py on its
# fix/security-audit branch (from commit a0b699c). AGPL-3.0-or-later; see NOTICE.
"""Damaged or hostile files give an error or a warning, and soon.

Each case here once took minutes, or all the memory. None of them is near
what a real design holds; the limits are in fyta/limits.py.
"""
import time

import numpy as np
import pytest
import shapely

from fyta.limits import TooLargeError


@pytest.fixture(autouse=True)
def soon():
    start = time.monotonic()
    yield
    assert time.monotonic() - start < 20.0


# --- Gerber -----------------------------------------------------------------

HEAD = "%FSLAX46Y46*%\n%MOMM*%\n%ADD10C,0.1*%\nD10*\n"


@pytest.mark.parametrize("body", [
    "%SRX100000Y100000I1J1*%\nX0Y0D03*\n%SR*%\n",
    "%SRX2000Y2000I1J1*%\n" + "X0Y0D03*\n" * 10 + "%SR*%\n",
    "A" * 1_000_000,
    "A" * 1_000_000 + "%",
], ids=["wide-repeat", "large-repeat", "no-end", "one-long-command"])
def test_gerber_film_that_grows_without_end(tmp_path, body):
    from fyta.importers.gerber.extract import render_gerber_to_shapely
    path = tmp_path / "a.gtl"
    path.write_text(HEAD + body)
    with pytest.raises(TooLargeError):
        render_gerber_to_shapely(path)


def test_step_and_repeat_of_a_real_panel_still_works(tmp_path):
    from fyta.importers.gerber.extract import render_gerber_to_shapely
    path = tmp_path / "a.gtl"
    path.write_text(HEAD + "%SRX3Y2I5J5*%\nX0Y0D03*\n%SR*%\nM02*\n")
    assert render_gerber_to_shapely(path).area > 0


def test_macro_with_too_many_shapes(tmp_path, monkeypatch):
    from fyta.importers.gerber import extract
    monkeypatch.setattr(extract, "MAX_FILM_PRIMITIVES", 100)
    path = tmp_path / "a.gtl"
    path.write_text(HEAD + "X0Y0D03*\n" * 101 + "M02*\n")
    with pytest.raises(TooLargeError):
        extract.render_gerber_to_shapely(path)


@pytest.mark.parametrize("line", ["R9999999999X1Y0", "R" + "9" * 5000 + "X1"],
                         ids=["large", "thousands-of-digits"])
def test_drill_repeat_count(tmp_path, line):
    from fyta.importers.gerber.extract import _excellon_to_vias
    path = tmp_path / "a.drl"
    path.write_text(f"M48\nMETRIC,TZ\nT1C0.5\n%\nT1\nX1Y1\n{line}\nM30\n")
    vias, holes, warnings = _excellon_to_vias([path], [1, 32])
    assert not vias and not holes and "repeats a hole" in warnings[0]


def test_endless_drill_slot():
    from fyta.importers.gerber.extract import _stamp_slot_chain
    with pytest.raises(TooLargeError):
        _stamp_slot_chain(0, 0, 1e9, 0, 0.1, False, 1, 32, [], [])
    with pytest.raises(TooLargeError):
        _stamp_slot_chain(0, 0, float("nan"), 0, 0.1, False, 1, 32, [], [])


def test_outline_of_many_strokes_through_one_point(tmp_path):
    from fyta.importers.gerber.extract import render_outline_to_polyline
    path = tmp_path / "a.gko"
    spokes = "".join(f"X0Y0D02*\nX{i}000Y1000000D01*\n" for i in range(20_000))
    square = ("X0Y0D02*\nX90000000Y0D01*\nX90000000Y90000000D01*\n"
              "X0Y90000000D01*\nX0Y0D01*\n")
    path.write_text(HEAD + square + spokes + "M02*\n")
    assert len(render_outline_to_polyline(path)) >= 4


def test_step_model_that_never_finishes(monkeypatch):
    from concurrent.futures import Future

    from fyta.geometry import step_model

    class Stuck:
        _processes: dict = {}

        def submit(self, *_args):
            f = Future()
            f.set_running_or_notify_cancel()
            return f

        def shutdown(self, **_how):
            pass

    monkeypatch.setattr(step_model, "CONVERT_TIMEOUT_S", 1.0)
    monkeypatch.setattr(step_model, "_converter_pool", Stuck)
    monkeypatch.setattr(step_model, "_too_slow", set())
    for _ in range(2):      # the second time without waiting
        with pytest.raises(step_model.StepReadError, match="too long"):
            step_model._convert(b"ISO-10303-21;", "a.step", 0.1, 0.5)


def test_deep_stack_is_one_that_windows_takes():
    from fyta.geometry import deep_stack
    assert deep_stack._STACK_BYTES < 256 << 20


def test_outline_with_thousands_of_equal_teeth():
    # GEOS goes one call deeper for each tooth, which ended the program.
    from fyta.geometry.deep_stack import simplify
    n = 10_000
    comb = np.c_[np.arange(n * 2) * 1.0, np.tile([10.0, 20.0], n)]
    teeth = shapely.Polygon(np.r_[[[0.0, 0.0]], comb, [[n * 2 - 1.0, 0.0]]])
    assert simplify(teeth, 0.05).area == pytest.approx(teeth.area)
    assert simplify(np.array([teeth, None]), 0.05)[1] is None


def test_model_path_with_a_repeated_variable(tmp_path, monkeypatch):
    from fyta.bodies import resolve_model_path
    monkeypatch.setenv("KICAD9_3DMODEL_DIR", str(tmp_path))
    assert resolve_model_path("${KICAD9_3DMODEL_DIR}/" * 30 + "a.step", tmp_path) is None
    many = "/".join(f"${{KICAD{i}_3DMODEL_DIR}}" for i in range(30))
    assert resolve_model_path(many + "/a.step", tmp_path) is None


def test_control_characters_are_written_out():
    from fyta.cli import _shown
    assert _shown("U1\x1b[2J\x9b\ta\n") == "U1\\x1b[2J\\x9b\ta\n"


def test_workers_do_not_import_from_the_current_folder(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    (tmp_path / "fyta.py").write_text("raise SystemExit('planted')")
    (tmp_path / "multiprocessing.py").write_text("raise SystemExit('planted')")
    root = Path(__file__).parents[1]
    for safe in ({}, {"PYTHONSAFEPATH": "1"}):      # also when FYTA starts FYTA
        env = {k: v for k, v in os.environ.items() if k != "PYTHONSAFEPATH"} | safe
        out = subprocess.run([sys.executable, str(root / "FYTA.py"), "--help"],
                             cwd=tmp_path, env=env, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr

def test_report_figure_text_of_a_hostile_name():
    from fyta.report.figures import _text
    out = _text("U1$\\foo$" + "W\n" * 5000)
    assert len(out) < 70 and "\n" not in out and "\\$" in out


def test_models_past_the_triangle_limit_are_drawn_as_outlines(monkeypatch):
    from types import SimpleNamespace as NS

    from fyta import bodies
    comps = [NS(designator=f"U{i}", layer_name="TOP") for i in range(3)]
    board = NS(extract=NS(pcbdoc_path="a", pcb_components=comps, component_bodies=[]))
    tris = np.zeros((4, 3), dtype=int)

    def one(_board, rp, *_a):
        return bodies.BodyShape(rp.designator, shapely.box(0, 0, 1, 1), 0.0, 1.0, 1.0, 4.0, 1.0,
                                "x", mesh_xyz=np.zeros((3, 3)), mesh_tris=tris)

    monkeypatch.setattr(bodies, "_one_body", one)
    monkeypatch.setattr(bodies, "_prefetch_models", lambda *_a: None)
    monkeypatch.setattr(bodies, "MAX_PLACED_TRIANGLES", 8)
    got, notes = bodies.part_bodies(board, comps)
    assert [got[f"U{i}"].mesh_xyz is not None for i in range(3)] == [True, True, False]
    assert got["U2"].z_top_mm == 1.0 and "outlines" in notes[-1]


def test_workbook_that_unpacks_to_too_much(tmp_path, monkeypatch):
    import zipfile

    from fyta import limits
    path = tmp_path / "a.xlsx"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a", bytes(10_000))
    with zipfile.ZipFile(path) as zf:
        limits.check_zip(zf, 10_000, "a.xlsx")
        with pytest.raises(TooLargeError):
            limits.check_zip(zf, 9_999, "a.xlsx")


@pytest.mark.parametrize("text, value", [("10 mOhms", 0.01), ("1.5 mOhm", 0.0015), ("3V3", 3.3)])
def test_value_with_a_spelt_out_unit(text, value):
    from fyta.units import parse_si_value
    assert parse_si_value(text) == pytest.approx(value)


@pytest.mark.parametrize("line, plain", [
    (b"DocumentPath=sheet.SchDoc", True),
    (b"DocumentPath=..\\lib\\sheet.SchDoc", True),
    (b"OutputPath=\\\\srv\\out", True),
    (b"DocumentPath=\\\\srv\\x\\sheet.SchDoc", False),
    (b"documentpath = //srv/x/sheet.schdoc", False),
    (b"DocumentPath=\\??\\UNC\\srv\\x\\sheet.SchDoc", False),
])
def test_early_read_only_of_projects_without_network_sheets(tmp_path, monkeypatch, line, plain):
    import sys

    from fyta.importers.altium.extract import _cold_board_hint
    monkeypatch.delitem(sys.modules, "altium_monkey", raising=False)
    project = tmp_path / "a.PrjPcb"
    project.write_bytes(b"[Document1]\r\nDocumentPath=a.PcbDoc\r\n[Document2]\r\n" + line)
    hint = _cold_board_hint(project, None, False)
    assert hint == (tmp_path / "a.PcbDoc" if plain else None)
