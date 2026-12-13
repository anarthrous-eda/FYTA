"""The saved solve (fyta.solve_cache) on a copy of the KiCad internal test design: it reads
back the same, leaves the solve it saved alone, keys the setup and the
design apart, and notices a changed STEP file."""
from __future__ import annotations

import shutil

import numpy as np
import pytest

from fyta import solve_cache as sc
from fyta.analysis import run_analysis
from fyta.board import load_board
from fyta.copper import build_copper
from fyta.project_file import ProjectFile
from tests.conftest import KICAD_INTERNAL_TEST_DESIGN


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    d = tmp_path_factory.mktemp("kicad")
    for f in KICAD_INTERNAL_TEST_DESIGN.parent.iterdir():
        if f.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(f, d / f.name)
    board = load_board(d / KICAD_INTERNAL_TEST_DESIGN.name, use_cache=False)
    board.attach_copper(build_copper(board).shapes)
    project = ProjectFile(parts={"U1": {"power_w": 0.75}})
    a = run_analysis(board, board.copper_shapes, project)
    return board, project, a


def test_round_trip(solved, tmp_path):
    board, project, a = solved
    a.model.conduction_matrix()
    _ = a.model.mesh.tri_area
    key = sc.setup_key(board, project)
    assert sc.save(a, board, key, tmp_path)
    (f,) = tmp_path.iterdir()
    assert f.name == "solve_base.pkl.gz"
    # The caches were left out of the file, not taken from the solve shown.
    assert a.model._k is not None and a.model.mesh._cache
    r = sc.load(tmp_path, board)
    assert r is not None and r.setup == key and not r.changed_files()
    b = r.analysis
    assert b.model._k is None and not b.model.mesh._cache
    assert np.array_equal(b.result.t_nodes, a.result.t_nodes)
    assert [p.designator for p in b.part_rows] == [p.designator for p in a.part_rows]
    assert b.result.t_max_c == a.result.t_max_c
    # Rebuilt when asked for.
    assert b.model.conduction_matrix().shape == a.model.conduction_matrix().shape
    assert np.array_equal(b.model.mesh.tri_area, a.model.mesh.tri_area)


def test_setup_key(solved):
    board, project, _a = solved
    key = sc.setup_key(board, project)
    assert sc.setup_key(board, project) == key               # stable
    edited = ProjectFile(parts={"U1": {"power_w": 0.8}})
    assert sc.setup_key(board, edited) != key                # a power
    cond = ProjectFile(parts=project.parts, thermal_settings={"ambient_c": 40.0})
    assert sc.setup_key(board, cond) != key                  # the conditions
    viewer = ProjectFile(parts=project.parts, viewer_settings={"anything": 1},
                         dismissed_gaps=["x"])
    assert sc.setup_key(board, viewer) == key                # not the view


def test_design_change_discards(solved, tmp_path):
    board, project, a = solved
    assert sc.save(a, board, sc.setup_key(board, project), tmp_path)
    pcb = board.extract.pcbdoc_path
    original = pcb.read_bytes()
    try:
        pcb.write_bytes(original + b"\n")
        assert sc.load(tmp_path, board) is None
    finally:
        pcb.write_bytes(original)


def test_garbage_is_ignored(solved, tmp_path):
    board, _project, _a = solved
    sc.cache_path(tmp_path, board).write_bytes(b"not a solve")
    assert sc.load(tmp_path, board) is None


def test_variants_have_their_own_file(solved, tmp_path):
    board, _project, _a = solved

    class V:
        def __init__(self, name):
            self.variant = object()
            self.name = name

    class B:
        def __init__(self, name):
            self.variant = V(name)

    base = sc.cache_path(tmp_path, board)
    a, b = sc.cache_path(tmp_path, B("Lite / EU")), sc.cache_path(tmp_path, B("Lite / US"))
    assert len({base, a, b}) == 3
    assert a.name.startswith("solve_Lite_EU_")


def test_changed_files(tmp_path):
    step = tmp_path / "part.step"
    step.write_text("one")
    r = sc.Restored(None, "", 0.0, [sc._file_stamp(str(step))])
    assert r.changed_files() == []
    step.write_text("two, longer")
    assert r.changed_files() == [str(step.resolve())]
    step.unlink()
    assert r.changed_files() == [str(step.resolve())]
