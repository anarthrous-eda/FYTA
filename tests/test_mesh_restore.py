"""Reusing the mesh from a saved solve must check the full set of inputs."""
from __future__ import annotations

import numpy as np
import pytest
import shapely
from shapely.affinity import translate

from fyta import solve_cache
from fyta.analysis import run_analysis
from fyta.board import load_board
from fyta.copper import build_copper
from fyta.parts import resolve_parts
from fyta.project_file import ProjectFile
from fyta.settings import ThermalSettings
from fyta.thermal import build as B
from fyta.thermal import fem as F
from fyta.thermal import mesh as M
from tests.conftest import KICAD_INTERNAL_TEST_DESIGN


def test_restored_mesh_reused_with_a_new_power_and_ambient(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "KEEP_FACTOR", False)
    F.release_kept()
    board = load_board(KICAD_INTERNAL_TEST_DESIGN, use_cache=False)
    shapes = build_copper(board).shapes
    base = ProjectFile(parts={"U1": {"power_w": 0.5}})
    analysis = run_analysis(board, shapes, base)
    assert solve_cache.save(analysis, board, solve_cache.setup_key(board, base), tmp_path)
    monkeypatch.setattr(B, "_REUSE", {})
    loaded = solve_cache.load(tmp_path, board)
    assert loaded is not None
    saved = loaded.analysis.model.mesh
    assert not saved._cache
    changed = ProjectFile(parts={"U1": {"power_w": 0.8}}, thermal_settings={"ambient_c": 35})
    again = build_copper(board).shapes
    # The desktop app starts workers on a large board. When the saved
    # copper still matches it can wait for the mesh key to be checked.
    with monkeypatch.context() as patch:
        patch.setattr(B, "PREFETCH_MIN_VERTICES", 0)
        patch.setattr(M, "_share_workers", lambda n: 2)
        patch.setattr(M, "start_pool", lambda n: pytest.fail("prefetched unchanged copper"))
        B.prefetch_copper(board, again, ThermalSettings())
    warm = run_analysis(board, again, changed)
    assert warm.model.mesh is saved
    assert warm.result.t_max_c != analysis.result.t_max_c
    monkeypatch.setattr(B, "REUSE_MESH", False)
    cold = run_analysis(board, again, changed)
    assert cold.model.mesh is not saved
    np.testing.assert_array_equal(warm.result.t_nodes, cold.result.t_nodes)
    assert not saved.sparse_weights(budget=1)
    assert saved.sparse_weights()


def test_changed_copper_or_mesh_settings_reject_a_restored_mesh(monkeypatch):
    monkeypatch.setattr(B, "_REUSE", {})
    board = load_board(KICAD_INTERNAL_TEST_DESIGN, use_cache=False)
    shapes = build_copper(board).shapes
    parts = resolve_parts(board, {"U1": {"power_w": 0.5}})
    settings = ThermalSettings(mesh_max_area_mm2=4.0)
    m, _ = B.build_model(board, shapes, parts, settings)
    original = m.mesh
    key = next(k for k, shape in shapes.items() if not shape.is_empty)
    centre = B.board_outline(board).representative_point()
    for new_shapes, options, edits in (
        ({**shapes, key: shapely.Polygon()}, settings, None),
        ({**shapes, key: translate(shapes[key], xoff=0.2)}, settings, None),
        (shapes, settings, B.ModelEdits(filled_layer_ids={key[0]})),
        (shapes, settings, B.ModelEdits(vias=[(centre.x, centre.y, 0.4)])),
        (shapes, ThermalSettings(mesh_max_area_mm2=2.0), None),
        (shapes, ThermalSettings(mesh_max_area_mm2=4.0, mesh_quality="draft"), None),
    ):
        monkeypatch.setattr(B, "_REUSE", {})
        B.remember_mesh(original)
        new, _ = B.build_model(board, new_shapes, parts, options, edits=edits)
        assert new.mesh is not original


def test_copper_key_includes_precision_layer_assignment_and_shape_order(monkeypatch):
    monkeypatch.setattr(B, "_REUSE", {})

    def token(items):
        return B._copper_token(*B._copper_by_layer(dict(items), [1, 2]))

    a, b = shapely.box(0, 0, 2, 1), shapely.box(3, 0, 4, 1)
    a_grid = shapely.set_precision(a, 0.01, mode="pointwise")
    assert shapely.to_wkb(a) == shapely.to_wkb(a_grid)
    assert M.geometry_key(a) != M.geometry_key(a_grid)
    ref = token([((1, "a"), a), ((1, "b"), b)])
    assert ref == token([((1, "a"), shapely.from_wkb(a.wkb)), ((1, "b"), b)])
    assert ref != token([((1, "a"), a_grid), ((1, "b"), b)])
    assert ref != token([((1, "a"), a), ((2, "b"), b)])
    assert ref != token([((1, "b"), b), ((1, "a"), a)])


def test_sparse_save_budgets_whole_entries_and_excludes_dense_data():
    board = shapely.box(0, 0, 2, 1)
    mesh = M.build_mesh(board, [board], [1], max_area_mm2=0.1)
    mesh.tri_share(board)
    B.disc_weights(mesh, [(1, 0.5, 0.2), (3, 3, 0.0)])
    mesh._cache["conduction"] = np.zeros(200)
    all_weights = mesh.sparse_weights()
    assert "conduction" not in all_weights
    assert all_weights["share_kept"] == mesh.n_tris
    discs = next(key for key in all_weights if isinstance(key, tuple) and key[0] == "discs")
    share = next(key for key in all_weights if isinstance(key, tuple) and key[0] == "share")
    budget = 256 + sum(arr.nbytes for arr in all_weights[share])
    kept = mesh.sparse_weights(budget)
    assert share in kept and discs not in kept
    assert share not in mesh.sparse_weights(budget - 1)
