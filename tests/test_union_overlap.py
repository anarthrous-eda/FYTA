"""The original fixed-precision copper decides which triangles survive."""
from __future__ import annotations

from threading import Event

import numpy as np
import pytest
import shapely

from fyta.thermal import build as B
from fyta.thermal import mesh as M


def test_large_layers_are_independent_and_small_or_cached_ones_skip(monkeypatch):
    monkeypatch.setattr(B.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(B, "_REUSE", {})
    monkeypatch.setattr(B, "_PREFETCH", {})
    rings = shapely.buffer(shapely.points(np.arange(280), 0.0), 0.3, quad_segs=16)
    parts = list(shapely.from_wkb(shapely.to_wkb(shapely.set_precision(rings, 0.001))))
    assert B._trial_layers({1: parts[:4]}, (1,)) is None
    before = shapely.to_wkb(parts)
    layers = B._trial_layers({1: parts, 2: []}, (1,))
    assert layers is not None and len(layers) == 2
    assert np.array_equal(before, shapely.to_wkb(parts))
    assert all(a is not b for a, b in zip(parts, layers[0], strict=True))
    assert B._trial_union(layers[1]).is_empty
    for other in (shapely.box(0, 0, 1.00001, 1), shapely.set_precision(parts[0], 0.01)):
        assert B._trial_layers({1: [other, *parts]}, (1,)) is None
    B._REUSE["copper"] = ((1,), [], [])
    assert B._trial_layers({1: parts}, (1,)) is None
    B._PREFETCH["copper"] = object()
    assert B._trial_layers({1: parts}, (2,)) is None
    B._PREFETCH.clear()
    monkeypatch.setattr(B.os, "cpu_count", lambda: 2)
    assert B._trial_layers({1: parts}, (2,)) is None


@pytest.mark.parametrize("change", [
    "same", "order", "shape", "precision", "srid", "trial_error", "stop",
])
def test_only_verified_triangles_pass_the_checkpoint(monkeypatch, change):
    original = shapely.box(0, 0, 3, 4)
    provisional = {
        "order": shapely.reverse(original),
        "shape": shapely.box(1, 0, 4, 4),
        "precision": shapely.set_precision(original, 0.01, mode="pointwise"),
        "srid": shapely.set_srid(original, 4326),
    }.get(change, shapely.from_wkb(original.wkb))
    ready = Event()
    seen, accepted = [], []

    def merge(*args):
        assert ready.wait(5)
        return [original]

    def mesh(layers, confirm=None):
        seen.append(layers[0])
        if confirm is not None:
            ready.set()
            if change == "trial_error":
                raise ValueError("cannot mesh")
            confirm(True)
        if change == "stop":
            raise RuntimeError("cancelled")
        accepted.append(layers[0])

    monkeypatch.setattr(B, "_trial_layers", lambda *args: [[]])
    monkeypatch.setattr(B, "_trial_union", lambda p: provisional)
    monkeypatch.setattr(B, "_merge_layers", merge)
    if change == "stop":
        with pytest.raises(RuntimeError, match="cancelled"):
            B._mesh_with_copper({}, (), [1], mesh)
        assert len(seen) == 1 and not accepted
        return
    B._mesh_with_copper({}, (), [1], mesh)
    assert len(accepted) == 1
    if change == "same":
        assert len(seen) == 1 and accepted[0] is provisional
    else:
        assert len(seen) == 2 and accepted[0] is original


@pytest.mark.parametrize("mode", [M.MODE_AUTO, M.MODE_CONFORMING, M.MODE_COVERAGE])
def test_unconfirmed_mesh_never_reaches_the_solver(monkeypatch, mode):
    import triangle

    outline = shapely.box(0, 0, 5, 5)
    monkeypatch.setattr(M, "MAX_CONFORMING_TRIANGLES", 1)
    monkeypatch.setattr(triangle, "triangulate", lambda *a: pytest.fail("started Triangle"))

    def reject():
        raise ValueError("wrong geometry")

    with pytest.raises(ValueError, match="wrong geometry"):
        M.build_mesh(outline, [outline], [1], max_area_mm2=0.2, mode=mode,
                     verify_copper=reject, on_triangles=lambda m: pytest.fail("started FEM"))


def test_retry_by_coverage_verifies_the_union_just_once(monkeypatch):
    outline = shapely.box(0, 0, 5, 5)
    monkeypatch.setattr(M, "MAX_CONFORMING_TRIANGLES", 1)
    checks = []
    mesh = M.build_mesh(outline, [outline], [1], max_area_mm2=0.2, mode=M.MODE_AUTO,
                        verify_copper=lambda: checks.append(True))
    assert mesh.info["mode"] == M.MODE_COVERAGE
    assert checks == [True]


@pytest.mark.parametrize("cause", ["copy", "thread"])
def test_optional_work_cannot_prevent_the_regular_union(monkeypatch, cause):
    from concurrent.futures import ThreadPoolExecutor

    def copies(*args):
        if cause == "copy":
            raise ValueError("not available")
        return [[]]

    def unavailable(*args, **kwargs):
        raise RuntimeError("no thread")

    monkeypatch.setattr(B, "_trial_layers", copies)
    monkeypatch.setattr(B, "_REUSE", {})
    monkeypatch.setattr(ThreadPoolExecutor, "submit", unavailable)
    layer = shapely.box(1, 1, 2, 2)
    got = B._mesh_with_copper({1: [layer]}, (1,), [1], lambda layers: layers[0])
    assert shapely.equals(got, layer)


@pytest.mark.parametrize("wrong_order", [False, True])
def test_stop_at_first_progress_discards_any_trial(monkeypatch, wrong_order):
    from fyta.analysis import Cancelled
    from fyta.board import load_board
    from fyta.settings import ThermalSettings
    from tests.conftest import KICAD_INTERNAL_TEST_DESIGN

    board = load_board(KICAD_INTERNAL_TEST_DESIGN, use_cache=False)
    layer = B.board_outline(board).envelope
    trial = (shapely.reverse(layer) if wrong_order else layer).wkb
    original = layer.wkb
    entered = Event()
    attempts, callbacks = [], []

    def merge(by, key, layer_ids):
        assert entered.wait(5)
        return [shapely.from_wkb(original) for _ in layer_ids]

    def mesh(*args, **kw):
        attempts.append(kw["verify_copper"] is not None)
        entered.set()
        return M.build_mesh(*args, **kw)

    def cancel(msg):
        if msg.startswith("mesh: copper cleaned"):
            callbacks.append(msg)
            raise Cancelled()

    monkeypatch.setattr(B, "_REUSE", {})
    monkeypatch.setattr(B, "_trial_layers", lambda by, key: [trial] * len(by))
    monkeypatch.setattr(B, "_trial_union", shapely.from_wkb)
    monkeypatch.setattr(B, "_merge_layers", merge)
    monkeypatch.setattr(B, "build_mesh", mesh)
    with pytest.raises(Cancelled):
        B.build_model(board, {}, [], ThermalSettings(), detail=cancel)
    assert attempts == ([True, False] if wrong_order else [True])
    assert len(callbacks) == 1
    assert "mesh" not in B._REUSE
