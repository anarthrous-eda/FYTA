"""The mesh references used only for reporting can follow preparation."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from tests.jedec_board import jedec_board

from fyta.copper import build_copper
from fyta.parts import resolve_parts
from fyta.settings import ThermalSettings
from fyta.thermal import build as B


def _case(monkeypatch):
    monkeypatch.setattr(B, "_REUSE", {})
    monkeypatch.setattr(B, "REUSE_MESH", True)
    board = jedec_board("TO-263 (D2PAK)")
    parts = resolve_parts(board, {"U1": {"power_w": 3.0, "package": "TO-263 (D2PAK)"}})
    settings = ThermalSettings(mesh_max_area_mm2=4.0, mesh_mode="coverage")
    return board, build_copper(board).shapes, parts, settings


def test_reference_follows_preparation_and_keeps_the_pad_weights(monkeypatch):
    args = _case(monkeypatch)
    started = []

    def prepare(model):
        part, = model.parts
        assert part.two_resistor and len(part.nodes)
        assert not len(part.footprint_nodes) and not len(part.ref_nodes)
        started.append(part)

    monkeypatch.setattr(B.ThermalModel, "prepare", prepare)
    model, _ = B.build_model(*args, solve_next=True)
    part, = started
    assert model.parts[0] is part and len(part.footprint_nodes) and len(part.ref_nodes)
    again, _ = B.build_model(*args)
    other, = again.parts
    assert again.mesh is model.mesh and part.ref_on == other.ref_on
    for name in ("footprint_nodes", "ref_nodes", "ref_weights"):
        assert np.array_equal(getattr(part, name), getattr(other, name))


@pytest.mark.parametrize("reuse", [False, True])
def test_cancel_during_the_reference_releases_only_this_ordering(monkeypatch, reuse):
    args = _case(monkeypatch)
    saved = B.build_model(*args)[0].mesh if reuse else None
    started, dropped = [], []

    def prepare(model):
        started.append(model.mesh)
        model.mesh._cache["ahead"] = SimpleNamespace(
            model=model, drop=lambda: dropped.append(model.mesh))

    class Stop(Exception):
        pass

    def stop():
        if started:
            raise Stop

    monkeypatch.setattr(B.ThermalModel, "prepare", prepare)
    with pytest.raises(Stop):
        B.build_model(*args, check=stop, solve_next=True)
    mesh, = started
    assert dropped == [mesh] and "ahead" not in mesh._cache and mesh._pending is None
    if reuse:
        assert B._REUSE["mesh"][1] is saved is mesh
    else:
        assert "mesh" not in B._REUSE
