"""Part footprints and board reference points in repeated solves."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import shapely

from fyta.thermal import build as B
from fyta.thermal import mesh as M


def test_reused_footprint_checks_body_and_pads(monkeypatch):
    outline = shapely.box(-10, -10, 10, 10)
    mesh = M.build_mesh(outline, [outline], [1], max_area_mm2=0.2)
    body = shapely.box(-3, -3, 3, 3)
    pads = shapely.box(-1, -4, 1, 4)
    expected = np.flatnonzero(shapely.contains_xy(body.union(pads).buffer(1e-3), *mesh.xy.T))
    first = mesh.footprint_nodes(body, pads)
    np.testing.assert_array_equal(first, expected)
    first[:] = -1
    assert not mesh.sparse_weights(budget=128)
    restored = copy.copy(mesh)
    restored._cache = mesh.sparse_weights()
    assert restored._cache["share_kept"] == len(expected)
    with monkeypatch.context() as patch:
        patch.setattr(shapely, "contains_xy", lambda *args: pytest.fail("checked twice"))
        again = restored.footprint_nodes(shapely.from_wkb(body.wkb), pads)
        np.testing.assert_array_equal(again, expected)
        again[:] = -1
        np.testing.assert_array_equal(restored.footprint_nodes(body, pads), expected)
    assert len(restored.footprint_nodes(body, shapely.Polygon())) < len(expected)
    assert len(restored.footprint_nodes(body.buffer(1), pads)) > len(expected)
    monkeypatch.setattr(M, "_SHARE_KEPT_MAX", 1)
    restored._cache = {}
    np.testing.assert_array_equal(restored.footprint_nodes(body, pads), expected)
    assert not restored.sparse_weights()


def test_board_reference_ties_and_exposed_pad(monkeypatch):
    body = shapely.box(-4, -1, 4, 1)
    left = shapely.box(-1.5, 1, -0.5, 2)
    right = shapely.box(0.5, 1, 1.5, 2)
    half = shapely.box(-1.5, 1, -1, 2)
    seen = []

    def record(mesh, region):
        seen.append(region)
        return np.array([1]), np.ones(1)

    monkeypatch.setattr(B, "area_weights", record)
    for first, second, skip, choice in (
        (left, right, None, left), (right, left, None, right),
        (left, right, left, right), (left, right, half, left),
    ):
        group = shapely.GeometryCollection([shapely.Point(0, 1.5), first, second])
        got = B.board_reference(None, body, group, skip)
        assert got is not None and got[-1] == B.BOARD_REF_PAD
        assert seen[-1].equals(choice)
    got = B.board_reference(None, body)
    assert got is not None and got[-1] == B.BOARD_REF_BOARD
    assert len(shapely.get_parts(seen[-1])) == 2
