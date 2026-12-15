"""Only a graph independent of the provisional copper may be prepared."""
from __future__ import annotations

from functools import partial

import numpy as np
import pytest
import shapely
import triangle

from fyta.thermal import mesh as M


@pytest.mark.parametrize("case", ["use", "not needed", "waiting ended", "retry", "reject"])
def test_wait_only_uses_the_original_coverage_graph(monkeypatch, case):
    outer = shapely.box(0, 0, 12.1, 6.7)
    body = shapely.box(0.54, 1.23, 8.76, 3.21)
    island = shapely.box(3, 3, 4, 4)
    mesher = partial(M.build_mesh, keep=[body, island], max_area_mm2=0.4, refine=body,
                     refine_area_mm2=0.07, points=[(2.57, 1.894)])
    layers = [shapely.box(1, 1, 6, 4), shapely.Polygon()]
    monkeypatch.setattr(M, "MAX_CONFORMING_VERTICES", 8)
    if case != "not needed":
        monkeypatch.setattr(M, "MAX_CONFORMING_TRIANGLES", 1)
    control = mesher(outer, layers, [1, 2])
    log = []
    make = M._graph
    tri = triangle.triangulate

    def graph(*args):
        log.append("edges")
        if len(log) == 2 and case == "retry":
            raise ValueError("could not prepare the alternative")
        return make(*args)

    def observe(graph, opts):
        assert "verified" in log
        log.append("triangle")
        return tri(graph, opts)

    def check():
        log.append("verified")
        if case == "reject":
            raise ValueError("wrong copper")

    monkeypatch.setattr(triangle, "triangulate", observe)
    monkeypatch.setattr(M, "_graph", graph)
    messages = []

    def build():
        return mesher(outer, layers, [1, 2], timing=messages.append,
                      verify_copper=check, waiting=lambda: case != "waiting ended",
                      on_triangles=lambda m: log.append("solver"))

    if case == "reject":
        with pytest.raises(ValueError, match="wrong copper"):
            build()
        assert log == ["edges", "edges", "verified"]
        return
    mesh = build()
    expected = ["edges"] * (1 if case == "waiting ended" else 2)
    expected.extend(["verified", "triangle"])
    if case in ("waiting ended", "retry"):
        expected.append("edges")
    if case != "not needed":
        expected.append("triangle")
    assert log == [*expected, "solver"]
    assert mesh.info == control.info
    for attr in ("xy", "tris", "points", "copper"):
        np.testing.assert_array_equal(getattr(mesh, attr), getattr(control, attr))
