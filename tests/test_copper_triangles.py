"""Board copper triangles (fyta.copper.build_copper): worker processes and this
process give the same buffers, the triangles cover each net's copper, and the
outlines are the shapes' own rings."""
import concurrent.futures

import numpy as np
import pytest
import shapely

from fyta import copper as C


def _area(v: np.ndarray) -> float:
    t = v.reshape(-1, 3, 2).astype(np.float64)
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    return float(np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                        - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])).sum() / 2)


def _same(a: C.BoardCopper, b: C.BoardCopper) -> None:
    assert a.layers.keys() == b.layers.keys()
    for lid, la in a.layers.items():
        lb = b.layers[lid]
        assert la.nets == lb.nets
        for name in ("vertices", "firsts", "counts", "edges", "edge_firsts", "edge_counts"):
            x, y = getattr(la, name), getattr(lb, name)
            assert x.dtype == y.dtype and np.array_equal(x, y), (lid, name)


@pytest.mark.parametrize("design", ["internal_test_design", "kicad_internal_test_design"])
def test_triangles_cover_each_net_and_outlines_are_its_rings(design, request, monkeypatch):
    monkeypatch.setenv("FYTA_COPPER_WORKERS", "0")
    copper = C.build_copper(request.getfixturevalue(design))
    nets = 0
    for lid, layer in copper.layers.items():
        assert layer.vertices.dtype == np.float32 and len(layer.vertices) % 3 == 0
        for i, net in enumerate(layer.nets):
            shape = copper.shapes[(lid, net)]
            tris = layer.vertices[layer.firsts[i]:layer.firsts[i] + layer.counts[i]]
            # float32 rings and copper_tris's 0.1 µm simplification.
            assert _area(tris) == pytest.approx(shape.area, rel=1e-4)
            edges = layer.edges[layer.edge_firsts[i]:layer.edge_firsts[i] + layer.edge_counts[i]]
            assert np.array_equal(edges, C.outline_segments(shape).astype(np.float32))
            nets += 1
    assert nets > 0


def test_worker_processes_give_the_same_buffers(internal_test_design, monkeypatch):
    # Small chunks, so the worker processes get several each.
    monkeypatch.setattr(C, "CHUNK_POLYGONS", 4)
    monkeypatch.setenv("FYTA_COPPER_WORKERS", "0")
    here = C.build_copper(internal_test_design)
    monkeypatch.setenv("FYTA_COPPER_WORKERS", "2")
    _same(here, C.build_copper(internal_test_design))


def test_no_worker_processes_falls_back_to_this_process(internal_test_design, monkeypatch):
    monkeypatch.setattr(C, "CHUNK_POLYGONS", 4)
    monkeypatch.setenv("FYTA_COPPER_WORKERS", "0")
    here = C.build_copper(internal_test_design)

    def unavailable(*args, **kwargs):
        raise OSError("no processes")

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", unavailable)
    monkeypatch.setenv("FYTA_COPPER_WORKERS", "2")
    _same(here, C.build_copper(internal_test_design))


def test_rings_of_invalid_and_mixed_shapes():
    bowtie = shapely.Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])      # self-crossing
    holed = shapely.box(0, 0, 10, 10).difference(shapely.box(2, 2, 4, 4))
    mixed = shapely.GeometryCollection([
        shapely.box(20, 0, 21, 1), shapely.Point(5, 5),
        shapely.MultiPolygon([shapely.box(30, 0, 31, 1), shapely.box(32, 0, 33, 1)])])
    polys, owner = C._polygon_rings([bowtie, holed, mixed])
    assert list(owner) == [0, 0, 1, 2, 2, 2]
    for exterior, holes in polys:
        for ring in (exterior, *holes):
            assert ring.dtype == np.float32 and np.array_equal(ring[0], ring[-1])
    assert [len(h) for _, h in polys] == [0, 0, 1, 0, 0, 0]
    tris = C._triangulate(polys, workers=0)
    assert len(tris) == len(polys)
    assert sum(_area(t) for t in tris) == pytest.approx(
        shapely.make_valid(bowtie).area + holed.area + 3.0, rel=1e-6)


def test_outline_edges_match_outline_segments():
    shapes = [shapely.box(0, 0, 10, 10).difference(shapely.box(2, 2, 4, 4)),
              shapely.Polygon(),
              shapely.MultiPolygon([shapely.box(30, 0, 31, 1), shapely.box(32, 0, 33, 1)])]
    edges, counts = C._outline_edges(shapes)
    ends = np.cumsum(counts)
    for shape, a, b in zip(shapes, ends - counts, ends, strict=True):
        assert np.array_equal(edges[a:b], C.outline_segments(shape))


def test_worker_count(monkeypatch):
    monkeypatch.setenv("FYTA_COPPER_WORKERS", "3")
    assert C._copper_workers(10) == 3
    monkeypatch.setenv("FYTA_COPPER_WORKERS", "many")
    assert C._copper_workers(10**6) == 0
    monkeypatch.delenv("FYTA_COPPER_WORKERS")
    # pytest is not FYTA itself: a library caller keeps the work in-process.
    assert C._copper_workers(10**6) == 0
    assert C._copper_workers(C.PROCESS_MIN_POLYGONS - 1) == 0
