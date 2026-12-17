"""STEP part-body models (fyta.geometry.step_model) on synthetic STEP files
written by tests/data/step/generate.py: units, axes, assembly transforms,
surface metrics, winding repair, placement and the cache."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from fyta.geometry import step_model as sm

DATA = Path(__file__).resolve().parent / "data" / "step"
BOX = DATA / "box_10x6x2.step"  # x 5..15, y 3..9, z 1..3 mm
STEPPED = DATA / "stepped_block.step"  # 10 x 6 L-shape minus a 4 x 3 notch, z 0..2
ASSEMBLY = DATA / "assembly_two_boxes.step"  # two placed 4 x 2 x 1 boxes
INCH = DATA / "box_inch.step"  # 1 x 0.5 x 0.25 inch
CYLINDER = DATA / "cylinder_r2_h1.step"  # r 2 mm, z 0..1
COLOURED = DATA / "box_coloured.step"  # BOX's box, red, its top face blue

TOL = 1e-6


def _close(a, b, tol=TOL):
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=tol, rtol=0)


@pytest.fixture(scope="module")
def box() -> sm.Mesh:
    return sm.read_step(BOX)


# --------------------------------------------------------------------------
# Reading: units, axes, transforms
# --------------------------------------------------------------------------


def test_box_bounds_are_mm_in_step_axes(box):
    lo, hi = box.bounds
    # Z stays up: cascadio does not rotate to glTF's Y-up.
    assert _close(lo, [5, 3, 1]) and _close(hi, [15, 9, 3])
    assert box.vertices.dtype == np.float64 and box.vertices.shape[1] == 3
    assert box.triangles.dtype == np.int64 and box.triangles.shape == (12, 3)


def test_inch_file_is_converted_to_mm():
    lo, hi = sm.read_step(INCH).bounds
    assert _close(lo, [0, 0, 0]) and _close(hi, [25.4, 12.7, 6.35])


def test_assembly_node_transforms_and_merge():
    mesh = sm.read_step(ASSEMBLY)
    assert len(mesh.triangles) == 24  # both instances merged
    m = sm.body_metrics(mesh)
    assert m.outline.geom_type == "MultiPolygon"
    parts = sorted(m.outline.geoms, key=lambda g: g.bounds[0])
    # Instance B: the 4 x 2 box turned +90 deg about Z, then moved to (0, 10).
    assert _close(parts[0].bounds, [-2, 10, 0, 14])
    # Instance A: moved to (20, 0).
    assert _close(parts[1].bounds, [20, 0, 24, 2])
    assert m.top_area_mm2 == pytest.approx(16.0, abs=1e-6)
    assert m.side_area_mm2 == pytest.approx(24.0, abs=1e-6)
    assert m.fallback_area_fraction == 0.0


def test_model_colours_per_triangle(box):
    """The STEP's colours come back per triangle in sRGB: the solid's colour,
    and a face's own over it. A model without colours has none."""
    assert box.colors is None
    mesh = sm.read_step(COLOURED)
    assert mesh.colors is not None and mesh.colors.shape == (len(mesh.triangles), 3)
    assert mesh.colors.dtype == np.float32 and not mesh.colors.flags.writeable
    z = mesh.vertices[mesh.triangles][:, :, 2]
    top = np.all(np.abs(z - 3.0) < 1e-9, axis=1)
    assert top.sum() == 2
    # The GLB holds float32 linear light: back to sRGB within a hair.
    assert np.allclose(mesh.colors[top], [0.1, 0.2, 0.9], atol=2e-3)
    assert np.allclose(mesh.colors[~top], [0.8, 0.1, 0.1], atol=2e-3)
    # Placement keeps the triangles' order, so their colours.
    moved = sm.transform(mesh, sm.placement_matrix(scale=(-1, 1, 1)))
    assert moved.colors is mesh.colors
    # And the disk cache keeps them.
    sm.cache_clear()
    again = sm.read_step(COLOURED)
    assert again.colors is not None and np.array_equal(again.colors, mesh.colors)


def test_linear_to_srgb_round_trips_the_converter():
    assert sm._linear_to_srgb(np.array([0.0, 0.6038273572921753, 1.0])) == \
        pytest.approx([0.0, 0.8, 1.0], abs=1e-6)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def test_box_metrics(box):
    m = sm.body_metrics(box)
    assert m.z_min_mm == pytest.approx(1.0) and m.z_max_mm == pytest.approx(3.0)
    assert m.height_mm == pytest.approx(2.0)
    assert m.top_area_mm2 == pytest.approx(60.0, abs=1e-6)
    assert m.bottom_area_mm2 == pytest.approx(60.0, abs=1e-6)
    assert m.side_area_mm2 == pytest.approx(2 * (10 + 6) * 2, abs=1e-6)  # 64
    assert m.total_area_mm2 == pytest.approx(184.0, abs=1e-6)
    assert m.outline.geom_type == "Polygon" and m.outline.is_valid
    assert m.outline.area == pytest.approx(60.0, abs=1e-6)
    assert _close(m.outline.bounds, [5, 3, 15, 9])
    assert m.fallback_area_fraction == 0.0


def test_stepped_block_metrics():
    m = sm.body_metrics(sm.read_step(STEPPED))
    assert m.outline.area == pytest.approx(48.0, abs=1e-6)  # 60 - 4 x 3 notch
    assert m.top_area_mm2 == pytest.approx(48.0, abs=1e-6)
    assert m.bottom_area_mm2 == pytest.approx(48.0, abs=1e-6)
    # Perimeter is unchanged by the notch (32 mm), height 2 mm.
    assert m.side_area_mm2 == pytest.approx(64.0, abs=1e-6)


def test_cylinder_areas_within_tessellation_tolerance():
    """Curved faces: the facets lie inside the true surface by at most the
    linear deflection, and get closer as it shrinks. Tolerances are mm even
    though the converter works in metres."""
    exact_cap = math.pi * 2.0**2
    exact_side = 2 * math.pi * 2.0 * 1.0
    errors = []
    for deflection in (0.05, 0.005):
        mesh = sm.read_step(CYLINDER, linear_deflection_mm=deflection,
                            angular_deflection_rad=0.5)
        m = sm.body_metrics(mesh)
        # A polygon inscribed in the circle with sagitta <= deflection loses
        # at most perimeter * deflection of area.
        bound = 2 * math.pi * 2.0 * deflection
        assert exact_cap - bound <= m.top_area_mm2 <= exact_cap
        assert m.top_area_mm2 == pytest.approx(m.bottom_area_mm2, abs=1e-9)
        assert exact_side - bound <= m.side_area_mm2 <= exact_side
        assert m.outline.area == pytest.approx(m.top_area_mm2, rel=2e-3)
        errors.append(exact_cap - m.top_area_mm2)
    assert errors[1] < errors[0] / 5


def test_reversed_winding_is_repaired(box):
    flipped = sm.Mesh(box.vertices, box.triangles[:, ::-1].copy())
    m = sm.body_metrics(flipped)
    # A closed but inside-out solid is flipped whole.
    assert m.top_area_mm2 == pytest.approx(60.0, abs=1e-6)
    assert m.bottom_area_mm2 == pytest.approx(60.0, abs=1e-6)
    assert m.fallback_area_fraction == 0.0


def test_degenerate_triangles_do_not_break_a_clean_solid(box):
    # A zero-area sliver along one of the box's edges (as meshers leave at
    # poles and seams) must not mark the solid as badly wound.
    i, j = box.triangles[0, 0], box.triangles[0, 1]
    tri = np.vstack([box.triangles, [[i, j, j]]])
    m = sm.body_metrics(sm.Mesh(box.vertices, tri))
    assert m.fallback_area_fraction == 0.0
    assert m.top_area_mm2 == pytest.approx(60.0, abs=1e-6)


def test_mixed_winding_falls_back_to_centroid_rule(box):
    tri = box.triangles.copy()
    tri[::2] = tri[::2, ::-1]  # every other triangle reversed
    m = sm.body_metrics(sm.Mesh(box.vertices, tri))
    assert m.top_area_mm2 == pytest.approx(60.0, abs=1e-6)
    assert m.bottom_area_mm2 == pytest.approx(60.0, abs=1e-6)
    assert m.side_area_mm2 == pytest.approx(64.0, abs=1e-6)
    assert m.outline.area == pytest.approx(60.0, abs=1e-6)
    assert m.fallback_area_fraction == pytest.approx(1.0)


def test_open_mesh_uses_centroid_rule(box):
    # Drop the two bottom triangles (z = 1): an open box, a lid and walls.
    centre_z = box.vertices[box.triangles].mean(axis=1)[:, 2]
    open_box = sm.Mesh(box.vertices, box.triangles[centre_z > 1.0 + 1e-9])
    m = sm.body_metrics(open_box)
    assert m.top_area_mm2 == pytest.approx(60.0, abs=1e-6)
    assert m.bottom_area_mm2 == pytest.approx(0.0, abs=1e-9)
    assert m.outline.area == pytest.approx(60.0, abs=1e-6)
    assert m.fallback_area_fraction == pytest.approx(1.0)


def test_metrics_speed_20k_triangles():
    cyl = sm.read_step(CYLINDER, linear_deflection_mm=0.001, angular_deflection_rad=0.1)
    copies = math.ceil(20_000 / len(cyl.triangles))
    verts = [cyl.vertices + [3.0 * i, (i % 3) * 1.0, 0.0] for i in range(copies)]
    tris = [cyl.triangles + i * len(cyl.vertices) for i in range(copies)]
    mesh = sm.Mesh(np.concatenate(verts), np.concatenate(tris))
    assert len(mesh.triangles) >= 20_000
    sm.body_metrics(mesh)  # warm imports
    t0 = time.perf_counter()
    m = sm.body_metrics(mesh)
    assert time.perf_counter() - t0 < 1.0
    assert m.outline.is_valid and m.outline.geom_type == "Polygon"  # overlapping discs
    assert m.top_area_mm2 == pytest.approx(copies * sm.body_metrics(cyl).top_area_mm2)


# --------------------------------------------------------------------------
# Placement
# --------------------------------------------------------------------------


def test_placement_rotate_z_swaps_extents(box):
    moved = sm.transform(box, sm.placement_matrix(rotate_deg=(0, 0, 90)))
    lo, hi = moved.bounds
    # (x, y) -> (-y, x): x 5..15, y 3..9 becomes x -9..-3, y 5..15.
    assert _close(lo, [-9, 5, 1]) and _close(hi, [-3, 15, 3])
    m = sm.body_metrics(moved)
    assert m.top_area_mm2 == pytest.approx(60.0, abs=1e-6)


def test_placement_translation_scale_and_order(box):
    m = sm.placement_matrix(translate=(1, 2, 3), scale=(2, 1, 1))
    lo, hi = sm.transform(box, m).bounds
    assert _close(lo, [11, 5, 4]) and _close(hi, [31, 11, 6])
    # Fixed-axis order: "xyz" is Rz @ Ry @ Rx; "zyx" is Rx @ Ry @ Rz.
    rx = sm.placement_matrix(rotate_deg=(90, 0, 0))
    rz = sm.placement_matrix(rotate_deg=(0, 0, 90))
    both = (90, 0, 90)
    assert _close(sm.placement_matrix(rotate_deg=both, order="xyz"), rz @ rx)
    assert _close(sm.placement_matrix(rotate_deg=both, order="zyx"), rx @ rz)
    # +90 about X takes +Y to +Z (right-handed).
    assert _close((rx @ [0, 1, 0, 1])[:3], [0, 0, 1])
    with pytest.raises(ValueError):
        sm.placement_matrix(order="xxz")


def test_mirror_keeps_outward_winding(box):
    flip = sm.placement_matrix(rotate_deg=(180, 0, 0), scale=(-1, 1, 1))  # bottom-side style
    moved = sm.transform(box, flip)
    m = sm.body_metrics(moved)
    lo, hi = moved.bounds
    assert _close(lo, [-15, -9, -3]) and _close(hi, [-5, -3, -1])
    assert m.top_area_mm2 == pytest.approx(60.0, abs=1e-6)
    # Mirroring flips the winding with it: still a cleanly wound solid.
    assert m.fallback_area_fraction == 0.0
    mirror_only = sm.transform(box, sm.placement_matrix(scale=(1, 1, -1)))
    assert sm.body_metrics(mirror_only).fallback_area_fraction == 0.0


# --------------------------------------------------------------------------
# Input handling and cache
# --------------------------------------------------------------------------


def test_bytes_equal_path_and_cache_hits():
    sm.cache_clear()
    a = sm.read_step(BOX)
    b = sm.read_step(BOX.read_bytes())
    assert b is a  # same bytes, same tolerances: one conversion
    info = sm.cache_info()
    assert info["misses"] == 1 and info["hits"] == 1
    c = sm.read_step(BOX, linear_deflection_mm=0.1)
    assert c is not a and sm.cache_info()["misses"] == 2
    assert np.array_equal(c.vertices, a.vertices)  # planar faces: tolerance-independent
    assert not a.vertices.flags.writeable and not a.triangles.flags.writeable


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"   \n",
        b"this is not a STEP file",
        b"\x00\x01\x02garbage" * 10,
        b"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n",
    ],
)
def test_garbage_raises(data):
    with pytest.raises(sm.StepReadError):
        sm.read_step(data)


def test_missing_file_raises(tmp_path):
    with pytest.raises(sm.StepReadError):
        sm.read_step(tmp_path / "nope.step")


def test_generated_files_are_current(tmp_path, monkeypatch):
    """The committed STEP files are exactly what generate.py writes."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("step_generate", DATA / "generate.py")
    assert spec and spec.loader
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    monkeypatch.setattr(gen, "HERE", tmp_path)
    gen.main()
    for f in tmp_path.glob("*.step"):
        assert f.read_bytes() == (DATA / f.name).read_bytes(), f.name


# --------------------------------------------------------------------------
# Conversion on worker processes
# --------------------------------------------------------------------------


def test_worker_conversion_matches_conversion_here(monkeypatch, tmp_path):
    """A conversion handed to the worker process gives what one in this
    process gives, colours included."""
    monkeypatch.setattr("fyta.board.CACHE_ROOT", tmp_path / "cache")
    sm.cache_clear()
    there = sm.read_step(COLOURED)
    assert sm._converter is not None
    sm.cache_clear()
    monkeypatch.setattr("fyta.board.CACHE_ROOT", tmp_path / "cache2")
    monkeypatch.setattr(sm, "_converter_pool", lambda: None)
    here = sm.read_step(COLOURED)
    assert np.array_equal(there.vertices, here.vertices)
    assert np.array_equal(there.triangles, here.triangles)
    assert there.colors is not None and here.colors is not None
    assert np.array_equal(there.colors, here.colors)
    assert not there.vertices.flags.writeable


def test_a_model_that_kills_the_worker_is_unreadable(monkeypatch, tmp_path):
    """The worker dying on a model is tried once more on a new worker (the
    model may not have been the one at fault), then reported as unreadable;
    the application goes on."""
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool
    monkeypatch.setattr("fyta.board.CACHE_ROOT", tmp_path / "cache")
    started: list[object] = []

    class Dying:
        def submit(self, *_a):
            f: Future = Future()
            f.set_exception(BrokenProcessPool("worker died"))
            return f

        def shutdown(self, **_k):
            pass

    def pool():
        started.append(Dying())
        return started[-1]

    monkeypatch.setattr(sm, "_converter_pool", pool)
    sm.cache_clear()
    with pytest.raises(sm.StepReadError, match="converter stopped"):
        sm.read_step(BOX)
    assert len(started) == 2


def test_prefetch_converts_what_is_not_cached(monkeypatch, tmp_path):
    """prefetch converts each uncached model once (repeats and the same
    bytes by path or by value counted once), skips what cannot be read, and
    leaves read_step nothing to convert."""
    monkeypatch.setattr("fyta.board.CACHE_ROOT", tmp_path / "cache")
    sm.cache_clear()
    cyl = CYLINDER.read_bytes()
    missing = tmp_path / "missing.step"
    assert sm.prefetch([BOX, BOX, BOX.read_bytes(), cyl, cyl, b"not a STEP file",
                        missing], workers=2) == 2
    assert len(list((tmp_path / "cache" / "step-meshes").glob("*.npz"))) == 2
    with pytest.raises(sm.StepReadError):                 # still reported by read_step
        sm.read_step(b"not a STEP file")

    def no_convert(*_a, **_k):
        raise AssertionError("converted again")
    monkeypatch.setattr(sm, "_convert", no_convert)
    box = sm.read_step(BOX)
    assert _close(box.bounds[0], [5, 3, 1]) and _close(box.bounds[1], [15, 9, 3])
    sm.read_step(cyl)
    assert sm.prefetch([BOX, CYLINDER]) == 0             # all cached now
