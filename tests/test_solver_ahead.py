"""What a run starts on ahead of its solve gives the same answers: the
conduction matrix written into a pattern found before its values
(fem._Base, fem._Structure), PARDISO's reordering started on a thread
(fem._Ahead, ThermalModel.prepare), and a coverage mesh's copper shares
worked out while the build goes on (mesh.build_mesh(defer_shares=True)).
"""
from __future__ import annotations

import threading

import numpy as np
import pytest
import scipy.sparse as sp
import shapely

from fyta.settings import ThermalSettings
from fyta.thermal import build as B
from fyta.thermal import fem
from fyta.thermal import mesh as M
from fyta.thermal.fem import Barrel, Face, PartThermal, SheetLayer, ThermalModel

pytestmark = pytest.mark.threads


@pytest.fixture(autouse=True)
def _nothing_kept():
    fem.release_kept()
    yield
    fem.release_kept()


def _has_pardiso() -> bool:
    try:
        import pypardiso  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


needs_pardiso = pytest.mark.skipif(not _has_pardiso(), reason="pypardiso not installed")


def _plate_mesh(max_area: float = 0.5) -> M.ThermalMesh:
    plate = shapely.box(0, 0, 60, 40)
    return M.build_mesh(plate, [plate, plate.buffer(-5), plate], [1, 2, 3],
                        max_area_mm2=max_area)


def _model(mesh, *, inner=(2, 0), barrel: bool = True, part: bool = True) -> ThermalModel:
    lays = [SheetLayer(f"L{k}", k, 0.035, 386.0, 2e-4) for k in (1, 2, 3)]
    m = ThermalModel(mesh=mesh, layers=lays, r_between=[0.005, 0.002], top=Face(),
                     bottom=Face(kind="down"), pitch_mm=[1.0, 0.2],
                     inner_sheets=list(inner), inner_kt=[1e-4 if k else 0.0 for k in inner])
    a = mesh.node_area()
    hot = np.nonzero(np.hypot(mesh.xy[:, 0] - 30.0, mesh.xy[:, 1] - 20.0) < 3.0)[0]
    if barrel:
        # One across each gap: the second's entry is the laminate's own
        # (no hidden sheet between those layers), the first's is not.
        m.barrels = [Barrel(int(hot[0]), 0, 2, 0.05)]
    if part:
        m.parts = [PartThermal("U1", 1.5, 0, hot, a[hot] / a[hot].sum(), theta_jb=8.0,
                               theta_jc=4.0, case_area_mm2=36.0)]
    q = np.zeros((3, mesh.n_nodes))
    q[0, hot] = 0.5 * a[hot] / a[hot].sum()
    m.node_heat_w = q
    return m


def _loose(m: ThermalModel) -> sp.csr_matrix:
    """The conduction matrix assembled as loose entries, summed by scipy."""
    mesh, nn, n = m.mesh, m.mesh.n_nodes, m.n_unknowns
    p = mesh.xy[mesh.tris]
    b = np.stack([p[:, 1, 1] - p[:, 2, 1], p[:, 2, 1] - p[:, 0, 1], p[:, 0, 1] - p[:, 1, 1]], 1)
    c = np.stack([p[:, 2, 0] - p[:, 1, 0], p[:, 0, 0] - p[:, 2, 0], p[:, 1, 0] - p[:, 0, 0]], 1)
    local = ((b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :])
             / (4.0 * mesh.tri_area)[:, None, None]).reshape(-1, 9)
    ri, ci = np.repeat(mesh.tris, 3, axis=1).ravel(), np.tile(mesh.tris, (1, 3)).ravel()
    single, chains, inner_sheets = m._joins()
    rows, cols, vals = [single[0]], [single[1]], [single[2]]
    s = m.sheet_conductance()
    for li in range(m.n_layers):
        rows.append(ri + li * nn)
        cols.append(ci + li * nn)
        vals.append((local * s[li][:, None]).ravel())
    for start, kt in inner_sheets:
        rows.append(ri + start)
        cols.append(ci + start)
        vals.append((local * kt).ravel())
    node_a = mesh.node_area() * 1e-6
    nodes = np.arange(nn)
    for starts, steps, r_m2 in chains:
        g = node_a * steps / r_m2
        for a0, b0 in zip(starts[:-1], starts[1:], strict=True):
            rows.extend((a0 + nodes, b0 + nodes, a0 + nodes, b0 + nodes))
            cols.extend((a0 + nodes, b0 + nodes, b0 + nodes, a0 + nodes))
            vals.extend((g, g, -g, -g))
    return sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(n, n)).tocsr()


@pytest.mark.parametrize("inner", [(0, 0), (2, 0), (1, 3)])
@pytest.mark.parametrize("single", [False, True])
def test_conduction_matrix_written_into_its_pattern_is_the_loose_sum(inner, single):
    m = _model(_plate_mesh(2.0), inner=inner, barrel=single, part=single)
    k = m.conduction_matrix()
    ref = _loose(m)
    assert k.shape == ref.shape
    assert abs(k - ref).max() <= 1e-12 * abs(ref).max()
    assert k.has_sorted_indices
    # A diagonal on every row, where the solve adds its coefficients.
    at = m.mesh._cache["conduction"][2]
    assert np.array_equal(k.indices[at], np.arange(k.shape[0]))
    # The pattern is the structure's whatever the values: zeros are stored.
    st = m._structure()
    assert np.array_equal(k.indptr, st.indptr) and np.array_equal(k.indices, st.indices)


def test_pattern_does_not_depend_on_the_values():
    mesh = _plate_mesh(2.0)
    a = _model(mesh)
    b = _model(mesh)
    b.layers[1].k_copper = 0.0
    b.layers[1].laminate_kt = 0.0              # a sheet of zeros: still stored
    ka, kb = a.conduction_matrix(), b.conduction_matrix()
    assert np.array_equal(ka.indptr, kb.indptr) and np.array_equal(ka.indices, kb.indices)
    assert a._structure() is b._structure()    # found once for the mesh


def test_insert_puts_in_only_what_is_missing():
    a = sp.random(40, 40, 0.1, random_state=3, format="csr")
    a.sort_indices()
    more = sp.random(40, 40, 0.05, random_state=4, format="csr")
    more.sort_indices()
    rows = np.repeat(np.arange(40), np.diff(more.indptr))
    indptr, indices, at, moved = fem._insert(a.indptr.astype(np.int64), a.indices, rows,
                                             more.indices)
    both = (abs(a) + abs(more)).tocsr()
    both.sort_indices()
    assert np.array_equal(indptr, both.indptr) and np.array_equal(indices, both.indices)
    assert np.array_equal(indices[at], more.indices)
    old = np.arange(a.nnz)
    assert np.array_equal(indices[old + moved[old]], a.indices)


def _first_matrices(monkeypatch) -> list:
    """Records ``(thread, analysed there?)`` of every analysis made."""
    seen: list = []
    orig = fem._Pardiso.analyse

    def analyse(self, indptr, indices, data=None):
        seen.append(threading.current_thread().name)
        return orig(self, indptr, indices, data)
    monkeypatch.setattr(fem._Pardiso, "analyse", analyse)
    return seen


@needs_pardiso
def test_solve_with_the_reordering_ahead_is_the_same_to_the_bit(monkeypatch):
    mesh = _plate_mesh()
    monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    monkeypatch.setattr(fem, "ANALYSE_AHEAD", False)
    plain = _model(mesh).solve(25.0)
    mesh._cache.clear()
    monkeypatch.setattr(fem, "ANALYSE_AHEAD", True)
    seen = _first_matrices(monkeypatch)
    m = _model(mesh)
    m.prepare()
    ahead = m.solve(25.0)
    assert [t.split("_")[0] for t in seen] == ["fyta-ahead"]     # one analysis, made ahead
    assert np.array_equal(plain.t_nodes, ahead.t_nodes)
    assert plain.iterations == ahead.iterations
    # Not asked for: the solve starts it itself, to the same bits again.
    seen.clear()
    mesh._cache.clear()
    own = _model(mesh).solve(25.0)
    assert [t.split("_")[0] for t in seen] == ["fyta-ahead"]
    assert np.array_equal(plain.t_nodes, own.t_nodes)


@needs_pardiso
def test_a_model_changed_after_prepare_is_solved_as_it_is(monkeypatch):
    mesh = _plate_mesh()
    monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    ref = _model(mesh, part=False).solve(25.0)
    mesh._cache.clear()
    m = _model(mesh)
    m.prepare()
    m.parts = []                               # two unknowns fewer than analysed
    got = m.solve(25.0)
    assert np.array_equal(ref.t_nodes, got.t_nodes)


@needs_pardiso
def test_no_reordering_ahead_of_a_repeat_run(monkeypatch):
    mesh = _plate_mesh()
    _model(mesh).solve(25.0)                   # its factorisation is kept
    seen = _first_matrices(monkeypatch)
    m = _model(mesh)
    m.prepare()
    assert "ahead" not in mesh._cache
    m.solve(26.0)
    assert seen == []


@needs_pardiso
def test_held_regions_are_analysed_by_the_solve_itself(monkeypatch):
    from fyta.thermal.fem import FixedRegion
    mesh = _plate_mesh(2.0)
    monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    m = _model(mesh)
    edge = np.nonzero(mesh.xy[:, 0] < 0.5)[0]
    m.fixed = [FixedRegion(name="edge", layer=2, nodes=edge, t_c=30.0)]
    assert m._first_pattern(m._structure()) is None
    seen = _first_matrices(monkeypatch)
    r = m.solve(25.0)
    assert seen == ["MainThread"] and r.converged


@needs_pardiso
@pytest.mark.parametrize("kw", [
    {},
    {"h_mode": "forced", "air_speed_m_s": 2.0},
    {"h_mode": "forced", "air_speed_m_s": 2.0, "wakes": True, "local_h": True,
     "air_heating": True, "air_mixing_mm": 1.0, "channel_top_mm": 10.0},
    {"enclosure": True},
], ids=["natural", "forced", "warming stream", "box"])
def test_a_run_factorises_the_pattern_reordered_ahead(monkeypatch, kw):
    """The pattern foreseen from the model is the first matrix's: gaps
    under bodies, a warming stream's cross terms, a box's nodes."""
    from fyta.analysis import run_analysis
    from fyta.copper import build_copper
    from tests.jedec_board import jedec_board
    monkeypatch.setattr(B, "REUSE_MESH", False)
    board = jedec_board("TO-263 (D2PAK)")
    seen = _first_matrices(monkeypatch)
    a = run_analysis(board, build_copper(board).shapes, None,
                     settings=ThermalSettings(ambient_c=25.0, mesh_max_area_mm2=4.0, **kw),
                     part_setups={"U1": {"power_w": 3.0, "package": "TO-263 (D2PAK)"}})
    assert a.result.converged
    assert [t.split("_")[0] for t in seen] == ["fyta-ahead"]


def _coverage_mesh(**kw) -> M.ThermalMesh:
    plate = shapely.box(0, 0, 40, 30)
    copper = [plate.buffer(-2), shapely.box(5, 5, 20, 25).union(shapely.box(22, 3, 38, 12))]
    return M.build_mesh(plate, copper, [1, 2], max_area_mm2=1.0, mode=M.MODE_COVERAGE, **kw)


def test_deferred_shares_are_the_same_shares():
    now = _coverage_mesh()
    later = _coverage_mesh(defer_shares=True)
    assert later._pending is not None
    assert later.info["mode"] == M.MODE_COVERAGE and "copper_fraction" not in later.info
    said: list[str] = []
    later = _coverage_mesh(defer_shares=True, timing=said.append)
    later.finish()
    assert later._pending is None
    assert np.array_equal(now.copper, later.copper)
    assert later.info["copper_fraction"] == now.info["copper_fraction"]
    assert any(s.startswith("copper share of each triangle") for s in said)
    later.finish()                             # nothing left to do


def test_a_conforming_mesh_has_nothing_deferred():
    plate = shapely.box(0, 0, 20, 20)
    mesh = M.build_mesh(plate, [plate], [1], max_area_mm2=2.0, defer_shares=True)
    assert mesh._pending is None and "copper_fraction" in mesh.info


def test_abandoned_shares_cannot_be_finished():
    mesh = _coverage_mesh(defer_shares=True)
    mesh.abandon()
    assert mesh._pending is None
    mesh.finish()                              # no error: nothing is pending


def test_a_stopped_build_abandons_its_shares_and_keeps_no_mesh(monkeypatch):
    from tests.jedec_board import jedec_board

    from fyta.copper import build_copper
    from fyta.parts import resolve_parts
    board = jedec_board("TO-263 (D2PAK)")
    shapes = build_copper(board).shapes
    parts = resolve_parts(board, {"U1": {"power_w": 3.0, "package": "TO-263 (D2PAK)"}})
    settings = ThermalSettings(ambient_c=25.0, mesh_max_area_mm2=4.0, mesh_mode="coverage")
    with B._REUSE_LOCK:
        B._REUSE.pop("mesh", None)
    abandoned: list = []
    orig = M.ThermalMesh.abandon
    monkeypatch.setattr(M.ThermalMesh, "abandon",
                        lambda self: (abandoned.append(self), orig(self))[1])

    class Stop(Exception):
        pass

    def stop_while_placing(msg: str) -> None:
        if msg.startswith("Placing"):
            raise Stop

    with pytest.raises(Stop):
        B.build_model(board, shapes, parts, settings, progress=stop_while_placing)
    assert len(abandoned) == 1
    assert B._REUSE.get("mesh") is None
    # The next build is whole, and its mesh is kept for the one after.
    m, _info = B.build_model(board, shapes, parts, settings)
    assert m.mesh._pending is None and m.mesh.copper.any()
    assert B._REUSE["mesh"][1] is m.mesh
