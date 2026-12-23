"""The solver's and the build's speed-ups give the same answers: the sheet
pattern assembly, the threaded matrix-vector product, the copper shares on
worker processes, the caches kept for the next run (mesh, conduction
matrix, triangle shares, body metrics), and the coefficient iteration's
start, tangent radiation and acceleration (fyta.thermal.fem, .mesh, .build).
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import shapely

from fyta.thermal import build as B
from fyta.thermal import fem
from fyta.thermal import mesh as M
from fyta.thermal.fem import Barrel, Face, PartThermal, SheetLayer, ThermalModel

pytestmark = pytest.mark.threads


def _model(mesh, *, hidden: bool = True, barrel: bool = True, part: bool = True,
           r_between: float = 0.005) -> ThermalModel:
    lays = [SheetLayer("L1", 1, 0.035, 386.0, 2e-4), SheetLayer("L2", 2, 0.035, 386.0, 2e-4)]
    m = ThermalModel(mesh=mesh, layers=lays, r_between=[r_between], top=Face(),
                     bottom=Face(kind="down"), pitch_mm=[1.0],
                     inner_sheets=[2] if hidden else [], inner_kt=[1e-4] if hidden else [])
    a = mesh.node_area()
    hot = np.nonzero(np.hypot(mesh.xy[:, 0] - 30.0, mesh.xy[:, 1] - 20.0) < 3.0)[0]
    if barrel:
        m.barrels = [Barrel(int(hot[0]), 0, 1, 0.05)]
    if part:
        m.parts = [PartThermal("U1", 1.5, 0, hot, a[hot] / a[hot].sum(), theta_jb=8.0,
                               theta_jc=4.0, case_area_mm2=36.0)]
    q = np.zeros((2, mesh.n_nodes))
    q[0, hot] = 0.5 * a[hot] / a[hot].sum()
    m.node_heat_w = q
    return m


@pytest.fixture(scope="module")
def mesh():
    plate = shapely.box(0, 0, 60, 40)
    return M.build_mesh(plate, [plate, plate.buffer(-5)], [1, 2], max_area_mm2=0.2)


def _loose_conduction(m: ThermalModel) -> sp.csr_matrix:
    """The sheets' part of the conduction matrix assembled as loose entries."""
    mesh, nn = m.mesh, m.mesh.n_nodes
    p = mesh.xy[mesh.tris]
    b = np.stack([p[:, 1, 1] - p[:, 2, 1], p[:, 2, 1] - p[:, 0, 1], p[:, 0, 1] - p[:, 1, 1]], 1)
    c = np.stack([p[:, 2, 0] - p[:, 1, 0], p[:, 0, 0] - p[:, 2, 0], p[:, 1, 0] - p[:, 0, 0]], 1)
    local = ((b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :])
             / (4.0 * mesh.tri_area)[:, None, None]).reshape(-1, 9)
    ri, ci = np.repeat(mesh.tris, 3, axis=1).ravel(), np.tile(mesh.tris, (1, 3)).ravel()
    rows, cols, vals = [], [], []
    s = m.sheet_conductance()
    for li in range(m.n_layers):
        rows.append(ri + li * nn)
        cols.append(ci + li * nn)
        vals.append((local * s[li][:, None]).ravel())
    for u in m.inner_uids(0):
        rows.append(u[ri])
        cols.append(u[ci])
        vals.append((local * m.inner_kt[0]).ravel())
    n = m.n_unknowns
    return sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(n, n)).tocsr()


def test_sheet_pattern_assembly_matches_loose_entries(mesh):
    m = _model(mesh, barrel=False, part=False)
    k = m.conduction_matrix()
    # Only the sheets differ from the loose assembly by the couplings
    # between them, which are diagonal blocks: compare off those.
    sheets = _loose_conduction(m)
    nn = mesh.n_nodes
    for a0 in range(0, m.n_unknowns, nn):
        blk = slice(a0, a0 + nn)
        d = (k[blk, blk] - sheets[blk, blk]).tocsr()
        d.setdiag(0.0)
        d.eliminate_zeros()
        assert d.nnz == 0 or abs(d).max() < 1e-12 * abs(sheets).max()
    assert fem._diagonal_positions(k) is not None


def test_with_diagonal_inserts_the_missing_ones():
    a = sp.csr_matrix(np.array([[1.0, 2, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 3]]))
    a.eliminate_zeros()
    b = fem._with_diagonal(a)
    assert np.array_equal(b.toarray(), a.toarray())
    assert fem._diagonal_positions(b) is not None and b.nnz == a.nnz + 2


def test_parallel_matvec_is_bit_identical():
    n = fem.PARALLEL_MATVEC_ROWS + 1234
    rng = np.random.default_rng(1)
    k = 5 * n
    a = sp.coo_matrix((rng.random(k), (rng.integers(0, n, k), rng.integers(0, n, k))),
                      shape=(n, n)).tocsr()
    x = rng.random(n)
    assert np.array_equal(fem._parallel_matvec(a)(x), a @ x)


def test_conduction_matrix_kept_with_the_mesh_and_rekeyed(mesh):
    a = _model(mesh)
    k1 = a.conduction_matrix()
    assert _model(mesh).conduction_matrix() is k1
    changed = _model(mesh, r_between=0.01).conduction_matrix()
    assert changed is not k1
    assert abs(changed - k1).max() > 0


def test_tri_share_is_kept_by_content(mesh):
    disc = shapely.Point(30, 20).buffer(4.0)
    first = mesh.tri_share(disc)
    again = mesh.tri_share(shapely.Point(30, 20).buffer(4.0))     # another object, same shape
    assert np.array_equal(first, again)
    other = mesh.tri_share(shapely.Point(10, 10).buffer(4.0))
    assert not np.array_equal(first, other)
    assert (first * mesh.tri_area).sum() == pytest.approx(disc.area, rel=1e-9)


def test_area_weights_match_the_exact_intersection(mesh):
    region = shapely.union_all([shapely.box(20, 15, 26, 19), shapely.Point(35, 25).buffer(2.0)])
    nodes, w = B.area_weights(mesh, region)
    share = shapely.area(shapely.intersection(mesh.tri_polygons(), region))
    ref = np.zeros(mesh.n_nodes)
    for k in range(3):
        np.add.at(ref, mesh.tris[:, k], share / 3.0)
    ref /= ref.sum()
    got = np.zeros(mesh.n_nodes)
    got[nodes] = w
    assert np.allclose(got, ref, atol=1e-12)


def test_copper_shares_on_processes_equal_the_threads(mesh):
    copper = [shapely.box(5, 5, 55, 35).difference(shapely.Point(30, 20).buffer(3)),
              shapely.box(0, 0, 30, 40)]
    xy, tris, a = mesh.xy, mesh.tris, mesh.tri_area
    threads = [M.coverage(shapely.polygons(xy[tris]), a, g) for g in copper]
    pool = M.start_pool(2)
    assert pool is not None
    procs = M._shares_in_processes(pool, xy, tris, a, copper)
    assert procs is not None
    for t, p in zip(threads, procs, strict=True):
        assert np.array_equal(t, p)


def test_mesh_is_reused_only_when_nothing_changed():
    from fyta.copper import build_copper
    from fyta.settings import ThermalSettings
    from tests.jedec_board import jedec_board
    board = jedec_board("TO-263 (D2PAK)")
    shapes = build_copper(board).shapes
    from fyta.parts import resolve_parts
    parts = resolve_parts(board, {"U1": {"power_w": 2.0, "package": "TO-263 (D2PAK)"}})
    st = ThermalSettings(mesh_max_area_mm2=4.0)
    m1, _ = B.build_model(board, shapes, parts, st)
    parts2 = resolve_parts(board, {"U1": {"power_w": 3.0, "package": "TO-263 (D2PAK)"}})
    m2, _ = B.build_model(board, shapes, parts2, st)
    assert m2.mesh is m1.mesh                       # only the power changed
    m3, _ = B.build_model(board, shapes, parts2, ThermalSettings(mesh_max_area_mm2=3.0))
    assert m3.mesh is not m1.mesh                   # the mesh's size did


def test_iteration_features_reach_the_plain_iterations_answer(mesh, monkeypatch):
    """The start guess, tangent radiation, Anderson acceleration and the
    looser early inner solves change the path, not the converged answer."""
    tight = 1e-7
    fast = _model(mesh).solve(25.0, tol_k=tight)
    for name, off in (("START_GUESS", False), ("NEWTON_RADIATION", False),
                      ("ANDERSON_DEPTH", 0), ("CG_FORCING", 0.0),
                      ("FACTOR_ITERATIONS_GUESSED", 2)):
        monkeypatch.setattr(fem, name, off)
    plain = _model(mesh).solve(25.0, tol_k=tight)
    assert fast.converged and plain.converged
    assert fast.iterations < plain.iterations
    assert np.abs(fast.t_nodes - plain.t_nodes).max() < 1e-5
    assert abs(fast.balance_error_w) < 1e-6 and abs(plain.balance_error_w) < 1e-6


def test_the_same_model_solves_to_the_same_bits(mesh):
    a = _model(mesh).solve(25.0)
    b = _model(mesh).solve(25.0)
    assert a.iterations == b.iterations
    assert np.array_equal(a.t_nodes, b.t_nodes)
