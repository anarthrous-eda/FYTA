"""The solve's own economies (fyta.thermal.fem): conjugate-gradient solves
that stop early on all but the last iteration, the heat balance closed on
the last, the factorisation kept from one solve to the next, and the matrix
assembled in one fixed pattern. Each must leave the answer where a plain
solve puts it.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import shapely

from fyta.thermal import fem
from fyta.thermal.convection import FACE_VERTICAL
from fyta.thermal.fem import H_FIXED, H_NATURAL, Face, SheetLayer, ThermalModel
from fyta.thermal.mesh import build_mesh

pytestmark = pytest.mark.threads

K_CU = 390.0


@pytest.fixture(autouse=True)
def _nothing_kept():
    """Each test starts and ends with no factorisation kept."""
    fem.release_kept()
    yield
    fem.release_kept()


def _plate(side_mm: float = 60.0, layers: int = 2, max_area: float = 4.0) -> ThermalModel:
    """A copper plate in still air, radiating: coefficients that iterate."""
    outline = shapely.box(0, 0, side_mm, side_mm)
    mesh = build_mesh(outline, [outline] * layers, list(range(1, layers + 1)), None,
                      max_area_mm2=max_area)
    lays = [SheetLayer(f"L{i + 1}", i + 1, 0.035, K_CU, 0.0) for i in range(layers)]
    m = ThermalModel(mesh=mesh, layers=lays, r_between=[1e-3] * (layers - 1),
                     top=Face(h_mode=H_NATURAL, radiation=True, emissivity=0.9),
                     bottom=Face(h_mode=H_NATURAL, radiation=True, emissivity=0.9))
    for f in (m.top, m.bottom):
        f.kind, f.length_m = FACE_VERTICAL, side_mm * 1e-3
    _heat(m, 2.0)
    return m


def _heat(m: ThermalModel, power_w: float) -> None:
    """*power_w* into a corner patch of the top sheet (a gradient to solve)."""
    xy = m.mesh.xy
    a = m.mesh.node_area() * ((xy[:, 0] < 15.0) & (xy[:, 1] < 15.0))
    q = np.zeros((m.n_layers, m.mesh.n_nodes))
    q[0] = power_w * a / a.sum()
    m.node_heat_w = q


def _kept() -> fem._Pardiso | None:
    return fem._KEPT[0] if fem._KEPT else None


def _has_pardiso() -> bool:
    try:
        import pypardiso  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


needs_pardiso = pytest.mark.skipif(not _has_pardiso(), reason="pypardiso is not installed")


# --- the pieces ---------------------------------------------------------------

def _spd(n: int, seed: int) -> sp.csr_matrix:
    """A symmetric, diagonally dominant matrix: conductances between random
    pairs of unknowns, and one from each to the surroundings."""
    r = sp.random(n, n, 0.05, random_state=seed)
    g = sp.triu(r + r.T, 1)
    g = g + g.T
    a = (sp.diags(np.asarray(g.sum(axis=1)).ravel() + 1.0) - g).tocsr()
    a.sort_indices()
    return a


def test_merged_matrix_is_the_plain_sum():
    """Conduction + diagonal + couplings from the fixed pattern equals the
    sparse sum, on every call: couplings on entries the conduction matrix
    has and on new ones, the same pattern again, and another."""
    rng = np.random.default_rng(3)
    for seed in range(40):
        n = int(rng.integers(4, 30))
        k = _spd(n, seed)
        merged = fem._Merged(k, fem._diagonal_positions(k))
        more = None
        for step in range(5):
            if step not in (2, 3):                      # 2, 3: the last pattern again
                density = float(rng.choice([0.0, 0.03, 0.3]))
                more = sp.random(n, n, density, random_state=seed * 7 + step).tocsr()
            else:
                assert more is not None
                more = more.copy()
                more.data = rng.random(more.nnz)
            diag = rng.random(n) * (rng.random(n) < 0.6)
            got = merged.matrix(diag, more if more.nnz else None)
            assert got.has_sorted_indices
            rows = np.repeat(np.arange(n), np.diff(got.indptr))
            order = np.lexsort((got.indices, rows))
            assert np.array_equal(order, np.arange(got.nnz))    # sorted, row by row
            want = (k + sp.diags(diag) + more).toarray()
            assert np.allclose(got.toarray(), want, rtol=0, atol=1e-14)


def test_pcg_stops_early_only_when_asked():
    a = _spd(400, 1)
    b = np.random.default_rng(1).random(400)
    near = spla.factorized((a + sp.eye(400) * 0.05).tocsc())     # a factor of a matrix nearby
    x0 = np.zeros(400)
    size = float(np.linalg.norm(b))
    loose, used_loose, reached, tight = fem._pcg(a, b, x0, near, 1e-12, forcing=1e-2)
    assert reached and not tight
    assert np.linalg.norm(b - a @ loose) <= 1e-2 * size
    full, used_full, reached, tight = fem._pcg(a, b, x0, near, 1e-12)
    assert reached and tight and used_full > used_loose
    assert np.linalg.norm(b - a @ full) <= 1e-12 * size
    # On from the loose answer: the same solution.
    again, _used, reached, tight = fem._pcg(a, b, loose, near, 1e-12)
    assert reached and tight and np.allclose(again, full, rtol=0, atol=1e-10)


def test_pcg_gives_up_on_a_preconditioner_far_from_the_matrix():
    n = 600
    main = np.logspace(0, 6, n)                                  # badly conditioned
    a = sp.diags([main, -0.3 * np.ones(n - 1), -0.3 * np.ones(n - 1)], [0, 1, -1]).tocsr()
    b = np.ones(n)
    x, used, reached, _tight = fem._pcg(a, b, np.zeros(n), lambda r: r, 1e-12, patience=16)
    assert not reached and used < 16                 # judged by its first steps' rate


def test_close_balance_leaves_no_heat_unaccounted_for():
    a = _spd(300, 5)
    b = np.random.default_rng(5).random(300)
    x = spla.spsolve(a.tocsc(), b) + 1e-6 * np.random.default_rng(6).random(300)
    before = abs(float((b - a @ x).sum()))
    y = fem._close_balance(a, b, x)
    assert abs(float((b - a @ y).sum())) < 1e-9 * before
    assert np.max(np.abs(y - x)) < 1e-5                          # one small uniform shift
    assert np.ptp(y - x) < 1e-12


# --- a whole solve -------------------------------------------------------------

def test_early_stopping_changes_nothing_that_matters(monkeypatch):
    """Loose inner solves on the way, the same answer at the end: within a
    hundredth of the tolerance of every solve taken to the full tolerance,
    in no more iterations, the balance closed."""
    monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    m = _plate()
    monkeypatch.setattr(fem, "CG_FORCING", 0.0)
    exact = m.solve(25.0)
    monkeypatch.undo()
    monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    r = m.solve(25.0)
    assert r.converged and r.iterations <= exact.iterations
    assert np.max(np.abs(r.t_nodes - exact.t_nodes)) < 1e-5
    assert abs(r.balance_error_w) < 1e-9
    for name, w in exact.routes_w.items():
        assert r.routes_w[name] == pytest.approx(w, abs=1e-6)


@needs_pardiso
def test_the_next_solve_uses_the_kept_factorisation(monkeypatch):
    """A second solve of the same model analyses and factorises nothing, and
    gives the first's answer; so does one after its heat changes, against a
    solve from scratch."""
    m = _plate()
    first = m.solve(25.0)
    handle = _kept()
    assert handle is not None and handle.factorised
    assert (handle.analyses, handle.factorisations) == (1, 1)

    second = m.solve(25.0)
    assert _kept() is handle
    assert (handle.analyses, handle.factorisations) == (1, 1)
    assert second.iterations == first.iterations
    assert np.max(np.abs(second.t_nodes - first.t_nodes)) < 1e-6
    assert abs(second.balance_error_w) < 1e-9

    _heat(m, 3.0)
    warm = m.solve(25.0)
    assert (handle.analyses, handle.factorisations) == (1, 1)
    monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    fem.release_kept()
    cold = m.solve(25.0)
    assert _kept() is None
    assert np.max(np.abs(warm.t_nodes - cold.t_nodes)) < 1e-6
    assert abs(warm.balance_error_w) < 1e-9
    for name, w in cold.routes_w.items():
        assert warm.routes_w[name] == pytest.approx(w, abs=1e-7)


@needs_pardiso
def test_a_kept_factorisation_far_from_the_matrix_is_made_again(monkeypatch):
    """Coefficients a thousand times the kept factorisation's: it is no
    preconditioner for them, so the matrix is factorised afresh, on the kept
    analysis (the pattern has not changed), and the answer is the plain
    solve's."""
    m = _plate()
    for f in (m.top, m.bottom):
        f.h_mode, f.h_fixed, f.radiation = H_FIXED, 2.0, False
    m.solve(25.0)
    handle = _kept()
    assert handle is not None and handle.factorisations == 1
    for f in (m.top, m.bottom):
        f.h_fixed = 5000.0
    r = m.solve(25.0)
    assert _kept() is handle
    assert handle.analyses == 1 and handle.factorisations == 2
    monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    fem.release_kept()
    cold = m.solve(25.0)
    assert np.max(np.abs(r.t_nodes - cold.t_nodes)) < 1e-7
    assert abs(r.balance_error_w) < 1e-9


@needs_pardiso
def test_another_mesh_releases_the_kept_factorisation(monkeypatch):
    m = _plate()
    m.solve(25.0)
    old = _kept()
    assert old is not None
    other = _plate(side_mm=50.0)
    r = other.solve(25.0)
    new = _kept()
    assert new is not None and new is not old
    assert not old.factorised                    # released, not left allocated
    assert (new.analyses, new.factorisations) == (1, 1)
    assert r.converged and abs(r.balance_error_w) < 1e-9


@needs_pardiso
def test_a_factorisation_too_large_for_the_memory_is_not_kept(monkeypatch):
    m = _plate()
    monkeypatch.setattr(fem, "_free_memory_mb", lambda: 0.001)
    m.solve(25.0)
    assert _kept() is None
    monkeypatch.setattr(fem, "_free_memory_mb", lambda: None)   # not readable: the fixed limit
    m.solve(25.0)
    assert _kept() is not None
    monkeypatch.setattr(fem, "KEEP_FACTOR_MB", 0.0)
    m.solve(25.0)
    assert _kept() is None


@needs_pardiso
def test_release_kept_frees_it():
    m = _plate()
    m.solve(25.0)
    handle = _kept()
    assert handle is not None
    fem.release_kept()
    assert _kept() is None and not handle.factorised
    fem.release_kept()                           # nothing kept: nothing to do
    assert m.solve(25.0).converged


@needs_pardiso
def test_a_cancelled_solve_keeps_nothing():
    m = _plate()
    m.solve(25.0)
    handle = _kept()

    class Stop(Exception):
        pass

    def cancel(_i: int, _change: float) -> None:
        raise Stop

    with pytest.raises(Stop):
        m.solve(25.0, on_step=cancel)
    assert _kept() is None
    assert handle is not None and not handle.factorised
    assert m.solve(25.0).converged


def _on_same_mesh(m: ThermalModel) -> ThermalModel:
    """Another model on *m*'s mesh with the same conduction (a second run)."""
    other = ThermalModel(mesh=m.mesh, layers=list(m.layers), r_between=list(m.r_between),
                         top=m.top, bottom=m.bottom)
    other.node_heat_w = m.node_heat_w
    return other


def test_the_conduction_matrix_is_kept_with_its_mesh(monkeypatch):
    """A second model on the mesh with the same conduction gets the first's
    matrix; anything it is made from changed, a new one. A solve leaves the
    shared matrix as it was."""
    m = _plate()
    k = m.conduction_matrix()
    values = k.data.copy()
    again = _on_same_mesh(m)
    assert again.conduction_matrix() is k
    r = again.solve(25.0)
    assert np.array_equal(k.data, values)
    monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    fem.release_kept()
    assert np.max(np.abs(r.t_nodes - m.solve(25.0).t_nodes)) < 1e-9

    thinner = _on_same_mesh(m)
    thinner.r_between = [0.5e-3]                       # another laminate
    k2 = thinner.conduction_matrix()
    assert k2 is not k and abs(k2 - k).max() > 0
    thicker = _on_same_mesh(m)
    thicker.layers = [SheetLayer(lay.name, lay.layer_id, 0.070, K_CU, 0.0) for lay in m.layers]
    assert thicker.conduction_matrix() is not k2       # another copper weight
    # Back to the first: made again (one is kept), and equal to it.
    back = _on_same_mesh(m).conduction_matrix()
    assert back is not k and np.array_equal(back.data, values)

    monkeypatch.setattr(fem, "REUSE_CONDUCTION", False)
    assert _on_same_mesh(m).conduction_matrix() is not back


def test_free_memory_reads_as_a_positive_number_or_none():
    free = fem._free_memory_mb()
    assert free is None or free > 0


def test_a_solve_from_the_last_answer_lands_on_it_sooner():
    """``solve(start=model.last_rise)`` (solved air's exchanges): from the
    last answer after a small change, the same answer as from the guess, in
    fewer iterations."""
    m = _plate()
    m.solve(25.0, tol_k=1e-4)
    last = m.last_rise.copy()
    assert last.shape == (m.n_unknowns,)
    _heat(m, 2.1)
    cold = m.solve(25.0, tol_k=1e-4)
    m2 = _plate()
    _heat(m2, 2.1)
    warm = m2.solve(25.0, tol_k=1e-4, start=last)
    assert np.allclose(warm.t_nodes, cold.t_nodes, atol=2e-3)
    assert warm.iterations < cold.iterations
    # a start of the wrong size or not finite is ignored
    m3 = _plate()
    _heat(m3, 2.1)
    same = m3.solve(25.0, tol_k=1e-4, start=np.full(3, np.nan))
    assert same.iterations == cold.iterations
