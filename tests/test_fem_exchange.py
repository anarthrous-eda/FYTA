"""Invariant board terms can be shared across an air run and only that run."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import shapely

from fyta.thermal import fem
from tests.test_fem_closed_form import _sheet_model, _uniform_heat

pytestmark = pytest.mark.threads


@pytest.fixture(autouse=True)
def _release():
    fem.release_kept()
    yield
    fem.release_kept()


def _board():
    m = _sheet_model(shapely.box(0, 0, 50, 50), max_area=4.0, radiation=True)
    _uniform_heat(m, 0, 0.5)
    m.edge_height_mm = [1.5]
    m.top.sun_w_m2 = 200.0
    m.top.body_sun_w_m2 = 120.0
    hot = np.nonzero(np.linalg.norm(m.mesh.xy - 25.0, axis=1) < 4.0)[0]
    area = m.mesh.node_area()[hot]
    m.parts = [fem.PartThermal("U1", 0.8, 0, hot, area / area.sum(), theta_jb=4.0, theta_jc=5.0)]
    m.bodies = [fem.PartBody("U1", 0, 40.0, 25.0, height_mm=1.5, gap_mm=0.1,
                             shade_nodes=hot, shade_area_mm2=area)]
    return m


def test_workspace_reuses_the_pattern_but_recomputes_the_air(monkeypatch):
    """A gap under the part changes with temperature. The two faces
    share nodes, and their solved convection and view factors change too."""
    m = _board()
    monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    monkeypatch.setattr(fem, "EXCHANGE_ROWS", 1)
    work = m.exchange_workspace()
    data = m.conduction_matrix().data.copy()
    positions = None
    start = None
    for k in range(3):
        m.top.solved_h = np.full(m.mesh.n_nodes, 7.0 + 2 * k)
        m.top.solved_air_rise = np.full(m.mesh.n_nodes, 5.0 - k)
        m.top.solved_t_sur = np.linspace(22.0 + k, 32.0 + k, m.mesh.n_nodes)
        m.bottom.solved_t_sur = np.full(m.mesh.n_nodes, 32.0 + k)
        m.bodies[0].solved_g = 0.01 * (1 + k)
        m.bodies[0].solved_air_rise = 1.0 + k
        got = m.solve(start=start, workspace=work)
        ref = m.solve(start=start)
        assert got.converged and ref.converged
        assert np.array_equal(got.t_nodes, ref.t_nodes)
        assert got.face_h_rad_mean == ref.face_h_rad_mean
        assert got.parts == ref.parts
        assert got.routes_w == ref.routes_w
        assert abs(got.balance_error_w) < 1e-8
        assert work.merged is not None
        if positions is None:
            positions = work.merged._at
            assert len(positions)
        assert work.merged._at is positions
        start = m.last_rise
    assert np.array_equal(m.conduction_matrix().data, data)


@pytest.mark.parametrize("native", [False, True])
def test_report_uses_latest_exchange_and_never_changes_monitored_temperatures(monkeypatch, native):
    m = _board()
    m.sinks = [fem.SinkNode("U1", 0, air=lambda *_t: (0.1, 0.01, 0.0, "rated"),
                            link=lambda _g: 0.8)]
    monkeypatch.setattr(fem, "EXCHANGE_ROWS", 1)
    monkeypatch.setattr(fem, "FAST_EXCHANGE", native)
    monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    work = m.exchange_workspace(refactor=False)
    work.defer_reports = True
    old = m.solve(workspace=work)
    assert old.info.get("report_pending") and np.isnan(old.balance_error_w)
    assert not old.h_nodes and not old.t_hidden
    m.top.solved_h = np.linspace(4.0, 14.0, m.mesh.n_nodes)
    m.top.solved_air_rise = np.full(m.mesh.n_nodes, 1.0)
    m.bottom.solved_t_sur = np.linspace(19.0, 37.0, m.mesh.n_nodes)
    start = m.last_rise.copy()
    expected = m.solve(start=start)
    got = m.solve(start=start, workspace=work)
    assert got.converged and got.info["report_pending"]
    assert got.sinks == expected.sinks and got.bodies_c == expected.bodies_c
    assert got.t_max_c == expected.t_max_c and np.array_equal(got.t_nodes, expected.t_nodes)
    with pytest.raises(ValueError, match="latest"):
        work.finish_report(old)
    before = m.last_rise.copy()

    def unexpected(*_args, **_kwargs):
        pytest.fail("Finishing a report must not perform another linear solve")

    monkeypatch.setattr(fem.ThermalModel, "_solve_step", staticmethod(unexpected))
    work.finish_report(got)
    work.finish_report(got)
    assert not got.info.get("report_pending") and work._report is None
    assert np.array_equal(m.last_rise, before)
    assert list(got.routes_w.items()) == list(expected.routes_w.items())
    assert got.balance_error_w == expected.balance_error_w
    assert abs(got.balance_error_w) < 1e-8
    assert got.parts == expected.parts and got.parts["U1"].gap_w != 0
    for name in ("top", "bottom"):
        assert np.array_equal(got.h_nodes[name], expected.h_nodes[name])


@pytest.mark.parametrize("native", [False, True])
def test_face_work_preserves_area_means_and_previous_reports(monkeypatch, native):
    m = _board()
    monkeypatch.setattr(fem, "EXCHANGE_ROWS", 1)
    monkeypatch.setattr(fem, "FAST_EXCHANGE", native)
    monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    n = m.mesh.n_nodes
    work = m.exchange_workspace(refactor=False)
    work.defer_reports = True
    done = []
    for k, supplied in enumerate((np.linspace(6.0, 14.0, n), np.array(8.0), None)):
        for arr in work._face_work.values():
            arr.fill(np.nan)
        m.top.solved_h = supplied
        m.bottom.solved_h = np.linspace(9.0, 19.0 + k, n)
        m.top.solved_t_sur = np.linspace(22.0 + k, 31.0, n)
        m.top.solved_air_rise = np.full(n, k * 0.5)
        out = m.solve(workspace=work)
        work.finish_report(out)
        assert out.converged and abs(out.balance_error_w) < 1e-8
        for name, area, face in zip(("top", "bottom"), work.areas, (m.top, m.bottom), strict=True):
            actual = out.h_nodes[name]
            if face.solved_h is not None:
                weighted = face.solved_h * area
                assert out.face_h[name].h == float(weighted.sum() / area.sum())
                expected = np.where(area > 0, weighted * 1e-6 / np.maximum(area * 1e-6, 1e-30), 0)
                assert np.array_equal(actual, expected)
            done.append((actual, actual.copy()))
    for actual, expected in done:
        assert np.array_equal(actual, expected)


def test_deferred_hidden_sheets_own_their_arrays_and_a_preview_cannot_finish(monkeypatch):
    m = _sheet_model(shapely.box(0, 0, 20, 20), layers=3, max_area=4.0,
                     r_between=[0.001, 0.002], radiation=True)
    m.inner_sheets, m.inner_kt = [2, 0], [1e-4, 0.0]
    _uniform_heat(m, 0, 0.1)
    m.top.solved_h = np.full(m.mesh.n_nodes, 8.0)
    monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    work = m.exchange_workspace(refactor=False)
    work.defer_reports = True
    old = m.solve(workspace=work)
    preview = m.solve(workspace=work, max_iter=1, preview=True, start=m.last_rise)
    with pytest.raises(ValueError, match="preview"):
        work.finish_report(preview)
    with pytest.raises(ValueError, match="latest"):
        work.finish_report(old)
    result = m.solve(workspace=work, start=m.last_rise)
    assert not result.t_hidden
    work.finish_report(result)
    assert [len(gap) for gap in result.t_hidden] == m.inner_sheets
    expected = [t.copy() for t in result.t_hidden[0]]
    for t, u in zip(expected, m.inner_uids(0), strict=True):
        assert np.array_equal(t, result.ambient_c + m.last_rise[u])
    m.top.solved_h *= 2
    later = m.solve(workspace=work, start=m.last_rise)
    work.finish_report(later)
    for t, keep, changed in zip(result.t_hidden[0], expected, later.t_hidden[0], strict=True):
        assert np.array_equal(t, keep)
        assert not np.array_equal(t, changed)


def test_area_of_an_open_face_tracks_a_changed_mask_on_the_same_mesh():
    from copy import copy

    m = _board()
    mesh = m.mesh
    m.top_open = np.linspace(0.0, 1.0, mesh.n_tris)
    m.bottom_open = 1.0 - m.top_open
    a, b = m.face_areas()
    assert np.array_equal(a, mesh.node_area(m.top_open))
    assert np.array_equal(b, mesh.node_area(m.bottom_open))
    # Public results are only the caller's. A second board on the same
    # triangles need not have its parts in the same places.
    a.fill(0.0)
    assert np.array_equal(m.face_areas()[0], mesh.node_area(m.top_open))
    other = copy(m)
    other.top_open = m.bottom_open
    assert np.array_equal(other.face_areas()[0], b)
    m.top_open[:] *= 0.5
    assert np.array_equal(m.face_areas()[0], mesh.node_area(m.top_open))
    m.top_open[:] = 0.0
    assert not m.face_areas()[0].any()


def test_workspace_stops_at_the_end_of_the_run():
    m = _board()
    work = m.exchange_workspace()
    r = m.solve(workspace=work)
    m.parts[0].power_w += 0.4
    fresh = m.solve()
    assert fresh.power_in_w == pytest.approx(r.power_in_w + 0.4)
    assert fresh.t_max_c > r.t_max_c
    with pytest.raises(ValueError, match="different board"):
        _board().solve(workspace=work)


def test_every_flow_renews_the_factor_unless_told_otherwise(monkeypatch):
    m = _board()
    monkeypatch.setattr(fem, "REFACTOR_AIR", True)
    assert m.exchange_workspace().refactor
    m.bottom.h_mode = fem.H_FORCED
    work = m.exchange_workspace()
    assert work.refactor and work.predict
    strict = m.exchange_workspace(refactor=False)
    assert not strict.refactor and not strict.predict
    monkeypatch.setattr(fem, "REFACTOR_AIR", False)
    assert not m.exchange_workspace().refactor


def test_a_steady_trend_predicts_a_start_and_a_reversal_resets_it(monkeypatch):
    """Uniform heat and cooling give a closed-form answer even as the
    local air changes. The prediction can make a full solve a single step."""
    m = _sheet_model(shapely.box(0, 0, 50, 50), max_area=5.0)
    _uniform_heat(m, 0, 0.2)
    m.top.solved_h = np.full(m.mesh.n_nodes, 10.0)
    monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    work = m.exchange_workspace(refactor=True)
    assert work.predict and not m.exchange_workspace(refactor=False).predict
    previous = []
    start = None
    for air in (0.0, 2.0, 3.0, 3.5, 2.0):
        m.top.solved_air_rise = np.full(m.mesh.n_nodes, air)
        got = m.solve(25.0, workspace=work, start=start)
        assert got.converged and abs(got.balance_error_w) < 1e-8
        expected = 25.0 + 0.2 / (20.0 * 0.0025) + 0.5 * air
        assert np.allclose(got.t_nodes, expected, rtol=0, atol=1e-7)
        if air == 3.0:
            assert work.scale == pytest.approx(0.5)
        if air == 3.5:
            assert got.iterations == 1
        start = m.last_rise
        previous.append((start, start.copy(), got.t_nodes, got.t_nodes.copy()))
    assert work.scale == 0.0
    # A different caller's initial value also breaks the chain.
    m.solve(25.0, workspace=work, start=m.last_rise.copy())
    assert work.step is None
    for x, saved, nodes, saved_nodes in previous:
        np.testing.assert_array_equal(x, saved)
        np.testing.assert_array_equal(nodes, saved_nodes)


def test_predicted_start_rotates_two_vectors_and_preserves_both_inputs():
    work = _board().exchange_workspace(refactor=True)
    rng = np.random.default_rng(7126)
    answer = rng.normal(size=work.model.n_unknowns)
    trend = rng.normal(size=answer.shape)
    slots = set()
    for _ in range(7):
        start = answer
        if work.step is not None and work.scale > 0:
            expected = start + work.scale * work.step
            guess = work.predicted_start(start)
            assert guess.tobytes() == expected.tobytes()
            slots.add(guess.ctypes.data)
        answer = start + trend
        trend *= 0.71
        saved = start.copy(), answer.copy()
        work.record_step(start, answer)
        np.testing.assert_array_equal(start, saved[0])
        np.testing.assert_array_equal(answer, saved[1])
        np.testing.assert_array_equal(work.step, answer - start)
    assert len(slots) == 2
    # A caller retaining the trial start as its answer must not lose it.
    guess = work.predicted_start(answer)
    saved = guess.copy()
    work.record_step(answer, guess)
    np.testing.assert_array_equal(guess, saved)
    assert not np.shares_memory(work.step, guess)


def test_solved_body_keeps_radiation_and_skips_the_convection_correlation(monkeypatch):
    m = _board()
    body = m.bodies[0]
    _, rad = m._body_air(body, 70.0, 23.0, 30.0)
    assert rad > 0
    body.solved_g = 0.0123

    def unused(*_args, **_kwargs):
        pytest.fail("Convection has already been solved on the air grid")

    monkeypatch.setattr(fem.Face, "h_conv", unused)
    assert m._body_air(body, 70.0, 23.0, 30.0) == (0.0123, rad)


def test_held_edges_sun_and_hidden_sheets_keep_their_own_temperatures(monkeypatch):
    m = _sheet_model(shapely.box(0, 0, 20, 20), layers=4, max_area=4.0,
                     r_between=[0.001, 0.003, 0.002], radiation=True)
    m.inner_sheets, m.inner_kt = [0, 2, 1], [0.0, 1e-4, 2e-4]
    held = np.flatnonzero(m.mesh.xy[:, 0] < 1e-9)
    m.fixed = [fem.FixedRegion("rail", 1, held, 33.0)]
    _uniform_heat(m, 0, 0.2)
    m.bottom.sun_w_m2 = 375.0
    monkeypatch.setattr(fem, "EXCHANGE_ROWS", 1)
    work = m.exchange_workspace()
    for k in range(2):
        m.bottom.solved_h = np.full(m.mesh.n_nodes, 15.0 + k)
        m.bottom.solved_t_sur = np.full(m.mesh.n_nodes, 20.0 + k)
        m.bottom.solved_air_rise = np.full(m.mesh.n_nodes, 1.0 + k)
        r = m.solve(25.0, workspace=work, start=m.last_rise if k else None)
        assert r.converged and abs(r.balance_error_w) < 1e-8
        assert work.merged is not None and len(work.merged._diag) == m._inner_base()
        assert r.sun_w == pytest.approx(0.15)
        assert np.all(r.t_nodes[1, held] == 33.0)
        assert [len(gap) for gap in r.t_hidden] == m.inner_sheets
        for li, gap in enumerate(r.t_hidden):
            for t, u in zip(gap, m.inner_uids(li), strict=True):
                assert np.array_equal(t, 25.0 + m.last_rise[u])
        r.t_hidden[1][0].fill(-100.0)
        assert m.last_rise.min() > -100.0


@pytest.mark.parametrize("add_on", [False, True])
def test_unchanged_hidden_diagonals_unless_an_add_on_reaches_them(monkeypatch, add_on):
    m = _sheet_model(shapely.box(0, 0, 20, 20), layers=2, max_area=4.0,
                     r_between=[0.003], radiation=True)
    m.inner_sheets, m.inner_kt = [3], [1e-4]
    _uniform_heat(m, 0, 0.45)
    u = m._inner_base()

    class Contact:
        name = "laminate"

        def size(self, model):
            return 0

        def conduction(self, model, base):
            return [], [], []

        def add_heat(self, model, base, heat):
            pass

        def iterate(self, model, base, rise, ambient_c, t_sur, diag, extra, box):
            diag[u] += 0.01

        def report(self, model, base, rise, ambient_c, t_sur):
            return {self.name: 0.01 * rise[u]}, None

    if add_on:
        m.extras.append(Contact())
    monkeypatch.setattr(fem, "EXCHANGE_ROWS", 1)
    monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    work = m.exchange_workspace(refactor=False)
    start = None
    for k in range(3):
        m.top.solved_h = np.linspace(6.0, 12.0 + k, m.mesh.n_nodes)
        m.top.solved_t_sur = np.linspace(19.0 + k, 31.0, m.mesh.n_nodes)
        work.diag.fill(np.nan)
        work.newton.fill(np.nan)
        before = m.solve(start=start, tol_k=1e-7)
        want = m.last_rise.copy()
        after = m.solve(start=start, workspace=work, tol_k=1e-7)
        assert work.merged is not None
        assert len(work.merged._diag) == (m.n_unknowns if add_on else u)
        assert before.converged and after.converged
        assert np.array_equal(m.last_rise, want)
        assert before.routes_w == after.routes_w
        assert abs(after.balance_error_w) < 1e-8
        start = m.last_rise


def test_film_prefix_with_inserted_couplings_and_pattern_changes():
    a = sp.eye(6, format="csr")
    m = fem._Merged(a, fem._diagonal_positions(a), film_rows=3)
    more = sp.csr_matrix(([1.0, 1.0], ([2, 1], [1, 2])), shape=a.shape)
    for w, links in enumerate((None, more, 2 * more, None)):
        d = np.arange(3.0) + w
        got = m.matrix(d, links)
        want = a + sp.diags(np.r_[d, 0.0, 0.0, 0.0])
        if links is not None:
            want += links
        assert np.array_equal(got.toarray(), want.toarray())
        assert len(m._diag) == 3
    with pytest.raises(ValueError, match="Film vector"):
        m.matrix(np.zeros(6), None)
    with pytest.raises(ValueError, match="Film rows"):
        fem._Merged(a, fem._diagonal_positions(a), film_rows=7)


def test_lone_sparse_coupling_is_canonical_and_leaves_the_input_alone():
    a = sp.csr_matrix(([1.0, 2.0, 4.0], [1, 0, 1], [0, 3, 3]), shape=(2, 2))
    merged = fem._sum_sparse([None, a, None], 2)
    assert merged is not None and merged.has_canonical_format
    assert np.array_equal(merged.toarray(), [[2.0, 5.0], [0.0, 0.0]])
    assert a.nnz == 3


@pytest.mark.parametrize("unavailable", [False, True])
def test_parallel_cube_gives_numpy_rounding_and_can_fall_back(monkeypatch, unavailable):
    from fyta.thermal import _exchange

    kelvin = np.random.default_rng(5).uniform(273.15, 670.0, 24_576)
    out = np.empty_like(kelvin)
    _exchange.cube(kelvin, out)
    assert np.array_equal(out, kelvin ** 3)

    def rounded(values, exponent, target):
        if unavailable:
            raise RuntimeError("No compiled power")
        target[:] = np.nextafter(values ** exponent, np.inf)

    monkeypatch.setattr(_exchange, "_power", rounded)
    _exchange._same_cubes.cache_clear()
    try:
        assert not _exchange._same_cubes()
        out.fill(np.nan)
        _exchange.cube(kelvin, out)
        assert np.array_equal(out, kelvin ** 3)
    finally:
        _exchange._same_cubes.cache_clear()


def test_strict_surfaces_keep_numpy_power(monkeypatch):
    from fyta.thermal import _exchange

    m = _board()
    monkeypatch.setattr(fem, "EXCHANGE_ROWS", 1)
    work = m.exchange_workspace(refactor=False)
    m.top.solved_h = np.full(m.mesh.n_nodes, 12.0)

    def unused(*_args):
        pytest.fail("A sensitive flow must always use NumPy's cube")

    monkeypatch.setattr(_exchange, "cube", unused)
    assert m.solve(workspace=work).converged


def test_parallel_exchange_kernels_keep_every_pcg_step():
    from fyta.thermal import _exchange

    rng = np.random.default_rng(2026)
    n = 1234
    a = sp.diags([np.full(n - 1, -0.5), rng.random(n) + 2.0, np.full(n - 1, -0.5)],
                 [-1, 0, 1], format="csr")
    b, x0 = rng.random(n), rng.random(n)
    product = fem._parallel_matvec(a, _exchange)
    assert np.array_equal(product(x0), a @ x0)
    assert np.array_equal(fem._residual(a, b, x0, product, _exchange), b - a @ x0)
    assert _exchange.maximum(b, x0) == np.max(np.abs(b - x0))
    assert _exchange.maximum(x0, fem._EMPTY) == np.max(np.abs(x0))
    invalid = b.copy()
    invalid[12] = np.nan
    assert np.isnan(_exchange.maximum(invalid, x0))

    def precondition(x):
        return x / a.diagonal()

    plain = fem._pcg(a, b, x0, precondition, 1e-9)
    fast = fem._pcg(a, b, x0, precondition, 1e-9, matvec=product, kernels=_exchange)
    assert plain[1] > 1
    assert fast[1:] == plain[1:]
    assert np.array_equal(fast[0], plain[0])
    buffer = np.empty(n)
    residual = np.empty(n)
    product = fem._parallel_matvec(a, _exchange, buffer=buffer, residual=residual)
    assert fem._residual(a, b, x0, product, _exchange) is residual
    assert np.array_equal(residual, b - a @ x0)
    assert product.checked_balance(a.copy(), b, x0) is None
    assert product.checked_balance(a, b.copy(), x0) is None
    assert product.checked_balance(a, b, x0.copy()) is None
    saved = product.checked_balance(a, b, x0)
    residual.fill(np.nan)
    assert saved == float((b - a @ x0).sum())
    assert product.checked_balance(a, b, x0) is None
    fem._residual(a, b, x0, product, _exchange)
    assert product(x0) is buffer
    assert product.checked_balance(a, b, x0) is None
    assert np.array_equal(residual, b - a @ x0)
    repeated = fem._pcg(a, b, x0, precondition, 1e-9, matvec=product, kernels=_exchange)
    assert repeated[1:] == plain[1:]
    assert np.array_equal(repeated[0], plain[0])
    assert not np.shares_memory(repeated[0], buffer)
    assert not np.shares_memory(repeated[0], residual)
    with pytest.raises(ValueError, match="matrix product buffer"):
        product(buffer)
    with pytest.raises(ValueError, match="matrix product buffers"):
        fem._parallel_matvec(a, _exchange, buffer=buffer, residual=buffer)
    with pytest.raises(ValueError, match="matrix product buffer"):
        fem._residual(a, residual, x0, product, _exchange)
    with pytest.raises(ValueError, match="matrix product buffer"):
        fem._parallel_matvec(a, _exchange, residual=a.data[:n])
    for invalid in (np.empty(n - 1), np.empty(n, dtype=np.int32)):
        with pytest.raises(ValueError, match="matrix product buffer"):
            fem._parallel_matvec(a, _exchange, buffer=invalid)


def test_tiny_board_needs_no_compilation_and_preserves_the_starting_vector():
    m = _sheet_model(shapely.box(0, 0, 20, 20), max_area=1000.0, radiation=True)
    _uniform_heat(m, 0, 0.1)
    work = m.exchange_workspace(refactor=False)
    assert work.kernels is None
    m.solve(25.0, workspace=work)
    start = m.last_rise
    initial = start.copy()
    m.bottom.solved_h = np.full(m.mesh.n_nodes, 22.0)
    m.bottom.solved_air_rise = np.full(m.mesh.n_nodes, 1.0)
    got = m.solve(25.0, workspace=work, start=start)
    assert np.array_equal(start, initial)
    assert not np.shares_memory(start, m.last_rise)
    assert got.converged and abs(got.balance_error_w) < 1e-8


def test_new_factor_after_switch_to_solved_air_reuses_the_ordering(monkeypatch):
    monkeypatch.setattr(fem, "_free_memory_mb", lambda: 1e6)
    m = _board()
    work = m.exchange_workspace(refactor=True)
    seed = m.solve(workspace=work)
    if seed.method != "pardiso":
        pytest.skip("PARDISO not installed")
    handle = fem._KEPT[0]
    count = handle.factorisations
    m.top.solved_h = np.full(m.mesh.n_nodes, 50.0)
    result = m.solve(workspace=work, start=m.last_rise)
    assert result.converged
    assert fem._KEPT[0] is handle
    assert (handle.analyses, handle.factorisations) == (1, count + 1)
    m.top.solved_h *= 1.001
    result = m.solve(workspace=work, start=m.last_rise)
    assert result.converged and abs(result.balance_error_w) < 1e-8
    assert (handle.analyses, handle.factorisations) == (1, count + 1)
    fem.release_kept()
    plain = m.solve()
    assert np.max(np.abs(result.t_nodes - plain.t_nodes)) < 1e-3


def test_changed_worker_limit_releases_the_retained_factor(monkeypatch):
    """Even the identity shortcut on an unchanged sparse pattern must
    respect a different oneMKL limit on the calling thread."""
    limit = 8
    monkeypatch.setattr(fem, "_mkl_workers", lambda ps: limit)
    monkeypatch.setattr(fem, "_free_memory_mb", lambda: 1e6)
    m = _board()
    work = m.exchange_workspace(refactor=False)
    first = m.solve(workspace=work)
    if first.method != "pardiso":
        pytest.skip("PARDISO not installed")
    handle = fem._KEPT[0]
    same = m.solve(workspace=work)
    assert np.array_equal(same.t_nodes, first.t_nodes)
    assert fem._KEPT[0] is handle
    limit = 4
    changed = m.solve(workspace=work)
    assert fem._KEPT[0] is not handle and not handle.factorised
    assert np.array_equal(changed.t_nodes, first.t_nodes)


def test_worker_limit_changed_after_analysis(monkeypatch):
    """Ahead analysis may have run on a thread with a different limit."""
    limit = 8
    phases = []
    monkeypatch.setattr(fem, "_new_pardiso", lambda mtype: object())
    monkeypatch.setattr(fem._Pardiso, "_call", lambda self, phase: phases.append(phase))
    monkeypatch.setattr(fem, "_mkl_workers", lambda ps: limit)
    a = sp.eye(3, format="csr")
    handle = fem._Pardiso()
    try:
        handle.analyse(a.indptr, a.indices)
        limit = 4
        handle.factorize(a)
        assert (handle.analyses, handle.factorisations) == (2, 1)
        assert phases == [11, -1, 11, 22]
    finally:
        handle.release()


def test_a_cold_solve_after_draft_reuses_only_the_ordering(monkeypatch):
    """An air-grid preconditioner can change the first strict solve's
    numerical path enough to alter the following convective feedback."""
    monkeypatch.setattr(fem, "_free_memory_mb", lambda: 1e6)
    m = _board()
    seed = m.solve(workspace=m.exchange_workspace(refactor=False))
    if seed.method != "pardiso":
        pytest.skip("PARDISO not installed")
    handle = fem._KEPT[0]
    assert not handle.from_air
    m.top.solved_h = np.linspace(20.0, 35.0, m.mesh.n_nodes)
    work = m.exchange_workspace(refactor=True)
    m.solve(workspace=work, start=m.last_rise, preview=True, max_iter=1)
    assert handle.from_air
    count = handle.factorisations
    m.top.solved_h = None
    restored = m.solve(workspace=m.exchange_workspace(refactor=False))
    assert restored.converged and np.array_equal(restored.t_nodes, seed.t_nodes)
    assert fem._KEPT[0] is handle and not handle.from_air
    assert (handle.analyses, handle.factorisations) == (1, count + 1)
    # The normal reuse of a correlation matrix survives the mode switch.
    m.solve()
    assert (handle.analyses, handle.factorisations) == (1, count + 1)


def test_cold_air_solve_starts_on_its_own_matrix_after_a_correlation_run(monkeypatch):
    monkeypatch.setattr(fem, "_free_memory_mb", lambda: 1e6)
    m = _board()
    if m.solve().method != "pardiso":
        pytest.skip("PARDISO not installed")
    handle = fem._KEPT[0]
    assert not handle.from_air
    count = handle.factorisations
    m.top.h_fixed += 2.0
    # The existing preconditioner can still serve a stable natural run.
    stable = m.solve(workspace=m.exchange_workspace(refactor=True))
    assert stable.converged and handle.factorisations == count
    seed = m.solve(workspace=m.exchange_workspace(refactor=False))
    assert fem._KEPT[0] is handle and not handle.from_air
    assert (handle.analyses, handle.factorisations) == (1, count + 1)
    # Equal values let the next coupled solve reuse even the numbers.
    same = m.solve(workspace=m.exchange_workspace(refactor=False))
    assert handle.factorisations == count + 1
    fem.release_kept()
    clean = m.solve(workspace=m.exchange_workspace(refactor=False))
    assert seed.converged and same.converged and clean.converged
    assert np.array_equal(seed.t_nodes, same.t_nodes)
    assert np.array_equal(seed.t_nodes, clean.t_nodes)


def test_strict_live_seed_uses_only_its_own_retained_factor(monkeypatch):
    import pickle

    monkeypatch.setattr(fem, "_free_memory_mb", lambda: 1e6)
    m = _board()
    first = m.exchange_workspace(refactor=False)
    if m.solve(workspace=first).method != "pardiso":
        pytest.skip("PARDISO not installed")
    handle = fem._KEPT[0]
    assert handle.factor_token is first.factor_token
    count = handle.factorisations

    def repeat(token):
        m.top.h_fixed += 1.0
        work = m.exchange_workspace(refactor=False)
        work.start_factor_token = token
        assert m.solve(workspace=work).converged
        assert fem._KEPT[0] is handle and handle.factor_token is work.factor_token
        return work.factor_token

    current = repeat(first.factor_token)
    assert handle.factorisations == count
    # The original result is stale even though it shares this handle.
    repeat(first.factor_token)
    assert handle.factorisations == count + 1
    # A saved result cannot restore the live token's identity.
    token = repeat(pickle.loads(pickle.dumps(handle.factor_token)))
    assert handle.factorisations == count + 2
    assert current is not token
    # An intervening correlations solve breaks the link to the air.
    assert m.solve().converged and handle.factor_token is None
    count = handle.factorisations
    repeat(token)
    assert handle.factorisations == count + 1


def test_draft_preview_never_claims_a_finished_board_and_keeps_the_sink(monkeypatch):
    """The air reads sink heat in the exchange before a grid conductance
    is available. A settled preview still has to be solved in full."""
    m = _board()
    m.sinks = [fem.SinkNode("U1", 0, air=lambda *_t: (0.1, 0.0, 0.0, "rated"),
                            link=lambda _g: 0.8)]
    monkeypatch.setattr(fem, "EXCHANGE_ROWS", 1)
    work = m.exchange_workspace()
    with pytest.raises(ValueError, match="workspace"):
        m.solve(max_iter=1, preview=True)
    with pytest.raises(ValueError, match="max_iter"):
        m.solve(workspace=work, preview=True)
    old = m.solve(25.0, workspace=work)
    m.top.solved_h = np.full(m.mesh.n_nodes, 12.0)
    m.top.solved_air_rise = np.full(m.mesh.n_nodes, 1.0)
    steps = []
    original = fem.ThermalModel._solve_step

    def trace(*args, **kwargs):
        steps.append(kwargs.get("finish", False))
        return original(*args, **kwargs)

    monkeypatch.setattr(fem.ThermalModel, "_solve_step", staticmethod(trace))
    for _ in range(4):
        draft = m.solve(25.0, max_iter=1, start=m.last_rise, workspace=work, preview=True)
        assert not draft.converged and draft.iterations == 1
        assert draft.info["preview"] and not draft.routes_w and not draft.h_nodes
        assert np.isnan(draft.balance_error_w)
        assert np.isfinite(draft.t_nodes).all() and draft.parts.keys() == old.parts.keys()
        assert np.isfinite(draft.bodies_c["U1"])
        assert draft.sinks["U1"].heat_w == pytest.approx((draft.sinks["U1"].t_c - 25.0) * 0.1)
    assert steps == [False] * 4
    result = m.solve(25.0, workspace=work, start=m.last_rise)
    assert steps[-1] and result.converged
    assert result.routes_w and result.h_nodes and not result.info.get("preview")
    assert abs(result.balance_error_w) < 1e-8
    ordinary = m.solve(25.0, workspace=work, start=m.last_rise, max_iter=1)
    assert steps[-1] and ordinary.routes_w and abs(ordinary.balance_error_w) < 1e-8


def test_exchange_can_use_scipy_without_a_pardiso_handle(monkeypatch):
    def no_pardiso(_mtype):
        raise ImportError

    monkeypatch.setattr(fem, "_new_pardiso", no_pardiso)
    m = _board()
    work = m.exchange_workspace()
    m.solve(workspace=work)
    m.top.solved_h = np.full(m.mesh.n_nodes, 10.0)
    hot = m.solve(workspace=work, start=m.last_rise)
    m.top.solved_h *= 2.0
    cold = m.solve(workspace=work, start=m.last_rise)
    assert hot.converged and cold.converged
    assert hot.method == cold.method == "superlu"
    assert cold.t_max_c < hot.t_max_c
    assert abs(cold.balance_error_w) < 1e-8


def test_solved_air_analysis_without_pardiso(monkeypatch):
    from fyta.analysis import run_analysis
    from fyta.copper import build_copper
    from fyta.project_file import ProjectFile
    from fyta.settings import ThermalSettings
    from fyta.thermal import build
    from tests.jedec_board import jedec_board

    def no_pardiso(_mtype):
        raise ImportError

    monkeypatch.setattr(fem, "_new_pardiso", no_pardiso)
    # Keep this backend check small even with the device's local refinement.
    monkeypatch.setattr(build, "NEAR_HEAT_TRIANGLES", 1200)
    package = "TO-263 (D2PAK)"
    board = jedec_board(package)
    project = ProjectFile()
    project.parts = {"U1": {"power_w": 2.0, "package": package}}
    settings = ThermalSettings(air_model="solved", air_device="cpu", air_nest=False,
                               mesh_max_area_mm2=40, air_fine_mm=1.5, air_max_mm=12,
                               air_max_iterations=50)
    shapes = build_copper(board).shapes

    def run(keep):
        monkeypatch.setattr(fem, "KEEP_FACTOR", keep)
        out = run_analysis(board, shapes, project, settings=settings)
        assert out.air is not None and out.air.exchanges >= 2
        grid = out.air.grid
        board_id = next(k for k, solid in enumerate(grid.solids) if solid.name == "board")
        assert np.any(grid.owner == board_id)
        assert out.result.method == "superlu" and out.result.converged
        assert not out.result.info.get("preview") and not fem._KEPT
        assert not out.result.info.get("report_pending")
        assert set(out.result.h_nodes) == {"top", "bottom"}
        assert len(out.result.t_hidden) == len(out.result.t_nodes) - 1
        assert "top convection" in out.result.routes_w
        assert abs(out.result.balance_error_w) < 1e-7
        return out.result.t_nodes

    assert np.max(np.abs(run(False) - run(True))) < 1e-3


def test_sparse_pattern_key_requires_the_same_rows_and_columns():
    a = sp.eye(4, format="csr")
    merged = fem._Merged(a, fem._diagonal_positions(a))
    d = np.zeros(4)
    merged.matrix(d, None)
    plain = merged.pattern
    assert plain is not None
    merged.matrix(d + 1.0, None)
    assert merged.pattern is plain
    link = sp.csr_matrix(([2.0, 2.0], ([1, 2], [2, 1])), shape=a.shape)
    merged.matrix(d, link)
    with_link = merged.pattern
    assert with_link is not None and with_link is not plain
    merged.matrix(d, 0.5 * link)
    assert merged.pattern is with_link
    other = sp.csr_matrix(([2.0, 2.0], ([1, 3], [3, 1])), shape=a.shape)
    merged.matrix(d, other)
    assert merged.pattern is not with_link
    merged.matrix(d, None)
    assert merged.pattern is not with_link


def test_native_pcg_leaves_start_alone_even_when_it_needs_no_steps():
    from fyta.thermal import _exchange

    n = 384
    a = sp.eye(n, format="csr")
    product = fem._parallel_matvec(a, _exchange)
    b = np.linspace(1.0, 2.0, n)
    for start in (b.copy(), np.zeros(n)):
        before = start.copy()
        got, steps, reached, tight = fem._pcg(a, b, start, np.copy, 1e-9,
                                               matvec=product, kernels=_exchange)
        assert reached and tight and steps == int(not before.any())
        assert np.array_equal(b, got) and np.array_equal(start, before)
        assert not np.shares_memory(start, got)


def test_refresh_needs_repeated_expensive_first_corrections():
    work = _board().exchange_workspace(refactor=True)
    work.refactor = False
    factor = {"pardiso": object()}
    for steps in (2, 2, 1, 2):
        work.first_correction(dict(factor, backsubs=steps))
        assert not work.refactor
    work.first_correction(dict(factor, backsubs=3))
    assert work.refactor
    work.refactor = False
    work.first_correction(dict(factor, factorised=1, backsubs=1))
    for _ in range(3):
        work.first_correction(dict(factor, backsubs=2))
        assert not work.refactor
    work.first_correction(dict(factor, backsubs=2))
    assert work.refactor
    work.refactor = False
    for _ in range(5):
        work.first_correction({"backsubs": 3})
    assert not work.refactor


def test_known_diagonal_builds_the_same_upper_triangle_and_is_consumed(monkeypatch):
    """Use the analysis map without loading MKL. A changed pattern must
    ignore the original diagonal even when the dimensions match."""
    monkeypatch.setattr(fem, "_new_pardiso", lambda _mtype: object())
    monkeypatch.setattr(fem._Pardiso, "_call", lambda *_args: np.empty(0))
    diag = sp.eye(73, format="csr")
    handle = fem._Pardiso(fem._diagonal_positions(diag))
    for a in (diag, (diag + sp.random(73, 73, density=0.15, random_state=73)).tocsr()):
        a.sort_indices()
        handle.analyse(a.indptr, a.indices)
        row = np.repeat(np.arange(73), np.diff(a.indptr))
        mask = a.indices >= row
        assert np.array_equal(handle._upper, np.flatnonzero(mask))
        assert handle._ia is not None and handle._ja is not None
        assert np.array_equal(handle._ia, np.r_[1, 1 + np.cumsum(np.bincount(row[mask]))])
        assert np.array_equal(handle._ja, 1 + a.indices[mask])
        assert handle._first_diag is None


@pytest.mark.parametrize(("stable", "free_mb", "expected_factors"),
                         [(True, 1e6, 2), (False, 1e6, 4), (True, 0.0, 4)])
def test_superlu_reuse_needs_a_stable_model_and_free_memory(
        monkeypatch, stable, free_mb, expected_factors):
    import scipy.sparse.linalg as spla

    def no_pardiso(_mtype):
        raise ImportError

    seen = []

    def record(a):
        seen.append(a.shape)
        return spla.splu(a).solve

    monkeypatch.setattr(fem, "_new_pardiso", no_pardiso)
    monkeypatch.setattr(fem, "_free_memory_mb", lambda: free_mb)
    monkeypatch.setattr(spla, "factorized", record)
    m = _board()
    work = m.exchange_workspace(refactor=stable)
    result = m.solve(workspace=work)
    assert result.method == "superlu"
    for k in range(3):
        m.top.solved_h = np.full(m.mesh.n_nodes, 20.0 + k)
        result = m.solve(start=m.last_rise, workspace=work)
        assert result.converged and abs(result.balance_error_w) < 1e-8
    assert len(seen) == expected_factors
    plain = m.solve()
    assert np.max(np.abs(result.t_nodes - plain.t_nodes)) < 1e-3
    if work.lu is not None:
        old = work.lu
        work.merged = None
        m.solve(workspace=work, start=m.last_rise)
        assert work.lu is not None and work.lu[0] is not old[0] and work.lu[1] is not old[1]


@pytest.mark.parametrize("fail", [False, True])
def test_superlu_symmetric_order_keeps_pivoting_and_a_fallback(monkeypatch, fail):
    import scipy.sparse.linalg as spla

    def no_pardiso(_mtype):
        raise ImportError

    original = spla.splu
    seen = []

    def ordered(a, **kwargs):
        seen.append(kwargs)
        if fail:
            raise RuntimeError("No symmetric factor")
        return original(a, **kwargs)

    def ordinary(a):
        seen.append("ordinary")
        return original(a).solve

    monkeypatch.setattr(fem, "_new_pardiso", no_pardiso)
    monkeypatch.setattr(fem, "SUPERLU_ORDER_ROWS", 1)
    monkeypatch.setattr(spla, "splu", ordered)
    monkeypatch.setattr(spla, "factorized", ordinary)
    m = _board()
    warm = m.solve(workspace=m.exchange_workspace(refactor=True))
    assert seen[0] == {"permc_spec": "MMD_AT_PLUS_A", "options": {"SymmetricMode": True}}
    assert seen[1:] == (["ordinary"] if fail else [])
    seen.clear()
    strict = m.solve(workspace=m.exchange_workspace(refactor=False))
    assert seen == ["ordinary"]
    assert warm.converged and strict.converged
    assert np.max(np.abs(warm.t_nodes - strict.t_nodes)) < 1e-8
    assert abs(warm.balance_error_w) < 1e-8


def test_preview_keeps_the_full_calculation_with_held_nodes():
    m = _board()
    m.fixed = [fem.FixedRegion("rail", 0, np.array([0]), 32.0)]
    work = m.exchange_workspace(refactor=False)
    m.solve(workspace=work)
    m.top.solved_h = np.full(m.mesh.n_nodes, 12.0)
    draft = m.solve(workspace=work, start=m.last_rise, preview=True, max_iter=1)
    assert draft.info["preview"] and not draft.converged
    assert draft.routes_w and draft.h_nodes and abs(draft.balance_error_w) < 1e-8
    assert draft.t_nodes[0, 0] == 32.0
