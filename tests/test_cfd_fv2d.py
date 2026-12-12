"""The phase-0 air solver prototype (fyta.cfd.fv2d) against published answers,
on coarse grids so the tests stay quick (the study, studies/cfd_engine, runs
the fine ones)."""
from __future__ import annotations

import numpy as np
import pytest

from fyta.cfd import fv2d
from fyta.cfd.fv2d import WALL, Case2D, Fluid, Side
from studies.cfd_engine import cases


def test_cavity_ra_1e4_matches_de_vahl_davis():
    res = fv2d.solve(cases.cavity(1e4, 32), max_iter=2000)
    assert res.converged
    m = cases.cavity_metrics(res, 1e4)
    ref = cases.DE_VAHL_DAVIS[1e4]
    assert m.nu_flux == pytest.approx(ref["nu"], rel=0.01)
    assert m.u_max == pytest.approx(ref["u_max"], rel=0.02)
    assert m.v_max == pytest.approx(ref["v_max"], rel=0.02)
    assert abs(m.balance) < 1e-9


def test_pure_conduction_through_a_solid_slab():
    """No gravity, a solid wall between two fixed temperatures: the heat is
    k dT / L exactly, whatever the air beside it does."""
    n = 20
    f = np.linspace(0.0, 0.01, n + 1)
    fl = Fluid(rho=1.2, mu=1.8e-5, cp=1006.0, k=0.026)
    cs = Case2D(f.copy(), f.copy(), fl,
                west=Side.uniform(n, WALL, t=50.0, t_fixed=True),
                east=Side.uniform(n, WALL, t=20.0, t_fixed=True),
                south=Side.uniform(n, WALL), north=Side.uniform(n, WALL))
    cs.set_solid(-1.0, 1.0, -1.0, 1.0, k=5.0)          # the whole box solid
    res = fv2d.solve(cs, max_iter=50)
    q = res.boundary_heat()
    assert -q["west"].sum() == pytest.approx(5.0 * 30.0 / 0.01 * 0.01, rel=1e-9)
    assert np.allclose(res.u, 0.0) and np.allclose(res.v, 0.0)


def test_heated_part_in_a_sealed_box_balances():
    cs, board, part = cases.board_in_box(cell=0.0008)
    res = fv2d.solve(cs, max_iter=1500, tol=1e-5)
    assert res.converged
    q = res.boundary_heat()
    assert sum(v.sum() for v in q.values()) == pytest.approx(cases.BOX["power"], rel=1e-6)
    assert res.T[part].max() > res.T[board].mean() > cases.BOX["t_wall"]
