"""The air's properties at its own temperature, insulated and next-board
faces, and a body radiating to what it sees (docs/vented-chassis-check.md)."""
from __future__ import annotations

import numpy as np
import pytest

from fyta.cfd import fv3d
from fyta.cfd.fv2d import Fluid
from fyta.cfd.region import FACE_KINDS, INSULATED, NEXT_BOARD, AirRegion


def test_air_properties_follow_its_temperature():
    fl = Fluid.air(25.0, g=(0.0, 0.0, -9.81))
    T = np.array([25.0, 85.0, 125.0])
    tb, mu, k = fv3d.air_properties(T, fl)
    assert tb[0] == pytest.approx(25.0) and mu[0] == pytest.approx(fl.mu)
    assert k[0] == pytest.approx(fl.k)
    # Sutherland: air at 85 C is about 15 % more viscous than at 25 C
    # (Incropera Table A.4: 18.4e-6 -> 20.9e-6 Pa s from 300 to 350 K)
    assert mu[1] / mu[0] == pytest.approx(1.15, abs=0.03)
    assert k[1] / k[0] == pytest.approx(1.15, abs=0.04)
    # the exact lift: (rho_ref - rho) g = rho_ref g (1 - T_ref / T)
    tr, ta = 298.15, 358.15
    assert (tb[1] - 25.0) * fl.beta == pytest.approx(1.0 - tr / ta)


def test_variable_properties_lower_a_hot_chimneys_flow():
    """A heated vertical channel: with the air's properties at its own
    temperature it moves less air (more viscous, less lift per degree), the
    same as without at a small rise."""
    def run(dt: float, vp: bool) -> float:
        fl = Fluid.air(20.0, g=(0.0, -9.80665, 0.0))
        nx, ny, nz = 10, 30, 1
        xf = np.linspace(0, 0.01, nx + 1)
        yf = np.linspace(0, 0.1, ny + 1)
        zf = np.array([0.0, 0.01])
        S = fv3d.Side3D
        sides = [S.uniform((ny, nz), fv3d.WALL, t=20.0 + dt, t_fixed=True),
                 S.uniform((ny, nz), fv3d.WALL, t=20.0 + dt, t_fixed=True),
                 S.uniform((nx, nz), fv3d.OPENING, t=20.0),
                 S.uniform((nx, nz), fv3d.OPENING, t=20.0),
                 S.uniform((nx, ny), fv3d.SYMMETRY), S.uniform((nx, ny), fv3d.SYMMETRY)]
        cs = fv3d.Case3D(xf, yf, zf, fl, sides)
        r = fv3d.solve(cs, max_iter=1500, tol=1e-7, variable_properties=vp)
        return float(r.v[:, -1, 0].mean())
    hot_fixed, hot_var = run(80.0, False), run(80.0, True)
    assert hot_var < 0.95 * hot_fixed
    assert run(2.0, True) == pytest.approx(run(2.0, False), rel=0.02)


def test_new_face_kinds_are_kept():
    assert INSULATED in FACE_KINDS and NEXT_BOARD in FACE_KINDS
    fallback = AirRegion((10.0,) * 6, ("opening",) * 6)
    r = AirRegion.from_dict({"faces": {"above": "next_board", "left": "insulated"}}, fallback)
    assert r.face("above") == NEXT_BOARD and r.face("left") == INSULATED


def test_a_stacked_board_runs_warmer_than_one_in_open_air_and_balances():
    """The vented module's middle board (studies/vented_chassis) on a coarse
    grid: its channel's far side is the next board, so it runs far warmer
    than the same board alone in open air, and the heat balances."""
    from fyta.analysis import run_analysis
    from fyta.copper import build_copper
    from studies.vented_chassis import case as c
    b = c.board()
    shapes = build_copper(b).shapes
    st = c.settings(fine_mm=2.0, max_mm=8.0)
    st.air_max_iterations = 600
    a = run_analysis(b, shapes, None, settings=st, part_setups=c.part_setups(0.33),
                     detail=lambda _t: None)
    assert abs(a.result.balance_error_w) < 1e-6
    stacked = float(np.mean(a.result.t_nodes[0]))
    # the bodies radiate to what they see: the next board, not the room
    assert a.result.routes_w["part case radiation"] < 0.1 * 13.2
    assert a.model.bottom.solved_h is not None and float(a.model.bottom.solved_h.max()) > 0
    open_air = c.region()
    open_air["faces"] = dict.fromkeys(open_air["faces"], "opening")
    open_air["clear_mm"] = dict.fromkeys(open_air["clear_mm"], 40.0)
    st2 = c.settings(fine_mm=2.0, max_mm=8.0)
    st2.air_region = open_air
    st2.air_max_iterations = 600
    a2 = run_analysis(b, shapes, None, settings=st2, part_setups=c.part_setups(0.33),
                      detail=lambda _t: None)
    assert stacked > float(np.mean(a2.result.t_nodes[0])) + 10.0
