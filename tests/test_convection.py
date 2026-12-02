"""Air properties and the convection / radiation coefficients."""
from __future__ import annotations

import pytest

from heta.thermal.air import TABLE_A4_AIR, air_properties
from heta.thermal.convection import (
    FACE_DOWN,
    FACE_UP,
    FACE_VERTICAL,
    churchill_chu_nu,
    forced_h,
    natural_h,
    radiation_h,
)


@pytest.mark.parametrize("row", TABLE_A4_AIR)
def test_air_rows_are_self_consistent(row):
    """nu = mu / rho, alpha = k / (rho cp), Pr = nu / alpha: a mistyped digit
    breaks one of these."""
    _t, rho, cp, mu, nu, k, alpha, pr = row
    assert mu * 1e-7 / rho == pytest.approx(nu * 1e-6, rel=0.01)
    assert k * 1e-3 / (rho * cp * 1e3) == pytest.approx(alpha * 1e-6, rel=0.01)
    assert nu / alpha == pytest.approx(pr, rel=0.01)


def test_air_interpolates_and_clamps():
    a = air_properties(325.0)
    assert a.k == pytest.approx(0.5 * (26.3e-3 + 30.0e-3))
    assert not a.clamped
    assert air_properties(500.0).clamped


def test_churchill_chu_hand_value():
    """Ra = 1e6, Pr = 0.71, worked by hand from eq. 9.26:
    (0.492/0.71)^(9/16) = 0.81357; 1.81357^(8/27) = 1.19289;
    0.825 + 0.387 * 10 / 1.19289 = 4.0692; squared 16.558."""
    assert churchill_chu_nu(1e6, 0.71) == pytest.approx(16.558, rel=1e-3)


@pytest.mark.parametrize("ra", [1e3, 1e4, 1e5, 1e6, 1e7])
def test_churchill_chu_close_to_its_laminar_form(ra):
    """Eq. 9.26 and the laminar eq. 9.27 agree within 7 % over the board
    range Ra 1e3 - 1e7 (measured: -4.1, -6.7, -6.2, -2.3, +5.5 %; they part
    to +17 % by 1e8)."""
    pr = 0.71
    lam = 0.68 + 0.670 * ra ** 0.25 / (1 + (0.492 / pr) ** (9 / 16)) ** (4 / 9)
    assert churchill_chu_nu(ra, pr) == pytest.approx(lam, rel=0.08)


def test_natural_h_typical_board_values():
    """A 100 mm board 30 K over 25 deg C air: the coefficients land in the
    few-W/m^2K range the plan quotes (5-8 for natural convection), with the
    hot face up larger than the hot face down."""
    v = natural_h(FACE_VERTICAL, 55.0, 25.0, 0.1)
    up = natural_h(FACE_UP, 55.0, 25.0, 0.025)
    down = natural_h(FACE_DOWN, 55.0, 25.0, 0.025)
    assert 3.0 < v.h < 8.0
    assert 3.0 < up.h < 10.0
    assert down.h < up.h
    assert not v.extrapolated


def test_cold_face_up_behaves_as_hot_face_down():
    a = natural_h(FACE_UP, 15.0, 25.0, 0.025)
    b = natural_h(FACE_DOWN, 35.0, 25.0, 0.025)
    assert "down" in a.correlation
    assert a.h == pytest.approx(b.h, rel=0.05)


def test_forced_h_laminar():
    """1 m/s over 100 mm: Re ~ 6000, laminar; h a little above 10."""
    f = forced_h(1.0, 40.0, 25.0, 0.1)
    assert f.rayleigh == pytest.approx(1.0 * 0.1 / air_properties(305.65).nu)
    assert 8.0 < f.h < 15.0


def test_radiation_same_order_as_natural_convection():
    """The plan's claim (radiation comparable with natural convection at
    board temperatures), checked: eps 0.9, 60 deg C face in 25 deg C air."""
    hr = radiation_h(0.9, 60.0, 25.0)
    assert hr == pytest.approx(6.44, abs=0.05)
    hc = natural_h(FACE_VERTICAL, 60.0, 25.0, 0.1).h
    assert 0.5 < hr / hc < 2.0
