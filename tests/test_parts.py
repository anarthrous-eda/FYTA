"""Part power and package resolution, with origins."""
from __future__ import annotations

import pytest

from fyta.parts import (
    FROM_DESIGN,
    FROM_GUESS,
    FROM_LIBRARY,
    FROM_USER,
    PartSetup,
    guess_package,
    parse_quantity,
    resolve_part,
)


@pytest.mark.parametrize("text,unit,value", [
    ("0.5", "W", 0.5), ("500mW", "W", 0.5), ("1.2 W", "W", 1.2), ("2,5W", "W", 2.5),
    ("45", "C/W", 45.0), ("45C/W", "C/W", 45.0), ("45 °C/W", "C/W", 45.0),
    ("45K/W", "C/W", 45.0), ("125", "C", 125.0), ("125 °C", "C", 125.0),
    ("abc", "W", None), ("5V", "W", None), ("3A", "C/W", None),
])
def test_parse_quantity(text, unit, value):
    got = parse_quantity(text, unit)
    assert got == (pytest.approx(value) if value is not None else None)


@pytest.mark.parametrize("fp,key", [
    ("SOIC-8_3.9x4.9mm_P1.27mm", "SOIC-8"),
    ("SOT-23", "SOT-23-3"),
    ("SOT-23-5", "SOT-23-5"),
    ("TO-263-3_TabPin2", "TO-263 (D2PAK)"),
    ("test_connector_footprint", None),
    ("R0603", None),
])
def test_guess_package(fp, key):
    assert guess_package(fp) == key


def test_origins_user_beats_design_beats_library():
    params = {"FYTA_POWER": "250mW", "FYTA_THETA_JB": "20", "FYTA_PACKAGE": "SOIC-8"}
    r = resolve_part("U1", "SOIC-8", "TOP", True, params, PartSetup(theta_jc=10.0))
    assert (r.power_w, r.power_from) == (0.25, FROM_DESIGN)
    assert (r.theta_jc, r.theta_jc_from) == (10.0, FROM_USER)
    assert (r.theta_jb, r.theta_jb_from) == (20.0, FROM_DESIGN)
    assert r.package is not None and r.package_from == FROM_DESIGN
    assert (r.tj_max_c, r.tj_max_from) == (150.0, FROM_LIBRARY)
    assert r.two_resistor and r.dissipates


def test_guessed_package_values_are_marked_guessed():
    r = resolve_part("U2", "SOIC-8_3.9x4.9mm", "TOP", True, {}, None)
    assert r.package_from == FROM_GUESS
    assert r.theta_jc_from == FROM_GUESS
    assert r.power_w is None and not r.dissipates


def test_generic_power_parameter_is_not_read():
    """A 'Power' parameter is a rating, not a dissipation."""
    r = resolve_part("R1", "R0603", "TOP", True, {"Power": "0.1W"}, None)
    assert r.power_w is None


def test_bad_parameter_is_noted():
    r = resolve_part("U3", "X", "TOP", True, {"FYTA_POWER": "lots"}, None)
    assert r.power_w is None and r.notes


def test_setup_round_trip():
    s = PartSetup(power_w=1.5, package="SOT-223", excluded=True)
    assert PartSetup.from_dict(s.to_dict()) == s
    assert PartSetup().is_empty()
