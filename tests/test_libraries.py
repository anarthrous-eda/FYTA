"""Every library value is sourced (PLAN section 8: source every constant)."""
from __future__ import annotations

import pytest

from fyta.thermal import materials as mt


def test_every_material_has_a_source():
    for lib in (mt.dielectrics(), mt.conductors(), mt.emissivities(), mt.coin_materials()):
        assert lib
        for name, entry in lib.items():
            assert len(entry.source) > 20, name


def test_defaults_exist():
    assert mt.DEFAULT_DIELECTRIC in mt.dielectrics()
    assert mt.DEFAULT_SOLDERMASK in mt.dielectrics()
    assert mt.DEFAULT_CONDUCTOR in mt.conductors()
    assert mt.DEFAULT_COIN in mt.coin_materials()
    assert mt.DEFAULT_EMISSIVITY in mt.emissivities()
    assert mt.DEFAULT_PACKAGE_EMISSIVITY in mt.emissivities()


def test_generic_values_are_marked_as_assumptions():
    assert mt.dielectrics()[mt.DEFAULT_DIELECTRIC].assumption
    assert mt.emissivities()[mt.DEFAULT_EMISSIVITY].assumption


def test_packages_sourced_and_plausible():
    pk = mt.packages()
    assert len(pk) >= 15
    for name, p in pk.items():
        assert p.source.startswith(p.example_part) and "http" in p.source, name
        assert p.body_mm[0] > 0 and p.body_mm[1] > 0
        for v in (p.theta_ja, p.theta_jc_top, p.theta_jb):
            assert v is None or 0.1 < v < 500, name
        assert p.tj_max_c in (85, 125, 150), name
    assert sum(p.two_resistor for p in pk.values()) >= 15


@pytest.mark.parametrize("name", ["SOIC-8", "VQFN-16 3x3", "TO-263 (D2PAK)"])
def test_known_package_rows(name):
    """Spot checks against the data sheets' Thermal Information tables."""
    p = mt.packages()[name]
    expect = {"SOIC-8": (124.7, 66.9, 67.9), "VQFN-16 3x3": (45, 53.6, 17.4),
              "TO-263 (D2PAK)": (41.3, 44.1, 24.2)}[name]
    assert (p.theta_ja, p.theta_jc_top, p.theta_jb) == expect
