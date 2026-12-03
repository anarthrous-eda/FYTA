"""HETA's junction temperature on a JEDEC JESD51-7 (2s2p) board in still air
against the data sheets' theta_JA (docs/validation.md, "JEDEC theta_JA").

This checks the whole chain - board model, convection, radiation and the
two-resistor package model - against the vendors' own detailed simulations
of the same board. It is not a closed-form check: the land patterns and the
planes' depth are approximations (tests/jedec_board.py), and the
two-resistor model alone is typically 10-30 % off. The tolerances are what
docs/validation.md records, with a little room.
"""
from __future__ import annotations

import pytest

from tests.jedec_board import theta_ja


@pytest.mark.parametrize("package", ["SOT-23-5", "SOIC-8", "TSSOP-14", "SOT-223"])
def test_leaded_packages_within_25_percent(package):
    got, sheet, level = theta_ja(package)
    assert level == "FEM + 2R"
    assert got == pytest.approx(sheet, rel=0.25)


def test_exposed_pad_path_beats_all_pads_on_powerpad():
    """HTSSOP-16 PowerPAD with JESD51-5 vias: joining the junction to the
    exposed pad through theta_JC(bottom) lands near the data sheet; joining it
    to every pad through theta_JB does not."""
    ep, sheet, level = theta_ja("HTSSOP-16 PowerPAD")
    pads, _, level_pads = theta_ja("HTSSOP-16 PowerPAD", exposed_pad_path=False)
    assert level == "FEM + 2R (exposed pad)" and level_pads == "FEM + 2R"
    assert ep == pytest.approx(sheet, rel=0.10)
    assert abs(ep / sheet - 1) < abs(pads / sheet - 1)


def test_qfn_within_25_percent():
    got, sheet, _ = theta_ja("VQFN-20 5x5")
    assert got == pytest.approx(sheet, rel=0.25)
