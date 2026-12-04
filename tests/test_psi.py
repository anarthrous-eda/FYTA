"""FYTA's as-mounted psi_JB and psi_JT on a JEDEC JESD51-7 board in still air
against the data sheets' (docs/validation.md, "ΨJB and ΨJT on the same
board"). psi_JB of a leaded part is read on the lead's pad at the middle of
the package's longest side, where JESD51-8 puts the thermocouple; it should
land near the data sheet. psi_JT is only checked for its size: the
two-resistor model's case node runs almost at the junction's temperature.
"""
from __future__ import annotations

import pytest

from fyta.analysis import run_analysis
from fyta.copper import build_copper
from fyta.settings import ThermalSettings
from fyta.thermal import materials as mt
from fyta.thermal.build import BOARD_REF_BOARD, BOARD_REF_PAD, board_reference_points
from tests.jedec_board import jedec_board


def _row(package: str):
    pkg = mt.packages()[package]
    assert pkg.theta_ja is not None
    board = jedec_board(package)
    settings = ThermalSettings(ambient_c=25.0, orientation="horizontal", h_mode="natural",
                               radiation=True)
    a = run_analysis(board, build_copper(board).shapes, None, settings=settings,
                     part_setups={"U1": {"power_w": 40.0 / pkg.theta_ja, "package": package}})
    (row,) = a.part_rows
    return row, pkg


@pytest.mark.parametrize("package", ["SOIC-8", "TSSOP-14", "SOT-23-6"])
def test_psi_jb_of_leaded_packages_near_data_sheet(package):
    row, pkg = _row(package)
    assert row.board_edge_on == BOARD_REF_PAD
    assert row.psi_jb_sheet == pkg.psi_jb
    assert row.psi_jb == pytest.approx(pkg.psi_jb, rel=0.20)
    # The definition: the junction over the reference board point.
    assert row.psi_jb == pytest.approx((row.t_junction_c - row.t_board_edge_c) / row.power_w)


def test_psi_jt_is_small_and_positive():
    row, pkg = _row("SOIC-8")
    assert row.psi_jt is not None and 0 < row.psi_jt < pkg.theta_jc_top
    assert row.psi_jt == pytest.approx((row.t_junction_c - row.t_case_c) / row.power_w)


def test_parts_without_a_junction_have_no_psi():
    import dataclasses
    board = jedec_board("SOIC-8")
    comps = board.extract.pcb_components
    # A footprint the package library does not know: no package, no junction.
    board.extract = dataclasses.replace(
        board.extract, pcb_components=[dataclasses.replace(comps[0], footprint="CUSTOM-X")]
        + list(comps[1:]))
    a = run_analysis(board, build_copper(board).shapes, None,
                     settings=ThermalSettings(ambient_c=25.0),
                     part_setups={"U1": {"power_w": 0.5}})
    (row,) = a.part_rows
    assert row.psi_jt is None and row.psi_jb is None
    assert "psi_jb" in row.to_dict()


def test_reference_points_are_mid_long_sides_outside_the_body():
    import shapely
    pts = board_reference_points(shapely.box(-2.5, -1.0, 2.5, 1.0))
    assert sorted((round(x, 3), round(y, 3)) for x, y in pts) == [(0.0, -1.5), (0.0, 1.5)]
    assert len(board_reference_points(shapely.box(0, 0, 3, 3))) == 4
    assert BOARD_REF_BOARD != BOARD_REF_PAD
