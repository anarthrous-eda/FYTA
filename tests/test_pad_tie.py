"""A part with no package model: its pads tied to a node of its own by the
fallback resistance, so the copper decides which pad takes the heat."""
from __future__ import annotations

import pytest

from tests.jedec_board import jedec_board


@pytest.fixture(scope="module")
def qfn():
    from fyta.copper import build_copper
    from fyta.settings import ThermalSettings
    board = jedec_board("VQFN-16 3x3", None)
    settings = ThermalSettings(ambient_c=25.0, orientation="horizontal", h_mode="natural",
                               radiation=True)
    return board, build_copper(board).shapes, settings


def _run(qfn):
    from fyta.analysis import run_analysis
    board, shapes, settings = qfn
    return run_analysis(board, shapes, None, settings=settings,
                        part_setups={"U1": {"power_w": 1.0}})


def test_power_only_part_is_tied_and_keeps_its_power(qfn):
    from fyta.analysis import LEVEL_PAD_TIE
    from fyta.thermal.fem import PAD_TIE_K_PER_W
    a = _run(qfn)
    (pt,) = a.model.parts
    assert pt.tied and pt.pad_tie_k_per_w == PAD_TIE_K_PER_W
    (row,) = a.part_rows
    assert row.level == LEVEL_PAD_TIE
    r = a.result
    assert abs(r.balance_error_w) < 1e-6
    # Every watt crosses the pads' links, at the solved temperatures.
    q = a.model.power_density(r)[pt.layer][pt.nodes] * a.model.mesh.node_area()[pt.nodes] * 1e-6
    assert q.sum() == pytest.approx(1.0, rel=1e-6)
    assert any("pads tied by the default" in n for n in a.info.notes)


def test_tie_evens_the_pads(qfn, monkeypatch):
    """Fixed shares by pad area leave the poorly connected pads hottest; tied,
    the heat moves to the pads the copper takes it from."""
    from fyta.thermal import fem
    tied = _run(qfn)
    monkeypatch.setattr(fem.PartThermal, "tied", property(lambda self: False))
    fixed = _run(qfn)
    spread = []
    for a in (tied, fixed):
        (pt,) = a.model.parts
        t = a.result.t_nodes[pt.layer][pt.nodes]
        spread.append(t.max() - t.min())
    assert spread[0] < spread[1]
    assert tied.result.t_nodes.max() < fixed.result.t_nodes.max()


def test_side_panel_names_the_fallback():
    from fyta.parts import POWER_SINKS, PartSetup, ResolvedPart, Sink
    from fyta.viewer.part_editor import heat_path, part_details
    rp = ResolvedPart(designator="U3", footprint="BGA", side="BOTTOM", fitted=True,
                      power_w=2.0)
    assert "Default fallback" in heat_path(rp, placed=False)
    assert "1 K/W" in heat_path(rp, placed=False)
    rp.theta_jc, rp.theta_jb = 5.0, 10.0
    assert heat_path(rp, placed=False).startswith("Package model")
    setup = PartSetup(sinks=[Sink("VCC", 5.0, 0.4)], power_mode=POWER_SINKS)
    rows = dict(part_details(None, None, setup, resolved=rp)[1][1])
    assert rows["Power"] == "2 W from its supply rails"
    assert "Heat path" in rows
