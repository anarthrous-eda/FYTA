"""Vias and plated holes as the thermal model takes them
(:mod:`fyta.thermal.barrels`): their kind and plating, what fills them, the
soldered holes of through-hole parts; and how the board view draws them."""
from __future__ import annotations

import dataclasses
import math
import os
from types import SimpleNamespace as NS

import numpy as np
import pytest

from fyta.importers.altium.extract import Pt2D, RawPad, RawPcbComponent, RawStackupLayer
from fyta.settings import FILL_ALL, FILL_NONE, ThermalSettings
from fyta.thermal import barrels as br
from fyta.thermal import materials as mt
from tests.design_builder import DesignBuilder

TOP, IN1, IN2, BOTTOM = 1, 2, 3, 32
IDS = [TOP, IN1, IN2, BOTTOM]


def four_layers() -> tuple[RawStackupLayer, ...]:
    def lay(lid, name, gap, nxt):
        return RawStackupLayer(layer_id=lid, name=name, copper_thickness_mm=0.035,
                               dielectric_thickness_mm=gap, next_layer_id=nxt,
                               is_plane=False, plane_net_name=None, mech_enabled=True,
                               dielectric_dk=4.2)
    return (lay(TOP, "Top", 0.1, IN1), lay(IN1, "In1", 1.2, IN2), lay(IN2, "In2", 0.1, BOTTOM),
            lay(BOTTOM, "Bottom", 0.0, 0))


def builder() -> DesignBuilder:
    return DesignBuilder(stackup=four_layers())


def through_hole_part(b: DesignBuilder, designator: str, n_pins: int, at: tuple[float, float],
                      *, fitted: bool = True, plated: bool = True, hole: float = 0.9) -> None:
    ci = len(b.components)
    b.components.append(RawPcbComponent(designator=designator, center=Pt2D(*at),
                                        rotation_deg=0.0, layer_name="TOP", footprint="TH"))
    for k in range(n_pins):
        b.pads.append(RawPad(center=Pt2D(at[0] + 2.54 * k, at[1]), width_mm=1.6, height_mm=1.6,
                             hole_mm=hole, shape=1, rotation_deg=0.0, layer_id=74,
                             net_index=b.net("GND"), designator=str(k + 1),
                             component_index=ci, is_through_hole=True, is_smt=False,
                             is_plated=plated))
    if not fitted:
        b.not_fitted.append(designator)


# --- cross-sections -------------------------------------------------------------------

def test_section_of_a_round_hole():
    wall, bore = br.section(0.3, 0.025)
    assert wall == pytest.approx(math.pi * (0.15 ** 2 - 0.125 ** 2))
    assert bore == pytest.approx(math.pi * 0.125 ** 2)
    # Plating thicker than the hole's radius closes it: a copper rod.
    wall, bore = br.section(0.1, 0.06)
    assert bore == 0.0 and wall == pytest.approx(math.pi * 0.05 ** 2)


def test_section_of_a_slot():
    wall, bore = br.section(1.0, 0.025, slot_mm=3.0)
    outer = math.pi * 0.5 ** 2 + 1.0 * 2.0
    inner = math.pi * 0.475 ** 2 + 0.95 * 2.0
    assert bore == pytest.approx(inner) and wall == pytest.approx(outer - inner)
    # A "slot" no longer than its width is the round hole.
    assert br.section(1.0, 0.025, slot_mm=0.8) == br.section(1.0, 0.025)


def test_a_fill_adds_its_conductivity_as_copper():
    s = ThermalSettings()
    k_cu = mt.conductors()[s.conductor].k
    empty = br.make_barrel(0, 0, 0, 3, 0.3, "through", br.LABEL_VIA, s)
    assert empty.area_mm2 == empty.wall_mm2 and empty.fill == ""
    for name, fill in mt.via_fills().items():
        b = br.make_barrel(0, 0, 0, 3, 0.3, "through", br.LABEL_VIA, s, fill=name)
        ratio = 1.0 if fill.k is None else fill.k / k_cu
        assert b.area_mm2 == pytest.approx(b.wall_mm2 + b.bore_mm2 * ratio), name
    solid = br.make_barrel(0, 0, 0, 3, 0.3, "through", br.LABEL_VIA, s, fill=mt.FILL_COPPER)
    assert solid.area_mm2 == pytest.approx(math.pi * 0.15 ** 2)
    # The figures the Conditions tab's tooltip gives for a 0.3 mm via.
    assert solid.area_mm2 / empty.area_mm2 == pytest.approx(3.27, abs=0.01)
    solder = br.make_barrel(0, 0, 0, 3, 0.3, "through", br.LABEL_VIA, s, fill=mt.FILL_SOLDER)
    assert solder.area_mm2 / empty.area_mm2 == pytest.approx(1.35, abs=0.01)
    epoxy = br.make_barrel(0, 0, 0, 3, 0.3, "through", br.LABEL_VIA, s, fill=mt.FILL_EPOXY)
    assert 1.0 < epoxy.area_mm2 / empty.area_mm2 < 1.01
    # A name the library does not have is no fill.
    assert br.make_barrel(0, 0, 0, 3, 0.3, "through", br.LABEL_VIA, s, fill="Jam").fill == ""


@pytest.mark.parametrize(("text", "expect"), [
    ("", None), ("Epoxy", None), ("Polymer", None), ("Resin", None), ("Cuprate", None),
    ("Copper", mt.FILL_COPPER), ("Cu", mt.FILL_COPPER), ("Plated copper", mt.FILL_COPPER),
    ("Silver Epoxy", mt.FILL_PASTE), ("Ag-loaded", mt.FILL_PASTE),
    ("Conductive Paste", mt.FILL_PASTE), ("Copper paste", mt.FILL_PASTE),
    ("Cu epoxy", mt.FILL_PASTE),
    ("Non-Conductive Epoxy", mt.FILL_EPOXY), ("nonconductive resin", mt.FILL_EPOXY),
    ("Solder", mt.FILL_SOLDER), ("SAC305", mt.FILL_SOLDER),
])
def test_fill_material_from_the_designs_text(text, expect):
    assert br.fill_material(text) == expect


def test_every_fill_is_sourced():
    fills = mt.via_fills()
    assert mt.DEFAULT_VIA_FILL in fills
    assert {mt.FILL_EPOXY, mt.FILL_PASTE, mt.FILL_SOLDER, mt.FILL_COPPER} <= set(fills)
    for name, f in fills.items():
        assert len(f.source) > 20 and f.assumption, name
        assert f.k is None or 0.1 < f.k < 450, name


# --- the board's barrels ---------------------------------------------------------------

def test_kinds_and_their_plating():
    b = builder()
    b.via("GND", 1, 1)                                   # through
    b.via("GND", 2, 1, start=TOP, end=IN1)               # blind (0.3 mm drill)
    b.via("GND", 3, 1, start=TOP, end=IN1, hole=0.1)     # microvia
    b.via("GND", 4, 1, start=IN1, end=IN2)               # buried
    b.via("GND", 5, 1, start=IN2, end=TOP, hole=0.25)    # blind, ends given bottom first
    b.via("GND", 6, 1, hole=0.0)                         # no drill: not a barrel
    s = ThermalSettings()
    specs = br.board_barrels(b.board(), IDS, s)
    assert [x.kind for x in specs] == ["through", "blind", "micro", "buried", "blind"]
    assert [(x.top, x.bottom) for x in specs] == [(0, 3), (0, 1), (0, 1), (1, 2), (0, 2)]
    assert [x.plating_mm for x in specs] == [0.025, 0.025, 0.012, 0.015, 0.025]
    assert all(x.label == br.LABEL_VIA and x.fill == "" for x in specs)
    # Each wall is its own plating's tube.
    for x in specs:
        assert x.area_mm2 == pytest.approx(br.section(x.hole_mm, x.plating_mm)[0])
    lines = br.summary(specs)
    assert "1 through via" in lines[0] and "2 blind vias" in lines[0]
    assert "1 microvia" in lines[0] and "1 buried via" in lines[0]
    assert br.board_barrels(b.board(), IDS, dataclasses.replace(s, include_vias=False)) == []


def test_one_saved_plating_still_serves_every_kind():
    """A project saved before the kinds had their own plating."""
    s = ThermalSettings.from_dict({"via_plating_mm": 0.02})
    assert {s.plating_mm(k) for k in br.KINDS} == {0.02}
    assert "20" in s.describe_plating() and "blind" not in s.describe_plating()
    new = ThermalSettings.from_dict({})
    assert [new.plating_mm(k) for k in br.KINDS] == [0.025, 0.025, 0.015, 0.012, 0.025]
    kept = ThermalSettings.from_dict({"via_plating_mm": 0.02, "plating_micro_mm": 0.01})
    assert kept.plating_micro_mm == 0.01 and kept.plating_buried_mm == 0.02
    # Round trip: every kind's own value survives.
    assert ThermalSettings.from_dict(new.to_dict()).plating_buried_mm == 0.015
    assert ThermalSettings.from_dict({"via_fill_mode": "x", "via_fill": "y"}).via_fill_mode \
        == "auto"


def _filled_board() -> DesignBuilder:
    b = builder()
    b.via("GND", 1, 1)                                             # not marked filled
    for x, (ipc, text) in enumerate([(12, "Copper"), (9, "Silver Epoxy"), (10, ""),
                                     (11, "Polymer"), (5, "Copper")], start=2):
        b.via("GND", x, 1)
        b.vias[-1] = dataclasses.replace(b.vias[-1], ipc4761_via_type=ipc, fill_material=text)
    return b


def test_fill_as_the_design_says():
    specs = br.board_barrels(_filled_board().board(), IDS, ThermalSettings())
    assert [x.fill for x in specs] == ["", mt.FILL_COPPER, mt.FILL_PASTE, mt.FILL_EPOXY,
                                       mt.FILL_EPOXY, ""]       # type III (5) is a plug only
    assert [x.fill_assumed for x in specs] == [False, False, False, True, True, False]
    assert specs[1].area_mm2 == pytest.approx(math.pi * 0.15 ** 2)
    assert specs[0].area_mm2 < specs[3].area_mm2 < specs[2].area_mm2 < specs[1].area_mm2
    lines = br.summary(specs)
    assert any("Filled vias" in line and "names no material" in line for line in lines)
    assert "(assumed)" in specs[3].describe() and "empty" in specs[0].describe()
    # The fallback material is the user's.
    s = ThermalSettings(via_fill=mt.FILL_COPPER)
    assert br.board_barrels(_filled_board().board(), IDS, s)[3].fill == mt.FILL_COPPER


def test_fill_every_via_or_none():
    board = _filled_board().board()
    every = br.board_barrels(board, IDS, ThermalSettings(via_fill_mode=FILL_ALL,
                                                         via_fill=mt.FILL_PASTE))
    assert {x.fill for x in every} == {mt.FILL_PASTE}
    assert not any(x.fill_assumed for x in every)
    none = br.board_barrels(board, IDS, ThermalSettings(via_fill_mode=FILL_NONE))
    assert {x.fill for x in none} == {""}


def test_the_checklist_names_an_unnamed_fill():
    from fyta.checklist import find_gaps
    from fyta.project_file import ProjectFile
    board = _filled_board().board()
    pf = ProjectFile(design_path="synthetic.PrjPcb")
    gaps = find_gaps(board, pf)
    (g,) = [g for g in gaps if g.id == "via-fill-assumed"]
    assert "2 via(s)" in g.detail and mt.FILL_EPOXY in g.detail
    plating = next(g for g in gaps if g.id == "plating-assumed")
    assert "buried" in plating.detail
    pf.thermal_settings = {"via_fill_mode": FILL_NONE}
    assert not [g for g in find_gaps(board, pf) if g.id == "via-fill-assumed"]


def test_soldered_holes_of_through_hole_parts():
    b = builder()
    through_hole_part(b, "J1", 3, (0.0, 0.0))                     # fitted: soldered
    through_hole_part(b, "J2", 2, (0.0, 5.0), fitted=False)       # not fitted: empty
    through_hole_part(b, "H1", 1, (0.0, 10.0), hole=3.2)          # one pad: a mounting hole
    through_hole_part(b, "J3", 2, (0.0, 15.0), plated=False)      # not plated: no barrel
    b.pads.append(RawPad(center=Pt2D(20.0, 0.0), width_mm=1.6, height_mm=1.6, hole_mm=0.9,
                         shape=1, rotation_deg=0.0, layer_id=74, net_index=b.net("GND"),
                         designator="", component_index=-1, is_through_hole=True,
                         is_smt=False))                           # a pad of no part
    b.pads.append(dataclasses.replace(b.pads[0], center=Pt2D(30.0, 0.0), hole_shape=2,
                                      slot_length_mm=2.5))        # J1's slotted lug
    board = b.board()
    # J3 counts as soldered too (its pins are), but its holes make no barrel.
    assert br.soldered_components(board) == {0, 3}
    specs = br.board_barrels(board, IDS, ThermalSettings())
    assert all(x.kind == br.KIND_PTH and (x.top, x.bottom) == (0, 3) for x in specs)
    assert [(x.part, bool(x.fill)) for x in specs] == [
        ("J1", True), ("J1", True), ("J1", True), ("J2", False), ("J2", False),
        ("H1", False), ("", False), ("J1", True)]
    j1, slot = specs[0], specs[-1]
    k = mt.via_fills()[mt.FILL_SOLDER].k / mt.conductors()[ThermalSettings().conductor].k
    assert j1.fill == mt.FILL_SOLDER
    assert j1.area_mm2 == pytest.approx(j1.wall_mm2 + j1.bore_mm2 * k)
    assert 2.2 < j1.area_mm2 / j1.wall_mm2 < 2.3          # a 0.9 mm hole: solder doubles it
    assert slot.slot_mm == 2.5 and slot.wall_mm2 > 2 * j1.wall_mm2
    assert "hole of J1" in j1.describe() and "slot" in slot.describe()
    assert any("4 component hole(s)" in line for line in br.summary(specs))
    bare = br.board_barrels(board, IDS, ThermalSettings(pth_solder=False))
    assert not any(x.fill for x in bare)
    assert [x.area_mm2 for x in bare] == [x.wall_mm2 for x in bare]


def test_scenario_vias_take_their_own_fill():
    s = ThermalSettings()
    assert br.scenario_barrel(1, 2, 0.3, 4, s).fill == ""
    b = br.scenario_barrel(1, 2, 0.3, 4, s, mt.FILL_COPPER)
    assert (b.label, b.kind, b.top, b.bottom, b.fill) == (br.SCENARIO_VIA, "through", 0, 3,
                                                          mt.FILL_COPPER)
    every = ThermalSettings(via_fill_mode=FILL_ALL, via_fill=mt.FILL_PASTE)
    assert br.scenario_barrel(1, 2, 0.3, 4, every).fill == mt.FILL_PASTE
    assert br.scenario_barrel(1, 2, 0.3, 4, every, mt.FILL_COPPER).fill == mt.FILL_COPPER


def test_assumptions_say_what_the_barrels_are():
    words = " ".join(ThermalSettings().assumptions())
    assert "buried" in words and "IPC-4761" in words and "soldered leads" in words
    words = " ".join(ThermalSettings(via_fill_mode=FILL_ALL, via_fill=mt.FILL_COPPER,
                                     pth_solder=False).assumptions())
    assert "Every via's bore filled with Copper" in words and "empty tubes" in words
    assert "Vias left out" in " ".join(ThermalSettings(include_vias=False).assumptions())


# --- in the model ---------------------------------------------------------------------

def _two_layer_rise(fill_mode: str, pth_solder: bool = True) -> tuple[float, float]:
    """A heated top pour joined to a bottom pour by vias and by a soldered
    connector: ``(top rise, bottom rise)`` in still air."""
    from fyta.copper import build_copper
    from fyta.parts import resolve_parts
    from fyta.thermal.build import build_model
    b = DesignBuilder()
    b.pour("GND", 0, 0, 30, 30, 1).pour("GND", 0, 0, 30, 30, 32)
    b.part("U1", "x", {"1": "GND"}, at=(15.0, 15.0))
    for k in range(4):
        b.via("GND", 12.0 + 2 * k, 13.0)
        b.vias[-1] = dataclasses.replace(b.vias[-1], ipc4761_via_type=12,
                                         fill_material="Copper")
    ci = len(b.components)
    b.components.append(RawPcbComponent(designator="J1", center=Pt2D(15, 18), rotation_deg=0.0,
                                        layer_name="TOP", footprint="TH"))
    for k in range(4):
        b.pads.append(RawPad(center=Pt2D(11.0 + 2.54 * k, 18.0), width_mm=1.6, height_mm=1.6,
                             hole_mm=0.9, shape=1, rotation_deg=0.0, layer_id=74,
                             net_index=b.net("GND"), designator=str(k + 1),
                             component_index=ci, is_through_hole=True, is_smt=False))
    board = b.board()
    board.extract = dataclasses.replace(
        board.extract, board_outline=(Pt2D(0, 0), Pt2D(30, 0), Pt2D(30, 30), Pt2D(0, 30)))
    settings = ThermalSettings(via_fill_mode=fill_mode, pth_solder=pth_solder,
                               mesh_max_area_mm2=2.0)
    parts = resolve_parts(board, {"U1": {"power_w": 1.0}})
    model, info = build_model(board, build_copper(board).shapes, parts, settings)
    res = model.solve(settings.ambient_c)
    t = res.t_nodes - settings.ambient_c
    return float(t[0].max()), float(t[-1].max())


def test_filled_and_soldered_barrels_carry_more_heat():
    bare = _two_layer_rise(FILL_NONE, pth_solder=False)
    full = _two_layer_rise("auto", pth_solder=True)
    # More copper between the layers: the heated layer cooler, the far one
    # nearer to it.
    assert full[0] < bare[0]
    assert full[0] - full[1] < bare[0] - bare[1]


# --- drawn ----------------------------------------------------------------------------

def test_hole_rings_and_tubes():
    from fyta.viewer.board_view import hole_rings, tubes
    x, y, r = np.array([0.0, 10.0]), np.array([0.0, 5.0]), np.array([0.15, 0.5])
    segs = hole_rings(x, y, r, 12)
    assert segs.shape == (2 * 12 * 2, 2)
    d = np.hypot(segs[:24, 0], segs[:24, 1])
    assert np.allclose(d, 0.15, atol=1e-6)
    assert np.allclose(np.hypot(segs[24:, 0] - 10, segs[24:, 1] - 5), 0.5, atol=1e-6)
    assert hole_rings(x[:0], y[:0], r[:0], 12).shape == (0, 2)
    red, blue = np.tile([1.0, 0.0, 0.0], (2, 1)), np.tile([0.0, 0.0, 1.0], (2, 1))
    pos, col = tubes(x, y, r, 0.0, -3.0, red, blue, 8, shade=False)
    assert pos.shape == col.shape == (2 * 8 * 6, 3)
    assert set(np.unique(pos[:, 2])) == {0.0, -3.0}
    assert np.allclose(col[pos[:, 2] == 0.0], [1, 0, 0])
    assert np.allclose(col[pos[:, 2] == -3.0], [0, 0, 1])
    _pos, shaded = tubes(x, y, r, 0.0, -3.0, red, red, 8, shade=True)
    assert 0.7 < shaded[:, 0].min() < shaded[:, 0].max() <= 1.0


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_board_view_draws_the_barrels(qapp):
    import shapely

    from dataclasses import replace

    from fyta.viewer.board_view import MODE_TEMPERATURE, BoardView
    from fyta.viewer.features import ALL, DEFAULT_ADDED_COLOUR, default_styles
    s = ThermalSettings()
    specs = [br.make_barrel(5, 5, 0, 3, 0.3, "through", br.LABEL_VIA, s),
             br.make_barrel(8, 5, 0, 1, 0.1, "micro", br.LABEL_VIA, s, fill=mt.FILL_COPPER),
             br.make_barrel(11, 5, 1, 2, 0.3, "buried", br.LABEL_VIA, s),
             br.make_barrel(14, 5, 0, 3, 0.9, br.KIND_PTH, br.LABEL_PAD, s,
                            fill=mt.FILL_SOLDER, part="J1")]
    view = BoardView()
    try:
        view.layers = [(TOP, "Top"), (IN1, "In1"), (IN2, "In2"), (BOTTOM, "Bottom")]
        view.outline = shapely.box(0, 0, 20, 10)
        view.set_barrels(specs)
        assert view.shown_barrels() == specs
        # Rings: only the barrels that reach the layer.
        per_hole = 12 * 2
        assert len(view.barrel_rings(0)[0]) == 3 * per_hole     # not the buried via
        assert len(view.barrel_rings(1)[0]) == 4 * per_hole
        assert len(view.barrel_rings(2)[0]) == 3 * per_hole     # not the microvia
        assert len(view.barrel_rings(0)[1]) == 0                # none added
        # The vias are the Board Features panel's now, not the key's.
        assert view.legend_rows() == []
        assert view.barrel_counts() == ({"through": 1, "micro": 1, "buried": 1}, 0, 1)
        # Drawn rings: per row (each via kind, the plated holes).
        groups = view.barrel_ring_groups(0)
        assert sum(len(g) for g, _rgba in groups) == 3 * per_hole
        # The readout names the barrel under the cursor on the shown layer.
        view.layer_index = 0
        assert "through via" in view.barrel_at(5.05, 5.0).describe()
        assert view.barrel_at(8.0, 5.0).fill == mt.FILL_COPPER
        assert view.barrel_at(11.0, 5.0) is None                 # buried: not on the top
        assert view.barrel_at(6.0, 5.0) is None
        view.layer_index = 1
        assert view.barrel_at(11.0, 5.0).kind == "buried"
        assert "hole of J1" in view.barrel_at(14.3, 5.0).describe()
        # 3D: a tube between each two neighbouring shown layers a barrel joins.
        pos, col = view.barrel_tubes(2.0)
        hops = 3 + 1 + 1 + 3
        assert len(pos) == hops * 12 * 6 and len(col) == len(pos)
        assert pos[:, 2].min() == pytest.approx(-6.0) and pos[:, 2].max() == 0.0
        view.layer_visible = [True, False, False, True]          # inner layers hidden
        pos, _col = view.barrel_tubes(2.0)
        assert len(pos) == 2 * 12 * 6                            # the two through barrels
        view.layer_visible = []
        view.three_d = True
        view._draw_barrels(2.0)
        assert view.viewer._n_cyl_vertices == hops * 12 * 6
        hidden = {k: (replace(st, vis=None) if k[0] in ("vias", "pths") else st)
                  for k, st in default_styles().items()}
        view.feature_styles = hidden
        view._draw_barrels(2.0)
        assert view.viewer._n_cyl_vertices == 0
        assert view.barrel_at(5.0, 5.0) is None
        assert view.barrel_ring_groups(0) == []
        # Shown everywhere: every layer's rings and tubes, whatever is shown.
        view.feature_styles = {k: (replace(st, vis=ALL, alpha=0.5)
                                   if k[0] in ("vias", "pths") else st)
                               for k, st in default_styles().items()}
        assert sum(len(g) for g, _rgba in view.barrel_ring_groups(0)) == 4 * per_hole
        view.layer_visible = [True, False, False, True]
        pos, col = view.barrel_tubes(2.0)
        assert len(pos) == hops * 12 * 6 and np.allclose(col[:, 3], 0.5)
        view.layer_visible = []
        view.feature_styles = default_styles()

        # After a run: the model's barrels, coloured by the temperature at
        # their ends; a scenario's added vias in their own colour and row.
        added = br.scenario_barrel(17, 5, 0.3, 4, s)
        t = np.tile(np.array([[80.0], [60.0], [40.0], [20.0]]), (1, 6))
        view.analysis = NS(info=NS(barrels=[*specs, added]),
                           model=NS(barrels=[NS(node=i) for i in range(5)]),
                           result=NS(t_nodes=t))
        view.mode = MODE_TEMPERATURE
        view.levels = (20.0, 80.0)
        assert len(view.shown_barrels()) == 5
        assert view.barrel_counts()[1] == 1                      # the added via's row
        assert len(view.barrel_rings(0)[1]) == per_hole
        pos, col = view.barrel_tubes(2.0)
        top, bottom = col[pos[:, 2] == 0.0], col[np.isclose(pos[:, 2], -6.0)]
        assert np.allclose(top, top[0]) and np.allclose(bottom, bottom[0])
        assert not np.allclose(top[0], bottom[0])                # hot end, cold end
        view.mode = "power_density"
        _pos, col = view.barrel_tubes(2.0)
        pink = np.array(DEFAULT_ADDED_COLOUR)
        # Lit facets keep the hue: the added via's tubes are the pink ones.
        rgb = col[:, :3]
        hue = rgb / rgb.max(axis=1, keepdims=True)
        assert np.isclose(hue, pink / pink.max(), atol=0.02).all(axis=1).sum() == 3 * 12 * 6
    finally:
        view.analysis = None
        view.deleteLater()


def test_many_barrels_draw_one_tube_each(qapp, monkeypatch):
    import shapely

    from fyta.viewer import board_view as bv
    s = ThermalSettings()
    specs = [br.make_barrel(5, 5, 0, 3, 0.3, "through", br.LABEL_VIA, s),
             br.make_barrel(8, 5, 1, 2, 0.3, "buried", br.LABEL_VIA, s),
             br.make_barrel(11, 5, 0, 1, 0.1, "micro", br.LABEL_VIA, s)]
    view = bv.BoardView()
    try:
        view.layers = [(TOP, "Top"), (IN1, "In1"), (IN2, "In2"), (BOTTOM, "Bottom")]
        view.outline = shapely.box(0, 0, 20, 10)
        view.set_barrels(specs)
        monkeypatch.setattr(bv, "MAX_TUBE_PIECES", 1)
        pos, _col = view.barrel_tubes(2.0)
        assert len(pos) == 3 * 12 * 6                     # one tube per barrel
        tops = sorted({float(z) for z in pos[:, 2]})
        assert tops == [-6.0, -4.0, -2.0, 0.0]
        # In1 hidden: the microvia (Top-In1) and the buried via (In1-In2) are
        # left with one shown layer each, so no tube; the through via spans.
        view.layer_visible = [True, False, True, True]
        pos, _col = view.barrel_tubes(2.0)
        assert len(pos) == 12 * 6
        assert sorted({float(z) for z in pos[:, 2]}) == [-6.0, 0.0]
    finally:
        view.deleteLater()


def test_a_scenario_changes_only_the_plating_it_names():
    from fyta.scenarios import Scenario, scenario_settings
    s = scenario_settings({}, Scenario(conditions={"via_plating_mm": 0.02}))
    assert s.via_plating_mm == 0.02
    assert (s.plating_blind_mm, s.plating_buried_mm, s.plating_micro_mm) == (0.025, 0.015,
                                                                             0.012)
    old = scenario_settings({"via_plating_mm": 0.018}, Scenario())
    assert old.plating_micro_mm == 0.018                  # an old project's one plating
