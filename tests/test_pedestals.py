"""Metal-base boards and pedestals (fyta.coins, the metal base in
thermal/build.py): the base in the stack, a pedestal and a partial-depth coin
against closed forms (docs/validation.md, Pedestals), and NCAB Group's
pedestal design rules."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import shapely

from fyta import coins as cn
from fyta.importers.altium.extract import Pt2D, RawPad, RawPcbComponent, RawStackupLayer
from fyta.settings import ThermalSettings
from fyta.thermal import materials as mt
from tests.design_builder import DesignBuilder

SQUARE = (Pt2D(0, 0), Pt2D(30, 0), Pt2D(30, 30), Pt2D(0, 30))
IMS_DIELECTRIC = "IMS dielectric (Ventec VT-4B1)"


def ims_stackup(dielectric_mm: float = 0.1, base_mm: float = 1.5, circuit_mm: float = 0.035
                ) -> tuple[RawStackupLayer, ...]:
    """A single-sided metal-base board: the circuit layer on a thin
    dielectric over a thick base, drawn as the bottom copper layer."""
    return (
        RawStackupLayer(layer_id=1, name="Top", copper_thickness_mm=circuit_mm,
                        dielectric_thickness_mm=dielectric_mm, next_layer_id=32,
                        is_plane=False, plane_net_name=None, mech_enabled=True),
        RawStackupLayer(layer_id=32, name="Base", copper_thickness_mm=base_mm,
                        dielectric_thickness_mm=0.0, next_layer_id=0,
                        is_plane=False, plane_net_name=None, mech_enabled=True),
    )


def _ims(**kw) -> DesignBuilder:
    return DesignBuilder(stackup=ims_stackup(**kw))


def _board(b: DesignBuilder):
    board = b.board()
    board.extract = dataclasses.replace(board.extract, board_outline=SQUARE)
    return board


def _ply_materials(board) -> dict[str, str]:
    from fyta.importers.altium.extract import STACK_PLY_COPPER
    return {p.name: IMS_DIELECTRIC for p in board.stackup.plies if p.kind != STACK_PLY_COPPER}


def _still(**kw) -> ThermalSettings:
    return ThermalSettings(**{"h_mode": "fixed", "h_top": 0.0, "h_bottom": 0.0,
                              "radiation": False, "board_edges": False,
                              "mesh_max_area_mm2": 2.0, **kw})


def _build(board, settings, parts=(), edits=None):
    from fyta.copper import build_copper
    from fyta.thermal.build import build_model
    return build_model(board, build_copper(board).shapes, list(parts), settings,
                       ply_materials=_ply_materials(board), edits=edits)


def _column(board, settings, region, held_layer: int, power: float = 10.0) -> float:
    """Heat into the top layer over *region*, layer *held_layer* held there:
    the mean rise of the heated area (K)."""
    from fyta.thermal.fem import FixedRegion
    model, info = _build(board, settings)
    m = model.mesh
    a = m.node_area(m.tri_share(region))
    q = np.zeros((model.n_layers, m.n_nodes))
    q[0] = power * a / a.sum()
    model.node_heat_w = q
    model.fixed = [FixedRegion("held", held_layer, np.nonzero(a > 0)[0], 25.0)]
    res = model.solve(25.0)
    return float((res.t_nodes[0] * a).sum() / a.sum()) - 25.0


# --- the metal base --------------------------------------------------------------------

def test_the_metal_base_is_its_own_metal_over_the_whole_board():
    from fyta.thermal.build import BuildInfo, _stack
    b = _ims()
    b.pour("GND", 0, 0, 5, 5, 1)
    board = _board(b)
    s = _still(base_layer="Base", base_metal="Aluminium 5052-H32")
    info = BuildInfo()
    st = _stack(board, s, _ply_materials(board), info)
    k_al, k_cu = 138.0, mt.conductors()[s.conductor].k
    assert st.base == 1 and st.layers[1].k_copper == k_al
    assert st.layers[0].k_copper == k_cu
    k_d = mt.dielectrics()[IMS_DIELECTRIC].k_z
    expect = 0.1e-3 / k_d + 0.5e-3 * (0.035 / k_cu + 1.5 / k_al)
    assert st.r_between[0] == pytest.approx(expect)
    assert any("Metal base: Base, Aluminium 5052-H32" in n for n in info.notes)
    model, _info = _build(board, s)
    assert np.allclose(model.mesh.copper[1], 1.0)              # solid over the whole board
    assert model.mesh.copper[0].max() == 1.0 and model.mesh.copper[0].min() == 0.0
    words = " ".join(s.assumptions())
    assert "Metal base: Base is Aluminium 5052-H32" in words
    assert ThermalSettings.from_dict({"base_metal": "Gold"}).base_metal == mt.DEFAULT_COIN


# --- pedestals --------------------------------------------------------------------------

def test_a_pedestal_conducts_as_the_base_metal_column():
    board = _board(_ims())
    region = shapely.box(10, 10, 14, 14)
    s = _still(base_layer="Base", coins=[{"name": "P1", "kind": cn.KIND_PEDESTAL,
                                          "rect": [10, 10, 14, 14]}])
    # The thin dielectric conducts at the pedestal's edge over its edge
    # nodes' whole area: the error falls with the mesh (docs/validation.md).
    s.mesh_max_area_mm2 = 0.1
    rise = _column(board, s, region, held_layer=1)
    model, info = _build(board, s)
    assert info.coin_regions[0][3:] == (0, 1, cn.KIND_PEDESTAL)
    k = mt.coin_materials()[s.base_metal].k
    expect = 10.0 * model.pitch_mm[0] * 1e-3 / (k * 16e-6)
    assert rise == pytest.approx(expect, rel=5e-3)
    # Without the pedestal the heat crosses the dielectric: many times hotter,
    # though under the straight-through figure (it spreads as it goes).
    bare = _column(board, _still(base_layer="Base", mesh_max_area_mm2=0.1), region,
                   held_layer=1)
    k_d = mt.dielectrics()[IMS_DIELECTRIC].k_z
    assert 20 * rise < bare < 10.0 * 0.1e-3 / (k_d * 16e-6)


def test_a_pedestal_takes_the_base_metal_and_needs_a_base():
    from fyta.checklist import find_gaps
    from fyta.project_file import ProjectFile
    board = _board(_ims())
    ped = {"name": "P1", "kind": cn.KIND_PEDESTAL, "rect": [10, 10, 14, 14],
           "material": "Copper C10200 (OFHC)"}
    model, info = _build(board, _still(base_layer="Base", base_metal="Aluminium 6061-T6",
                                       coins=[ped]))
    assert model.coins[0].k == 167.0                    # the base's, not its own
    _model, info = _build(board, _still(coins=[ped]))
    assert info.pedestals_no_base == ["P1"] and not info.coin_regions
    pf = ProjectFile(design_path="synthetic.PrjPcb")
    pf.thermal_settings = {"coins": [ped]}
    gaps = {g.id: g for g in find_gaps(board, pf)}
    assert gaps["pedestal-no-base"].items == ("P1",)
    assert "coin-no-region" not in gaps
    c = cn.Coin.from_dict(ped)
    assert "pedestal" in c.describe() and "to the metal base" in c.describe()
    assert cn.Coin.from_dict(c.to_dict()) == c


def _ep_part(b: DesignBuilder, at=(10.0, 10.0), signal_dx: float = 2.5) -> None:
    """A part with a 3 x 3 mm exposed pad and two 0.5 mm signal pads."""
    ci = len(b.components)
    b.components.append(RawPcbComponent(designator="D1", center=Pt2D(*at), rotation_deg=0.0,
                                        layer_name="TOP", footprint="LED"))
    for name, dx, size in (("EP", 0.0, 3.0), ("1", -signal_dx, 0.5), ("2", signal_dx, 0.5)):
        b.pads.append(RawPad(center=Pt2D(at[0] + dx, at[1]), width_mm=size, height_mm=size,
                             hole_mm=0.0, shape=2, rotation_deg=0.0, layer_id=1,
                             net_index=b.net("GND"), designator=name, component_index=ci,
                             is_through_hole=False, is_smt=True))


def test_a_pedestal_under_a_parts_exposed_pad():
    from fyta.parts import resolve_parts
    b = _ims()
    _ep_part(b)
    board = _board(b)
    ped = cn.Coin(name="P", kind=cn.KIND_PEDESTAL, designator="D1")
    region = cn.coin_region(board, ped)
    assert region is not None and region.bounds == pytest.approx((8.5, 8.5, 11.5, 11.5))
    assert cn.coin_span(board, ped, _still(base_layer="Base")) == (0, 1)
    assert cn.coin_span(board, ped, _still()) is None

    def run(coins):
        s = ThermalSettings(mesh_max_area_mm2=2.0, base_layer="Base", coins=coins)
        parts = resolve_parts(board, {"D1": {"power_w": 3.0}})
        model, _info = _build(board, s, parts)
        res = model.solve(25.0)
        return model, res

    m0, r0 = run([])
    m1, r1 = run([ped.to_dict()])
    assert r1.t_nodes[0].max() < r0.t_nodes[0].max()
    assert m1.part_routes(r1, m1.parts[0])["coin"] > 0.5 * 3.0


def test_a_partial_depth_coin_and_a_stepped_one():
    from tests.test_barrels import four_layers
    b = DesignBuilder(stackup=four_layers())
    b.pour("GND", 0, 0, 1, 1, 1)
    board = _board(b)
    names = [c.name for c in board.stackup.copper]
    region = shapely.box(10, 10, 20, 20)
    s = _still(coins=[{"name": "C", "rect": [10, 10, 20, 20], "bottom": names[1]}])
    model, info = _build(board, s, edits=None)
    blk = model.coins[0]
    assert list(blk.layers) == [0, 1] and blk.g_gap[0] > 0 and not blk.g_gap[1:].any()
    rise = _column(board, s, region, held_layer=1)
    k = mt.coin_materials()[mt.DEFAULT_COIN].k
    assert rise == pytest.approx(10.0 * model.pitch_mm[0] * 1e-3 / (k * 1e-4), rel=5e-3)
    assert "top to In1" in cn.Coin.from_dict(s.coins[0]).describe()
    # A stepped coin: a wide one through the lower layers under a narrow one
    # through the upper; they share no layer, so neither loses its area.
    st = _still(coins=[{"name": "narrow", "rect": [12, 12, 18, 18], "bottom": names[1]},
                       {"name": "wide", "rect": [8, 8, 22, 22], "top": names[2]}])
    _m, info = _build(board, st)
    areas = {r[0]: r[1].area for r in info.coin_regions}
    assert areas == pytest.approx({"narrow": 36.0, "wide": 196.0})
    # A span of one layer, or a layer the board does not have: left out.
    bad = _still(coins=[{"name": "one", "rect": [1, 1, 3, 3], "top": names[1],
                         "bottom": names[1]},
                        {"name": "nowhere", "rect": [1, 1, 3, 3], "top": "L9"}])
    _m, info = _build(board, bad)
    assert info.coins_missing == ["one", "nowhere"]


def test_a_press_fit_pedestal_cuts_only_its_own_laminate():
    """A press-fit coin through two of four layers cuts the hidden sheets of
    the laminate it spans only."""
    from tests.test_barrels import four_layers
    b = DesignBuilder(stackup=four_layers())
    b.pour("GND", 0, 0, 1, 1, 1)
    board = _board(b)
    names = [c.name for c in board.stackup.copper]
    s = _still(coins=[{"name": "C", "rect": [10, 10, 20, 20], "top": names[1],
                       "bottom": names[2], "bond": cn.PRESS_FIT}])
    model, _info = _build(board, s)
    assert model.inner_scale(0) is None and model.inner_scale(2) is None
    cut = model.inner_scale(1)
    assert cut is not None and cut.min() == 0.0 and cut.max() == 1.0


# --- NCAB's pedestal rules --------------------------------------------------------------

def _rules(board, coins, base="Base"):
    s = _still(base_layer=base)
    placed = []
    for c in coins:
        g = cn.coin_region(board, c)
        span = cn.coin_span(board, c, s)
        assert g is not None and span is not None
        placed.append((c, g, span))
    return {f.id: f for f in cn.pedestal_findings(board, placed, s)}


def test_pedestal_rules():
    ped = cn.Coin(name="P", kind=cn.KIND_PEDESTAL, designator="D1")
    b = _ims()
    _ep_part(b)
    assert _rules(_board(b), [ped]) == {}
    # A: 0.2 mm dielectric; D: 4 oz circuit copper; E: a 1.3 mm base;
    # B: a signal pad 0.15 mm from the pedestal; F: a 0.5 mm pedestal.
    b = _ims(dielectric_mm=0.2, base_mm=1.3, circuit_mm=0.14)
    _ep_part(b, signal_dx=1.9)
    small = cn.Coin(name="S", kind=cn.KIND_PEDESTAL, rect=[20, 20, 20.5, 21.0])
    found = _rules(_board(b), [ped, small])
    assert set(found) == {"pedestal-dielectric", "pedestal-pad-gap", "pedestal-copper",
                          "pedestal-base", "pedestal-size"}
    assert found["pedestal-pad-gap"].coins == ("P (D1.1, D1.2)",)
    assert found["pedestal-size"].coins == ("S (0.5 mm)",)
    assert found["pedestal-base"].coins == ("Base (1.3 mm)",)
    # Coins are not judged by the pedestal rules, nor pedestals by the coin tips.
    coin = cn.Coin(name="C", rect=[20, 20, 20.5, 21.0])
    assert _rules(_board(b), [coin]) == {}


def test_the_checklist_judges_pedestals_by_their_own_rules():
    from fyta.checklist import CONDITIONS_PAGES, find_gaps
    from fyta.project_file import ProjectFile
    b = _ims(base_mm=1.3)
    _ep_part(b)
    board = _board(b)
    pf = ProjectFile(design_path="synthetic.PrjPcb")
    pf.thermal_settings = {"base_layer": "Base", "coins": [
        {"name": "P", "kind": cn.KIND_PEDESTAL, "designator": "D1"},
        {"name": "Q", "kind": cn.KIND_PEDESTAL, "rect": [20, 20, 23, 22.5]}]}
    gaps = {g.id: g for g in find_gaps(board, pf)}
    assert "pedestal-base" in gaps and CONDITIONS_PAGES["pedestal-base"] == "materials"
    # Two pedestals of near sizes: the coin tips say nothing about them.
    assert not [k for k in gaps if k.startswith("coin-")]
