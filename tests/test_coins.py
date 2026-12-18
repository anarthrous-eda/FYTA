"""Copper coins (fyta.coins): their regions, the board model with them against
closed forms (docs/validation.md, Copper coins), scenarios, the Checklist's
design tips and coins read from a drawing layer (fyta.coin_layers)."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace as NS

import numpy as np
import pytest
import shapely

from fyta import coins as cn
from fyta.importers.altium.extract import Pt2D, RawFill
from fyta.settings import ThermalSettings
from fyta.thermal import materials as mt
from tests.design_builder import DesignBuilder

SQUARE = (Pt2D(0, 0), Pt2D(30, 0), Pt2D(30, 30), Pt2D(0, 30))


def _board(b: DesignBuilder):
    board = b.board()
    board.extract = dataclasses.replace(board.extract, board_outline=SQUARE)
    return board


def _bare(pours: bool = False):
    b = DesignBuilder()
    if pours:
        b.pour("GND", 0, 0, 30, 30, 1).pour("GND", 0, 0, 30, 30, 32)
    else:
        b.pour("GND", 0, 0, 1, 1, 1)
    return _board(b)


def _still(**kw) -> ThermalSettings:
    """No faces, edges or radiation: the only way out is what a test holds."""
    return ThermalSettings(h_mode="fixed", h_top=0.0, h_bottom=0.0, radiation=False,
                           board_edges=False, mesh_max_area_mm2=2.0, **kw)


def _build(board, settings, parts=(), edits=None):
    from fyta.copper import build_copper
    from fyta.thermal.build import build_model
    return build_model(board, build_copper(board).shapes, list(parts), settings, edits=edits)


# --- the coin itself ------------------------------------------------------------------

def test_metals_are_sourced_and_the_default_is_copper():
    lib = mt.coin_materials()
    assert mt.DEFAULT_COIN in lib and 380 < lib[mt.DEFAULT_COIN].k < 400
    for name, m in lib.items():
        assert len(m.source) > 20 and "http" in m.source, name


def test_a_coin_round_trips_and_saves_only_what_it_sets():
    c = cn.Coin(name="C1", rect=[1, 2, 5, 6])
    assert c.to_dict() == {"name": "C1", "rect": [1, 2, 5, 6], "material": mt.DEFAULT_COIN}
    p = cn.Coin(name="C2", designator="U1", fit=cn.FIT_BODY, margin_mm=0.5,
                bond=cn.PRESS_FIT, r_k_cm2_w=0.2, material="Copper C10200 (OFHC)")
    back = cn.Coin.from_dict(p.to_dict())
    assert back == p
    junk = cn.Coin.from_dict({"name": "x", "rect": [1, 2], "bond": "glued", "fit": "?",
                              "material": "Unobtainium", "r_k_cm2_w": -3})
    assert (junk.rect, junk.bond, junk.fit, junk.material, junk.r_k_cm2_w) == (
        [], cn.BONDED, cn.FIT_PAD, mt.DEFAULT_COIN, 0.0)
    assert "press-fit" in p.describe() and "U1's body +0.5" in p.describe()


def test_regions_from_a_rectangle_a_polygon_and_a_part():
    b = DesignBuilder()
    b.part("U1", "x", {"1": "GND", "2": "GND"}, at=(10.0, 10.0))
    board = _board(b)
    assert cn.coin_region(board, cn.Coin(rect=[4, 3, 1, 1])).bounds == (1, 1, 4, 3)
    tri = cn.coin_region(board, cn.Coin(polygon=[[0, 0], [4, 0], [0, 4]]))
    assert tri.area == pytest.approx(8.0)
    body = cn.coin_region(board, cn.Coin(designator="U1", fit=cn.FIT_BODY))
    grown = cn.coin_region(board, cn.Coin(designator="U1", fit=cn.FIT_BODY, margin_mm=1.0))
    assert body is not None and grown is not None and grown.area > body.area
    assert grown.contains(body)
    assert cn.coin_region(board, cn.Coin(designator="U9")) is None
    assert cn.coin_region(board, cn.Coin()) is None
    assert cn.coin_size(shapely.box(0, 0, 10, 4)) == pytest.approx((10, 4))


# --- the model against closed forms ---------------------------------------------------

def _column(mode: str):
    """Heat into the top layer over a 10 x 10 mm coin, its bottom held: all of
    it goes down the coin's metal (the faces and edges are shut)."""
    from fyta.thermal.fem import FixedRegion
    s = _still(mesh_mode=mode, coins=[{"name": "C1", "rect": [10, 10, 20, 20]}])
    model, info = _build(_bare(), s)
    m = model.mesh
    region = info.coin_regions[0][1]
    a = m.node_area(m.tri_share(region))
    q = np.zeros((model.n_layers, m.n_nodes))
    q[0] = 10.0 * a / a.sum()
    model.node_heat_w = q
    inside = np.nonzero(a > 0)[0]
    model.fixed = [FixedRegion("base", model.n_layers - 1, inside, 25.0)]
    res = model.solve(25.0)
    rise = float((res.t_nodes[0] * a).sum() / a.sum()) - 25.0
    return model, rise


@pytest.mark.parametrize("mode", ["conforming", "coverage"])
def test_a_coin_conducts_as_a_metal_column(mode):
    model, rise = _column(mode)
    k = mt.coin_materials()[mt.DEFAULT_COIN].k
    # P t / (k A), t the copper layers' centre-to-centre distance.
    expect = 10.0 * model.pitch_mm[0] * 1e-3 / (k * 1e-4)
    # The laminate's own chain in parallel takes k_z / k of it.
    assert rise == pytest.approx(expect, rel=2e-3)


@pytest.mark.parametrize("r", [0.5, 5.0])
def test_a_press_fit_side_wall_conducts_as_its_area_resistance(r):
    """Every layer held outside the coin, heat into its middle: all of it
    crosses the side wall, G = perimeter x thickness / R''."""
    from fyta.thermal.build import BuildInfo, _stack
    from fyta.thermal.fem import FixedRegion
    board = _bare(pours=True)
    s = _still(coins=[{"name": "C1", "rect": [10, 10, 20, 20], "bond": cn.PRESS_FIT,
                       "r_k_cm2_w": r}])
    model, info = _build(board, s)
    m = model.mesh
    region = info.coin_regions[0][1]
    inner = region.buffer(-cn.interface_band_mm(region), join_style="mitre")
    strict = shapely.contains_xy(region.buffer(-1e-6), m.xy[:, 0], m.xy[:, 1])
    out = np.nonzero(~strict)[0]
    model.fixed = [FixedRegion(f"L{k}", k, out, 25.0) for k in range(model.n_layers)]
    a = m.node_area(m.tri_share(inner))
    q = np.zeros((model.n_layers, m.n_nodes))
    q[0] = a / a.sum()
    model.node_heat_w = q
    res = model.solve(25.0)
    edge = np.nonzero(shapely.dwithin(shapely.boundary(inner), shapely.points(m.xy), 1e-6))[0]
    rise = float(res.t_nodes[:, edge].mean()) - 25.0
    thickness = _stack(board, s, {}, BuildInfo()).thickness_mm
    g = 40e-3 * thickness * 1e-3 / (r * 1e-4)
    # The band's own metal in series adds a little at the low resistance.
    assert rise == pytest.approx(1.0 / g, rel=3e-2)


def _square_rise(coin: bool = False, vias: tuple = ()) -> float:
    """2 W into the top layer over 10 x 10 mm, its bottom held there: the
    mean rise (K)."""
    from fyta.thermal.build import ModelEdits
    from fyta.thermal.fem import FixedRegion
    s = _still(coins=[{"name": "C", "rect": [10, 10, 20, 20]}] if coin else [])
    model, _info = _build(_bare(pours=True), s, edits=ModelEdits(vias=list(vias)))
    m = model.mesh
    a = m.node_area(m.tri_share(shapely.box(10, 10, 20, 20)))
    q = np.zeros((model.n_layers, m.n_nodes))
    q[0] = 2.0 * a / a.sum()
    model.node_heat_w = q
    model.fixed = [FixedRegion("base", model.n_layers - 1, np.nonzero(a > 0)[0], 25.0)]
    res = model.solve(25.0)
    return float((res.t_nodes[0] * a).sum() / a.sum()) - 25.0


def test_a_dense_copper_filled_via_array_approaches_the_coin():
    """400 copper-filled 0.4 mm vias at 0.5 mm pitch are half copper: about
    twice the coin's resistance (docs/validation.md, Copper coins)."""
    vias = [(10.25 + 0.5 * i, 10.25 + 0.5 * j, 0.4, mt.FILL_COPPER)
            for i in range(20) for j in range(20)]
    coin, filled = _square_rise(coin=True), _square_rise(vias=vias)
    share = 400 * np.pi * 0.2 ** 2 / 100.0
    assert coin < filled
    assert filled == pytest.approx(coin / share, rel=3e-2)


def test_a_coin_under_a_part_takes_its_heat_down():
    from fyta.parts import resolve_parts

    def run(coins):
        b = DesignBuilder()
        b.pour("GND", 0, 0, 30, 30, 1).pour("GND", 0, 0, 30, 30, 32)
        b.part("U1", "x", {"1": "GND"}, at=(15.0, 15.0))
        board = _board(b)
        s = ThermalSettings(mesh_max_area_mm2=2.0, coins=coins, contacts=[
            {"name": "plate", "side": "bottom", "mode": "fixed", "t_c": 25.0,
             "rect": [12, 12, 18, 18]}])
        parts = resolve_parts(board, {"U1": {"power_w": 2.0}})
        model, info = _build(board, s, parts)
        res = model.solve(25.0)
        return model, info, res

    m0, _i0, r0 = run([])
    m1, info, r1 = run([{"name": "C1", "rect": [13, 13, 17, 17]}])
    assert r1.t_nodes[0].max() < r0.t_nodes[0].max() - 1.0
    routes = m1.part_routes(r1, m1.parts[0])
    # The footprint is one small pad: the rest of what the coin carries
    # reaches it in the top copper first (the "sideways" route).
    assert routes["coin"] > 0.05
    assert m0.part_routes(r0, m0.parts[0])["coin"] == 0.0
    assert any("Copper coins and pedestals: C1" in n for n in info.notes)


def test_vias_inside_a_coin_and_overlaps_and_misses():
    b = DesignBuilder()
    b.pour("GND", 0, 0, 30, 30, 1).pour("GND", 0, 0, 30, 30, 32)
    b.via("GND", 15, 15).via("GND", 16, 15).via("GND", 25, 25)
    board = _board(b)
    s = _still(coins=[{"name": "A", "rect": [12, 12, 18, 18]},
                      {"name": "B", "rect": [16, 12, 22, 18]},       # overlaps A
                      {"name": "Off", "rect": [40, 40, 50, 50]},     # off the board
                      {"name": "Who", "designator": "U9"}])          # no such part
    model, info = _build(board, s)
    assert info.n_coin_barrels == 2 and len(model.barrels) == 1
    assert [r[0] for r in info.coin_regions] == ["A", "B"]
    a, bb = info.coin_regions[0][1], info.coin_regions[1][1]
    assert a.intersection(bb).area == pytest.approx(0.0, abs=1e-6)
    assert bb.area == pytest.approx(24.0)
    assert info.coins_missing == ["Off", "Who"]
    assert len(model.coins) == 2


def test_settings_say_what_a_coin_is():
    words = " ".join(ThermalSettings(coins=[{"name": "C", "rect": [0, 0, 1, 1],
                                              "bond": cn.PRESS_FIT}]).assumptions())
    assert "1 copper coin(s)" in words and "1 press-fit" in words
    back = ThermalSettings.from_dict({"coins": [{"name": "C"}, "junk"]})
    assert back.coins == [{"name": "C"}]


# --- scenarios ------------------------------------------------------------------------

def test_a_scenario_adds_a_coin_under_a_part():
    from fyta.scenarios import Scenario, scenario_edits
    sc = Scenario(name="coin", coins=[cn.Coin(name="Coin under U1", designator="U1",
                                              margin_mm=0.5).to_dict()])
    back = Scenario.from_dict(sc.to_dict())
    assert back.coins == sc.coins
    assert "adds Coin under U1: U1's exposed pad +0.5" in back.describe()
    assert "coins" not in Scenario(name="none").to_dict()
    b = DesignBuilder()
    b.part("U1", "x", {"1": "GND"}, at=(15.0, 15.0))
    board = _board(b)
    edits = scenario_edits(board, sc)
    assert edits.coins == sc.coins
    _model, info = _build(board, _still(), edits=edits)
    assert [r[0] for r in info.coin_regions] == ["Coin under U1"]


# --- design tips (NCAB) ---------------------------------------------------------------

def _placed(*rects, names=None):
    names = names or [f"C{i + 1}" for i in range(len(rects))]
    return [(cn.Coin(name=n, rect=list(r)), shapely.box(*r)) for n, r in zip(names, rects,
                                                                              strict=True)]


def _ids(findings):
    return {f.id for f in findings}


def test_design_tips():
    board = DesignBuilder().board()
    good = _placed((0, 0, 10, 8), (20, 0, 30, 8), (0, 20, 12, 18 + 2))
    assert cn.design_findings(board, good) == []
    # Sizes 0.5 mm apart; long and short sides 0.5 mm apart; 0.1 mm apart.
    assert "coin-size-step" in _ids(cn.design_findings(board, _placed((0, 0, 10, 8),
                                                                      (20, 0, 30.5, 8))))
    found = cn.design_findings(board, _placed((0, 0, 10, 9.5), (20, 0, 30, 9.9)))
    near_square = next(f for f in found if f.id == "coin-near-square")
    assert any("taken as square" in c for c in near_square.coins)
    assert any("0.5 mm" in c for c in near_square.coins)
    assert "coin-spacing" in _ids(cn.design_findings(board, _placed((0, 0, 10, 8),
                                                                    (10.5, 0, 20.5, 8))))
    many = _placed(*[(15 * i, 0, 15 * i + 10, 8) for i in range(33)])
    assert "coin-count" in _ids(cn.design_findings(board, many))
    holes = DesignBuilder()
    holes.via("GND", 2, 2, hole=0.3).via("GND", 4, 2, hole=0.4).via("GND", 22, 2, hole=0.3)
    found = cn.design_findings(holes.board(), _placed((0, 0, 10, 8), (20, 0, 30, 8)))
    (f,) = [f for f in found if f.id == "coin-hole-sizes"]
    assert f.coins == ("C1 (0.3, 0.4 mm)",)


def test_the_checklist_lists_coin_gaps():
    from fyta.checklist import CONDITIONS_PAGES, find_gaps
    from fyta.project_file import ProjectFile
    b = DesignBuilder()
    b.pour("GND", 0, 0, 30, 30, 1)
    board = _board(b)
    pf = ProjectFile(design_path="synthetic.PrjPcb")
    pf.thermal_settings = {"coins": [
        {"name": "A", "rect": [0, 0, 10, 9.5], "bond": cn.PRESS_FIT},
        {"name": "Off", "rect": [40, 40, 50, 50]}]}
    gaps = {g.id: g for g in find_gaps(board, pf)}
    assert gaps["coin-no-region"].items == ("Off",)
    assert gaps["coin-press-fit-assumed"].items == ("A",)
    assert "coin-near-square" in gaps
    assert all(CONDITIONS_PAGES[k] == "coins" for k in gaps if k.startswith("coin-"))
    pf.thermal_settings = {}
    assert not [g for g in find_gaps(board, pf) if g.id.startswith("coin-")]


# --- coins read from a drawing layer --------------------------------------------------

def test_coins_from_an_altium_mechanical_layer():
    from fyta import coin_layers as cl
    b = DesignBuilder()
    # Mechanical 13 (layer 69): a coin drawn as four tracks, the board's
    # outline drawn on it too; Mechanical 2 (58): a filled rotated coin.
    for a, bb in (((5, 5), (11, 5)), ((11, 5), (11, 9)), ((11, 9), (5, 9)), ((5, 9), (5, 5))):
        b.track("", a, bb, width=0.2, layer=69)
    for a, bb in (((0, 0), (30, 0)), ((30, 0), (30, 30)), ((30, 30), (0, 30)),
                  ((0, 30), (0, 0))):
        b.track("", a, bb, width=0.1, layer=69)
    b.track("GND", (0, 15), (30, 15), layer=1)                       # copper: never a coin
    board = _board(b)
    board.extract = dataclasses.replace(board.extract, fills=(
        RawFill(x1_mm=20, y1_mm=20, x2_mm=24, y2_mm=26, rotation_deg=30.0, layer_id=58,
                net_index=-1, is_keepout=False),))
    layers = {lay.name: lay for lay in cl.coin_layers(board)}
    assert set(layers) == {"Mechanical 13", "Mechanical 2"}
    assert layers["Mechanical 13"].n_shapes == 1
    shapes = cl.layer_shapes(board, layers["Mechanical 13"].key)
    coins = cl.coins_from_shapes(shapes, "Mechanical 13", start=3, bond=cn.PRESS_FIT)
    assert len(coins) == 1 and coins[0].name == "Coin 3" and coins[0].bond == cn.PRESS_FIT
    assert coins[0].rect == pytest.approx([5, 5, 11, 9])
    assert "outline" not in coins[0].where()
    rotated = cl.coins_from_shapes(cl.layer_shapes(board, layers["Mechanical 2"].key), "M2")
    assert rotated[0].polygon and not rotated[0].rect
    assert cn.coin_region(board, rotated[0]).area == pytest.approx(24.0, rel=1e-3)
    assert "1 shape(s), 6 x 4 mm" == cl.describe_shapes(
        cl.layer_shapes(board, layers["Mechanical 13"].key))


KICAD_BOARD = """(kicad_pcb (version 20240108) (generator "test")
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (50 "User.1" user))
  (gr_rect (start 10 -20) (end 16 -14) (layer "User.1") (width 0.1))
  (gr_rect (start 0 0) (end 1 1) (layer "F.SilkS") (width 0.1))
  (footprint "COIN" (layer "F.Cu") (at 50 -50 90)
    (fp_rect (start -2 -1) (end 2 1) (layer "User.2") (width 0.1)))
)
"""


def test_coins_from_kicad_user_layers(tmp_path):
    from fyta import coin_layers as cl
    path = tmp_path / "coins.kicad_pcb"
    path.write_text(KICAD_BOARD, encoding="utf-8")
    board = NS(kind="kicad", path=path, extract=None)
    layers = {lay.name: lay for lay in cl.coin_layers(board)}
    assert set(layers) == {"User.1", "User.2"}
    (c,) = cl.coins_from_shapes(cl.layer_shapes(board, layers["User.1"].key), "User.1")
    assert c.rect == pytest.approx([10, 14, 16, 20])          # y-up, as the importer
    (r,) = cl.layer_shapes(board, layers["User.2"].key)
    x0, y0, x1, y1 = r.bounds                                  # turned a quarter: 2 x 4
    assert (x1 - x0, y1 - y0) == pytest.approx((2, 4))
    assert r.centroid.x == pytest.approx(50) and r.centroid.y == pytest.approx(50)


GERBER = """%FSLAX46Y46*%
%MOMM*%
%ADD10C,0.200000*%
D10*
X0Y0D02*
X10000000Y0D01*
X10000000Y8000000D01*
X0Y8000000D01*
X0Y0D01*
G36*
X20000000Y0D02*
X26000000Y0D01*
X26000000Y4000000D01*
X20000000Y4000000D01*
X20000000Y0D01*
G37*
M02*
"""


def test_coins_from_a_gerber_drawing(tmp_path):
    from fyta import coin_layers as cl
    path = tmp_path / "coins.gbr"
    path.write_text(GERBER, encoding="ascii")
    shapes = sorted(cl.gerber_shapes(path), key=lambda p: p.centroid.x)
    assert len(shapes) == 2
    stroked, filled = shapes
    # The stroke's middle: 10 x 8 mm, within the round caps' corners.
    assert cn.coin_size(stroked) == pytest.approx((10, 8), abs=0.02)
    assert filled.area == pytest.approx(24.0, rel=1e-3)
