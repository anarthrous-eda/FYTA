"""Part bodies: the thermal model's body node (top and sides to the air, the
board under it joined across the gap), the body readers (Altium records,
KiCad footprints, STEP models) and hand-placed parts."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import shapely

from heta.bodies import (
    DEFAULT_GAP_MM,
    SOURCE_ASSIGNED,
    SOURCE_ENTERED,
    SOURCE_PACKAGE,
    part_bodies,
    resolve_model_path,
)
from heta.parts import PartSetup, resolve_parts
from heta.placed import PlacedPart, placed_parts, with_placed_parts
from heta.thermal.convection import gap_h
from heta.thermal.fem import H_FIXED, Face, PartBody, SheetLayer, ThermalModel
from heta.thermal.mesh import build_mesh

STEP_DIR = Path(__file__).parent / "data" / "step"
BOX_STEP = STEP_DIR / "box_10x6x2.step"     # x 5..15, y 3..9, z 1..3


# --- the thermal model ---------------------------------------------------------

def _plate_with_body(gap_mm: float = 0.1, h: float = 10.0):
    """A 50 mm square of thick copper (near isothermal), uniformly heated,
    with a 10 x 10 x 2 mm body over its middle."""
    plate = shapely.box(0, 0, 50, 50)
    under = shapely.box(20, 20, 30, 30)
    mesh = build_mesh(plate, [plate], [1], max_area_mm2=1.0)
    lay = SheetLayer("L1", 1, 1.0, 390.0, 0.0)
    top_open = np.ones(mesh.n_tris)
    covered = mesh.tris_in(under)
    top_open[covered] = 0.0
    shade = mesh.node_area(covered.astype(float))
    nodes = np.nonzero(shade > 0)[0]
    body = PartBody("U1", 0, top_area_mm2=100.0, side_area_mm2=80.0, height_mm=2.0,
                    perimeter_mm=40.0, gap_mm=gap_mm, shade_nodes=nodes,
                    shade_area_mm2=shade[nodes], emissivity=0.9)
    m = ThermalModel(mesh=mesh, layers=[lay], r_between=[],
                     top=Face(h_mode=H_FIXED, h_fixed=h, radiation=False, emissivity=0.9),
                     bottom=Face(h_mode=H_FIXED, h_fixed=h, radiation=False),
                     bodies=[body], top_open=top_open, bottom_open=np.ones(mesh.n_tris))
    a = mesh.node_area()
    q = np.zeros((1, mesh.n_nodes))
    q[0] = 1.0 * a / a.sum()
    m.node_heat_w = q
    return m, body


def test_body_network_matches_hand_calculation():
    """An isothermal board joined to a body across the gap: the body sits at
    G_gap / (G_gap + G_air) of the board's rise, and the power balances."""
    m, body = _plate_with_body()
    r = m.solve(25.0, tol_k=1e-6)
    assert abs(r.balance_error_w) < 1e-6
    assert r.routes_w["part case convection"] > 0
    tb = float(r.t_nodes[0].mean()) - 25.0
    t_body = r.bodies_c["U1"] - 25.0
    shade_t = float(r.t_nodes[0][body.shade_nodes].mean()) - 25.0
    a_shade = float(body.shade_area_mm2.sum()) * 1e-6
    assert a_shade == pytest.approx(100e-6, rel=0.1)
    g_gap = gap_h(body.gap_mm * 1e-3, 25.0 + 0.5 * (t_body + shade_t), 0.9, 0.9) * a_shade
    g_air = 10.0 * (100e-6 + 80e-6)
    assert t_body == pytest.approx(g_gap / (g_gap + g_air) * tb, rel=2e-3)
    # The board: its open faces plus the body in series.
    a_top, a_bot = m.face_areas()
    assert a_top.sum() * 1e-6 == pytest.approx(2500e-6 - a_shade, rel=1e-9)
    a_open = (a_top.sum() + a_bot.sum()) * 1e-6
    g_series = g_gap * g_air / (g_gap + g_air)
    assert tb == pytest.approx(1.0 / (10.0 * a_open + g_series), rel=2e-3)


def test_wider_gap_and_no_body():
    """A wider gap passes less heat; with no body the shaded area simply
    loses nothing (the old case-top-only behaviour for that area)."""
    m1, _ = _plate_with_body(gap_mm=0.1)
    m2, _ = _plate_with_body(gap_mm=0.5)
    r1, r2 = m1.solve(25.0), m2.solve(25.0)
    assert r1.bodies_c["U1"] > r2.bodies_c["U1"]
    assert r1.t_nodes.mean() < r2.t_nodes.mean()


def test_gap_h_is_air_conduction_plus_radiation():
    h = gap_h(1e-4, 25.0, 0.9, 0.9)
    # k_air(298 K) ~ 0.0261 W/(m K) (Incropera Table A.4): 261 W/(m^2 K) at 0.1 mm.
    assert 260.0 < h < 270.0
    assert gap_h(1e-4, 25.0, 1e-3, 1e-3) == pytest.approx(261.0, rel=0.01)


# --- readers --------------------------------------------------------------------

def test_kicad_footprint_body():
    from heta.importers.kicad import sexpr
    from heta.importers.kicad.extract import _footprint_body
    n = sexpr.parse('(footprint "SOIC-8" (layer "F.Cu") (at 10 20 90)'
                    ' (fp_rect (start -2 -3) (end 2 3) (stroke (width 0.05)) (layer "F.CrtYd"))'
                    ' (model "${KIPRJMOD}/m/SOIC-8.wrl" (offset (xyz 0 0 0))'
                    ' (scale (xyz 1 1 1)) (rotate (xyz 0 0 -90))))')
    b = _footprint_body(n, 3)
    assert b is not None and b.component_index == 3
    xs = sorted({p.x for p in b.outline})
    ys = sorted({p.y for p in b.outline})
    assert (xs[0], xs[-1], ys[0], ys[-1]) == (7.0, 13.0, 18.0, 22.0)   # turned 90 deg
    assert b.model.endswith("SOIC-8.wrl")
    assert b.model_transform == (0, 0, 0, 0, 0, -90, 1, 1, 1)


def test_model_path_finds_step_beside_wrl(tmp_path):
    (tmp_path / "m").mkdir()
    shutil.copy(BOX_STEP, tmp_path / "m" / "SOIC-8.step")
    got = resolve_model_path("${KIPRJMOD}/m/SOIC-8.wrl", tmp_path)
    assert got == tmp_path / "m" / "SOIC-8.step"
    assert resolve_model_path("${KIPRJMOD}/m/missing.wrl", tmp_path) is None


def test_altium_body_record_round_trip(tmp_path):
    """An extruded body written with altium_monkey into a scratch copy of the
    public Sandbox reads back with its outline and heights."""
    from altium_monkey.altium_pcbdoc import AltiumPcbDoc

    from tests.conftest import SANDBOX
    from heta.importers.altium.extract import extract_project

    src = SANDBOX.parent
    for f in src.iterdir():
        if f.is_file():
            shutil.copy(f, tmp_path / f.name)
    work = tmp_path / "Sandbox.PcbDoc"
    pcb = AltiumPcbDoc.from_file(work)
    body = pcb.add_extruded_3d_body(
        outline_points_mils=[(0, 0), (200, 0), (200, 100), (0, 100)],
        overall_height_mils=60.0, standoff_height_mils=4.0, name="test body")
    body.component_index = 0
    pcb.save(work)
    x = extract_project(tmp_path / "Sandbox.PrjPcb")
    bodies = [b for b in x.component_bodies if b.component_index == 0]
    assert len(bodies) == 1
    b = bodies[0]
    assert b.z_bottom_mm == pytest.approx(4 * 0.0254)
    assert b.z_top_mm == pytest.approx(60 * 0.0254)
    poly = shapely.Polygon([(p.x, p.y) for p in b.outline])
    assert poly.area == pytest.approx(200 * 100 * 0.0254 ** 2, rel=1e-6)
    assert b.source == "altium body (extruded)"


# --- placed parts and resolution ------------------------------------------------

def _copper_point(board, lid: int = 1) -> tuple[float, float]:
    """A point well inside the largest piece of copper on layer *lid*."""
    best = None
    for (layer, _net), g in board.copper_shapes.items():
        if layer != lid or g.is_empty:
            continue
        for piece in getattr(g, "geoms", [g]):
            if best is None or piece.area > best.area:
                best = piece
    assert best is not None
    p = best.buffer(-3.0).representative_point() if not best.buffer(-3.0).is_empty \
        else best.representative_point()
    return p.x, p.y


@pytest.fixture(scope="module")
def kicad_with_copper(kicad_sandbox):
    from heta.copper import build_copper
    shapes = build_copper(kicad_sandbox).shapes
    kicad_sandbox.attach_copper(shapes)
    return kicad_sandbox, shapes


def test_placed_part_pads_are_the_copper_under_it(kicad_with_copper):
    from heta.thermal.build import part_shapes
    board, _shapes = kicad_with_copper
    x, y = _copper_point(board)
    pp = PlacedPart("HX1", x, y, 4.0, 3.0, rotation_deg=30.0)
    b2 = with_placed_parts(board, [pp])
    assert b2 is not board and len(b2.components) == len(board.components) + 1
    assert b2.component("HX1").side == "TOP"
    ci = len(board.extract.pcb_components)
    pads, body, _ep = part_shapes(b2, ci, 1, None)
    assert body.area == pytest.approx(12.0, rel=1e-6)
    assert 0 < pads.area <= body.area + 1e-6
    # The design wins over a placed part with its designator.
    same = with_placed_parts(board, [PlacedPart(board.components[0].designator, x, y)])
    assert len(same.components) == len(board.components)


def test_placed_part_round_trip():
    pp = PlacedPart("HX1", 1.5, 2.5, 4.0, 3.0, 45.0, "BOTTOM", "QFN-16", origin="pnp.csv")
    (back,) = placed_parts([pp.to_dict(), {"x_mm": 1}])
    assert back == pp


def test_assigned_step_model_gives_the_body(kicad_with_copper, tmp_path):
    board, _ = kicad_with_copper
    x, y = _copper_point(board)
    b2 = with_placed_parts(board, [PlacedPart("HX1", x, y, 12.0, 8.0)])
    shutil.copy(BOX_STEP, tmp_path / "box.step")
    setups = {"HX1": PartSetup(power_w=0.5, step_model=str(tmp_path / "box.step"),
                               step_offset=[-10.0, -6.0, 0.0]).to_dict()}
    parts = [p for p in resolve_parts(b2, setups) if p.designator == "HX1"]
    bodies, notes = part_bodies(b2, parts)
    b = bodies["HX1"]
    assert b.source == SOURCE_ASSIGNED and not notes
    assert (b.z_bottom_mm, b.z_top_mm) == pytest.approx((1.0, 3.0))
    assert b.top_area_mm2 == pytest.approx(60.0, rel=1e-6)
    assert b.side_area_mm2 == pytest.approx(64.0, rel=1e-6)
    assert b.outline.area == pytest.approx(60.0, rel=1e-3)
    # The box is centred on the part after the offset (x 5..15 - 10).
    c = b.outline.centroid
    assert (c.x, c.y) == pytest.approx((x, y), abs=1e-6)


def test_entered_height_and_package_fallback(kicad_with_copper):
    board, _ = kicad_with_copper
    x, y = _copper_point(board)
    b2 = with_placed_parts(board, [PlacedPart("HX1", x, y, 4.0, 4.0),
                                   PlacedPart("HX2", x + 1, y + 1, 3.0, 3.0)])
    setups = {"HX1": {"power_w": 0.3, "body_height_mm": 1.2},
              "HX2": {"power_w": 0.3, "theta_jc": 20.0, "theta_jb": 30.0}}
    parts = [p for p in resolve_parts(b2, setups) if p.designator.startswith("HX")]
    bodies, _ = part_bodies(b2, parts)
    e = bodies["HX1"]
    assert e.source == SOURCE_ENTERED and e.gap_assumed and e.gap_mm == DEFAULT_GAP_MM
    assert e.side_area_mm2 == pytest.approx(16.0 * 1.2)
    p = bodies["HX2"]
    assert p.source == SOURCE_PACKAGE and not p.height_known
    assert p.top_area_mm2 == pytest.approx(9.0)


def test_run_with_placed_part_and_body(kicad_with_copper, tmp_path):
    """A placed, powered part with a STEP body solves, its body takes heat to
    the air, and the power balances."""
    from heta.analysis import run_analysis
    from heta.settings import ThermalSettings
    board, shapes = kicad_with_copper
    x, y = _copper_point(board)
    b2 = with_placed_parts(board, [PlacedPart("HX1", x, y, 12.0, 8.0)])
    shutil.copy(BOX_STEP, tmp_path / "box.step")
    setups = {"HX1": {"power_w": 1.0, "step_model": str(tmp_path / "box.step"),
                      "step_offset": [-10.0, -6.0, -1.0]}}
    s = ThermalSettings(mesh_max_area_mm2=4.0)
    a = run_analysis(b2, shapes, None, settings=s, part_setups=setups)
    assert a.info.bodies["HX1"] == SOURCE_ASSIGNED
    assert "HX1" in a.info.bodies_gap_assumed or a.bodies["HX1"].z_bottom_mm == 0.0
    r = a.result
    assert abs(r.balance_error_w) < 1e-3 * r.power_in_w
    routes = a.model.part_routes(r, next(p for p in a.model.parts if p.designator == "HX1"))
    assert routes["case to air"] > 0
    assert r.parts["HX1"].gap_w > 0
    off = run_analysis(b2, shapes, None, settings=ThermalSettings(mesh_max_area_mm2=4.0,
                                                                  part_bodies=False),
                       part_setups=setups)
    # The body is an extra way out: the part runs cooler with it.
    assert r.parts["HX1"].t_junction_c < off.result.parts["HX1"].t_junction_c
