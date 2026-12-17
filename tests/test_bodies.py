"""Part bodies: the thermal model's body node (top and sides to the air, the
board under it joined across the gap), the body readers (Altium records,
KiCad footprints, STEP models) and hand-placed parts."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import shapely

from fyta.bodies import (
    DEFAULT_GAP_MM,
    SOURCE_ASSIGNED,
    SOURCE_ENTERED,
    SOURCE_PACKAGE,
    part_bodies,
    preview_bodies,
    resolve_model_path,
)
from fyta.parts import PartSetup, resolve_parts
from fyta.placed import PlacedPart, placed_parts, with_placed_parts
from fyta.thermal.convection import gap_h
from fyta.thermal.fem import H_FIXED, Face, PartBody, SheetLayer, ThermalModel
from fyta.thermal.mesh import build_mesh

STEP_DIR = Path(__file__).parent / "data" / "step"
BOX_STEP = STEP_DIR / "box_10x6x2.step"     # x 5..15, y 3..9, z 1..3
STEPPED_STEP = STEP_DIR / "stepped_block.step"   # L-shaped, 48 mm^2 plan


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
    from fyta.importers.kicad import sexpr
    from fyta.importers.kicad.extract import _footprint_body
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

    from tests.conftest import INTERNAL_TEST_DESIGN
    from fyta.importers.altium.extract import extract_project

    src = INTERNAL_TEST_DESIGN.parent
    for f in src.iterdir():
        if f.is_file():
            shutil.copy(f, tmp_path / f.name)
    work = tmp_path / "InternalTestDesign.PcbDoc"
    pcb = AltiumPcbDoc.from_file(work)
    body = pcb.add_extruded_3d_body(
        outline_points_mils=[(0, 0), (200, 0), (200, 100), (0, 100)],
        overall_height_mils=60.0, standoff_height_mils=4.0, name="test body")
    body.component_index = 0
    pcb.save(work)
    x = extract_project(tmp_path / "InternalTestDesign.PrjPcb")
    bodies = [b for b in x.component_bodies if b.component_index == 0]
    assert len(bodies) == 1
    b = bodies[0]
    assert b.z_bottom_mm == pytest.approx(4 * 0.0254)
    assert b.z_top_mm == pytest.approx(60 * 0.0254)
    poly = shapely.Polygon([(p.x, p.y) for p in b.outline])
    assert poly.area == pytest.approx(200 * 100 * 0.0254 ** 2, rel=1e-6)
    assert b.source == "altium body (extruded)"


def _altium_rec(model: str, xf: tuple, outline=(), z_top=0.0, z_bottom=0.0,
                kind: str = "model"):
    from fyta.importers.altium.extract import Pt2D, RawComponentBody
    return RawComponentBody(component_index=0, outline=tuple(Pt2D(*p) for p in outline),
                            z_bottom_mm=z_bottom, z_top_mm=z_top,
                            source=f"altium body ({kind})", model=model, model_transform=xf)


def _altium_model_at(rot: tuple, bottom: bool, dz: float = 0.0):
    from fyta.bodies import _design_model
    rec = _altium_rec(str(BOX_STEP), (0.0, 0.0, dz, *rot, 0.0))
    return _design_model(None, "J1", rec, None, 0.0, 0.0, 0.0, bottom, STEP_DIR, [])


def test_altium_bottom_model_is_the_top_seen_through_the_board():
    """Altium stores a bottom body's rotation as seen through the board (rz
    negated): the same model placed on the bottom at the same spot is the
    top one mirrored in x, not turned half round."""
    def bounds(rz, bottom):
        return _altium_model_at((0.0, 0.0, rz), bottom).outline.bounds

    x0, y0, x1, y1 = bounds(90.0, False)          # box x 5..15, y 3..9 turned 90 deg
    assert (x0, y0, x1, y1) == pytest.approx((-9, 5, -3, 15))
    assert bounds(-90.0, True) == pytest.approx((3, 5, 9, 15))   # mirrored in x


def test_altium_bottom_model_is_turned_over_about_x():
    """A bottom body is the part turned over about the board's x axis: its
    model is rotated as stored, then mirrored in y. Unturned, the box (x
    5..15, y 3..9) lands at y -9..-3, not mirrored in x to x -15..-5."""
    b = _altium_model_at((0.0, 0.0, 0.0), True)
    assert b.outline.bounds == pytest.approx((5, -9, 15, -3))


def test_altium_bottom_upright_model_faces_the_same_way_as_altium():
    """A model stood up by a quarter turn about x (a connector drawn lying
    down, as many makers draw them): on the top the box (z 1..3) reaches y
    -3..-1; on the bottom it is mirrored in y to 1..3, so a connector's mouth
    faces the board edge it faces in Altium, and the height stays upwards
    from the mounting face."""
    top = _altium_model_at((90.0, 0.0, 0.0), False, dz=0.5)
    bot = _altium_model_at((90.0, 0.0, 0.0), True, dz=0.5)
    assert top.outline.bounds == pytest.approx((5, -3, 15, -1))
    assert bot.outline.bounds == pytest.approx((5, 1, 15, 3))
    assert (bot.z_bottom_mm, bot.z_top_mm) == pytest.approx((top.z_bottom_mm, top.z_top_mm))
    assert bot.z_top_mm == pytest.approx(9.5)


def test_design_model_keeps_its_colours():
    """A design's model brings its STEP colours, one per triangle, for the
    3D view (View > Model Colours); a model without any brings none."""
    from fyta.bodies import _design_model

    def body(name):
        rec = _altium_rec(str(STEP_DIR / name), (0.0,) * 7)
        return _design_model(None, "U1", rec, None, 0.0, 0.0, 0.0, False, STEP_DIR, [])

    b = body("box_coloured.step")
    assert b.mesh_rgb is not None and len(b.mesh_rgb) == len(b.mesh_tris)
    reds = np.isclose(b.mesh_rgb[:, 0], 0.8, atol=2e-3)
    blues = np.isclose(b.mesh_rgb[:, 2], 0.9, atol=2e-3)
    assert reds.sum() == 10 and blues.sum() == 2
    assert body("box_10x6x2.step").mesh_rgb is None


@pytest.mark.parametrize("at", [(0.0, 0.0, 0.0, False), (12.5, -3.0, 90.0, False),
                                (-4.0, 7.25, 33.0, True), (40.0, 2.0, 180.0, True)])
def test_body_from_unplaced_mesh_matches_measuring_it_placed(at):
    """Turning, moving and mirroring a mesh in the board's plane changes no
    area or height, so measuring the unplaced mesh and placing the outline
    gives the body measuring the placed mesh does."""
    from fyta import bodies
    from fyta.geometry.step_model import Mesh, body_metrics

    xyz, tris = bodies._read(STEPPED_STEP)
    b = bodies._from_mesh("U1", xyz, tris, at, "test", "")
    placed = bodies._place(xyz, *at)
    ref = body_metrics(Mesh(vertices=placed, triangles=tris))
    assert np.allclose(b.mesh_xyz, placed)
    assert (b.top_area_mm2, b.side_area_mm2, b.bottom_area_mm2) == pytest.approx(
        (ref.top_area_mm2, ref.side_area_mm2, ref.bottom_area_mm2), rel=1e-12)
    assert b.z_top_mm == pytest.approx(ref.z_max_mm)
    assert b.outline.area == pytest.approx(ref.outline.area, rel=1e-6)
    # The outline union snaps to a 1e-4 mm grid, in the frame it is made
    # in: a turned edge lands up to that far from where the other put it.
    assert b.outline.symmetric_difference(ref.outline).area < 1e-4 * b.outline.length


def test_body_metrics_kept_on_disk_for_the_next_session(tmp_path, monkeypatch):
    """A mesh measured once is answered from disk after the in-memory store
    is gone (a new session), without measuring it again."""
    from fyta import bodies
    from fyta.geometry import step_model

    monkeypatch.setattr("fyta.board.CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(bodies, "_METRICS", {})
    xyz, tris = bodies._read(STEPPED_STEP)
    first = bodies._from_mesh("U1", xyz, tris, (5.0, 5.0, 45.0, False), "test", "")
    assert len(list((tmp_path / "cache" / "body-metrics").glob("*.json"))) == 1
    bodies._METRICS.clear()

    def no_measuring(*_a, **_k):
        raise AssertionError("measured again")
    monkeypatch.setattr(step_model, "body_metrics", no_measuring)
    monkeypatch.setattr(bodies, "_down_face_height", no_measuring)
    again = bodies._from_mesh("U2", xyz, tris, (-5.0, 1.0, 120.0, True), "test", "")
    assert (again.top_area_mm2, again.side_area_mm2, again.z_bottom_mm, again.z_top_mm) == \
        (first.top_area_mm2, first.side_area_mm2, first.z_bottom_mm, first.z_top_mm)
    assert again.outline.area == pytest.approx(first.outline.area, rel=1e-12)


def test_altium_extruded_pieces_make_one_body():
    """A chip drawn as two end caps and a middle is one body over all three,
    not one of its caps."""
    from types import SimpleNamespace

    from fyta.bodies import _one_body
    from fyta.importers.altium.extract import Pt2D

    caps = [((-0.5, -0.25), (-0.3, -0.25), (-0.3, 0.25), (-0.5, 0.25)),
            ((-0.3, -0.25), (0.3, -0.25), (0.3, 0.25), (-0.3, 0.25)),
            ((0.3, -0.25), (0.5, -0.25), (0.5, 0.25), (0.3, 0.25))]
    recs = [_altium_rec("", (0,) * 7, outline=o, z_top=0.55, kind="extruded") for o in caps]
    comp = SimpleNamespace(layer_name="TOP", center=Pt2D(0.0, 0.0), rotation_deg=0.0,
                           parameters={})
    board = SimpleNamespace(extract=SimpleNamespace(pcb_components=[comp]))
    rp = SimpleNamespace(designator="C1", step_model="", body_mm=None, body_height_mm=None,
                         standoff_mm=None, two_resistor=False)
    b = _one_body(board, rp, 0, recs, STEP_DIR, STEP_DIR)
    assert b.outline.bounds == pytest.approx((-0.5, -0.25, 0.5, 0.25))
    assert (b.z_bottom_mm, b.z_top_mm) == pytest.approx((0.0, 0.55))


def test_design_body_is_the_design_alone():
    """design_body gives what the design's model (or extruded body) makes,
    whatever is entered for the part; a model it cannot find gives no body
    and a note saying why, and a part without records gives neither."""
    from types import SimpleNamespace

    from fyta.bodies import SOURCE_DESIGN_MODEL, SOURCE_RECORD, design_body
    from fyta.importers.altium.extract import Pt2D

    def board(recs):
        comp = SimpleNamespace(designator="U1", layer_name="TOP", center=Pt2D(0.0, 0.0),
                               rotation_deg=0.0, parameters={})
        return SimpleNamespace(extract=SimpleNamespace(
            pcb_components=[comp], component_bodies=recs,
            pcbdoc_path=str(STEP_DIR / "x.PcbDoc")))

    model = _altium_rec(str(BOX_STEP), (0.0,) * 7)
    b, notes = design_body(board([model]), "U1")
    assert b is not None and b.source == SOURCE_DESIGN_MODEL and not notes
    assert (b.z_bottom_mm, b.z_top_mm) == pytest.approx((1.0, 3.0))
    box = _altium_rec("", (0,) * 7, outline=((0, 0), (2, 0), (2, 1), (0, 1)), z_top=1.5,
                      z_bottom=0.2, kind="extruded")
    b, _ = design_body(board([box]), "U1")
    assert b.source == SOURCE_RECORD and b.height_mm == pytest.approx(1.3)
    gone = _altium_rec(str(STEP_DIR / "missing.step"), (0.0,) * 7)
    b, notes = design_body(board([gone]), "U1")
    assert b is None and notes and "not found" in notes[0]
    assert design_body(board([]), "U1") == (None, [])
    assert design_body(board([model]), "U9") == (None, [])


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
def kicad_with_copper(kicad_internal_test_design):
    from fyta.copper import build_copper
    shapes = build_copper(kicad_internal_test_design).shapes
    kicad_internal_test_design.attach_copper(shapes)
    return kicad_internal_test_design, shapes


def test_placed_part_pads_are_the_copper_under_it(kicad_with_copper):
    from fyta.thermal.build import part_shapes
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


def test_preview_bodies_read_only_what_changed(kicad_with_copper, monkeypatch):
    import fyta.bodies as bodies_mod
    board, _ = kicad_with_copper
    x, y = _copper_point(board)
    setups = {"HX1": {"power_w": 0.3, "body_height_mm": 1.2},
              "HX2": {"power_w": 0.3, "body_height_mm": 2.0}}
    read: list[str] = []
    real = bodies_mod.part_bodies

    def counting(b, parts, **kw):
        parts = list(parts)
        read.extend(p.designator for p in parts)
        return real(b, parts, **kw)

    monkeypatch.setattr(bodies_mod, "part_bodies", counting)

    def shown(px):
        b2 = with_placed_parts(board, [PlacedPart("HX1", px, y, 4.0, 4.0),
                                       PlacedPart("HX2", x + 1, y + 1, 3.0, 3.0, 0.0,
                                                  "BOTTOM")])
        parts = [p for p in resolve_parts(b2, setups) if p.designator.startswith("HX")]
        return preview_bodies(b2, parts, cache)

    cache: dict = {}
    out = shown(x)
    assert set(out) == {"HX1", "HX2"} and sorted(read) == ["HX1", "HX2"]
    assert not out["HX1"][1] and out["HX2"][1]            # HX2 on the bottom
    assert out["HX1"][0].z_top_mm == pytest.approx(1.2)
    read.clear()
    again = shown(x)
    assert not read and again["HX1"][0] is out["HX1"][0]  # nothing read again
    moved = shown(x + 0.5)                                # HX1 dragged
    assert read == ["HX1"] and moved["HX2"][0] is out["HX2"][0]
    assert moved["HX1"][0].outline.centroid.x == pytest.approx(
        out["HX1"][0].outline.centroid.x + 0.5)
    assert len(cache) == len(moved)                       # no trail of old places


def test_run_with_placed_part_and_body(kicad_with_copper, tmp_path):
    """A placed, powered part with a STEP body solves, its body takes heat to
    the air, and the power balances."""
    from fyta.analysis import run_analysis
    from fyta.settings import ThermalSettings
    board, shapes = kicad_with_copper
    x, y = _copper_point(board)
    b2 = with_placed_parts(board, [PlacedPart("HX1", x, y, 12.0, 8.0)])
    shutil.copy(BOX_STEP, tmp_path / "box.step")
    setups = {"HX1": {"power_w": 1.0, "step_model": str(tmp_path / "box.step"),
                      "step_offset": [-10.0, -6.0, -1.0]}}
    s = ThermalSettings(mesh_max_area_mm2=4.0)
    # The progress protocol of FYPA's solve dialog: the stage count first,
    # then each stage, with detail lines under them (each solver iteration).
    heard: list[tuple[str, object]] = []
    a = run_analysis(b2, shapes, None, settings=s, part_setups=setups,
                     progress=lambda m: heard.append(("stage", m)),
                     detail=lambda m: heard.append(("detail", m)),
                     stages=lambda n: heard.append(("stages", n)))
    assert heard[0] == ("stages", 6)
    assert [m for k, m in heard if k == "stage"][0] == "Reading the parts…"
    assert len([m for k, m in heard if k == "stage"]) == 6
    steps = [m for k, m in heard if k == "detail" and "iteration" in str(m)]
    assert len(steps) == a.result.iterations
    # A cancel between solver iterations ends the solve.
    from fyta.analysis import Cancelled
    calls: list[str] = []

    def cancel_after_first_step() -> bool:
        return any("iteration 1" in c for c in calls)

    with pytest.raises(Cancelled):
        run_analysis(b2, shapes, None, settings=s, part_setups=setups,
                     detail=calls.append, cancelled=cancel_after_first_step)
    # A cancel during the model's build ends it there: Stop doesn't wait for
    # the parts, heatsinks and air to be placed.
    stages: list[str] = []

    def cancel_once_meshing() -> bool:
        return any(m.startswith("Meshing") for m in stages)

    with pytest.raises(Cancelled):
        run_analysis(b2, shapes, None, settings=s, part_setups=setups,
                     progress=stages.append, cancelled=cancel_once_meshing)
    assert not any(m.startswith("Placing") for m in stages)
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


# --- the heat area: a margin inside the body, and parts with no pads -----------------

def test_heat_region_and_area_weights():
    """A 10 x 10 mm body with a 2 mm margin is the central 6 x 6 mm; heat
    over a region splits by the area each triangle overlaps, exactly,
    whether or not the mesh follows the region's edges."""
    from fyta.thermal.build import area_weights, heat_region
    body = shapely.box(0, 0, 10, 10)
    r = heat_region(body, 2.0)
    assert r is not None and r.bounds == pytest.approx((2, 2, 8, 8)) and r.area == 36.0
    assert heat_region(body, 0.0).equals(body)
    assert heat_region(body, 5.0) is None and heat_region(body, 6.0) is None
    mesh = build_mesh(shapely.box(-20, -20, 30, 30), [shapely.Polygon()], [1],
                      max_area_mm2=20.0)
    nodes, w = area_weights(mesh, r)
    assert w.sum() == pytest.approx(1.0) and len(nodes) > 3
    # The heat's centre is the region's centre.
    cx, cy = (mesh.xy[nodes] * w[:, None]).sum(axis=0)
    assert (cx, cy) == pytest.approx((5.0, 5.0), abs=0.6)
    assert area_weights(mesh, heat_region(body, 4.5)) is not None
    # A region inside one triangle still lands on that triangle's corners.
    tiny = shapely.box(4.9, 4.9, 5.1, 5.1)
    nodes, w = area_weights(mesh, tiny)
    assert 1 <= len(nodes) <= 6 and w.sum() == pytest.approx(1.0)
    assert area_weights(mesh, shapely.box(100, 100, 101, 101)) is None


def test_ball_pads_share_heat_by_area_however_the_mesh_falls():
    """A BGA's pads, smaller than the triangles under them: each takes heat
    by its own area (a pad whose triangles' centres all miss it too), so a
    grid of equal pads splits evenly, the pads' union being the sum of the
    pads one by one."""
    from fyta.thermal.build import area_weights
    mesh = build_mesh(shapely.box(-20, -20, 30, 30), [shapely.Polygon()], [1],
                      max_area_mm2=20.0)
    pads = [shapely.Point(1.3 + 0.8 * i, 2.1 + 0.8 * j).buffer(0.2, quad_segs=8)
            for i in range(6) for j in range(6)]
    one = [area_weights(mesh, p) for p in pads]
    assert all(s is not None for s in one)                  # none left out
    expect = np.zeros(mesh.n_nodes)
    for nodes, w in one:
        np.add.at(expect, nodes, w / len(pads))
    nodes, w = area_weights(mesh, shapely.union_all(pads))
    got = np.zeros(mesh.n_nodes)
    got[nodes] = w
    assert got == pytest.approx(expect, abs=1e-9)
    # Most of those pads miss every triangle centre: by centre they got nothing.
    assert sum(not mesh.tris_in(p).any() for p in pads) > len(pads) // 2


def test_heat_margin_is_for_placed_parts_only():
    """A placed part takes the user's margin; a design part ignores it (its
    heat goes in through its real pads), with a note, and the design's
    parameters give none."""
    from fyta.parts import FROM_USER, resolve_part
    from fyta.placed import PLACED_PARAM
    s = PartSetup.from_dict({"power_w": 1.0, "heat_margin_mm": 2})
    assert s.heat_margin_mm == 2.0 and s.to_dict()["heat_margin_mm"] == 2.0
    r = resolve_part("PP1", "PLACED", "TOP", True, {PLACED_PARAM: "1"}, s)
    assert r.heat_margin_mm == 2.0 and r.heat_margin_from == FROM_USER
    r = resolve_part("U1", "QFN", "TOP", True, {}, s)
    assert r.heat_margin_mm is None and any("Heat margin not used" in n for n in r.notes)
    r = resolve_part("U1", "QFN", "TOP", True, {"FYTA_HEAT_MARGIN": "1.5mm"}, None)
    assert r.heat_margin_mm is None and not r.notes


def _laminate_point(board, lid: int = 1, half: float = 5.5) -> tuple[float, float]:
    """The centre of a (2 half)-mm square on the board with no copper on
    layer *lid*."""
    from fyta.thermal.build import board_outline
    outline = board_outline(board)
    cu = shapely.union_all([g for (layer, _n), g in board.copper_shapes.items()
                            if layer == lid and not g.is_empty])
    x0, y0, x1, y1 = outline.bounds
    for x in np.arange(x0 + half + 0.5, x1 - half, 1.0):
        for y in np.arange(y0 + half + 0.5, y1 - half, 1.0):
            sq = shapely.box(x - half, y - half, x + half, y + half)
            if outline.contains(sq) and not sq.intersects(cu):
                return float(x), float(y)
    raise AssertionError("no bare laminate on the board")


def test_heat_margin_spreads_the_heat(kicad_with_copper):
    """A 10 x 10 mm part placed on bare laminate: with no pads its heat is
    spread over its body (not one node); a margin spreads it over the
    centre only, which runs hotter, and the heat's centre stays put."""
    from fyta.analysis import run_analysis
    from fyta.settings import ThermalSettings
    board, shapes = kicad_with_copper
    x, y = _laminate_point(board)
    b2 = with_placed_parts(board, [PlacedPart("HX1", x, y, 10.0, 10.0)])
    s = ThermalSettings(mesh_max_area_mm2=2.0, part_bodies=False)

    def run(margin):
        setup = {"power_w": 0.5} | ({} if margin is None else {"heat_margin_mm": margin})
        return run_analysis(b2, shapes, None, settings=s, part_setups={"HX1": setup})

    whole, inner = run(None), run(3.0)
    assert "HX1" in whole.info.parts_no_pads and "HX1" in inner.info.parts_heat_area
    pw = next(p for p in whole.model.parts if p.designator == "HX1")
    pi = next(p for p in inner.model.parts if p.designator == "HX1")
    assert len(pw.nodes) > 10 and len(pi.nodes) < len(pw.nodes)
    for p in (pw, pi):
        cx, cy = (whole.model.mesh.xy[p.nodes] * p.weights[:, None]).sum(axis=0)
        assert (cx, cy) == pytest.approx((x, y), abs=1.0)
    # The heat goes in over 4 x 4 mm instead of 10 x 10 mm: a hotter spot.
    assert inner.result.parts["HX1"].t_board_c > whole.result.parts["HX1"].t_board_c
    for a in (whole, inner):
        assert abs(a.result.balance_error_w) < 1e-3
    # A part with a package model keeps its heat where θJB says: the margin
    # is not used, and the run says so.
    pkg = run_analysis(b2, shapes, None, settings=s, part_setups={"HX1": {
        "power_w": 0.5, "theta_jc": 10.0, "theta_jb": 20.0, "heat_margin_mm": 3.0}})
    assert "HX1" in pkg.info.parts_margin_ignored
    assert "HX1" not in pkg.info.parts_heat_area
    assert any("Heat margin not used" in n and "HX1" in n for n in pkg.info.notes)


def test_covered_area_is_the_region_s_own_on_any_mesh():
    """What a body, sink or contact covers is taken by area, so the board it
    shades (or the contact's area) is the region's own whatever the mesh:
    by triangle centres it was the area of the triangles whose centres fell
    inside, on a coarse mesh far from it."""
    mesh = build_mesh(shapely.box(-20, -20, 30, 30), [shapely.Polygon()], [1],
                      max_area_mm2=20.0)
    for region in (shapely.box(1.3, 2.7, 4.1, 4.9), shapely.Point(7.7, -3.2).buffer(1.1)):
        share = mesh.tri_share(region)
        assert (share >= 0).all() and (share <= 1).all()
        assert mesh.node_area(share).sum() == pytest.approx(region.area, rel=1e-9)
    assert not mesh.tri_share(shapely.box(100, 100, 101, 101)).any()
    assert not mesh.tri_share(None).any()
