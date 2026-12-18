"""The realistic board: the solder mask read from each kind of design, the
Board Features' Solder mask row and holes, the realistic geometry and the lit
pass's strips."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import shapely

from tests.conftest import REPO

KICAD_QFN = REPO / "ExampleDesigns" / "KiCad_QFN_10W" / "KiCad_QFN_10W.kicad_pcb"


# --- reading the mask ----------------------------------------------------------------

def test_kicad_pads_follow_their_mask_layers():
    from fyta.importers.kicad.extract import extract_kicad_project
    x = extract_kicad_project(KICAD_QFN)
    # SMD pads on F.Cu name F.Mask: open on the top only.
    assert Counter((p.mask_open_top, p.mask_open_bottom) for p in x.pads) == {
        (True, False): len(x.pads)}
    # The board says nothing about tenting: KiCad's default, tented.
    assert all(not v.mask_open_top and not v.mask_open_bottom for v in x.vias)


def test_kicad_silkscreen_and_reference_texts():
    from fyta.importers.kicad.extract import extract_kicad_project
    x = extract_kicad_project(KICAD_QFN)
    assert any(t.layer_id == 33 for t in x.tracks)                # silkscreen lines
    refs = {t.text for t in x.texts if t.is_designator}
    assert {"U1", "C1"} <= refs
    # Mirrored into FYTA's Y-up frame with the rest of the board.
    u1 = next(c for c in x.pcb_components if c.designator == "U1")
    t = next(t for t in x.texts if t.text == "U1")
    assert abs(t.center.y - u1.center.y) < 15


@pytest.mark.parametrize("setup, tented", [
    ("(setup (tenting front back))", (True, True)),
    ("(setup (tenting none))", (False, False)),
    ("(setup (tenting front))", (True, False)),
    ("(setup (tenting (front yes) (back no)))", (True, False)),
    ("(setup (pcbplotparams (viasonmask yes)))", (False, False)),
    ("(setup)", (True, True)),
])
def test_kicad_board_tenting(setup, tented):
    from fyta.importers.kicad import sexpr
    from fyta.importers.kicad.extract import _board_tenting
    assert _board_tenting(sexpr.parse(setup)) == tented


def test_altium_pads_and_vias_carry_mask(internal_test_design):
    x = internal_test_design.extract
    assert x.pads and all(p.mask_expansion_mm > 0 for p in x.pads)
    assert all(isinstance(v.mask_open_top, bool) for v in x.vias)


def test_gerber_mask_roles():
    from fyta.importers.gerber.attributes import role_from_file_function
    from fyta.importers.gerber.design import ROLE_DRILL, ROLE_MASK_BOT, ROLE_MASK_TOP
    from fyta.importers.gerber.extract import classify_file
    assert classify_file(Path("b.GTS")) == ROLE_MASK_TOP
    assert classify_file(Path("b-B_Mask.gbr")) == ROLE_MASK_BOT
    assert role_from_file_function(("Soldermask", "Top")) == ROLE_MASK_TOP
    assert role_from_file_function(("Soldermask", "Bot")) == ROLE_MASK_BOT
    # KiCad's merged plated + non-plated drill file.
    assert role_from_file_function(("MixedPlating", "1", "4")) == ROLE_DRILL


def test_gerber_mask_file_becomes_openings(tmp_path):
    from fyta.importers.gerber.design import ROLE_MASK_TOP, _art_regions
    g = tmp_path / "board-F_Mask.gbr"
    g.write_text("%FSLAX46Y46*%\n%MOMM*%\n%TF.FileFunction,Soldermask,Top*%\n"
                 "%ADD10C,1.000000*%\nD10*\nX0Y0D03*\nX5000000Y0D03*\nM02*\n")
    regions, notes = _art_regions({ROLE_MASK_TOP: g})
    assert not notes
    assert len(regions) == 2 and {r.layer_id for r in regions} == {37}


# --- Board Features --------------------------------------------------------------------

def test_tented_board_has_no_openings(kicad_internal_test_design):
    from fyta.viewer.features import TOP, build_features
    board = kicad_internal_test_design
    f = build_features(board)
    # Its pads name no mask layer and its vias are tented (KiCad's default).
    assert f.mask_openings[TOP].is_empty and not f.has("soldermask")
    open_holes, tented = f.holes[TOP]
    assert open_holes.n_items == 0 and tented.n_items == len(board.extract.vias)


@pytest.fixture(scope="module")
def kicad_qfn():
    from fyta.board import load_board
    return load_board(KICAD_QFN, use_cache=False)


def test_mask_openings_hold_the_open_pads(kicad_qfn):
    from fyta.viewer.features import TOP, BOTTOM, build_features
    f = build_features(kicad_qfn)
    top = f.mask_openings[TOP]
    for p in kicad_qfn.extract.pads:
        assert top.contains(shapely.Point(p.center.x, p.center.y))
    assert f.has("soldermask") and f.mask_openings[BOTTOM].is_empty


def test_mask_openings_grow_by_the_expansion(internal_test_design):
    from fyta.viewer.features import TOP, mask_openings, pad_polygon
    x = internal_test_design.extract
    top = mask_openings(internal_test_design)[TOP]
    p = next(p for p in x.pads if p.layer_id == 1 and p.mask_open_top)
    grown = pad_polygon(p).buffer(p.mask_expansion_mm * 0.9)
    assert top.contains(grown)


# --- the realistic board ----------------------------------------------------------------

def test_realistic_board_bare_copper_is_in_the_openings(kicad_qfn):
    from fyta.copper import build_copper
    from fyta.viewer.features import build_features
    from fyta.viewer.realistic import RealisticBoard, RealisticLook
    board = kicad_qfn
    copper = build_copper(board)
    f = build_features(board)
    outline = shapely.Polygon([(p.x, p.y) for p in board.extract.board_outline])
    tris = np.array([[0, 0], [1, 0], [0, 1]], float)
    rl = RealisticBoard(tris, outline, copper.shapes, f, {"top": 1, "bottom": 32})
    cu = rl.verts["cu:top"][:, :2]
    assert len(cu)
    grown = f.mask_openings["top"].buffer(1e-4)       # float32 vertices
    assert all(grown.contains(shapely.Point(x, y)) for x, y in cu[::3])
    draws = rl.draws(RealisticLook(), [("top", 0, 0.0)], three_d=False)
    metals = [d for d in draws if d.metal]
    assert metals and all(d.key[1].startswith("cu") for d in metals)
    assert draws[0].key == ("rl", "board")
    d3 = rl.draws(RealisticLook(), [("bottom", None, -1.6), ("top", 0, 0.0)], three_d=True)
    assert [d.key for d in d3 if d.base] == [("rl", "board"), ("rl", "board"), ("rl", "walls")]


def test_realistic_drills_by_face_and_kind(kicad_qfn):
    from dataclasses import replace
    from types import SimpleNamespace

    from fyta.importers.altium.extract import Pt2D, RawVia
    from fyta.viewer.features import FeatureStyle, _holes, BoardFeatures
    from fyta.viewer.realistic import RealisticBoard, RealisticLook

    p = replace(kicad_qfn.extract.pads[0], is_through_hole=True, hole_mm=0.4, is_plated=True)
    mounting = replace(p, is_plated=False, center=Pt2D(0, 1), hole_shape=2, slot_length_mm=1)
    via = RawVia(Pt2D(2, 1), 0.7, 0.4, 1, 32, 0, mask_open_top=True, mask_open_bottom=False)
    blind = replace(via, center=Pt2D(3, 1), layer_end=2)
    buried = replace(via, center=Pt2D(4, 1), layer_start=2, layer_end=3)
    x = SimpleNamespace(vias=[via, blind, buried], pads=[p, mounting])
    drills, counts = _holes(x, 1, 32, [1, 2, 3, 32])
    assert counts == {"through": 1, "blind": 1}
    assert ("top", "vias", "through", False) in drills
    assert ("bottom", "vias", "through", True) in drills
    assert not any(k[0] == "bottom" and k[2] == "blind" for k in drills)
    features = BoardFeatures({}, [], drills=drills)
    board = RealisticBoard(np.zeros((0, 2)), None, {}, features, {})
    styles = {("vias", "through"): FeatureStyle(None, (1, 1, 1)),
              ("pths", ""): FeatureStyle(None, (1, 1, 1)),
              ("npth", ""): FeatureStyle("on", (0, 1, 0), 0.5)}
    sides = [("bottom", None, -1.6), ("top", None, 0)]
    draws = board.draws(RealisticLook(), sides, three_d=True, styles=styles)
    holes = [d for d in draws if d.key[1].startswith(("holes:", "tented:"))]
    assert len(holes) == 3
    assert sum(d.rgba == (0, 1, 0, 0.5) for d in holes) == 2
    assert any("blind" in d.key[1] for d in holes)


def test_non_pad_openings_keep_their_finish():
    from fyta.viewer.realistic import _split_finish

    bare = shapely.box(0, 0, 10, 2)
    pad = shapely.box(-1, 0, 3, 2)
    footprint, finish, other = _split_finish(bare, [pad], shapely.box(0, 0, 12, 4))
    assert footprint.equals(shapely.box(0, 0, 3, 2))
    assert finish.equals(footprint)
    assert other.equals(shapely.box(3, 0, 10, 2))


def test_bare_copper_and_finish_match_a_plain_overlay():
    """The shortcuts (an opening inside the copper, copper inside or clear of
    a footprint, taken as they are) give what a full overlay gives."""
    from fyta.viewer.realistic import _bare_copper, _split_finish

    outline = shapely.box(0, 0, 40, 20)
    # A pour with a clearance hole, a track and a pad off the pour.
    pour = shapely.box(1, 1, 25, 19).difference(shapely.box(10, 8, 14, 12))
    track = shapely.box(27, 9, 39, 11)
    copper = shapely.MultiPolygon([pour, track])
    openings = shapely.union_all([
        shapely.box(3, 3, 5, 5),          # inside the pour
        shapely.box(24, 4, 26, 6),        # across its edge
        shapely.box(9, 9, 11, 11),        # across the clearance hole
        shapely.box(30, 8, 33, 12),       # over the track
        shapely.box(35, 15, 37, 17),      # on bare laminate
        shapely.box(38, 9, 41, 11),       # off the board's edge
    ])
    bare, laminate = _bare_copper(copper, openings, outline)
    want = shapely.intersection(copper, shapely.intersection(openings, outline))
    assert shapely.symmetric_difference(bare, want).area < 1e-9
    assert laminate.equals(shapely.intersection(openings, outline))
    # Overlapping pads; one opening inside a pad, one across a pad's edge.
    pads = [shapely.box(2, 2, 6, 6), shapely.box(5, 2, 7, 6), shapely.box(29, 9, 31, 11)]
    footprints, metal, other = _split_finish(bare, pads, outline)
    fp = shapely.intersection(shapely.union_all(pads), outline)
    assert shapely.symmetric_difference(footprints, fp).area < 1e-9
    assert shapely.symmetric_difference(metal, shapely.intersection(bare, fp)).area < 1e-9
    assert shapely.symmetric_difference(other, shapely.difference(bare, fp)).area < 1e-9
    assert metal.is_valid and other.is_valid and footprints.is_valid


def test_look_from_saved_settings():
    from fyta.viewer.realistic import RealisticLook, look_from_dict
    assert look_from_dict(None) == RealisticLook()
    assert look_from_dict({"mask": "black", "finish": "hasl", "silk": "nope"}) == \
        RealisticLook(mask="black", finish="hasl")


def test_bevel_strips_face_outward():
    from fyta.viewer.lit_surface import STRIDE, bevel_strips, wall_vertices
    sq = shapely.box(0, 0, 10, 10).difference(shapely.box(4, 4, 6, 6))
    inset = bevel_strips(sq, inset=True)
    assert np.all((inset[:, 3:5] * inset[:, 6:8]).sum(axis=1) <= 0)
    v = bevel_strips(sq)
    assert v.shape[1] == STRIDE and len(v) % 6 == 0
    # Each strip's normal leans away from the copper: out of the square on
    # its outer edges, into the hole on its inner ones.
    for k in range(0, len(v), 6):
        mid = v[k:k + 6, :2].mean(axis=0)
        n = v[k, 3:5]
        inside = sq.buffer(-0.01).contains(shapely.Point(*(mid - 0.5 * n)))
        outside = not sq.buffer(-0.01).contains(shapely.Point(*(mid + 0.5 * n)))
        assert inside and outside
    w = wall_vertices(shapely.box(0, 0, 2, 2), 0.0, -1.6)
    assert len(w) == 4 * 6
    assert np.allclose(np.abs(w[:, 3:5]).sum(axis=1), 1.0) and np.allclose(w[:, 5], 0.0)


def test_bevel_strips_smooth_on_curves():
    """A round pad's bevel closes up (each strip's corners land on its
    neighbour's) and shares normals there, so it does not draw as a fan of
    facets; a square's corners keep their crease."""
    from fyta.viewer.lit_surface import STRIDE, bevel_strips
    ring = shapely.Point(0, 0).buffer(1.0, quad_segs=16).difference(
        shapely.Point(0, 0).buffer(0.4, quad_segs=16))
    v = bevel_strips(ring).reshape(-1, 6, STRIDE)
    # Per strip: corner 2 is b's outer corner, corner 5 a's outer corner;
    # corner 1 b's inner, corner 0 a's inner. Strips run in ring order.
    for k in range(len(v)):
        nxt = v[(k + 1) % len(v)]
        if not np.allclose(v[k, 1, :2], nxt[0, :2]):
            continue                      # the last edge of one ring
        assert np.allclose(v[k, 2, 6:8], nxt[5, 6:8], atol=1e-6)   # outer corner shared
        assert np.allclose(v[k, 1, 6:8], nxt[0, 6:8], atol=1e-6)   # inner corner shared
        assert np.allclose(v[k, 2, 3:6], nxt[5, 3:6], atol=1e-6)   # one normal there
    sq = bevel_strips(shapely.box(0, 0, 1, 1)).reshape(-1, 6, STRIDE)
    # A right-angle corner: each side keeps its own normal (a crease).
    assert not np.allclose(sq[0, 1, 3:6], sq[1, 0, 3:6])


def test_bare_copper_bevel_has_no_seam_where_a_track_meets_a_pad():
    """A track running into a pad in the same opening is one piece of
    copper: its raised edge runs round the outside only, never along the
    line the pad's finish is cut from the rest."""
    from types import SimpleNamespace

    from fyta.viewer.lit_surface import STRIDE
    from fyta.viewer.realistic import RealisticBoard

    pad = shapely.box(0, 0, 4, 3)
    track = shapely.box(1.5, 3, 2.5, 6)
    net = shapely.union_all([pad, track])
    opening = pad.buffer(0.5, join_style="mitre")
    features = SimpleNamespace(meshes={}, mask_openings={"top": opening},
                               pad_shapes={"top": [pad]}, drills={})
    rl = RealisticBoard(np.zeros((0, 2)), shapely.box(-5, -5, 10, 10),
                        {(1, "N"): net}, features, {"top": 1})
    bare = shapely.intersection(net, opening)
    for name, region in (("cubevel:top", pad), ("exposedbevel:top", track)):
        e = rl.verts[name].reshape(-1, 6, STRIDE)
        assert len(e), name
        mids = shapely.points((e[:, 0, :2] + e[:, 1, :2]) / 2)
        # On the bare copper's boundary, not across its inside.
        assert np.all(shapely.distance(bare.boundary, mids) < 1e-5), name
        assert np.all(shapely.distance(region, mids) < 1e-5), name
