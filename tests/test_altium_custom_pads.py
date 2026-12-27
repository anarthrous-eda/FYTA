"""Altium and KiCad custom pads: a small anchor pad whose copper is a region tied to it.
The pad's shape, and so a part's body drawn from its pads, must come from
that region, not from the anchor's size."""
from __future__ import annotations

import pytest
from shapely import affinity

from fyta.geometry.altium_geometry import MULTI_LAYER_PAD_LAYER_ID as MULTI_LAYER_ID
from fyta.geometry.altium_geometry import _pad_polygon
from fyta.importers.altium.extract import Pt2D, RawPad
from fyta.thermal.build import _body_outline, _pads_outline

ANCHOR_MM = 0.0254   # 1 mil, as Altium makes a custom pad's anchor


def _rect(cx: float, cy: float, w: float, h: float) -> tuple[Pt2D, ...]:
    return (Pt2D(cx - w / 2, cy - h / 2), Pt2D(cx + w / 2, cy - h / 2),
            Pt2D(cx + w / 2, cy + h / 2), Pt2D(cx - w / 2, cy + h / 2))


def _custom_pad(designator: str, cx: float, cy: float, w: float, h: float,
                layer_id: int = 1, outline_layers: tuple[int, ...] = (1,)) -> RawPad:
    return RawPad(
        center=Pt2D(cx, cy), width_mm=ANCHOR_MM, height_mm=ANCHOR_MM, hole_mm=0.0,
        shape=1, rotation_deg=0.0, layer_id=layer_id, net_index=-1,
        designator=designator, component_index=0,
        is_through_hole=layer_id == MULTI_LAYER_ID, is_smt=layer_id != MULTI_LAYER_ID,
        custom_outlines=tuple((lid, _rect(cx, cy, w, h), ()) for lid in outline_layers))


def test_custom_pad_takes_its_region_outline():
    pad = _custom_pad("1", 10.0, 5.0, 2.0, 1.5)
    g = _pad_polygon(pad, 1)
    assert g.area == pytest.approx(3.0)
    assert g.bounds == pytest.approx((9.0, 4.25, 11.0, 5.75))
    # No layer named: the pad's own.
    assert _pad_polygon(pad, None).area == pytest.approx(3.0)


def test_custom_pad_without_outline_on_a_layer_keeps_its_anchor():
    pad = _custom_pad("1", 0.0, 0.0, 2.0, 2.0, layer_id=MULTI_LAYER_ID, outline_layers=(1,))
    assert _pad_polygon(pad, 1).area == pytest.approx(4.0)
    assert _pad_polygon(pad, None).area == pytest.approx(4.0)   # the top for a TH pad
    assert _pad_polygon(pad, 32).area < 1e-3


def test_part_body_from_custom_pads_is_not_a_sliver():
    # Two custom pads whose anchors sit on one line: the anchors alone
    # would make the body a 1-mil-wide line between them.
    pads = (_custom_pad("1", 0.0, 0.8, 1.6, 0.9), _custom_pad("2", 0.0, -0.9, 2.6, 1.8))
    region, _ep = _pads_outline(pads, 1)
    body = _body_outline(region, None, 0.0, 0.0, 0.0)
    x0, y0, x1, y1 = affinity.rotate(body, 0.0, origin="centroid").bounds
    assert x1 - x0 == pytest.approx(2.6)
    assert y1 - y0 == pytest.approx(0.8 + 0.45 + 0.9 + 0.9)
    assert region.area == pytest.approx(1.6 * 0.9 + 2.6 * 1.8)


def test_custom_pad_outline_read_from_a_pcbdoc(tmp_path):
    from altium_monkey.altium_pcbdoc import AltiumPcbDoc

    from fyta.importers.altium.extract import _extract_pads

    doc = AltiumPcbDoc()
    doc.add_custom_pad(designator="1", position_mils=(1000, 1000),
                       outline_points_mils=[(-60, -30), (60, -30), (60, 30), (-60, 30)])
    path = tmp_path / "custom_pad.PcbDoc"
    doc.save(path)
    (pad,) = _extract_pads(AltiumPcbDoc.from_file(path), 0.0, 0.0)
    assert pad.width_mm == pytest.approx(ANCHOR_MM)
    assert [lid for lid, _o, _h in pad.custom_outlines] == [1]
    g = _pad_polygon(pad, 1)
    assert g.area == pytest.approx(120 * 60 * 0.0254 ** 2, rel=1e-3)
    assert g.centroid.x == pytest.approx(1000 * 0.0254, abs=1e-3)


# --- KiCad custom pads: an anchor with primitives drawn on it ----------------
_KICAD_LED = """(kicad_pcb (version 20241229) (net 0 "") (net 1 "A") (net 2 "K")
 (general (thickness 1.6))
 (layers (0 "F.Cu" signal) (2 "B.Cu" signal) (25 "Edge.Cuts" user))
 (footprint "t:LED" (layer "F.Cu") (at 10 10 %(turn)s)
  (property "Reference" "D1" (at 0 0) (layer "F.SilkS"))
  (pad "1" %(kind)s custom (at 0 -0.8 %(turn)s) (size 0.1 0.1) %(layers)s
   (options (clearance outline) (anchor rect))
   (primitives (gr_poly (pts (xy -0.8 -0.45) (xy 0.8 -0.45) (xy 0.8 0.45) (xy -0.8 0.45))
    (width %(width)s) (fill yes))) (net 1 "A"))
  (pad "2" smd rect (at 0 0.9 %(turn)s) (size 2.6 1.8) (layers "F.Cu") (net 2 "K"))))"""


def _kicad_led(tmp_path, *, turn=0, width=0, through=False):
    from fyta.importers.kicad.extract import extract_kicad_project

    path = tmp_path / "led.kicad_pcb"
    path.write_text(_KICAD_LED % {
        "turn": turn, "width": width, "kind": "thru_hole" if through else "smd",
        "layers": '(drill 0.05) (layers "*.Cu")' if through else '(layers "F.Cu")'},
        encoding="utf-8")
    return extract_kicad_project(path)


def test_kicad_custom_pad_is_its_anchor_and_primitives(tmp_path):
    pad = _kicad_led(tmp_path).pads[0]
    assert pad.width_mm == pytest.approx(0.1)             # the record keeps the anchor
    g = _pad_polygon(pad, 1)
    assert g.area == pytest.approx(1.6 * 0.9)
    assert g.bounds == pytest.approx((9.2, -9.65, 10.8, -8.75))      # Y up


def test_kicad_custom_pad_takes_its_primitives_line_width(tmp_path):
    g = _pad_polygon(_kicad_led(tmp_path, width=0.2).pads[0], 1)
    assert g.bounds == pytest.approx((9.1, -9.75, 10.9, -8.65))


def test_kicad_custom_pad_turns_with_its_part(tmp_path):
    g = _pad_polygon(_kicad_led(tmp_path, turn=90).pads[0], 1)
    x0, y0, x1, y1 = g.bounds
    assert (x1 - x0, y1 - y0) == pytest.approx((0.9, 1.6))


def test_kicad_through_hole_custom_pad_has_its_outline_on_every_layer(tmp_path):
    pad = _kicad_led(tmp_path, through=True).pads[0]
    assert [lid for lid, _o, _h in pad.custom_outlines] == [1, 32]
    assert _pad_polygon(pad, 32).area == pytest.approx(1.6 * 0.9)


def test_kicad_custom_pad_outline_matches_the_copper_drawn_for_it(tmp_path):
    # The pad and its primitives are one shape: together they are no larger.
    import shapely
    from fyta.geometry.altium_geometry import _track_polygon

    proj = _kicad_led(tmp_path, turn=30, width=0.2)
    copper = shapely.union_all(
        [_track_polygon(t) for t in proj.tracks]
        + [shapely.Polygon([(v.pos.x, v.pos.y) for v in r.outline])
           for r in proj.shape_based_regions])
    pad = _pad_polygon(proj.pads[0], 1)
    assert shapely.symmetric_difference(pad, copper).area < 1e-9


def test_a_part_with_kicad_custom_pads_has_its_real_size(tmp_path):
    from types import SimpleNamespace

    from fyta.thermal.build import part_shapes

    board = SimpleNamespace(extract=_kicad_led(tmp_path))
    pads, body, _ep = part_shapes(board, 0, 1, None)
    assert pads.area == pytest.approx(1.6 * 0.9 + 2.6 * 1.8)   # where its heat goes in
    assert body.bounds == pytest.approx((8.7, -11.8, 11.3, -8.75))


def test_custom_pads_are_drawn_at_their_own_size(tmp_path):
    from fyta.viewer.features import pad_polygon

    assert pad_polygon(_custom_pad("1", 0.0, 0.0, 2.0, 1.5)).area == pytest.approx(3.0)
    assert pad_polygon(_kicad_led(tmp_path).pads[0]).area == pytest.approx(1.6 * 0.9)
