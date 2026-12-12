"""The heatsink generator's model: the solid shape, its STEP export (read
back through OpenCASCADE), the generator's entries in the part's frame, the
elliptical-pin and cross-cut kinds, and the user's own heatsink library."""
from __future__ import annotations

import math

import numpy as np
import pytest

from fyta import heatsink_shape as hshape
from fyta import heatsinks as hsm
from fyta.heatsinks import Heatsink

SIZE = {"length_mm": 40.0, "width_mm": 30.0, "height_mm": 12.0, "base_mm": 3.0}
SINKS = {
    "plate": Heatsink(kind=hsm.KIND_PLATE, fin_count=7, fin_thickness_mm=1.3, **SIZE),
    "pin": Heatsink(kind=hsm.KIND_PIN, pins_x=6, pins_y=5, pin_diameter_mm=2.5, **SIZE),
    "elliptic": Heatsink(kind=hsm.KIND_ELLIPTIC, pins_x=5, pins_y=6, pin_diameter_mm=5.0,
                         pin_minor_mm=2.0, **SIZE),
    "elliptic across": Heatsink(kind=hsm.KIND_ELLIPTIC, pins_x=8, pins_y=3,
                                pin_diameter_mm=2.0, pin_minor_mm=6.0, **SIZE),
    "cross-cut": Heatsink(kind=hsm.KIND_CROSSCUT, fin_count=7, fin_thickness_mm=1.3, cuts=3,
                          cut_mm=2.0, **SIZE),
}


def _volume_area(mesh) -> tuple[float, float]:
    tri = mesh.vertices[mesh.triangles]
    vol = abs(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) / 6.0
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
                          axis=1).sum() / 2.0
    return float(vol), float(area)


@pytest.mark.parametrize("name", list(SINKS))
def test_step_is_one_closed_solid_of_the_right_size(name, tmp_path):
    """Every edge bounds two faces, and OpenCASCADE reads the file back with
    the solid's volume and surface (pins as true cylinders / ellipses, so
    only the tessellation differs) and its bounds."""
    from fyta.geometry.step_model import read_step
    shape = hshape.shape_of(SINKS[name])
    assert hshape.open_edges(shape) == 0
    path = tmp_path / "sink.step"
    hshape.write_step(shape, path, f"Sink {name} ø")
    mesh = read_step(path, linear_deflection_mm=0.002, angular_deflection_rad=0.05)
    vol, area = _volume_area(mesh)
    assert vol == pytest.approx(hshape.volume_mm3(shape), rel=2e-3)
    assert area == pytest.approx(hshape.area_mm2(shape), rel=2e-3)
    lo, hi = mesh.bounds
    assert lo == pytest.approx([-20, -15, 0], abs=1e-6)
    assert hi == pytest.approx([20, 15, 12], abs=1e-6)
    text = path.read_text(encoding="ascii")
    assert "MANIFOLD_SOLID_BREP" in text and text.count("MANIFOLD_SOLID_BREP") == 1
    if name.startswith("elliptic"):
        assert "ELLIPSE(" in text and "SURFACE_OF_LINEAR_EXTRUSION" in text
    if name == "pin":
        assert "CYLINDRICAL_SURFACE" in text
    assert "\\X2\\00F8\\X0\\" in text                  # the ø in the name


def test_step_read_back_as_the_same_sink(tmp_path):
    """FYTA's own shape reader finds the fins and pins the generator wrote."""
    for name in ("plate", "pin"):
        path = tmp_path / f"{name}.step"
        hshape.write_step(hshape.shape_of(SINKS[name]), path)
        got = hsm.from_step(path).heatsink
        want = SINKS[name]
        assert got.kind == want.kind
        if name == "plate":
            assert got.fin_count == 7 and got.fin_thickness_mm == pytest.approx(1.3, abs=0.05)
        else:
            assert (got.pins_x, got.pins_y) == (6, 5)
            assert got.pin_diameter_mm == pytest.approx(2.5, abs=0.1)
        assert got.base_mm == pytest.approx(3.0, abs=12 / 60)


def test_shape_layout():
    """Plate fins flush with the sides; cross-cut pieces flush with the ends;
    pins half a gap in; a turned shape swaps the sides."""
    plate = hshape.shape_of(SINKS["plate"])
    ys = sorted({r[1] for r in plate.rects} | {r[3] for r in plate.rects})
    assert ys[0] == -15.0 and ys[-1] == 15.0 and len(plate.rects) == 7
    cut = hshape.shape_of(SINKS["cross-cut"])
    assert len(cut.rects) == 7 * 4
    xs = sorted({r[0] for r in cut.rects} | {r[2] for r in cut.rects})
    assert xs[0] == -20.0 and xs[-1] == 20.0
    seg = (40 - 3 * 2) / 4
    assert xs[1] - xs[0] == pytest.approx(seg)
    pins = hshape.shape_of(SINKS["pin"])
    assert pins.ovals[0][:2] == pytest.approx((-20 + 40 / 12, -15 + 30 / 10))
    turned = plate.turned()
    assert (turned.length, turned.width) == (30.0, 40.0)
    tri = hshape.triangles(turned)
    assert tri[:, 0].min() == pytest.approx(-15) and tri[:, 1].max() == pytest.approx(20)
    assert hshape.ellipse_perimeter(2, 2) == pytest.approx(4 * math.pi)


def test_generator_design_in_the_part_frame():
    from fyta.viewer import heatsink_generator as hg
    d = hg.Design(kind=hsm.KIND_PLATE, length=50, width=30, height=15, base=4,
                  along=hg.ALONG_WIDTH, fin_mode=hg.FINS_COUNT_THICK, fin_count=11,
                  fin_thickness=1.5)
    hs = d.heatsink()
    # Fins along the part's Y: the sink's own length (along its fins) is 30,
    # turned a quarter turn.
    assert (hs.length_mm, hs.width_mm, hs.rotation_deg) == (30, 50, 90)
    assert hs.fin_count == 11 and hsm.fin_gap_mm(hs) == pytest.approx((50 - 16.5) / 10)
    shape = d.shape()
    assert (shape.length, shape.width) == (50, 30)
    assert all(abs((x1 - x0) - 1.5) < 1e-9 for x0, _y0, x1, _y1 in shape.rects)
    back = hg.design_from(hs)
    assert (back.along, back.length, back.width, back.fin_count) == (hg.ALONG_WIDTH, 50, 30, 11)
    # Thickness and gap: the count follows, the gap rounded to whole fins.
    d.fin_mode, d.fin_gap = hg.FINS_THICK_GAP, 3.0
    n, t, gap = d.fins()
    assert n == math.floor((50 + 3) / 4.5) and gap == pytest.approx((50 - n * 1.5) / (n - 1))
    d.fin_mode, d.fin_count = hg.FINS_COUNT_GAP, 6
    n, t, gap = d.fins()
    assert t == pytest.approx((50 - 5 * 3.0) / 6) and gap == pytest.approx(3.0)
    # Elliptical pins with the long axis along Y: counts follow the frame.
    e = hg.Design(kind=hsm.KIND_ELLIPTIC, length=40, width=30, along=hg.ALONG_WIDTH,
                  pins_x=8, pins_y=4, pin_long=5, pin_short=2)
    hs = e.heatsink()
    assert (hs.pins_x, hs.pins_y, hs.pin_diameter_mm, hs.pin_minor_mm) == (4, 8, 5, 2)
    assert not hs.problems()
    xs = sorted({round(o[0], 6) for o in e.shape().ovals})
    assert len(xs) == 8 and e.shape().ovals[0][2:] == (1.0, 2.5)
    e.pin_mode, e.pin_gap = hg.PINS_GAP, 1.0
    nx, ny, gx, gy = e.pins()
    assert (nx, ny) == (math.floor(40 / 3), math.floor(30 / 6))
    # Any further turn the sink had is kept.
    start = Heatsink(kind=hsm.KIND_PIN, rotation_deg=180.0, **SIZE)
    assert hg.design_from(start).heatsink(start).rotation_deg == 180.0
    # The defaults: a small sink with few fins, every style complete.
    base = hg.Design()
    assert (base.length, base.width, base.height, base.base, base.fin_count) == (
        30.0, 30.0, 30.0, 5.0, 5)
    for kind in hsm.COMPUTED_KINDS:
        assert not hg.Design(kind=kind).heatsink().problems(), kind


def test_new_kinds_are_modelled_and_flagged():
    for name in ("elliptic", "cross-cut"):
        hs = SINKS[name]
        assert not hs.problems() and hs.approximated
        still = hsm.theta_sa(hs, dt_k=40.0)
        moving = hsm.theta_sa(hs, dt_k=40.0, air=hsm.AirState(speed_m_s=2.0, forced=True))
        assert 0 < moving < still < 100
        how = hsm.sink_conductance(hs, 65, 25, 25, hsm.AirState()).how
        assert how.startswith("approximation:")
    # Cross-cut: less fin than the uncut sink, more base.
    plate, cut = SINKS["plate"], SINKS["cross-cut"]
    g_plate = hsm.sink_conductance(plate, 65, 25, 25, hsm.AirState(radiation=False)).g_conv
    g_cut = hsm.sink_conductance(cut, 65, 25, 25, hsm.AirState(radiation=False)).g_conv
    assert g_cut < g_plate
    # Round pins of the elliptical model reduce to the round-pin model.
    oval = Heatsink(kind=hsm.KIND_ELLIPTIC, pins_x=6, pins_y=5, pin_diameter_mm=2.5,
                    pin_minor_mm=2.5, **SIZE)
    assert hsm.theta_sa(oval) == pytest.approx(hsm.theta_sa(SINKS["pin"]), rel=1e-9)
    assert "its pins touch" in Heatsink(kind=hsm.KIND_ELLIPTIC, pins_y=10, pin_minor_mm=3.5,
                                        **SIZE).problems()[0]
    assert "no cuts" in Heatsink(kind=hsm.KIND_CROSSCUT, **SIZE).problems()[0]
    assert "whole length" in Heatsink(kind=hsm.KIND_CROSSCUT, cuts=20, cut_mm=2.0,
                                      **SIZE).problems()[0]
    # Their fields are saved only with their kind.
    assert "cuts" in cut.to_dict() and "pin_minor_mm" not in cut.to_dict()
    assert "cuts" not in plate.to_dict() and "pin_minor_mm" not in plate.to_dict()
    assert Heatsink.from_dict(SINKS["elliptic"].to_dict()) == SINKS["elliptic"]
    assert "elliptical pin fin, 5 x 6 pins" in SINKS["elliptic"].describe()


def test_user_library(tmp_path, monkeypatch):
    """The user's own sinks: a generated one under Custom or the maker it was
    found from, its θSA computed; a rated one from a data sheet; listed with
    FYTA's, replaced by name or renamed, deleted; FYTA's own never replaced."""
    monkeypatch.setenv(hsm.USER_LIBRARY_ENV, str(tmp_path / "mine.json"))
    makers = len(hsm.library())
    hs = replace_turned(SINKS["cross-cut"])
    name = hsm.save_user(hs, hsm.CUSTOM_MAKER, "CPU 40x30")
    assert name == "Custom CPU 40x30" and len(hsm.library()) == makers + 1
    entry = next(e for e in hsm.library_entries() if e.name == name)
    assert entry.manufacturer == hsm.CUSTOM_MAKER and entry.part_number == "CPU 40x30"
    assert entry.style == "cross-cut fin" and entry.user and entry.computed
    assert "generator" in entry.source
    assert entry.theta_at(None) == pytest.approx(
        hsm.theta_sa(SINKS["cross-cut"], dt_k=hsm.BROWSE_RISE_K,
                     ambient_c=hsm.BROWSE_AMBIENT_C), rel=1e-9)
    assert entry.theta_at(2.0) is not None and entry.theta_at(2.0) < entry.theta_at(None)
    # Its own frame: not how it sat on a part.
    got = hsm.from_library(name)
    assert got is not None and got.rotation_deg == 0.0 and got.cuts == 3
    assert got.label == "" and got.offset_mm == []
    assert hsm.LibraryFilter(manufacturer=hsm.CUSTOM_MAKER).matches(entry)
    assert hsm.LibraryFilter(theta_max=entry.theta_at(None) + 0.01).matches(entry)
    hsm.save_user(SINKS["plate"], hsm.CUSTOM_MAKER, "CPU 40x30")    # same name: replaced
    assert hsm.from_library(name).kind == hsm.KIND_PLATE and len(hsm.user_library()) == 1
    # Modelled from a maker's sink found online: under that maker, renamed in place.
    found = hsm.save_user(SINKS["pin"], "Acme Thermal", "PF-30",
                          meta={"product_url": "https://example.com/pf-30", "bogus": "x"})
    meta = hsm.library_meta(found)
    assert meta["manufacturer"] == "Acme Thermal" and meta["part_number"] == "PF-30"
    assert meta["style"] == "pin fin" and meta["product_url"] == "https://example.com/pf-30"
    assert "bogus" not in hsm.library()[found]
    assert "Acme Thermal" in hsm.manufacturers() and hsm.CUSTOM_MAKER in hsm.manufacturers()
    moved = hsm.save_user(SINKS["pin"], "Acme Thermal", "PF-30B", replaces=found)
    assert found not in hsm.library() and moved in hsm.library()
    # A rated sink from its data sheet: its rating kept, its source said.
    rated = Heatsink(theta_sa=6.5, curve=[[1.0, 3.2]], fin_count=7, fin_thickness_mm=1.3,
                     **SIZE)
    rn = hsm.save_user(rated, "Acme Thermal", "AT-40",
                       meta={"datasheet": "https://example.com/at-40.pdf"})
    back = hsm.from_library(rn)
    assert back.kind == hsm.KIND_RATED and back.theta_sa == 6.5 and back.curve == [[1.0, 3.2]]
    e = next(x for x in hsm.library_entries() if x.name == rn)
    assert e.user and not e.computed and e.theta_at(None) == 6.5
    assert "data sheet" in e.source
    # FYTA's own entries are not the user's to replace.
    with pytest.raises(ValueError, match="come with FYTA"):
        hsm.save_user(rated, "MyHeatSinks", "S819-220-18-100")
    assert not next(x for x in hsm.library_entries()
                    if x.name == "MyHeatSinks S819-220-18-100").user
    assert hsm.delete_user(name) and not hsm.delete_user(name)
    assert not hsm.delete_user("MyHeatSinks S819-220-18-100")
    assert len(hsm.library()) == makers + 2
    # An unreadable file is no user sinks, not an error.
    (tmp_path / "mine.json").write_text("{ not json", encoding="utf-8")
    assert hsm.user_library() == {} and len(hsm.library()) == makers


def replace_turned(hs: Heatsink) -> Heatsink:
    from dataclasses import replace
    return replace(hs, rotation_deg=90.0, offset_mm=[1.0, 2.0], label="on U1")
