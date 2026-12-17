"""Write the QFN 10 W example design as an Altium project (ExampleDesigns/QFN_10W,
with altium_monkey) and its KiCad twin (ExampleDesigns/KiCad_QFN_10W).

A 100 x 100 mm, 1.6 mm four-layer FR-4 board with one 10 x 10 mm QFN-68
(exposed pad) in the middle of the top side, dissipating 10 W:

* Stackup: Top / GND / VCC / Bottom, 1 oz (35 um) copper on every layer,
  0.2 mm prepreg under each outer layer and a 1.06 mm core (1.60 mm in all).
* U1: QFN-68, 0.5 mm pitch, 7.7 x 7.7 mm exposed pad (pin 69, GND) with a
  5 x 5 array of 0.3 mm thermal vias at 1.2 mm pitch. Its FYTA_* parameters
  give 10 W, theta_JC 5 C/W, theta_JB 3 C/W, theta_JC(bot) 1 C/W, Tj max 125 C.
  The pins: three GND and two VCC on each side, the rest not connected.
* C1-C8: 100 nF 0402 decoupling, one at each VCC pin's via.
* Pours (direct connect, 10 mil clearance): GND on Top, L2 and Bottom, VCC
  on L3, each 0.5 mm in from the board edge, the top one kept off U1's pins.
  The poured copper is written with each pour, so neither board needs a
  repour. Altium's PolygonConnect rule is set to Direct and KiCad's zones
  connect pads solidly, so a repour gives the same copper.
* A 10 mm grid of GND stitching vias, away from U1.

Both boards come from one description (:func:`design`), in board millimetres
with y up and the origin at the board's lower-left corner; each writer maps
it to its own frame. The KiCad files are KiCad 8's format (KiCad 9 and 10
open and convert them); the part bodies are STEP boxes beside the board.

Run from the repository root (``python tools/make_thermal_example.py``);
it overwrites both folders' design files.
"""
from __future__ import annotations

import datetime
import json
import math
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import split, unary_union

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from fyta.heatsink_shape import SinkShape, open_edges, step_text  # noqa: E402

NAME = "QFN_10W"
OUT_ALTIUM = REPO / "ExampleDesigns" / NAME
KICAD_NAME = f"KiCad_{NAME}"
OUT_KICAD = REPO / "ExampleDesigns" / KICAD_NAME

# --- Board -----------------------------------------------------------------
BOARD_MM = 100.0
CENTRE = (50.0, 50.0)         # U1, in board mm
EDGE_PULLBACK = 0.5           # pours stop this far from the board edge
CLEARANCE = 0.254             # 10 mil, Altium's default clearance rule
CU_MM, PREPREG_MM, CORE_MM = 0.035, 0.2, 1.06
MASK_MM = 0.4 * 0.0254        # Altium's default 0.4 mil solder mask

GND, VCC = "GND", "VCC"
LAYERS = ("TOP", "MID1", "MID2", "BOTTOM")
POUR_NET = {"TOP": GND, "MID1": GND, "MID2": VCC, "BOTTOM": GND}

# --- U1: QFN-68, 10 x 10 mm, 0.5 mm pitch, 7.7 mm exposed pad --------------
QFN_NAME = "QFN50P1000X1000X90-69N"
PINS_PER_SIDE = 17
PITCH = 0.5
PAD_W, PAD_L = 0.25, 0.85     # across, along the pad's length
PAD_R = 4.875                 # pad centre from the package centre
EP = 7.7
EP_PIN = 69
BODY = 10.0
BODY_H = 0.9
GND_IDX = (0, 8, 16)          # per side, counted along the side
VCC_IDX = (4, 12)

# Side: outward unit vector, and the direction pins count along it
# (pin 1 top-left, counter-clockwise, as the IPC/JEDEC convention).
SIDES = (
    ((-1, 0), (0, -1)),       # left:   pins 1-17, top to bottom
    ((0, -1), (1, 0)),        # bottom: 18-34, left to right
    ((1, 0), (0, 1)),         # right:  35-51, bottom to top
    ((0, 1), (-1, 0)),        # top:    52-68, right to left
)

# --- Vias, decoupling, stitching -------------------------------------------
VIA_D, VIA_HOLE = 0.6, 0.3
THERMAL_N, THERMAL_PITCH = 5, 1.2
VCC_VIA_R = 6.5               # VCC via, from U1's centre along the pin
CAP_R = 8.0                   # cap centre; pad 1 (VCC) at 7.5, pad 2 at 8.5
CAP_GND_VIA_R = 9.4
GND_STUB_R = 6.2              # GND pins: a stub out into the top pour
TRACK_W = 0.25
U1_CUTOUT = PAD_R + PAD_L / 2 + CLEARANCE  # top pour kept off U1's pins
STITCH_PITCH = 10.0

CAP_NAME = "CAPC1005X55N"
CAP_PAD = (0.5, 0.6)          # along, across
CAP_PITCH = 1.0
CAP_BODY = (1.0, 0.5, 0.55)

U1_LIBREF = "THERMAL_QFN68"
CAP_LIBREF = "CAP"
U1_PARAMS = {
    "FYTA_POWER": "10W",
    "FYTA_THETA_JC": "5C/W",
    "FYTA_THETA_JB": "3C/W",
    "FYTA_THETA_JC_BOT": "1C/W",
    "FYTA_TJ_MAX": "125C",
}
U1_COMMENT = "QFN-68 10W"
CAP_COMMENT = "100nF"


# ===========================================================================
# The design, in board mm (y up, origin at the board's lower-left corner)
# ===========================================================================
@dataclass
class Pad:
    number: str
    x: float                  # footprint-local, y up
    y: float
    w: float
    h: float


@dataclass
class Footprint:
    name: str
    description: str
    pads: list[Pad]
    body: tuple[float, float, float]           # x, y, height
    courtyard: tuple[float, float]             # half sizes
    silk: list[tuple[tuple[float, float], tuple[float, float]]] = field(default_factory=list)
    dot: tuple[float, float] | None = None     # a pin 1 mark
    step: str = ""                             # the KiCad body's file name
    body_colour: int = 0x808080                # Win32 BGR, for Altium


@dataclass
class Part:
    designator: str
    footprint: Footprint
    libref: str
    x: float
    y: float
    rotation: float
    comment: str
    params: dict[str, str]
    pad_nets: dict[str, str]


@dataclass
class Design:
    parts: list[Part]
    vias: list[tuple[float, float, str]]
    tracks: list[tuple[tuple[float, float], tuple[float, float], str, float]]
    pours: dict[str, list[Polygon]]            # layer -> poured pieces
    pour_outline: Polygon
    cutout: Polygon                            # top pour kept out of this


def qfn_pins():
    """``(number, (x, y) local mm, outward (ux, uy), net or None)``."""
    out = []
    n = 1
    for (ux, uy), (tx, ty) in SIDES:
        for i in range(PINS_PER_SIDE):
            t = -4.0 + PITCH * i
            net = GND if i in GND_IDX else VCC if i in VCC_IDX else None
            out.append((n, (ux * PAD_R + tx * t, uy * PAD_R + ty * t), (ux, uy), net))
            n += 1
    return out


PINS = qfn_pins()


def footprints() -> tuple[Footprint, Footprint]:
    pads = []
    for n, (x, y), (ux, _uy), _net in PINS:
        w, h = (PAD_L, PAD_W) if ux else (PAD_W, PAD_L)
        pads.append(Pad(str(n), x, y, w, h))
    pads.append(Pad(str(EP_PIN), 0.0, 0.0, EP, EP))
    s, k = BODY / 2 + 0.15, 1.0
    silk = []
    for cx, cy in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        x, y = cx * s, cy * s
        silk += [((x, y), (x - cx * k, y)), ((x, y), (x, y - cy * k))]
    qfn = Footprint(QFN_NAME, "QFN-68, 10 x 10 mm body, 0.5 mm pitch, 7.7 x 7.7 mm exposed pad",
                    pads, (BODY, BODY, BODY_H), (5.6, 5.6), silk, dot=(-s - 0.4, 4.0),
                    step="QFN-68_10x10x0.9mm_body.step", body_colour=0x303030)
    cap = Footprint(CAP_NAME, "Chip capacitor, 0402 (1005 metric)",
                    [Pad("1", -CAP_PITCH / 2, 0.0, *CAP_PAD), Pad("2", CAP_PITCH / 2, 0.0, *CAP_PAD)],
                    CAP_BODY, (0.95, 0.5), step="C_0402_body.step", body_colour=0x3A6EA5)
    return qfn, cap


def rotate(x, y, deg):
    a = math.radians(deg)
    return x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)


def pad_box(cx, cy, w, h):
    return box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def design() -> Design:
    qfn, cap = footprints()
    cx0, cy0 = CENTRE
    parts: list[Part] = []
    vias: list = []
    tracks: list = []
    copper: list[tuple[str, str | None, BaseGeometry]] = []    # (layer, net, shape)

    def add_part(fp, des, libref, x, y, rot, comment, params, nets):
        parts.append(Part(des, fp, libref, x, y, rot, comment, params, nets))
        for p in fp.pads:
            px, py = rotate(p.x, p.y, rot)
            w, h = (p.w, p.h) if rot % 180 == 0 else (p.h, p.w)
            copper.append(("TOP", nets.get(p.number), pad_box(x + px, y + py, w, h)))

    def via(x, y, net):
        vias.append((x, y, net))
        for layer in LAYERS:
            copper.append((layer, net, Point(x, y).buffer(VIA_D / 2, quad_segs=8)))

    def track(p, q, net, width=TRACK_W):
        tracks.append((p, q, net, width))
        copper.append(("TOP", net, LineString([p, q]).buffer(width / 2, quad_segs=8)))

    pad_nets = {str(n): net for n, _p, _u, net in PINS if net}
    pad_nets[str(EP_PIN)] = GND
    add_part(qfn, "U1", U1_LIBREF, cx0, cy0, 0.0, U1_COMMENT, dict(U1_PARAMS), pad_nets)

    # Thermal vias in the exposed pad.
    half = (THERMAL_N - 1) * THERMAL_PITCH / 2
    for i in range(THERMAL_N):
        for j in range(THERMAL_N):
            via(cx0 - half + i * THERMAL_PITCH, cy0 - half + j * THERMAL_PITCH, GND)

    # GND pins: a stub out into the pour. VCC pins: a track out to a via
    # and on to the decoupling cap's pad 1; the cap's pad 2 is in the pour
    # with its own GND via.
    caps = 0
    for _n, (x, y), (ux, uy), net in PINS:
        start = (cx0 + x, cy0 + y)
        if net == GND:
            r = GND_STUB_R - PAD_R
            track(start, (start[0] + ux * r, start[1] + uy * r), GND)
        elif net == VCC:
            t = (x * (1 - abs(ux)), y * (1 - abs(uy)))   # along-side offset

            def radial(r, t=t, ux=ux, uy=uy) -> tuple[float, float]:
                return (cx0 + t[0] + ux * r, cy0 + t[1] + uy * r)
            track(start, radial(CAP_R - CAP_PITCH / 2), VCC)
            vx, vy = radial(VCC_VIA_R)
            via(vx, vy, VCC)
            caps += 1
            rot = {(1, 0): 0, (0, 1): 90, (-1, 0): 180, (0, -1): 270}[(ux, uy)]
            px, py = radial(CAP_R)
            add_part(cap, f"C{caps}", CAP_LIBREF, px, py, rot, CAP_COMMENT, {},
                     {"1": VCC, "2": GND})
            gx, gy = radial(CAP_GND_VIA_R)
            via(gx, gy, GND)
    assert caps == 8

    # GND stitching on a 10 mm grid, clear of U1 and its caps.
    for i in range(10):
        for j in range(10):
            x, y = 5 + STITCH_PITCH * i, 5 + STITCH_PITCH * j
            if max(abs(x - cx0), abs(y - cy0)) > 12:
                via(x, y, GND)

    # The pours: the outline less everything of another net, with clearance.
    outline = box(EDGE_PULLBACK, EDGE_PULLBACK, BOARD_MM - EDGE_PULLBACK,
                  BOARD_MM - EDGE_PULLBACK)
    cutout = pad_box(cx0, cy0, 2 * U1_CUTOUT, 2 * U1_CUTOUT)
    pours: dict[str, list[Polygon]] = {}
    for layer in LAYERS:
        net = POUR_NET[layer]
        foreign = unary_union([g.buffer(CLEARANCE, quad_segs=8)
                               for ly, n, g in copper if ly == layer and n != net])
        own = unary_union([g for ly, n, g in copper if ly == layer and n == net])
        pour = outline.difference(foreign)
        if layer == "TOP":
            pour = pour.difference(cutout)
        pours[layer] = [p.simplify(0.0005) for p in getattr(pour, "geoms", [pour])
                        if p.area > 0.01 and (p.intersects(own) or p.area > 1000)]
    return Design(parts, vias, tracks, pours, outline, cutout)


# ===========================================================================
# Altium (altium_monkey)
# ===========================================================================
SCHDOC = f"{NAME}.SchDoc"
PCBDOC = f"{NAME}.PcbDoc"
SCHLIB = f"{NAME}.SchLib"
PCBLIB = f"{NAME}.PcbLib"
SHEET = Path(SCHDOC).stem
MIL = 0.0254                  # mm per mil
OFFSET_MIL = 1000.0           # the board's lower-left corner in Altium space
SCH_PIN_LEN = 300
ROW = 100
U1_BODY_W = 1400


def mil(mm: float) -> float:
    return mm / MIL


def at(x_mm: float, y_mm: float) -> tuple[float, float]:
    """Board mm -> Altium absolute mils."""
    return (OFFSET_MIL + mil(x_mm), OFFSET_MIL + mil(y_mm))


def u1_symbol_rows():
    """Left column: VCC pins, then GND pins and the pad; right: the rest."""
    vcc = [n for n, _p, _u, net in PINS if net == VCC]
    gnd = [n for n, _p, _u, net in PINS if net == GND] + [EP_PIN]
    nc = [n for n, _p, _u, net in PINS if net is None]
    return vcc, gnd, nc


def altium_pcblib(fps):
    from altium_monkey.altium_pcb_enums import PadShape
    from altium_monkey.altium_pcblib import AltiumPcbLib
    from altium_monkey.altium_record_types import PcbLayer

    lib = AltiumPcbLib()
    for f in fps:
        fp = lib.add_footprint(f.name, height=f"{mil(f.body[2]):.3f}mil",
                               description=f.description)
        for p in f.pads:
            fp.add_pad(designator=p.number, position_mils=(mil(p.x), mil(p.y)),
                       width_mils=mil(p.w), height_mils=mil(p.h), layer=PcbLayer.TOP,
                       shape=PadShape.RECTANGLE)
        for a, b in f.silk:
            fp.add_track((mil(a[0]), mil(a[1])), (mil(b[0]), mil(b[1])),
                         width_mils=mil(0.15), layer=PcbLayer.TOP_OVERLAY)
        if f.dot:
            x, y = mil(f.dot[0]), mil(f.dot[1])
            fp.add_track((x, y), (x, y + 0.01), width_mils=mil(0.3),
                         layer=PcbLayer.TOP_OVERLAY)
        bx, by = mil(f.body[0] / 2), mil(f.body[1] / 2)
        fp.add_extruded_3d_body(
            outline_points_mils=[(-bx, -by), (bx, -by), (bx, by), (-bx, by)],
            layer=PcbLayer.MECHANICAL_13, overall_height_mils=mil(f.body[2]),
            name=f"{f.name} body", body_color_3d=f.body_colour)
    return lib


def altium_schlib():
    from altium_monkey import (AltiumSchLib, ColorValue, PinElectrical, Rotation90,
                               SchPointMils, SchRectMils, make_sch_line, make_sch_pin,
                               make_sch_rectangle)
    lib = AltiumSchLib()
    vcc, gnd, nc = u1_symbol_rows()

    sym = lib.add_symbol(U1_LIBREF, "10 W QFN-68 (FYTA thermal example)")
    rows = max(len(vcc) + len(gnd) + 1, len(nc))
    sym.add_object(make_sch_rectangle(
        bounds_mils=SchRectMils(0, ROW, U1_BODY_W, -ROW * rows),
        color=ColorValue.from_hex("#800000"), fill_color=ColorValue.from_hex("#FFFFB0")))
    left = [(n, VCC) for n in vcc] + [None] + [(n, GND) for n in gnd]
    for r, entry in enumerate(left):
        if entry is None:
            continue
        n, name = entry
        sym.add_pin(make_sch_pin(
            designator=str(n), name="EP" if n == EP_PIN else name,
            location_mils=SchPointMils(0, -ROW * r), orientation=Rotation90.DEG_180,
            length_mils=SCH_PIN_LEN, electrical_type=PinElectrical.POWER))
    for r, n in enumerate(nc):
        sym.add_pin(make_sch_pin(
            designator=str(n), name="NC",
            location_mils=SchPointMils(U1_BODY_W, -ROW * r), orientation=Rotation90.DEG_0,
            length_mils=SCH_PIN_LEN, electrical_type=PinElectrical.PASSIVE))
    sym.add_designator("U?", 0, 2 * ROW)
    sym.add_parameter("Comment", U1_COMMENT, x=0, y=int(1.2 * ROW))
    sym.add_footprint(QFN_NAME, description="QFN-68 10x10 mm, exposed pad",
                      library_name=PCBLIB)

    cap = lib.add_symbol(CAP_LIBREF, "Capacitor, 100 nF, 0402")
    for y in (20, -20):
        cap.add_object(make_sch_line(start_mils=SchPointMils(-80, y),
                                     end_mils=SchPointMils(80, y)))
    cap.add_pin(make_sch_pin(designator="1", name="1", location_mils=SchPointMils(0, 20),
                             orientation=Rotation90.DEG_90, length_mils=180,
                             electrical_type=PinElectrical.PASSIVE,
                             name_visible=False, designator_visible=False))
    cap.add_pin(make_sch_pin(designator="2", name="2", location_mils=SchPointMils(0, -20),
                             orientation=Rotation90.DEG_270, length_mils=180,
                             electrical_type=PinElectrical.PASSIVE,
                             name_visible=False, designator_visible=False))
    cap.add_designator("C?", 120, 40)
    cap.add_parameter("Comment", CAP_COMMENT, x=120, y=-80)
    cap.add_footprint(CAP_NAME, description="0402 chip capacitor", library_name=PCBLIB)
    return lib


def _unique_id(component) -> str:
    """A placed component's unique ID: add_component_from_library always assigns
    one, though altium_monkey types the field as optional."""
    if component.unique_id is None:
        raise RuntimeError(f"{component} was placed without a unique ID")
    return component.unique_id


def altium_schdoc(lib_path: Path):
    """The sheet, and each designator's schematic unique id."""
    from altium_monkey import (AltiumSchDoc, PowerObjectStyle, SchPointMils,
                               TextOrientation, make_sch_junction, make_sch_parameter,
                               make_sch_power_port, make_sch_wire)

    def port(x, y, net, orientation):
        style = PowerObjectStyle.GND_POWER if net == GND else PowerObjectStyle.BAR
        doc.add_object(make_sch_power_port(location_mils=SchPointMils(x, y), text=net,
                                           style=style, orientation=orientation))

    def wire(*pts):
        doc.add_object(make_sch_wire(points_mils=[SchPointMils(x, y) for x, y in pts]))

    def junction(x, y):
        doc.add_object(make_sch_junction(location_mils=SchPointMils(x, y)))

    doc = AltiumSchDoc()
    uids: dict[str, str] = {}
    ux, uy = 3000, 6800
    u1 = doc.add_component_from_library(lib_path, U1_LIBREF, "U1", ux, uy)
    u1.library_path = SCHLIB
    uids["U1"] = _unique_id(u1)
    for i, (k, v) in enumerate(U1_PARAMS.items()):
        doc.add_object(make_sch_parameter(
            location_mils=SchPointMils(ux + U1_BODY_W + 1000, uy - 400 - ROW * i),
            name=k, text=v, show_name=True), owner=u1)

    # Left column: VCC rows to one bus, GND rows to another, by wires.
    vcc, gnd, _nc = u1_symbol_rows()
    hot_x = ux - SCH_PIN_LEN
    bus_x = hot_x - 300
    for net, first, count in ((VCC, 0, len(vcc)), (GND, len(vcc) + 1, len(gnd))):
        ys = [uy - ROW * (first + r) for r in range(count)]
        for y in ys:
            wire((hot_x, y), (bus_x, y))
        wire((bus_x, ys[0]), (bus_x, ys[-1]))
        for y in ys[1:-1]:
            junction(bus_x, y)
        if net == VCC:
            wire((bus_x, ys[0]), (bus_x, ys[0] + 200))
            junction(bus_x, ys[0])
            port(bus_x, ys[0] + 200, VCC, TextOrientation.DEGREES_90)
        else:
            wire((bus_x, ys[-1]), (bus_x, ys[-1] - 200))
            junction(bus_x, ys[-1])
            port(bus_x, ys[-1] - 200, GND, TextOrientation.DEGREES_270)

    # C1-C8 in a row, VCC above, GND below.
    for i in range(8):
        cx, cy = 6500 + 500 * i, 2600
        c = doc.add_component_from_library(lib_path, CAP_LIBREF, f"C{i + 1}", cx, cy)
        c.library_path = SCHLIB
        uids[f"C{i + 1}"] = _unique_id(c)
        port(cx, cy + 200, VCC, TextOrientation.DEGREES_90)
        port(cx, cy - 200, GND, TextOrientation.DEGREES_270)
    return doc, uids


def altium_stack_template():
    from altium_monkey.altium_pcbdoc_layer_stack_builder import (
        PcbDocCopperLayerTemplate, PcbDocDielectricTemplate, PcbDocLayerStackTemplate)
    cu, pp, core = mil(CU_MM), mil(PREPREG_MM), mil(CORE_MM)
    return PcbDocLayerStackTemplate(
        name="4-layer-1.6mm",
        copper_layers=(
            PcbDocCopperLayerTemplate(1, 16777217, "Top Layer", cu, component_placement=1),
            PcbDocCopperLayerTemplate(2, 16777218, "GND", cu),
            PcbDocCopperLayerTemplate(3, 16777219, "VCC", cu),
            PcbDocCopperLayerTemplate(32, 16842751, "Bottom Layer", cu,
                                      component_placement=2, copper_orientation=1),
        ),
        dielectrics_between=(
            PcbDocDielectricTemplate("Prepreg 1", pp, 4.1, "PP-006", 2, 0.020),
            PcbDocDielectricTemplate("Core", core, 4.8, "FR-4", 0),
            PcbDocDielectricTemplate("Prepreg 2", pp, 4.1, "PP-006", 2, 0.020),
        ),
    )


def direct_polygon_connect(rules):
    """The rules with PolygonConnect set to a direct connection."""
    from altium_monkey.altium_pcbdoc_builder import PcbDocRulesData
    raw = rules.build_stream()
    out = bytearray()
    pos = 0
    while pos + 6 <= len(raw):
        leader = raw[pos:pos + 2]
        length = int.from_bytes(raw[pos + 2:pos + 6], "little")
        payload = raw[pos + 6:pos + 6 + length]
        pos += 6 + length
        if b"RULEKIND=PolygonConnect" in payload:
            payload = payload.replace(b"CONNECTSTYLE=Relief", b"CONNECTSTYLE=Direct")
        out += leader + len(payload).to_bytes(4, "little") + payload
    new = PcbDocRulesData.from_bytes(bytes(out))
    rule = next(r for r in new.records if r.rule_kind == "PolygonConnect")
    assert rule.raw_record.get("CONNECTSTYLE") == "Direct", rule.raw_record
    return new


def altium_pcbdoc(d: Design, lib, uids: dict[str, str]):
    from altium_monkey.altium_pcb_enums import PcbRegionKind
    from altium_monkey.altium_pcbdoc_builder import PcbDocBuilder
    from altium_monkey.altium_record_pcb__polygon import PcbPolygonVertex
    from altium_monkey.altium_record_types import PcbLayer

    layer_enum = {"TOP": PcbLayer.TOP, "MID1": PcbLayer.MID1, "MID2": PcbLayer.MID2,
                  "BOTTOM": PcbLayer.BOTTOM}
    b = PcbDocBuilder()
    b.set_layer_stack_template(altium_stack_template())
    lo, hi = OFFSET_MIL, OFFSET_MIL + mil(BOARD_MM)
    b.set_outline_rectangle_mils(lo, lo, hi, hi)
    b.set_sheet_frame_mils(0, 0, hi + OFFSET_MIL, hi + OFFSET_MIL)
    b.rules_data = direct_polygon_connect(b.rules_data)
    for net in (GND, VCC):
        b.add_net(net)

    by_name = {f.name: f for f in lib.footprints}
    for p in d.parts:
        i = b.place_footprint(by_name[p.footprint.name], designator=p.designator,
                              position_mils=at(p.x, p.y), rotation_degrees=p.rotation,
                              source_footprint_library=PCBLIB, comment_text=p.comment,
                              component_parameters=dict(p.params) or None,
                              pad_nets=p.pad_nets, source_pcblib=lib)
        # Link the part to its schematic symbol, as Update PCB does.
        comp = b.components[i]
        rec = comp.raw_record if comp.raw_record is not None else {}
        rec.update({
            "SOURCEDESIGNATOR": p.designator,
            "SOURCEUNIQUEID": "\\" + uids[p.designator],
            "SOURCEHIERARCHICALPATH": SHEET,
            "SOURCECOMPONENTLIBRARY": SCHLIB,
            "SOURCELIBREFERENCE": p.libref,
            "SOURCECOMPLIBIDENTIFIERKIND": "2",
            "SOURCECOMPLIBRARYIDENTIFIER": SCHLIB,
        })
        comp.raw_record = rec
        b._components_dirty = True

    for x, y, net in d.vias:
        b.add_via(position_mils=at(x, y), diameter_mils=mil(VIA_D),
                  hole_size_mils=mil(VIA_HOLE), net=net)
    for p, q, net, w in d.tracks:
        b.add_track(at(*p), at(*q), width_mils=mil(w), layer=PcbLayer.TOP, net=net)

    b.add_region(outline_points_mils=[at(*c) for c in d.cutout.exterior.coords[:-1]],
                 layer=PcbLayer.TOP, region_kind=PcbRegionKind.POLYGON_CUTOUT)
    for li, layer in enumerate(LAYERS):
        net = POUR_NET[layer]
        b.add_polygon(
            outline_vertices=[PcbPolygonVertex(*at(*c))
                              for c in d.pour_outline.exterior.coords[:-1]],
            layer=layer_enum[layer], net=net, name=f"{net}_{layer}",
            track_width_mils=10.0, hatch_style="Solid", remove_dead=True, pour_index=li)
        for k, piece in enumerate(d.pours[layer]):
            b.add_region(outline_points_mils=[at(*c) for c in piece.exterior.coords[:-1]],
                         hole_points_mils=[[at(*c) for c in h.coords[:-1]]
                                           for h in piece.interiors],
                         layer=layer_enum[layer], polygon_index=li, subpoly_index=k)

    b.set_origin_to_outline_lower_left()
    b.set_current_view_state("2D")
    b.set_2d_current_layer("TOP")
    return b


def write_altium(d: Design, fps) -> None:
    from altium_monkey.altium_prjpcb_builder import AltiumPrjPcbBuilder
    OUT_ALTIUM.mkdir(parents=True, exist_ok=True)
    lib = altium_pcblib(fps)
    lib.save(OUT_ALTIUM / PCBLIB)
    altium_schlib().save(OUT_ALTIUM / SCHLIB)
    doc, uids = altium_schdoc(OUT_ALTIUM / SCHLIB)
    doc.save(OUT_ALTIUM / SCHDOC)
    altium_pcbdoc(d, lib, uids).save(OUT_ALTIUM / PCBDOC)
    prj = AltiumPrjPcbBuilder(NAME)
    prj.add_schdoc(SCHDOC)
    prj.add_pcbdoc(PCBDOC)
    prj.add_schlib(SCHLIB)
    prj.add_pcblib(PCBLIB)
    prj.save(OUT_ALTIUM / f"{NAME}.PrjPcb")


# ===========================================================================
# KiCad (KiCad 8 format, written as text)
# ===========================================================================
KICAD_PCB_VERSION = 20240108
KICAD_SCH_VERSION = 20231120
KX0 = KY0 = 50.0              # the board's top-left corner on the KiCad page
KLIB = NAME                   # the project's own symbol and footprint library
MODEL_DIR = "3dmodels"
STEP_DATE = datetime.datetime(2026, 12, 12)   # fixed: a rerun leaves the files alone
KLAYER = {"TOP": "F.Cu", "MID1": "In1.Cu", "MID2": "In2.Cu", "BOTTOM": "B.Cu"}
NET_NO = {GND: 1, VCC: 2}
_NS = uuid.UUID("6f1b5a8e-8a60-4c55-9f43-0a1fd5f2a9c1")


def kuid(*key) -> str:
    """A uuid that stays the same from run to run."""
    return str(uuid.uuid5(_NS, "/".join(map(str, key))))


def n(v: float) -> str:
    s = f"{v:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def kxy(x: float, y: float) -> str:
    """Board mm (y up) -> a KiCad board point (y down)."""
    return f"{n(KX0 + x)} {n(KY0 + BOARD_MM - y)}"


def q(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def fracture(poly: Polygon) -> list[Polygon]:
    """*poly* as pieces with no holes (a KiCad fill has none): cut across
    each hole until none is left. The pieces meet edge to edge."""
    out, todo = [], [poly]
    while todo:
        p = todo.pop()
        if not p.interiors:
            out.append(p)
            continue
        x = p.interiors[0].centroid.x
        _x0, y0, _x1, y1 = p.bounds
        todo.extend(g for g in split(p, LineString([(x, y0 - 1), (x, y1 + 1)])).geoms
                    if g.area > 1e-9)
    return out


def _font(size=1.0, thickness=0.15):
    return f"(effects (font (size {n(size)} {n(size)}) (thickness {n(thickness)})))"


def _fp_property(key, value, x, y, rot, layer, hide, fid):
    return (f'    (property {q(key)} {q(value)} (at {n(x)} {n(y)} {n(rot)}) '
            f'(layer {q(layer)}){" (hide yes)" if hide else ""} '
            f'(uuid {q(kuid(fid, "prop", key))}) {_font()})')


def kicad_footprint(f: Footprint, *, part: Part | None = None,
                    sym_uuid: str = "", sch_file: str = "") -> str:
    """A footprint: a board's (with *part*) or the library's."""
    rot = part.rotation if part else 0.0
    fid = part.designator if part else f.name
    ref = part.designator if part else "REF**"
    value = part.comment if part else f.name
    cy = f.courtyard[1] + 1.0
    lines = [f"  (footprint {q(f'{KLIB}:{f.name}' if part else f.name)}",
             '    (layer "F.Cu")',
             f"    (uuid {q(kuid(fid, 'fp'))})"]
    if part:
        lines.append(f"    (at {kxy(part.x, part.y)}{'' if rot == 0 else ' ' + n(rot)})")
    lines.append(f"    (descr {q(f.description)})")
    lines.append(_fp_property("Reference", ref, 0, -cy, rot, "F.SilkS", False, fid))
    lines.append(_fp_property("Value", value, 0, cy, rot, "F.Fab", False, fid))
    lines.append(_fp_property("Footprint", f"{KLIB}:{f.name}", 0, 0, rot, "F.Fab", True, fid))
    lines.append(_fp_property("Datasheet", "", 0, 0, rot, "F.Fab", True, fid))
    lines.append(_fp_property("Description", f.description, 0, 0, rot, "F.Fab", True, fid))
    for k, v in (part.params if part else {}).items():
        lines.append(_fp_property(k, v, 0, 0, rot, "F.Fab", True, fid))
    if part:
        lines += [f"    (path {q('/' + sym_uuid)})", '    (sheetname "Root")',
                  f"    (sheetfile {q(sch_file)})"]
    lines.append("    (attr smd)")

    def graphic(kind, body, layer, tag, fill="none", width=0.12):
        lines.append(f"    ({kind} {body} (stroke (width {n(width)}) (type solid)) "
                     f'{"" if kind == "fp_line" else f"(fill {fill}) "}'
                     f"(layer {q(layer)}) (uuid {q(kuid(fid, tag))}))")

    for i, (a, b) in enumerate(f.silk):
        graphic("fp_line", f"(start {n(a[0])} {n(-a[1])}) (end {n(b[0])} {n(-b[1])})",
                "F.SilkS", f"silk{i}")
    if f.dot:
        x, y = f.dot
        graphic("fp_circle", f"(center {n(x)} {n(-y)}) (end {n(x + 0.15)} {n(-y)})",
                "F.SilkS", "dot", fill="solid")
    bx, by = f.body[0] / 2, f.body[1] / 2
    graphic("fp_rect", f"(start {n(-bx)} {n(-by)}) (end {n(bx)} {n(by)})", "F.Fab", "fab",
            width=0.1)
    cx, cyy = f.courtyard
    graphic("fp_rect", f"(start {n(-cx)} {n(-cyy)}) (end {n(cx)} {n(cyy)})", "F.CrtYd",
            "crtyd", width=0.05)
    for p in f.pads:
        net = part.pad_nets.get(p.number) if part else None
        net_s = f" (net {NET_NO[net]} {q(net)})" if net else ""
        angle = "" if rot == 0 else f" {n(rot)}"
        lines.append(f"    (pad {q(p.number)} smd rect (at {n(p.x)} {n(-p.y)}{angle}) "
                     f"(size {n(p.w)} {n(p.h)}) (layers \"F.Cu\" \"F.Paste\" \"F.Mask\")"
                     f"{net_s} (uuid {q(kuid(fid, 'pad', p.number))}))")
    lines.append(f"    (model {q('${KIPRJMOD}/' + MODEL_DIR + '/' + f.step)}\n"
                 "      (offset (xyz 0 0 0)) (scale (xyz 1 1 1)) (rotate (xyz 0 0 0)))")
    lines.append("  )")
    return "\n".join(lines)


def kicad_pcb(d: Design, sym_uuids: dict[str, str], sch_file: str) -> str:
    out = [f"(kicad_pcb (version {KICAD_PCB_VERSION}) (generator \"pcbnew\") "
           '(generator_version "8.0")',
           "  (general (thickness " + n(4 * CU_MM + 2 * PREPREG_MM + CORE_MM + 2 * MASK_MM)
           + ") (legacy_teardrops no))",
           '  (paper "A4")',
           '  (title_block (title "QFN 10 W thermal example") '
           '(comment 1 "FYTA example: one 10 W QFN-68 on a 100 x 100 mm 4-layer board"))',
           "  (layers"]
    for lid, name, kind, user in (
            (0, "F.Cu", "signal", None), (1, "In1.Cu", "signal", "GND"),
            (2, "In2.Cu", "signal", "VCC"), (31, "B.Cu", "signal", None),
            (32, "B.Adhes", "user", "B.Adhesive"), (33, "F.Adhes", "user", "F.Adhesive"),
            (34, "B.Paste", "user", None), (35, "F.Paste", "user", None),
            (36, "B.SilkS", "user", "B.Silkscreen"), (37, "F.SilkS", "user", "F.Silkscreen"),
            (38, "B.Mask", "user", None), (39, "F.Mask", "user", None),
            (40, "Dwgs.User", "user", "User.Drawings"), (41, "Cmts.User", "user", "User.Comments"),
            (42, "Eco1.User", "user", "User.Eco1"), (43, "Eco2.User", "user", "User.Eco2"),
            (44, "Edge.Cuts", "user", None), (45, "Margin", "user", None),
            (46, "B.CrtYd", "user", "B.Courtyard"), (47, "F.CrtYd", "user", "F.Courtyard"),
            (48, "B.Fab", "user", None), (49, "F.Fab", "user", None)):
        out.append(f"    ({lid} {q(name)} {kind}{'' if user is None else ' ' + q(user)})")
    out.append("  )")
    diel = '(material "FR4") (epsilon_r {er}) (loss_tangent 0.02)'
    out += [
        "  (setup",
        "    (stackup",
        '      (layer "F.SilkS" (type "Top Silk Screen"))',
        '      (layer "F.Paste" (type "Top Solder Paste"))',
        f'      (layer "F.Mask" (type "Top Solder Mask") (thickness {n(MASK_MM)}) (epsilon_r 3.3))',
        f'      (layer "F.Cu" (type "copper") (thickness {n(CU_MM)}))',
        f'      (layer "dielectric 1" (type "prepreg") (thickness {n(PREPREG_MM)}) '
        + diel.format(er=4.1) + ")",
        f'      (layer "In1.Cu" (type "copper") (thickness {n(CU_MM)}))',
        f'      (layer "dielectric 2" (type "core") (thickness {n(CORE_MM)}) '
        + diel.format(er=4.8) + ")",
        f'      (layer "In2.Cu" (type "copper") (thickness {n(CU_MM)}))',
        f'      (layer "dielectric 3" (type "prepreg") (thickness {n(PREPREG_MM)}) '
        + diel.format(er=4.1) + ")",
        f'      (layer "B.Cu" (type "copper") (thickness {n(CU_MM)}))',
        f'      (layer "B.Mask" (type "Bottom Solder Mask") (thickness {n(MASK_MM)}) (epsilon_r 3.3))',
        '      (layer "B.Paste" (type "Bottom Solder Paste"))',
        '      (layer "B.SilkS" (type "Bottom Silk Screen"))',
        '      (copper_finish "None")',
        "      (dielectric_constraints no))",
        "    (pad_to_mask_clearance 0)",
        "    (allow_soldermask_bridges_in_footprints no))",
        '  (net 0 "")',
    ]
    out += [f"  (net {i} {q(net)})" for net, i in NET_NO.items()]
    for p in d.parts:
        out.append(kicad_footprint(p.footprint, part=p, sym_uuid=sym_uuids[p.designator],
                                   sch_file=sch_file))
    out.append(f"  (gr_rect (start {kxy(0, BOARD_MM)}) (end {kxy(BOARD_MM, 0)}) "
               f'(stroke (width 0.05) (type default)) (fill none) (layer "Edge.Cuts") '
               f"(uuid {q(kuid('edge'))}))")
    for i, (a, b, net, w) in enumerate(d.tracks):
        out.append(f"  (segment (start {kxy(*a)}) (end {kxy(*b)}) (width {n(w)}) "
                   f'(layer "F.Cu") (net {NET_NO[net]}) (uuid {q(kuid("track", i))}))')
    for i, (x, y, net) in enumerate(d.vias):
        out.append(f"  (via (at {kxy(x, y)}) (size {n(VIA_D)}) (drill {n(VIA_HOLE)}) "
                   f'(layers "F.Cu" "B.Cu") (net {NET_NO[net]}) (uuid {q(kuid("via", i))}))')

    def pts(coords):
        return "(pts " + " ".join(f"(xy {kxy(x, y)})" for x, y in coords) + ")"

    outline = pts(d.pour_outline.exterior.coords[:-1])
    for layer in LAYERS:
        net, kl = POUR_NET[layer], KLAYER[layer]
        out += [f"  (zone (net {NET_NO[net]}) (net_name {q(net)}) (layer {q(kl)}) "
                f"(uuid {q(kuid('zone', layer))}) (name {q(f'{net}_{layer}')}) (hatch edge 0.5)",
                f"    (connect_pads yes (clearance {n(CLEARANCE)}))",
                "    (min_thickness 0.2) (filled_areas_thickness no)",
                "    (fill yes (thermal_gap 0.5) (thermal_bridge_width 0.5) "
                "(island_removal_mode 1))",
                f"    (polygon {outline})"]
        for piece in d.pours[layer]:
            for f in fracture(piece):
                out.append(f"    (filled_polygon (layer {q(kl)}) "
                           f"{pts(f.exterior.coords[:-1])})")
        out.append("  )")
    out += ['  (zone (net 0) (net_name "") (layer "F.Cu") '
            f"(uuid {q(kuid('keepout'))}) (name \"U1 pour keepout\") (hatch edge 0.5)",
            "    (connect_pads (clearance 0)) (min_thickness 0.25) (filled_areas_thickness no)",
            "    (keepout (tracks allowed) (vias allowed) (pads allowed) "
            "(copperpour not_allowed) (footprints allowed))",
            "    (fill (thermal_gap 0.5) (thermal_bridge_width 0.5))",
            f"    (polygon {pts(d.cutout.exterior.coords[:-1])})",
            "  )",
            ")", ""]
    return "\n".join(out)


# --- schematic ---------------------------------------------------------------
G = 2.54                      # schematic grid


def _sfont(hide=False, justify=""):
    j = f" (justify {justify})" if justify else ""
    return f"(effects (font (size 1.27 1.27)){j}{' (hide yes)' if hide else ''})"


def _sprop(key, value, x, y, hide=False, rot=0, justify=""):
    return f"(property {q(key)} {q(value)} (at {n(x)} {n(y)} {rot}) {_sfont(hide, justify)})"


def _pin(kind, x, y, angle, length, name, number, hide_name=False):
    return (f"(pin {kind} line (at {n(x)} {n(y)} {angle}) (length {n(length)})"
            f" (name {q(name)} {_sfont(hide_name)}) (number {q(number)} {_sfont()}))")


def _stroke():
    return "(stroke (width 0) (type default))"


def kicad_symbols(prefix: str) -> list[str]:
    """The project's symbols (U1's and the cap's), named with *prefix*."""
    vcc, gnd, nc = u1_symbol_rows()
    rows = max(len(vcc) + len(gnd) + 1, len(nc))
    w = 14 * G
    u1 = [f"(symbol {q(prefix + U1_LIBREF)} (exclude_from_sim no) (in_bom yes) (on_board yes)",
          _sprop("Reference", "U", 0, 2 * G),
          _sprop("Value", U1_LIBREF, 0, 3 * G),
          _sprop("Footprint", f"{KLIB}:{QFN_NAME}", 0, 0, hide=True),
          _sprop("Datasheet", "", 0, 0, hide=True),
          _sprop("Description", "10 W QFN-68 (FYTA thermal example)", 0, 0, hide=True),
          f"(symbol {q(U1_LIBREF + '_0_1')} (rectangle (start 0 {n(G)}) "
          f"(end {n(w)} {n(-G * rows)}) (stroke (width 0.254) (type default)) "
          "(fill (type background))))",
          f"(symbol {q(U1_LIBREF + '_1_1')}"]
    left = [(m, VCC) for m in vcc] + [None] + [(m, GND) for m in gnd]
    for r, entry in enumerate(left):
        if entry:
            m, name = entry
            u1.append("  " + _pin("power_in", -3 * G, -G * r, 0, 3 * G,
                                  "EP" if m == EP_PIN else name, str(m)))
    for r, m in enumerate(nc):
        u1.append("  " + _pin("no_connect", w + 3 * G, -G * r, 180, 3 * G, "NC", str(m)))
    u1 += [")", ")"]
    cap = [f"(symbol {q(prefix + CAP_LIBREF)} (pin_numbers (hide yes)) "
           "(pin_names (offset 0.254) (hide yes)) (exclude_from_sim no) (in_bom yes) "
           "(on_board yes)",
           _sprop("Reference", "C", 2.54, 1.27, justify="left"),
           _sprop("Value", CAP_LIBREF, 2.54, -1.27, justify="left"),
           _sprop("Footprint", f"{KLIB}:{CAP_NAME}", 0, 0, hide=True),
           _sprop("Datasheet", "", 0, 0, hide=True),
           _sprop("Description", "Capacitor, 100 nF, 0402", 0, 0, hide=True),
           f"(symbol {q(CAP_LIBREF + '_0_1')}"
           f" (polyline (pts (xy -2.032 0.762) (xy 2.032 0.762)) (stroke (width 0.508) "
           "(type default)) (fill (type none)))"
           f" (polyline (pts (xy -2.032 -0.762) (xy 2.032 -0.762)) (stroke (width 0.508) "
           "(type default)) (fill (type none))))",
           f"(symbol {q(CAP_LIBREF + '_1_1')}",
           "  " + _pin("passive", 0, 3.81, 270, 2.794, "~", "1"),
           "  " + _pin("passive", 0, -3.81, 90, 2.794, "~", "2"),
           ")", ")"]
    return ["\n".join(u1), "\n".join(cap)]


def _power_symbol(net: str) -> str:
    if net == VCC:
        graphics = ("(polyline (pts (xy -0.762 1.27) (xy 0 2.54)) " + _stroke()
                    + " (fill (type none))) (polyline (pts (xy 0 0) (xy 0 2.54)) " + _stroke()
                    + " (fill (type none))) (polyline (pts (xy 0 2.54) (xy 0.762 1.27)) "
                    + _stroke() + " (fill (type none)))")
        pin_angle, value_y = 90, 3.556
    else:
        graphics = ("(polyline (pts (xy 0 0) (xy 0 -1.27) (xy 1.27 -1.27) (xy 0 -2.54) "
                    "(xy -1.27 -1.27) (xy 0 -1.27)) " + _stroke() + " (fill (type none)))")
        pin_angle, value_y = 270, -3.81
    return "\n".join([
        f"(symbol {q('power:' + net)} (power) (pin_numbers (hide yes)) "
        "(pin_names (offset 0) (hide yes)) (exclude_from_sim no) (in_bom yes) (on_board yes)",
        _sprop("Reference", "#PWR", 0, -value_y, hide=True),
        _sprop("Value", net, 0, value_y),
        _sprop("Footprint", "", 0, 0, hide=True),
        _sprop("Datasheet", "", 0, 0, hide=True),
        _sprop("Description", f'Power symbol creates a global label with name "{net}"',
               0, 0, hide=True),
        _sprop("ki_keywords", "global power", 0, 0, hide=True),
        f"(symbol {q(net + '_0_1')} {graphics})",
        f"(symbol {q(net + '_1_1')} (pin power_in line (at 0 0 {pin_angle}) (length 0) "
        f"(hide yes) (name {q(net)} {_sfont()}) (number \"1\" {_sfont()})))",
        ")"])


def kicad_sch(project: str) -> tuple[str, dict[str, str]]:
    """The schematic, and each designator's symbol uuid."""
    root = kuid("sheet")
    body: list[str] = []
    uids: dict[str, str] = {}
    pwr = [0]

    def instance(lib_id, ref, x, y, props, pins, unit_uuid_key):
        u = kuid("sym", unit_uuid_key)
        lines = [f"(symbol (lib_id {q(lib_id)}) (at {n(x)} {n(y)} 0) (unit 1) "
                 "(exclude_from_sim no) (in_bom yes) (on_board yes) (dnp no) "
                 f"(uuid {q(u)})"]
        lines += ["  " + p for p in props]
        lines += [f"  (pin {q(p)} (uuid {q(kuid('pin', unit_uuid_key, p))}))" for p in pins]
        lines.append(f"  (instances (project {q(project)} (path {q('/' + root)} "
                     f"(reference {q(ref)}) (unit 1))))")
        lines.append(")")
        body.append("\n".join(lines))
        return u

    def power(net, x, y):
        pwr[0] += 1
        ref = f"#PWR{pwr[0]:02d}"
        dy = -3.556 if net == VCC else 3.81
        instance(f"power:{net}", ref, x, y,
                 [_sprop("Reference", ref, x, y - dy, hide=True), _sprop("Value", net, x, y + dy),
                  _sprop("Footprint", "", x, y, hide=True),
                  _sprop("Datasheet", "", x, y, hide=True),
                  _sprop("Description", "", x, y, hide=True)], ["1"], ref)

    def wire(a, b):
        body.append(f"(wire (pts (xy {n(a[0])} {n(a[1])}) (xy {n(b[0])} {n(b[1])})) "
                    f"{_stroke()} (uuid {q(kuid('wire', a, b))}))")

    def junction(x, y):
        body.append(f"(junction (at {n(x)} {n(y)}) (diameter 0) (color 0 0 0 0) "
                    f"(uuid {q(kuid('junction', x, y))}))")

    # U1: lib (x, y) -> sheet (X + x, Y - y).
    ux, uy = 30 * G, 16 * G
    vcc, gnd, nc = u1_symbol_rows()
    props = [_sprop("Reference", "U1", ux, uy - 2 * G), _sprop("Value", U1_COMMENT, ux, uy - 3 * G),
             _sprop("Footprint", f"{KLIB}:{QFN_NAME}", ux, uy, hide=True),
             _sprop("Datasheet", "", ux, uy, hide=True),
             _sprop("Description", "10 W QFN-68 (FYTA thermal example)", ux, uy, hide=True)]
    for i, (k, v) in enumerate(U1_PARAMS.items()):
        props.append(_sprop(k, v, ux + 22 * G, uy + (2 + i) * G, justify="left"))
    all_pins = [str(m) for m in vcc + gnd + nc]
    uids["U1"] = instance(f"{KLIB}:{U1_LIBREF}", "U1", ux, uy, props, all_pins, "U1")

    hot_x, bus_x = ux - 3 * G, ux - 6 * G
    for net, first, count in ((VCC, 0, len(vcc)), (GND, len(vcc) + 1, len(gnd))):
        ys = [uy + G * (first + r) for r in range(count)]
        for y in ys:
            wire((hot_x, y), (bus_x, y))
        wire((bus_x, ys[0]), (bus_x, ys[-1]))
        for y in ys[1:-1]:
            junction(bus_x, y)
        end = ys[0] - 2 * G if net == VCC else ys[-1] + 2 * G
        wire((bus_x, ys[0] if net == VCC else ys[-1]), (bus_x, end))
        junction(bus_x, ys[0] if net == VCC else ys[-1])
        power(net, bus_x, end)

    for i in range(8):
        cx, cy = (70 + 5 * i) * G, 20 * G
        ref = f"C{i + 1}"
        uids[ref] = instance(
            f"{KLIB}:{CAP_LIBREF}", ref, cx, cy,
            [_sprop("Reference", ref, cx + G, cy - 0.5 * G, justify="left"),
             _sprop("Value", CAP_COMMENT, cx + G, cy + 0.5 * G, justify="left"),
             _sprop("Footprint", f"{KLIB}:{CAP_NAME}", cx, cy, hide=True),
             _sprop("Datasheet", "", cx, cy, hide=True),
             _sprop("Description", "", cx, cy, hide=True)], ["1", "2"], ref)
        power(VCC, cx, cy - 3.81)
        power(GND, cx, cy + 3.81)

    libs = kicad_symbols(f"{KLIB}:") + [_power_symbol(GND), _power_symbol(VCC)]
    text = "\n".join([
        f"(kicad_sch (version {KICAD_SCH_VERSION}) (generator \"eeschema\") "
        '(generator_version "8.0")',
        f"  (uuid {q(root)})",
        '  (paper "A3")',
        '  (title_block (title "QFN 10 W thermal example"))',
        "  (lib_symbols",
        *("    " + s.replace("\n", "\n    ") for s in libs),
        "  )",
        *("  " + s.replace("\n", "\n  ") for s in body),
        '  (sheet_instances (path "/" (page "1")))',
        ")", ""])
    return text, uids


def kicad_sym_lib() -> str:
    return "\n".join(["(kicad_symbol_lib (version 20231120) (generator \"kicad_symbol_editor\") "
                      '(generator_version "8.0")',
                      *("  " + s.replace("\n", "\n  ") for s in kicad_symbols("")),
                      ")", ""])


def kicad_project(name: str) -> str:
    return json.dumps({
        "board": {"design_settings": {"defaults": {}}},
        "meta": {"filename": f"{name}.kicad_pro", "version": 1},
        "net_settings": {"classes": [{"name": "Default", "clearance": 0.2,
                                      "track_width": TRACK_W, "via_diameter": VIA_D,
                                      "via_drill": VIA_HOLE}],
                         "meta": {"version": 3}},
        "sheets": [[kuid("sheet"), "Root"]],
    }, indent=2) + "\n"


def write_kicad(d: Design, fps) -> None:
    OUT_KICAD.mkdir(parents=True, exist_ok=True)
    (OUT_KICAD / MODEL_DIR).mkdir(exist_ok=True)
    pretty = OUT_KICAD / f"{KLIB}.pretty"
    pretty.mkdir(exist_ok=True)

    def write(path: Path, text: str) -> None:
        path.write_text(text, encoding="utf-8", newline="\n")

    sch_file = f"{KICAD_NAME}.kicad_sch"
    sch, uids = kicad_sch(KICAD_NAME)
    write(OUT_KICAD / sch_file, sch)
    write(OUT_KICAD / f"{KICAD_NAME}.kicad_pcb", kicad_pcb(d, uids, sch_file))
    write(OUT_KICAD / f"{KICAD_NAME}.kicad_pro", kicad_project(KICAD_NAME))
    write(OUT_KICAD / f"{KLIB}.kicad_sym", kicad_sym_lib())
    write(OUT_KICAD / "sym-lib-table",
          f'(sym_lib_table\n  (version 7)\n  (lib (name {q(KLIB)})(type "KiCad")'
          f'(uri "${{KIPRJMOD}}/{KLIB}.kicad_sym")(options "")(descr "QFN 10 W example"))\n)\n')
    write(OUT_KICAD / "fp-lib-table",
          f'(fp_lib_table\n  (version 7)\n  (lib (name {q(KLIB)})(type "KiCad")'
          f'(uri "${{KIPRJMOD}}/{KLIB}.pretty")(options "")(descr "QFN 10 W example"))\n)\n')
    for f in fps:
        mod = kicad_footprint(f).replace("\n  ", "\n").removeprefix("  ")
        write(pretty / f"{f.name}.kicad_mod",
              mod.replace(f"(footprint {q(f.name)}",
                          f"(footprint {q(f.name)} (version {KICAD_PCB_VERSION}) "
                          '(generator "pcbnew") (generator_version "8.0")', 1) + "\n")
        shape = SinkShape(f.body[0], f.body[1], f.body[2], f.body[2])
        assert open_edges(shape) == 0
        step = step_text(shape, f"{f.name} body", when=STEP_DATE)
        step = (step.replace("Heatsink generated by FYTA", "Part body (a box), FYTA example")
                .replace("FYTA heatsink generator", "tools/make_thermal_example.py"))
        write(OUT_KICAD / MODEL_DIR / f.step, step)


# ===========================================================================
def main() -> int:
    d = design()
    fps = footprints()
    write_altium(d, fps)
    write_kicad(d, fps)
    for folder in (OUT_ALTIUM, OUT_KICAD):
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                print(f"{str(p.relative_to(REPO)):58s} {p.stat().st_size:>9,d} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
