"""Write the chassis fixtures: a board, its part models, three enclosures.

Everything here is authored by this script from the dimensions below (no
vendor models, no real design). Run from the repo root to regenerate:

    uv run python tests/data/chassis/generate.py

What it writes, beside this file:

* ``carrier_board.kicad_pcb`` (+ ``.kicad_pro``, ``.fyta``): a 4-layer
  160 x 100 mm carrier board, 1.6 mm thick, with one corner chamfered and a
  notch in one edge so its outline has no symmetry (a turned or flipped
  board can be told apart). A processor (BGA), a buck regulator (QFN), a
  switch (DPAK), an inductor, a mezzanine connector, a power connector, a
  memory on the bottom side and four plated mounting holes. Ground planes,
  a split power plane, a few tracks and thermal vias. The ``.fyta`` gives
  the hot parts their powers and junction resistances.
* ``models/*.step``: each part's body, in the footprint's frame (origin at
  its centre, z up from its seating plane), referenced from the footprints.
* ``enclosure_cast_aluminium.step``: a cast box (3 mm walls), finned lid
  with a pedestal on the processor through a gap pad and another 1 mm over
  the regulator; the board inside on standoffs, turned 180 degrees, as a
  nested ``PCBA`` sub-assembly that also carries a mezzanine card (a second
  1.6 mm plate, the decoy for board detection) with its own hot chip.
* ``enclosure_sheet_steel.step``: a 1 mm folded steel box, flat structure
  (every part at the top level, the board named ``Part_7``), the board
  hung upside down from the cover on standoffs, and an aluminium bracket
  from the floor to the switch through a gap pad.
* ``enclosure_plastic_no_board.step``: a two-shell plastic housing (2.5 mm
  walls) with bosses where the board, turned 90 degrees, would sit; no
  board in the file.
* ``truth.json``: what a reader should find: where the board is in each
  assembly (a 4x4 from the board's frame), which instances are its parts,
  what the other solids are made of, and where solids touch or nearly
  touch (with the expected overlap areas).

The board's frame is FYTA's: x, y in mm as FYTA reads the design (KiCad's y
negated), z = 0 on the board's top surface, the board from z = -1.6 to 0.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon

HERE = Path(__file__).resolve().parent

_spec = importlib.util.spec_from_file_location("chassis_stepwrite", HERE / "stepwrite.py")
sw = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules.setdefault(_spec.name, sw)       # dataclasses look their module up
_spec.loader.exec_module(sw)

# --------------------------------------------------------------------------
# The board
# --------------------------------------------------------------------------

THICKNESS = 1.6
#: Counter-clockwise, board frame (y up): a notch in the bottom edge and the
#: top-right corner chamfered.
OUTLINE = [(0, 0), (70, 0), (70, 6), (90, 6), (90, 0), (160, 0), (160, 90), (150, 100),
           (0, 100)]
HOLES = [(6.0, 6.0), (154.0, 6.0), (6.0, 94.0), (152.0, 78.0)]
DRILL = 3.2
HOLE_PAD = 6.0
N_ROUND = 24

NETS = ["", "GND", "+12V", "SW", "+3V3", "+0V9"]
NET = {n: i for i, n in enumerate(NETS)}

# Stackup: four 35 um copper layers, 0.2 / 1.06 / 0.2 mm laminate: 1.6 mm.
STACKUP = [("F.Cu", "copper", 0.035), ("dielectric 1", "prepreg", 0.2),
           ("In1.Cu", "copper", 0.035), ("dielectric 2", "core", 1.06),
           ("In2.Cu", "copper", 0.035), ("dielectric 3", "prepreg", 0.2),
           ("B.Cu", "copper", 0.035)]

#: Part bodies, in the footprint's frame (y up, z up from the seating
#: plane): ``(x0, y0, z0, x1, y1, z1)`` boxes.
BODIES = {
    "BGA_27x27": [(-13.5, -13.5, 0.35, 13.5, 13.5, 2.75)],
    "QFN_6x6": [(-3.0, -3.0, 0.0, 3.0, 3.0, 0.9)],
    "DPAK": [(-3.3, -2.0, 0.0, 3.3, 4.1, 2.3),
             (-2.68, -4.8, 0.0, -1.88, -2.0, 0.6), (1.88, -4.8, 0.0, 2.68, -2.0, 0.6)],
    "IND_10x10": [(-5.0, -5.0, 0.0, 5.0, 5.0, 4.0)],
    "CONN_MEZZ_60": [(-21.0, -3.5, 0.0, 21.0, 3.5, 5.0)],
    "CONN_PWR_3": [(-7.5, -4.0, 0.0, 7.5, 4.0, 10.0)],
    "MEM_12x14": [(-6.0, -7.0, 0.1, 6.0, 7.0, 1.2)],
}

#: ``designator: (model, x, y, rotation deg, bottom side)``
PARTS = {
    "U1": ("BGA_27x27", 45.0, 55.0, 0.0, False),
    "U2": ("QFN_6x6", 118.0, 25.0, 0.0, False),
    "Q1": ("DPAK", 95.0, 25.0, 0.0, False),
    "L1": ("IND_10x10", 138.0, 25.0, 0.0, False),
    "J1": ("CONN_MEZZ_60", 112.5, 90.0, 0.0, False),
    "J2": ("CONN_PWR_3", 10.0, 50.0, 90.0, False),
    "U3": ("MEM_12x14", 45.0, 20.0, 0.0, True),
}

#: What the .fyta gives the parts (W, C/W, C).
SETUPS = {
    "U1": {"power_w": 8.0, "theta_jc": 0.2, "theta_jb": 3.0, "tj_max_c": 100.0},
    "U2": {"power_w": 1.5, "theta_jc": 15.0, "theta_jb": 4.0, "tj_max_c": 125.0},
    "Q1": {"power_w": 1.0, "theta_jc": 2.0, "theta_jb": 10.0, "tj_max_c": 150.0},
    "L1": {"power_w": 0.4},
    "U3": {"power_w": 0.6, "theta_jc": 12.0, "theta_jb": 15.0, "tj_max_c": 95.0},
}

#: The mezzanine card (not in the design): a 1.6 mm plate on J1, with a chip.
MEZZ_RECT = (85.0, 52.0, 140.0, 97.0)
MEZZ_Z0 = 5.0                      # J1's height
MEZZ_ASIC = (112.5, 74.5, 19.0, 2.0)   # centre x, y, side, height


def _pads(model: str) -> list[dict]:
    """Pads in the footprint's frame (y up): number, kind, shape, x, y,
    w, h, net, drill."""
    out: list[dict] = []

    def smd(num, x, y, w, h, net, shape="rect"):
        out.append({"num": str(num), "kind": "smd", "shape": shape, "x": x, "y": y,
                    "w": w, "h": h, "net": net})

    if model == "BGA_27x27":
        k = 1
        for i in range(10):
            for j in range(10):
                smd(k, -11.25 + 2.5 * i, -11.25 + 2.5 * j, 1.0, 1.0,
                    "GND" if (i + j) % 2 == 0 else "+0V9", "circle")
                k += 1
    elif model == "QFN_6x6":
        k = 1
        for side, (nx, ny) in enumerate(((-1, 0), (0, -1), (1, 0), (0, 1))):
            net = ("+12V", "GND", "SW", "GND")[side]
            for t in (-1.5, -0.5, 0.5, 1.5):
                if nx:
                    smd(k, 2.9 * nx, t, 0.9, 0.4, net)
                else:
                    smd(k, t, 2.9 * ny, 0.4, 0.9, net)
                k += 1
        smd(k, 0.0, 0.0, 4.2, 4.2, "GND")
    elif model == "DPAK":
        smd(1, -2.28, -4.2, 1.1, 2.0, "GND")
        smd(2, 2.28, -4.2, 1.1, 2.0, "SW")
        smd(3, 0.0, 1.0, 6.0, 5.8, "+12V")
    elif model == "IND_10x10":
        smd(1, -4.0, 0.0, 3.0, 9.0, "SW")
        smd(2, 4.0, 0.0, 3.0, 9.0, "+3V3")
    elif model == "CONN_MEZZ_60":
        k = 1
        for row in (-1.0, 1.0):
            for c in range(30):
                smd(k, -18.415 + 1.27 * c, row, 0.7, 1.8, "GND" if c % 2 else "+3V3")
                k += 1
    elif model == "CONN_PWR_3":
        for k, (x, net) in enumerate(((-5.0, "+12V"), (0.0, "GND"), (5.0, "GND")), 1):
            out.append({"num": str(k), "kind": "thru_hole", "shape": "circle", "x": x,
                        "y": 0.0, "w": 2.6, "h": 2.6, "net": net, "drill": 1.3})
    elif model == "MEM_12x14":
        k = 1
        for i in range(6):
            for j in range(8):
                smd(k, -3.75 + 1.5 * i, -5.25 + 1.5 * j, 0.6, 0.6,
                    "GND" if (i + j) % 2 == 0 else "+3V3", "circle")
                k += 1
    return out


def _n(v: float) -> str:
    s = f"{float(v):.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _k(x: float, y: float) -> str:
    """A board-frame point in KiCad's coordinates (y down)."""
    return f"{_n(x)} {_n(-y)}"


def _footprint(des: str, model: str, x: float, y: float, rot: float, bottom: bool) -> str:
    cu = "B" if bottom else "F"
    lines = [f'  (footprint "FYTA_Fixtures:{model}"', f'    (layer "{cu}.Cu")',
             f"    (at {_k(x, y)}{' ' + _n(rot) if rot else ''})",
             f'    (property "Reference" "{des}")', f'    (property "Value" "{model}")']
    for p in _pads(model):
        # KiCad's footprint-local y is down too; a bottom-side footprint's
        # pads are stored mirrored (all of these are symmetric about x = 0).
        px, py = (-p["x"] if bottom else p["x"]), p["y"]
        at = f"(at {_k(px, py)}{' ' + _n(rot) if rot else ''})"
        net = f'(net {NET[p["net"]]} "{p["net"]}")'
        if p["kind"] == "thru_hole":
            lines.append(f'    (pad "{p["num"]}" thru_hole {p["shape"]} {at} '
                         f'(size {_n(p["w"])} {_n(p["h"])}) (drill {_n(p["drill"])}) '
                         f'(layers "*.Cu" "*.Mask") {net})')
        else:
            lines.append(f'    (pad "{p["num"]}" smd {p["shape"]} {at} '
                         f'(size {_n(p["w"])} {_n(p["h"])}) '
                         f'(layers "{cu}.Cu" "{cu}.Paste" "{cu}.Mask") {net})')
    xs = [b[0] for b in BODIES[model]] + [b[3] for b in BODIES[model]]
    ys = [b[1] for b in BODIES[model]] + [b[4] for b in BODIES[model]]
    x0, x1 = min(xs) - 0.25, max(xs) + 0.25
    y0, y1 = min(ys) - 0.25, max(ys) + 0.25
    if bottom:
        x0, x1 = -x1, -x0
    lines.append(f"    (fp_rect (start {_k(x0, y0)}) (end {_k(x1, y1)}) "
                 f'(stroke (width 0.05) (type solid)) (fill no) (layer "{cu}.CrtYd"))')
    lines.append(f'    (model "${{KIPRJMOD}}/models/{model}.step" (offset (xyz 0 0 0)) '
                 "(scale (xyz 1 1 1)) (rotate (xyz 0 0 0)))")
    lines.append("  )")
    return "\n".join(lines)


def _hole(des: str, x: float, y: float) -> str:
    return "\n".join([
        '  (footprint "FYTA_Fixtures:MountingHole_3.2mm_Pad"', '    (layer "F.Cu")',
        f"    (at {_k(x, y)})", f'    (property "Reference" "{des}")',
        '    (property "Value" "MountingHole")',
        f'    (pad "1" thru_hole circle (at 0 0) (size {_n(HOLE_PAD)} {_n(HOLE_PAD)}) '
        f'(drill {_n(DRILL)}) (layers "*.Cu" "*.Mask") (net {NET["GND"]} "GND"))',
        "  )"])


def _zone(net: str, layer: str, poly: Polygon) -> str:
    pts = " ".join(f"(xy {_k(x, y)})" for x, y in list(poly.exterior.coords)[:-1])
    return "\n".join([
        "  (zone", f"    (net {NET[net]})", f'    (net_name "{net}")', f'    (layer "{layer}")',
        "    (hatch edge 0.5)", "    (filled_polygon", f'      (layer "{layer}")',
        f"      (pts {pts})))"])


def board_text() -> str:
    out = ["(kicad_pcb", "  (version 20241229)", '  (generator "fyta_fixtures")',
           f"  (general (thickness {_n(THICKNESS)}))", '  (paper "A4")', "  (layers",
           '    (0 "F.Cu" signal)', '    (1 "In1.Cu" signal)', '    (2 "In2.Cu" signal)',
           '    (31 "B.Cu" signal)', '    (34 "B.Paste" user)', '    (35 "F.Paste" user)',
           '    (38 "B.Mask" user)', '    (39 "F.Mask" user)', '    (44 "Edge.Cuts" user)',
           '    (46 "B.CrtYd" user)', '    (47 "F.CrtYd" user))', "  (setup", "    (stackup"]
    for name, kind, t in STACKUP:
        extra = ' (material "FR4") (epsilon_r 4.4) (loss_tangent 0.02)' if kind != "copper" else ""
        out.append(f'      (layer "{name}" (type "{kind}") (thickness {_n(t)}){extra})')
    out[-1] += "))"
    out += [f'  (net {i} "{n}")' for i, n in enumerate(NETS)]
    out.append("")
    for i, a in enumerate(OUTLINE):
        b = OUTLINE[(i + 1) % len(OUTLINE)]
        out.append(f"  (gr_line (start {_k(*a)}) (end {_k(*b)}) (layer \"Edge.Cuts\") "
                   "(width 0.1))")
    out.append("")
    # Tracks: the switch node from Q1 through U2 to L1, and +12V from J2.
    for (a, b, w, net) in (((97.3, 25.0), (115.1, 25.0), 1.5, "SW"),
                           ((120.9, 25.0), (134.0, 25.0), 1.5, "SW"),
                           ((10.0, 45.0), (10.0, 15.0), 2.0, "+12V"),
                           ((10.0, 15.0), (95.0, 15.0), 2.0, "+12V"),
                           ((95.0, 15.0), (95.0, 23.0), 2.0, "+12V")):
        out.append(f"  (segment (start {_k(*a)}) (end {_k(*b)}) (width {_n(w)}) "
                   f'(layer "F.Cu") (net {NET[net]}))')
    # Thermal vias: between U1's balls, and under U2's exposed pad.
    vias = [(45.0 - 6.25 + 2.5 * i, 55.0 - 6.25 + 2.5 * j) for i in range(6) for j in range(6)]
    vias += [(118.0 + 1.2 * i, 25.0 + 1.2 * j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    for x, y in vias:
        out.append(f'  (via (at {_k(x, y)}) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") '
                   f'(net {NET["GND"]}))')
    out.append("")
    for des, (model, x, y, rot, bottom) in PARTS.items():
        out.append(_footprint(des, model, x, y, rot, bottom))
    for k, (x, y) in enumerate(HOLES, 1):
        out.append(_hole(f"H{k}", x, y))
    out.append("")
    inset = Polygon(OUTLINE).buffer(-0.5, join_style="mitre")
    out.append(_zone("GND", "In1.Cu", inset))
    out.append(_zone("GND", "B.Cu", inset))
    out.append(_zone("+0V9", "In2.Cu", inset.intersection(shapely.box(-1, -1, 79.5, 101))))
    out.append(_zone("+3V3", "In2.Cu", inset.intersection(shapely.box(80.5, -1, 161, 101))))
    out.append(")")
    return "\n".join(out) + "\n"


def project_text() -> str:
    return json.dumps({"board": {"design_settings": {"defaults": {}}},
                       "meta": {"filename": "carrier_board.kicad_pro", "version": 1},
                       "sheets": [["root", "carrier_board"]]}, indent=2) + "\n"


# --------------------------------------------------------------------------
# 3D: part models, the populated board, the enclosures
# --------------------------------------------------------------------------

def _model(name: str) -> sw.Product:
    return sw.Product(name, [sw.box(*b) for b in BODIES[name]])


MODELS = {name: _model(name) for name in BODIES}


def _area(r: float, n: int = N_ROUND) -> float:
    """Area of the n-gon the writer uses for a circle of radius r."""
    return 0.5 * n * r * r * math.sin(2 * math.pi / n)


def board_plate(name: str) -> sw.Product:
    return sw.Product(name, [sw.Solid(OUTLINE, -THICKNESS, 0.0,
                                      holes=[sw.circle(x, y, DRILL / 2) for x, y in HOLES])])


def part_placement(des: str) -> np.ndarray:
    _model_name, x, y, rot, bottom = PARTS[des]
    return sw.placement(rot, (x, y, -THICKNESS if bottom else 0.0), flip_x=bottom)


def mezz_products() -> tuple[sw.Product, sw.Product]:
    x0, y0, x1, y1 = MEZZ_RECT
    card = sw.Product("mezzanine_card", [sw.box(x0, y0, MEZZ_Z0, x1, y1, MEZZ_Z0 + THICKNESS)])
    cx, cy, side, h = MEZZ_ASIC
    z = MEZZ_Z0 + THICKNESS
    asic = sw.Product("MEZZ_ASIC", [sw.box(cx - side / 2, cy - side / 2, z, cx + side / 2,
                                            cy + side / 2, z + h)])
    return card, asic


STANDOFF = sw.Product("standoff_M3_8mm", [sw.cylinder(0, 0, 3.0, 0.0, 8.0)])
#: Origin on the board face it clamps: head above, shank down through the board.
SCREW = sw.Product("screw_M3", [sw.cylinder(0, 0, 2.75, 0.0, 2.5),
                                sw.cylinder(0, 0, 1.5, -THICKNESS, 0.0)])


def _to(m: np.ndarray, x: float, y: float, z: float = 0.0) -> tuple[float, float, float]:
    p = m @ np.array([x, y, z, 1.0])
    return float(p[0]), float(p[1]), float(p[2])


def _mat(m: np.ndarray) -> list[list[float]]:
    return [[round(float(v), 9) + 0.0 for v in row] for row in m]


def cast_aluminium() -> tuple[sw.Product, dict]:
    """Cast box, finned lid with pedestals; the board turned 180 degrees in a
    nested PCBA sub-assembly with a mezzanine card."""
    wall, l, w, h_in = 3.0, 176.0, 116.0, 26.0
    top = wall + h_in                                   # 29: lid underside
    base = sw.Product("base_cast", [
        sw.box(0, 0, 0, l, w, wall), sw.box(0, 0, wall, l, wall, top),
        sw.box(0, w - wall, wall, l, w, top), sw.box(0, wall, wall, wall, w - wall, top),
        sw.box(l - wall, wall, wall, l, w - wall, top)])
    t_board = sw.placement(180.0, (168.0, 108.0, wall + 8.0 + THICKNESS))
    z_top = wall + 8.0 + THICKNESS                      # 12.6: board top surface
    u1x, u1y, _ = _to(t_board, *PARTS["U1"][1:3])
    u2x, u2y, _ = _to(t_board, *PARTS["U2"][1:3])
    u1_top = z_top + BODIES["BGA_27x27"][0][5]
    u2_top = z_top + BODIES["QFN_6x6"][0][5]
    pad_t = 0.5
    fins = []
    n_fins, fin_t, fin_h = 15, 2.0, 12.0
    pitch = w / n_fins
    for k in range(n_fins):
        yc = (k + 0.5) * pitch
        fins.append(sw.box(0, yc - fin_t / 2, top + wall, l, yc + fin_t / 2, top + wall + fin_h))
    lid = sw.Product("lid_cast", [
        sw.box(0, 0, top, l, w, top + wall), *fins,
        sw.box(u1x - 12.5, u1y - 12.5, u1_top + pad_t, u1x + 12.5, u1y + 12.5, top),
        sw.box(u2x - 4.0, u2y - 4.0, u2_top + 1.0, u2x + 4.0, u2y + 4.0, top)])
    pad = sw.Product("gap_pad_25x25", [sw.box(-12.5, -12.5, 0.0, 12.5, 12.5, pad_t)])

    pcba = sw.Product("PCBA")
    pcba.add("carrier_board", board_plate("carrier_board"))
    for des, (model, *_rest) in PARTS.items():
        pcba.add(des, MODELS[model], part_placement(des))
    card, asic = mezz_products()
    pcba.add("mezzanine_card", card)
    pcba.add("MEZZ_ASIC", asic)

    root = sw.Product("enclosure_cast_aluminium")
    root.add("base", base)
    root.add("lid", lid)
    root.add("gap_pad_U1", pad, sw.placement(0.0, (u1x, u1y, u1_top)))
    for k, (hx, hy) in enumerate(HOLES, 1):
        x, y, _ = _to(t_board, hx, hy)
        root.add(f"standoff_{k}", STANDOFF, sw.placement(0.0, (x, y, wall)))
        root.add(f"screw_{k}", SCREW, sw.placement(0.0, (x, y, z_top)))
    root.add("PCBA", pcba, t_board)

    ring = _area(3.0) - _area(DRILL / 2)
    head = _area(2.75) - _area(DRILL / 2)
    x0, y0, x1, y1 = MEZZ_RECT
    contacts = [
        {"upper": "gap_pad_U1", "lower": "PCBA/U1", "gap_mm": 0.0, "area_mm2": 625.0},
        {"upper": "lid", "lower": "gap_pad_U1", "gap_mm": 0.0, "area_mm2": 625.0},
        {"upper": "lid", "lower": "PCBA/U2", "gap_mm": 1.0, "area_mm2": 36.0},
        {"upper": "PCBA/mezzanine_card", "lower": "PCBA/J1", "gap_mm": 0.0,
         "area_mm2": 42.0 * 7.0},
        {"upper": "PCBA/MEZZ_ASIC", "lower": "PCBA/mezzanine_card", "gap_mm": 0.0,
         "area_mm2": MEZZ_ASIC[2] ** 2},
    ]
    for k in range(1, 5):
        contacts += [
            {"upper": "PCBA/carrier_board", "lower": f"standoff_{k}", "gap_mm": 0.0,
             "area_mm2": ring},
            {"upper": f"standoff_{k}", "lower": "base", "gap_mm": 0.0, "area_mm2": _area(3.0)},
            {"upper": f"screw_{k}", "lower": "PCBA/carrier_board", "gap_mm": 0.0,
             "area_mm2": head},
        ]
    truth = {
        "description": "Cast aluminium box; board turned 180 degrees in a nested PCBA "
                       "sub-assembly with a mezzanine card (a second 1.6 mm plate).",
        "structure": "nested",
        "board_in_file": True,
        "board_instance": "PCBA/carrier_board",
        "board_to_assembly": _mat(t_board),
        "flipped": False,
        "board_parts": {des: f"PCBA/{des}" for des in PARTS},
        "not_in_design": ["PCBA/mezzanine_card", "PCBA/MEZZ_ASIC"],
        "materials": {"base": "cast aluminium", "lid": "cast aluminium",
                      "gap_pad_U1": "gap pad", "standoff_*": "brass", "screw_*": "steel",
                      "PCBA/mezzanine_card": "FR-4 board", "PCBA/MEZZ_ASIC": "package"},
        "powers_w": {"PCBA/MEZZ_ASIC": 4.0},
        "contacts": contacts,
        "bounds_mm": [[0.0, 0.0, 0.0], [l, w, top + wall + fin_h]],
    }
    return root, truth


def sheet_steel() -> tuple[sw.Product, dict]:
    """1 mm steel box, flat structure, the board hung upside down from the
    cover; an aluminium bracket from the floor to Q1 through a gap pad."""
    t, l, w, h = 1.0, 172.0, 112.0, 28.0
    base = sw.Product("base_steel", [
        sw.box(0, 0, 0, l, w, t), sw.box(0, 0, t, l, t, h), sw.box(0, w - t, t, l, w, h),
        sw.box(0, t, t, t, w - t, h), sw.box(l - t, t, t, l, w - t, h)])
    cover = sw.Product("cover_steel", [sw.box(0, 0, h, l, w, h + t)])
    z_top = h - 8.0 - THICKNESS                         # 18.4: board top, facing down
    t_board = sw.placement(0.0, (6.0, 106.0, z_top), flip_x=True)
    qx, qy, _ = _to(t_board, *PARTS["Q1"][1:3])
    q_face = z_top - BODIES["DPAK"][0][5]               # 16.1: Q1's top, facing down
    pad_t = 1.0
    pad = sw.Product("gap_pad_8x8", [sw.box(-4.0, -4.0, 0.0, 4.0, 4.0, pad_t)])
    plate_z0, plate_z1 = q_face - pad_t - 1.5, q_face - pad_t
    bracket = sw.Product("bracket_Q1", [
        sw.box(qx + 5.0, qy - 5.0, t, qx + 19.0, qy + 5.0, t + 1.5),           # foot
        sw.box(qx + 5.0, qy - 5.0, t + 1.5, qx + 6.5, qy + 5.0, plate_z0),       # web
        sw.box(qx - 5.0, qy - 5.0, plate_z0, qx + 6.5, qy + 5.0, plate_z1)])     # top

    root = sw.Product("enclosure_sheet_steel")
    root.add("base", base)
    root.add("cover", cover)
    root.add("Part_7", board_plate("Part_7"), t_board)
    for des in PARTS:
        root.add(des, MODELS[PARTS[des][0]], t_board @ part_placement(des))
    card, asic = mezz_products()
    root.add("mezzanine_card", card, t_board)
    root.add("MEZZ_ASIC", asic, t_board)
    root.add("bracket_Q1", bracket)
    root.add("gap_pad_Q1", pad, sw.placement(0.0, (qx, qy, q_face - pad_t)))
    for k, (hx, hy) in enumerate(HOLES, 1):
        x, y, _ = _to(t_board, hx, hy)
        root.add(f"standoff_{k}", STANDOFF, sw.placement(0.0, (x, y, h - 8.0)))
        root.add(f"screw_{k}", SCREW, sw.placement(0.0, (x, y, z_top), flip_x=True))

    # Q1's body (its first box) as placed, against the 8 x 8 pad.
    b = BODIES["DPAK"][0]
    xs =sorted(_to(t_board, PARTS["Q1"][1] + bx, 0.0)[0] for bx in (b[0], b[3]))
    ys = sorted(_to(t_board, 0.0, PARTS["Q1"][2] + by)[1] for by in (b[1], b[4]))
    q_body = shapely.box(xs[0], ys[0], xs[1], ys[1])
    pad_rect = shapely.box(qx - 4, qy - 4, qx + 4, qy + 4)
    plate_rect = shapely.box(qx - 5.0, qy - 5.0, qx + 6.5, qy + 5.0)
    ring = _area(3.0) - _area(DRILL / 2)
    head = _area(2.75) - _area(DRILL / 2)
    contacts = [
        {"upper": "Q1", "lower": "gap_pad_Q1", "gap_mm": 0.0,
         "area_mm2": round(q_body.intersection(pad_rect).area, 6)},
        {"upper": "gap_pad_Q1", "lower": "bracket_Q1", "gap_mm": 0.0,
         "area_mm2": round(pad_rect.intersection(plate_rect).area, 6)},
        {"upper": "bracket_Q1", "lower": "base", "gap_mm": 0.0, "area_mm2": 14.0 * 10.0},
    ]
    for k in range(1, 5):
        contacts += [
            {"upper": f"standoff_{k}", "lower": "Part_7", "gap_mm": 0.0, "area_mm2": ring},
            {"upper": "cover", "lower": f"standoff_{k}", "gap_mm": 0.0,
             "area_mm2": _area(3.0)},
            {"upper": "Part_7", "lower": f"screw_{k}", "gap_mm": 0.0, "area_mm2": head},
        ]
    truth = {
        "description": "Sheet steel box, flat structure, the board (named Part_7) hung "
                       "upside down from the cover; bracket from the floor to Q1.",
        "structure": "flat",
        "board_in_file": True,
        "board_instance": "Part_7",
        "board_to_assembly": _mat(t_board),
        "flipped": True,
        "board_parts": {des: des for des in PARTS},
        "not_in_design": ["mezzanine_card", "MEZZ_ASIC"],
        "materials": {"base": "steel", "cover": "steel", "bracket_Q1": "aluminium",
                      "gap_pad_Q1": "gap pad", "standoff_*": "brass", "screw_*": "steel",
                      "mezzanine_card": "FR-4 board", "MEZZ_ASIC": "package"},
        "powers_w": {"MEZZ_ASIC": 4.0},
        "contacts": contacts,
        "bounds_mm": [[0.0, 0.0, 0.0], [l, w, h + t]],
    }
    return root, truth


def plastic_no_board() -> tuple[sw.Product, dict]:
    """Two plastic shells with bosses for a board turned 90 degrees; no board."""
    t, l, w, split, h = 2.5, 125.0, 185.0, 10.0, 35.0

    def walls(z0, z1):
        return [sw.box(0, 0, z0, l, t, z1), sw.box(0, w - t, z0, l, w, z1),
                sw.box(0, t, z0, t, w - t, z1), sw.box(l - t, t, z0, l, w - t, z1)]

    bottom = sw.Product("shell_bottom", [sw.box(0, 0, 0, l, w, t), *walls(t, split)])
    top = sw.Product("shell_top", [*walls(split, h - t), sw.box(0, 0, h - t, l, w, h)])
    boss_h = 8.0
    t_board = sw.placement(90.0, (112.5, 12.5, t + boss_h + THICKNESS))
    boss = sw.Product("boss_7mm", [sw.cylinder(0, 0, 3.5, 0.0, boss_h)])
    root = sw.Product("enclosure_plastic_no_board")
    root.add("shell_bottom", bottom)
    root.add("shell_top", top)
    for k, (hx, hy) in enumerate(HOLES, 1):
        x, y, _ = _to(t_board, hx, hy)
        root.add(f"boss_{k}", boss, sw.placement(0.0, (x, y, t)))
    truth = {
        "description": "Two-shell plastic housing with bosses for the board turned 90 "
                       "degrees; no board in the file (it is placed by hand).",
        "structure": "flat",
        "board_in_file": False,
        "board_instance": None,
        "board_to_assembly": _mat(t_board),
        "flipped": False,
        "board_parts": {},
        "not_in_design": [],
        "materials": {"shell_bottom": "ABS", "shell_top": "ABS", "boss_*": "ABS"},
        "powers_w": {},
        "contacts": [{"upper": f"boss_{k}", "lower": "shell_bottom", "gap_mm": 0.0,
                      "area_mm2": _area(3.5)} for k in range(1, 5)],
        "bounds_mm": [[0.0, 0.0, 0.0], [l, w, h]],
    }
    return root, truth


# --------------------------------------------------------------------------

def main(out: Path = HERE) -> None:
    out = Path(out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "carrier_board.kicad_pcb").write_text(board_text(), encoding="ascii", newline="\n")
    (out / "carrier_board.kicad_pro").write_text(project_text(), encoding="ascii",
                                                 newline="\n")
    for name, prod in MODELS.items():
        sw.write(prod, out / "models" / f"{name}.step", "FYTA synthetic part model")
    truth = {
        "board": {
            "design": "carrier_board.kicad_pcb",
            "frame": "FYTA's board frame: x, y mm as FYTA reads the design (KiCad's y "
                     "negated); z = 0 on the board's top surface, the board from z = "
                     f"-{THICKNESS:g} to 0.",
            "thickness_mm": THICKNESS,
            "outline": [list(map(float, p)) for p in OUTLINE],
            "outline_area_mm2": Polygon(OUTLINE).area,
            "holes": [list(p) for p in HOLES],
            "drill_mm": DRILL,
            "parts": {des: {"model": m, "x": x, "y": y, "rotation_deg": r,
                            "side": "bottom" if b else "top"}
                      for des, (m, x, y, r, b) in PARTS.items()},
            "powers_w": {des: s["power_w"] for des, s in SETUPS.items()},
        },
        "assemblies": {},
    }
    for fn, make in (("enclosure_cast_aluminium.step", cast_aluminium),
                     ("enclosure_sheet_steel.step", sheet_steel),
                     ("enclosure_plastic_no_board.step", plastic_no_board)):
        root, t = make()
        sw.write(root, out / fn)
        truth["assemblies"][fn] = t
    (out / "truth.json").write_text(json.dumps(truth, indent=1) + "\n", encoding="ascii",
                                    newline="\n")

    sys.path.insert(0, str(HERE.parents[2]))
    from fyta.project_file import ProjectFile
    pf = ProjectFile(design_path=str(out / "carrier_board.kicad_pcb"), source_kind="kicad",
                     parts={des: dict(s) for des, s in SETUPS.items()})
    pf.save(out / "carrier_board.fyta")
    # ProjectFile writes the platform's line ends: make them LF, as the rest.
    fyta = out / "carrier_board.fyta"
    fyta.write_bytes(fyta.read_bytes().replace(b"\r\n", b"\n"))
    print("wrote the chassis fixtures to", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
