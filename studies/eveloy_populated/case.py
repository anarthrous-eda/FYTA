"""Eveloy's populated board: fifteen 160-lead PQFPs at 3 W each on a 233 x
178 x 1.6 mm FR-4 board, vertical, in still air, all powered together and
each alone, measured (V. Eveloy, PhD thesis, Dublin City University, 2003;
data from Lohan and Davies, Nokia Research Centre). Thesis page numbers.

**The method.** Each package design's junction-to-board resistance is set
from its own measurement on the single-part SEMI board in still air
(studies/eveloy_semi; the role a vendor's theta_JB plays), with FYTA's
correlations. Then this board, which FYTA has not seen, is predicted: its
size, its copper, and the parts heating one another through the board and
the air.

**The board** (p. 35 - 36, 121, Fig. 3.6, 3.8, 4.13): 35 um copper both
sides, no planes. On the part side each part's 160 lands have tracks round
it (Fig. 3.8(a): four blocks of tracks; the thesis's model 86.6 W/m K at
twice the thickness, about 45 % copper): here 0.3 mm tracks 6 mm long from
each land (46 % at the 0.65 mm pitch). On the back, each part's signal
tracks run down to the edge connectors (Fig. 3.8(b); the thesis's blocks 15
- 60 % copper): here a band of seven 0.3 mm tracks at 1.5 mm pitch (20 %)
from under each part down to the connector strip. The six plated holes per
part are left out.

**The parts** (p. 34 - 35, 56 - 57, 106, Fig. 3.6): three rows of five,
evenly spaced at about half a package apart, top row E D C B A from the
left; designs I (A, F, K, G, H, I: 18 mm square slug), II (J: 16 mm), III
(B - E, L - O: 20 mm round slug). The parts on this board had a delaminated
die attach from their assembly (the measured junction-to-case drops 4.9 -
6.1 K against about 1 K on the SEMI board): 1.48 K/W in the die-to-slug
path (the thesis's value, p. 106), added to both theta_JC and theta_JB, and
for design I its resin film between paddle and slug (17 um at 0.63 W/m K
over the paddle's ~81 mm^2: 0.33 K/W).

**The air** (p. 124, Table 4.17, Fig. 4.14): free air 235 mm above the board,
47 mm in front of the parts, 44 mm behind, 35 mm past each side; the
connector and its support close below (a floor 7 mm under the board).

Measured (Table 3.4: all powered, ambient 13.2 C; Table 3.3: each alone,
ambient 15.8 C), junction C, +-0.5 - 0.6 C.
"""
from __future__ import annotations

import dataclasses

from fyta.importers.altium.extract import Pt2D, RawPad, RawPcbComponent
from studies.eveloy_semi import case as semi
from tests.design_builder import DesignBuilder, two_layer_stackup

BOARD_W, BOARD_H = 233.0, 178.0
PITCH_MM = 42.0                    # 28 mm parts about half a package apart
COLS_X = [BOARD_W / 2 + (i - 2) * PITCH_MM for i in range(5)]
ROWS_Y = [BOARD_H - 15.0 - 14.0 - r * PITCH_MM for r in range(3)]
#: Each part's letter, by (row, column from the left).
LETTERS = [["E", "D", "C", "B", "A"], ["J", "I", "H", "G", "F"], ["O", "N", "M", "L", "K"]]
DESIGN = {**dict.fromkeys("AFKGHI", "I"), "J": "II", **dict.fromkeys("BCDELMNO", "III")}
TRACK_W, TRACK_MM = 0.30, 6.0
BACK_TRACKS, BACK_PITCH, BACK_W = 7, 1.5, 0.30
CONNECTOR_Y = 6.0
DELAM_K_W = 1.48
RESIN_K_W = {"I": 0.33}

#: Table 3.4: all fifteen powered, ambient 13.2 C.
MEASURED_ALL = {"A": 94.9, "B": 87.4, "C": 87.9, "D": 87.3, "E": 85.3, "F": 93.0, "G": 96.1,
                "H": 95.1, "I": 92.9, "J": 92.4, "K": 85.9, "L": 78.3, "M": 76.7, "N": 77.1,
                "O": 76.7}
AMBIENT_ALL = 13.2
#: Table 3.3: each powered alone, ambient 15.8 C.
MEASURED_ALONE = {"C": 72.7, "F": 81.8, "G": 77.9, "H": 79.4, "I": 80.8, "J": 81.5,
                  "K": 82.0, "M": 70.3}
AMBIENT_ALONE = 15.8
#: The thesis's FloTHERM model's error on the all-powered board (Table 6.x is
#: per part; its summary: within about +-5 C, 7 %).


def positions() -> dict[str, tuple[float, float]]:
    return {LETTERS[r][c]: (COLS_X[c], ROWS_Y[r]) for r in range(3) for c in range(5)}


def board():
    b = DesignBuilder(stackup=two_layer_stackup(gap_mm=1.53))
    k = 0
    for ci, (des, (cx, cy)) in enumerate(positions().items()):
        b.components.append(RawPcbComponent(designator=des, center=Pt2D(cx, cy),
                                            rotation_deg=0.0, layer_name="TOP",
                                            footprint="PQFP-160", parameters={}))
        for n in range(semi.N_SIDE):
            s = (n - 0.5 * (semi.N_SIDE - 1)) * semi.PITCH
            for (lx, ly, w, h, (dx, dy)) in (
                    (-semi.ROW_MM, s, semi.LAND_L, semi.LAND_W, (-1, 0)),
                    (semi.ROW_MM, s, semi.LAND_L, semi.LAND_W, (1, 0)),
                    (s, -semi.ROW_MM, semi.LAND_W, semi.LAND_L, (0, -1)),
                    (s, semi.ROW_MM, semi.LAND_W, semi.LAND_L, (0, 1))):
                k += 1
                net = f"N{k}"
                x, y = cx + lx, cy + ly
                b.pads.append(RawPad(center=Pt2D(x, y), width_mm=w, height_mm=h, hole_mm=0.0,
                                     shape=2, rotation_deg=0.0, layer_id=1,
                                     net_index=b.net(net), designator=str(k),
                                     component_index=ci, is_through_hole=False, is_smt=True))
                b.track(net, (x, y), (x + dx * TRACK_MM, y + dy * TRACK_MM), width=TRACK_W,
                        layer=1)
        for t in range(BACK_TRACKS):
            x = cx + (t - 0.5 * (BACK_TRACKS - 1)) * BACK_PITCH
            b.track(f"S{des}{t}", (x, cy), (x, CONNECTOR_Y), width=BACK_W, layer=32)
    bd = b.board()
    outline = (Pt2D(0, 0), Pt2D(BOARD_W, 0), Pt2D(BOARD_W, BOARD_H), Pt2D(0, BOARD_H))
    bd.extract = dataclasses.replace(bd.extract, board_outline=outline)
    return bd


def part_setups(theta_jb: dict[str, float], powered: set[str]) -> dict[str, dict]:
    """Each part's setup: *theta_jb* by design (characterised on the SEMI
    board), plus the delamination (and design I's resin film) in both paths;
    3 W for those in *powered*, the rest unpowered bodies."""
    out = {}
    for des, design in DESIGN.items():
        extra = DELAM_K_W + RESIN_K_W.get(design, 0.0)
        out[des] = {"power_w": semi.POWER_W if des in powered else 0.0,
                    "theta_jc": semi.THETA_JC + extra, "theta_jb": theta_jb[design] + extra,
                    "body_height_mm": semi.BODY_H_MM, "standoff_mm": semi.STANDOFF_MM,
                    "body_size_mm": [semi.BODY_MM, semi.BODY_MM]}
    return out


def region() -> dict:
    return {"clear_mm": {"left": 35.0, "right": 35.0, "front": 7.0, "back": 235.0,
                         "above": 47.0, "below": 44.0},
            "faces": {"left": "opening", "right": "opening", "front": "wall",
                      "back": "opening", "above": "opening", "below": "opening"}}


def settings(model: str, ambient_c: float, *, fine_mm: float = 2.0):
    from fyta.settings import ThermalSettings
    return ThermalSettings.from_dict({
        "ambient_c": ambient_c, "orientation": "vertical", "radiation": True,
        "h_mode": "natural", "air_model": model, "air_fine_mm": fine_mm, "air_max_mm": 8.0,
        "air_region": region()})
