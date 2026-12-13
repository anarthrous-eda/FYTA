"""Write the validation boards as example designs FYTA opens:
``uv run python tools/make_validation_examples.py``.

Each board the validation studies build in code (``studies/``) is written
as a KiCad board (``.kicad_pcb`` and ``.kicad_pro``) under
``ExampleDesigns/Validation_*``, with a ``.fyta`` project beside it holding
the parts' setup and the conditions the published measurement was made in,
scenarios for the other measured conditions, and a ``README.md`` giving the
source and the measured values to compare with. ``fyta/examples.py`` lists
them; docs/validation-report.md gives FYTA's results on each.

The KiCad writer here is general for what the studies' boards hold: parts
with SMD and through-hole pads, tracks on any copper layer, rectangular
pours, through vias and a rectangular outline (Board ``extract`` records).
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from fyta.project_file import ProjectFile, project_path_for  # noqa: E402

OUT = REPO / "ExampleDesigns"
_NS = uuid.UUID("6f1d8a52-0c7e-4f7b-9a8e-2b3c4d5e6f70")
X0, Y0 = 100.0, 100.0               # where the board sits on KiCad's page
TOP_ID, BOTTOM_ID = 1, 32


def kuid(*key) -> str:
    return str(uuid.uuid5(_NS, "/".join(map(str, key))))


def n(v: float) -> str:
    s = f"{v:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def q(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def copper_order(x) -> list:
    """The board's copper layers top to bottom (stackup records)."""
    by_id = {L.layer_id: L for L in x.stackup}
    out, lid = [], TOP_ID
    while lid and lid in by_id:
        out.append(by_id[lid])
        lid = by_id[lid].next_layer_id
    return out


def kicad_names(layers) -> dict[int, str]:
    names = {}
    for i, L in enumerate(layers):
        names[L.layer_id] = ("F.Cu" if i == 0 else "B.Cu" if i == len(layers) - 1
                             else f"In{i}.Cu")
    return names


def kicad_pcb(board, title: str, comment: str) -> str:
    x = board.extract
    layers = copper_order(x)
    kname = kicad_names(layers)
    xs = [p.x for p in x.board_outline]
    ys = [p.y for p in x.board_outline]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    ox, oy = min(xs), min(ys)

    def kxy(px: float, py: float) -> str:
        return f"{n(X0 + px - ox)} {n(Y0 + (h - (py - oy)))}"

    nets = [r.name for r in x.nets]
    thick = sum(L.copper_thickness_mm + L.dielectric_thickness_mm for L in layers)
    out = ['(kicad_pcb (version 20240108) (generator "pcbnew") (generator_version "8.0")',
           f"  (general (thickness {n(thick)}) (legacy_teardrops no))",
           '  (paper "A3")',
           f"  (title_block (title {q(title)}) (comment 1 {q(comment)}))",
           "  (layers"]
    for i, L in enumerate(layers):
        kid = 0 if i == 0 else 31 if i == len(layers) - 1 else i
        out.append(f"    ({kid} {q(kname[L.layer_id])} signal)")
    for kid, name in ((36, "B.SilkS"), (37, "F.SilkS"), (38, "B.Mask"), (39, "F.Mask"),
                      (44, "Edge.Cuts"), (46, "B.CrtYd"), (47, "F.CrtYd"), (48, "B.Fab"),
                      (49, "F.Fab")):
        out.append(f"    ({kid} {q(name)} user)")
    out += ["  )", "  (setup", "    (stackup"]
    out.append('      (layer "F.Mask" (type "Top Solder Mask") (thickness 0.01))')
    for i, L in enumerate(layers):
        out.append(f'      (layer {q(kname[L.layer_id])} (type "copper") '
                   f"(thickness {n(L.copper_thickness_mm)}))")
        if i < len(layers) - 1:
            out.append(f'      (layer "dielectric {i + 1}" (type "core") '
                       f'(thickness {n(L.dielectric_thickness_mm)}) (material "FR4") '
                       "(epsilon_r 4.5) (loss_tangent 0.02))")
    out += ['      (layer "B.Mask" (type "Bottom Solder Mask") (thickness 0.01))',
            '      (copper_finish "None") (dielectric_constraints no))',
            "    (pad_to_mask_clearance 0))"]
    out += [f"  (net {i} {q(name)})" for i, name in enumerate(nets)]
    pads_of: dict[int, list] = {}
    for p in x.pads:
        pads_of.setdefault(p.component_index, []).append(p)
    for ci, c in enumerate(x.pcb_components):
        cx, cy = c.center.x, c.center.y
        lines = [f"  (footprint {q(c.footprint)}", '    (layer "F.Cu")',
                 f"    (uuid {q(kuid('fp', c.designator))})",
                 f"    (at {kxy(cx, cy)})",
                 f'    (property "Reference" {q(c.designator)} (at 0 0 0) (layer "F.SilkS") '
                 f"(uuid {q(kuid('ref', c.designator))}) "
                 "(effects (font (size 1 1) (thickness 0.15))))",
                 f'    (property "Value" {q(c.parameters.get("Value", c.footprint))} '
                 f'(at 0 0 0) (layer "F.Fab") (uuid {q(kuid("val", c.designator))}) '
                 "(effects (font (size 1 1) (thickness 0.15))))"]
        tht = any(p.is_through_hole for p in pads_of.get(ci, []))
        lines.append(f"    (attr {'through_hole' if tht else 'smd'})")
        for p in pads_of.get(ci, []):
            net = nets[p.net_index] if 0 < p.net_index < len(nets) else ""
            net_s = f" (net {p.net_index} {q(net)})" if net else ""
            at = f"(at {n(p.center.x - cx)} {n(-(p.center.y - cy))})"
            if p.is_through_hole:
                lines.append(f"    (pad {q(p.designator)} thru_hole circle {at} "
                             f"(size {n(p.width_mm)} {n(p.height_mm)}) (drill {n(p.hole_mm)}) "
                             f'(layers "*.Cu" "*.Mask"){net_s} '
                             f"(uuid {q(kuid('pad', c.designator, p.designator))}))")
            else:
                lines.append(f"    (pad {q(p.designator)} smd rect {at} "
                             f"(size {n(p.width_mm)} {n(p.height_mm)}) "
                             f'(layers "F.Cu" "F.Paste" "F.Mask"){net_s} '
                             f"(uuid {q(kuid('pad', c.designator, p.designator))}))")
        lines.append("  )")
        out += lines
    out.append(f"  (gr_rect (start {kxy(ox, oy + h)}) (end {kxy(ox + w, oy)}) "
               '(stroke (width 0.05) (type default)) (fill none) (layer "Edge.Cuts") '
               f"(uuid {q(kuid('edge'))}))")
    for i, t in enumerate(x.tracks):
        out.append(f"  (segment (start {kxy(t.a.x, t.a.y)}) (end {kxy(t.b.x, t.b.y)}) "
                   f"(width {n(t.width_mm)}) (layer {q(kname[t.layer_id])}) "
                   f"(net {t.net_index}) (uuid {q(kuid('track', i))}))")
    for i, v in enumerate(x.vias):
        # its own span: a via from the top to an inner plane is blind
        l0 = kname.get(v.layer_start, "F.Cu")
        l1 = kname.get(v.layer_end, "B.Cu")
        kind = "" if (l0, l1) == ("F.Cu", "B.Cu") else "blind "
        out.append(f"  (via {kind}(at {kxy(v.center.x, v.center.y)}) (size {n(v.diameter_mm)}) "
                   f"(drill {n(v.hole_diameter_mm)}) (layers {q(l0)} {q(l1)}) "
                   f"(net {v.net_index}) (uuid {q(kuid('via', i))}))")
    for i, r in enumerate(x.regions):
        pts = "(pts " + " ".join(f"(xy {kxy(p.x, p.y)})" for p in r.outline) + ")"
        net = nets[r.net_index] if 0 < r.net_index < len(nets) else ""
        kl = kname[r.layer_id]
        out += [f"  (zone (net {r.net_index}) (net_name {q(net)}) (layer {q(kl)}) "
                f"(uuid {q(kuid('zone', i))}) (hatch edge 0.5)",
                "    (connect_pads yes (clearance 0.2)) (min_thickness 0.2) "
                "(filled_areas_thickness no)",
                "    (fill yes (thermal_gap 0.5) (thermal_bridge_width 0.5))",
                f"    (polygon {pts})",
                f"    (filled_polygon (layer {q(kl)}) {pts})",
                "  )"]
    out += [")", ""]
    return "\n".join(out)


def kicad_project(name: str) -> str:
    return json.dumps({"board": {"design_settings": {"defaults": {}}},
                       "meta": {"filename": f"{name}.kicad_pro", "version": 1},
                       "sheets": []}, indent=2) + "\n"


def write_example(folder: str, name: str, board, title: str, comment: str,
                  projects: dict[str, tuple[dict, dict, list]], readme: str) -> Path:
    """Write *board* as ``ExampleDesigns/<folder>/<name>.kicad_pcb``, and for
    each ``{suffix: (thermal settings, parts, scenarios)}`` a project
    (``<name>.fyta`` for suffix "", ``<name>_<suffix>.fyta`` otherwise)."""
    d = OUT / folder
    d.mkdir(parents=True, exist_ok=True)
    pcb = d / f"{name}.kicad_pcb"
    pcb.write_text(kicad_pcb(board, title, comment), encoding="utf-8")
    (d / f"{name}.kicad_pro").write_text(kicad_project(name), encoding="utf-8")
    for suffix, (ts, parts, scenarios) in projects.items():
        pf = ProjectFile(design_path=str(pcb), source_kind="kicad", thermal_settings=ts,
                         parts=parts, what_ifs=scenarios)
        path = project_path_for(pcb) if not suffix else d / f"{name}_{suffix}.fyta"
        pf.save(path)
    (d / "README.md").write_text(readme, encoding="utf-8")
    return pcb


def _scenario(name: str, sid: str, **kw) -> dict:
    return {"id": sid, "name": name, "conditions": kw.pop("conditions", {}),
            "power_scale": kw.pop("power_scale", 1.0), "parts": kw.pop("parts", {}),
            "ply_materials": {}, "stackup": {}, "filled_layers": [], "via_arrays": []}


def semi() -> None:
    from studies.eveloy_semi import case as c
    jb = 13.23                         # characterised from the still-air measurement
    parts = {"U1": c.part_setup(jb)}
    still = c.settings(0.0, "solved", fine_mm=1.0).to_dict()
    tunnel = c.settings(2.0, "solved", fine_mm=0.75).to_dict()
    write_example(
        "Validation_SEMI_PQFP", "SEMI_PQFP", c.board(),
        "Validation: a 3 W PQFP-160 on the SEMI G42-88 test board",
        "Eveloy, PhD thesis, DCU 2003: measured 80.6 C in still air (17 C ambient)",
        {"": (still, parts, []),
         "wind_tunnel": (tunnel, parts, [
             _scenario("1 m/s (measured 67.3 C)", "v1", conditions={"air_speed_m_s": 1.0}),
             _scenario("4 m/s (measured 48.2 C)", "v4", conditions={"air_speed_m_s": 4.0})])},
        SEMI_README)


def populated() -> None:
    from studies.eveloy_populated import case as pc
    jb = {"I": 13.23, "II": 13.23, "III": 8.70}
    parts = pc.part_setups(jb, set(pc.DESIGN))
    ts = pc.settings("solved", pc.AMBIENT_ALL, fine_mm=1.0).to_dict()
    alone = {d: {"power_w": 0.0} for d in pc.DESIGN if d != "H"}
    write_example(
        "Validation_Populated_15PQFP", "Populated_15PQFP", pc.board(),
        "Validation: fifteen 3 W PQFP-160s on a 233 x 178 mm board",
        "Eveloy, PhD thesis, DCU 2003: all powered, measured 77 - 96 C (13.2 C ambient)",
        {"": (ts, parts, [_scenario("H alone (measured 79.4 C at 15.8 C ambient)", "h",
                                    conditions={"ambient_c": pc.AMBIENT_ALONE},
                                    parts=alone)])},
        POPULATED_README)


def vented() -> None:
    from studies.vented_chassis import case as vc
    ts = vc.settings(fine_mm=1.0, max_mm=4.0).to_dict()
    write_example(
        "Validation_Vented_Module", "Vented_Module", vc.board(),
        "Validation: one board of a naturally vented eight-board module",
        "Beckermann, Smith and Pospichal, J. Electronic Packaging 1994: mean rise 67.2 K",
        {"": (ts, vc.part_setups(0.330), [
            _scenario("0.18 W a resistor (measured 43.8 K)", "p2", power_scale=0.18 / 0.33),
            _scenario("0.09 W a resistor (measured 27.4 K)", "p3", power_scale=0.09 / 0.33),
            _scenario("0.03 W a resistor (measured 13.1 K)", "p4", power_scale=0.03 / 0.33)])},
        VENTED_README)


def jedec() -> None:
    from fyta.settings import ThermalSettings
    from fyta.thermal import materials as mt
    from tests.jedec_board import jedec_board
    pkg = "HTSSOP-16 PowerPAD"
    theta = mt.packages()[pkg].theta_ja
    assert theta is not None
    power = round(40.0 / theta, 3)
    ts = ThermalSettings(ambient_c=25.0, orientation="horizontal", h_mode="natural",
                         radiation=True).to_dict()
    write_example(
        "Validation_JEDEC_PowerPAD", "JEDEC_PowerPAD", jedec_board(pkg),
        "Validation: an HTSSOP-16 PowerPAD on the JEDEC JESD51-7 high-k test board",
        f"Data-sheet theta_JA {theta} C/W in JESD51-2 still air",
        {"": (ts, {"U1": {"power_w": power, "package": pkg}}, [])},
        JEDEC_README.format(theta=theta, power=power, rise=round(power * theta, 1)))


SEMI_README = """# Validation: a PQFP-160 on the SEMI test board

A 3 W, 28 mm 160-lead PQFP (Amkor PowerQuad 2, design II) on the SEMI G42-88
test board (116 x 78 x 1.6 mm FR-4, 35 um tracks both sides), standing
vertical. Measured by Lohan and Davies (Nokia Research Centre, University of
Limerick), published in V. Eveloy's PhD thesis (Dublin City University, 2003,
Table 3.13).

| Air | Measured junction |
|---|---|
| Still (17 C ambient) | 80.6 C |
| 1 m/s | 67.3 C |
| 2 m/s | 58.8 C |
| 4 m/s | 48.2 C |

* `SEMI_PQFP.fyta`: still air, solved air at 1 mm.
* `SEMI_PQFP_wind_tunnel.fyta`: the wind tunnel at 2 m/s (scenarios for 1 and 4
  m/s), solved air at 0.75 mm (the Checklist asks for 0.5 mm at 4 m/s).

The part's junction-to-board resistance (13.2 K/W) is set from the still-air
measurement; its junction-to-case (0.38 K/W) from its published cross-section.
The tracks are rebuilt from the thesis's sketch. FYTA's results and the reasons
for the differences: docs/validation-report.md. Try: a copper pour under the
part, a heatsink, the board flat.
"""

POPULATED_README = """# Validation: fifteen PQFP-160s on a populated board

Fifteen 3 W, 28 mm 160-lead PQFPs in three rows of five on a 233 x 178 x 1.6 mm
FR-4 board (35 um tracks both sides, no planes), standing vertical in still air.
Measured by Lohan and Davies, published in V. Eveloy's PhD thesis (Dublin City
University, 2003, Tables 3.3 and 3.4).

All fifteen powered (13.2 C ambient), measured junctions (C):

| Row | | | | | |
|---|---|---|---|---|---|
| Top (E D C B A) | 85.3 | 87.3 | 87.9 | 87.4 | 94.9 |
| Middle (J I H G F) | 92.4 | 92.9 | 95.1 | 96.1 | 93.0 |
| Bottom (O N M L K) | 76.7 | 77.1 | 76.7 | 78.3 | 85.9 |

* `Populated_15PQFP.fyta`: all powered, solved air at 1 mm; a scenario with H
  alone (measured 79.4 C at 15.8 C ambient).

Each package design's junction-to-board resistance comes from its single-part
measurement; the 1.48 K/W delaminated die attach these parts had is included.
Compare the air models: the correlations cannot see that the bottom row gets the
fresh air (switch Conditions > Air model). docs/validation-report.md.
"""

VENTED_README = """# Validation: one board of a naturally vented eight-board module

Eight vertical boards 6.35 mm apart in a chassis open at the top and bottom,
each with forty carbon resistors; front and back covers insulated. Measured by
Thornton (1987), published by C. Beckermann, T. F. Smith and B. Pospichal, J.
Electronic Packaging 116, 126 - 133, 1994 (Table 3).

| Per resistor | Measured mean board rise |
|---|---|
| 0.33 W | 67.2 K |
| 0.18 W | 43.8 K |
| 0.09 W | 27.4 K |
| 0.03 W | 13.1 K |

FYTA solves one board from the middle of the stack: the air region's face over
the parts is *Next board (a stack)* (an identical board 6.35 mm away), the front
and rear covers *Insulated wall*, the chassis's top and bottom open. Scenarios for
the three lower powers. The measured rise is each board's mean over nine
thermocouples up its middle, averaged over all eight boards (the outer two run
cooler). docs/validation-report.md.
"""

JEDEC_README = """# Validation: the JEDEC high-k test board

An HTSSOP-16 PowerPAD on the JESD51-7 high-effective-conductivity test board
(114.3 x 76.2 x 1.6 mm, two buried 1 oz planes, 2 oz traces fanned out 25 mm,
vias under the exposed pad), horizontal in still air (JESD51-2) at 25 C.

Data sheet theta_JA: {theta} C/W, so the {power} W entered gives a {rise} K rise.
FYTA's theta_JA is the junction's rise over the power. The board is built from
the standards as vendor application notes describe them (tests/jedec_board.py);
data-sheet theta_JA values are themselves mostly vendors' simulations of this
board. docs/validation.md (JEDEC theta_JA) and docs/validation-report.md.
"""


def main() -> None:
    for make in (semi, populated, vented, jedec):
        make()
        print("wrote", make.__name__)


if __name__ == "__main__":
    main()
