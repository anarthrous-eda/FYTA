"""Write the sandbox board example FYTA opens:
``uv run python tools/make_sandbox_example.py``.

``ExampleDesigns/Sandbox_Board/Sandbox_Board.fyta``: a 100 x 80 mm board with
rounded corners, four M3 mounting holes and the 4-layer stackup
(fyta/data/stackups.json), three parts placed by hand with library packages and
powers, each on copper 1 mm beyond its body, still air, and two scenarios (the
top layer poured, thermal vias under the regulator).
``fyta/examples.py`` lists it.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from fyta.importers import sandbox as sb  # noqa: E402
from fyta.project_file import ProjectFile  # noqa: E402
from fyta.settings import ThermalSettings  # noqa: E402
from fyta.thermal import materials as mt  # noqa: E402

OUT = REPO / "ExampleDesigns" / "Sandbox_Board"

#: (designator, package, power W, x, y, value)
PARTS = (
    ("U1", "VQFN-48 7x7", 0.8, 35.0, 42.0, "Processor"),
    ("U2", "VQFN-20 5x5", 1.2, 72.0, 58.0, "Buck regulator"),
    ("Q1", "TO-252 (DPAK)", 1.0, 72.0, 24.0, "Load switch"),
)

README = """# Sandbox board

A board made in FYTA before there is a layout (File > New Sandbox Board...): 100 x 80
mm with 3 mm corners and four M3 mounting holes, the standard 4-layer stackup (1.6 mm
FR-4: signal, ground plane, power plane, signal), horizontal in still 25 C air.

| Part | Package | Power |
|---|---|---|
{rows}

The parts were drawn with editor mode's Place Part, each the size of its package and
standing on copper 1 mm beyond it (its pads and the copper round them). The top and
bottom layers are otherwise bare (no copper modelled), so the heat reaches the ground
plane through 0.2 mm of laminate under that copper. Two scenarios show what the
layout could change:

* *Top layer poured*: the top layer solid copper.
* *Vias under U2*: a 4 x 4 array of 0.3 mm thermal vias under the regulator.

File > Edit Sandbox Board... changes the board, stackup and copper (try the top layer
Partial at 30 %, a routed layer, or the 8-layer); editor mode's Place Copper (C) draws
a pour.
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "Sandbox_Board.fyta"
    if path.exists():
        path.unlink()
    board = sb.board_from_preset("4-layer", 100.0, 80.0)
    board.outline = sb.OUTLINE_ROUNDED
    board.corner_mm = 3.0
    board.holes = [sb.SandboxHole(x, y, 3.2) for x in (4.0, 96.0) for y in (4.0, 76.0)]
    sb.save_sandbox_design(path, board, keep_setup=False)
    pf = ProjectFile.load(path)
    pkgs = mt.packages()
    pf.placed_parts = []
    pf.parts = {}
    for des, pkg, power, x, y, value in PARTS:
        w, h = pkgs[pkg].body_mm
        pf.placed_parts.append({"designator": des, "x_mm": x, "y_mm": y, "w_mm": w, "h_mm": h,
                                "value": value, "origin": "editor"})
        pf.parts[des] = {"power_w": power, "package": pkg}
    pf.thermal_settings = ThermalSettings(ambient_c=25.0, orientation="horizontal",
                                          h_mode="natural", radiation=True).to_dict()
    pf.what_ifs = [
        {"id": "toppour", "name": "Top layer poured", "conditions": {}, "power_scale": 1.0,
         "parts": {}, "ply_materials": {}, "stackup": {}, "filled_layers": ["Top"],
         "via_arrays": []},
        {"id": "u2vias", "name": "Vias under U2", "conditions": {}, "power_scale": 1.0,
         "parts": {}, "ply_materials": {}, "stackup": {}, "filled_layers": [],
         "via_arrays": [{"designator": "U2", "rows": 4, "cols": 4, "pitch_mm": 1.0,
                         "drill_mm": 0.3}]},
    ]
    pf.save(path)
    rows = "\n".join(f"| {d} {v} | {p} | {w:g} W |" for d, p, w, _x, _y, v in PARTS)
    (OUT / "README.md").write_text(README.format(rows=rows), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
