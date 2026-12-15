"""Compare public FYTA validation projects with the readings in docs/validation-report.md."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from studies.eveloy_populated.case import MEASURED_ALL
from studies.eveloy_semi.case import MEASURED
from studies.vented_chassis import case as module
from tools.compare_solve import load_run


def thermocouples(xy, top):
    # KiCad places the validation design away from the origin and reverses
    # the drawing's y axis. The study's y is measured up from the lower edge.
    if (not len(xy) or xy.shape != (len(xy), 2) or top.shape != (len(xy),)
            or not np.isfinite(xy).all() or not np.isfinite(top).all()):
        raise ValueError("Invalid vented board field")
    corner = xy.min(axis=0)
    size = xy.max(axis=0) - corner
    if not np.allclose(size, [module.DEPTH_MM, module.HEIGHT_MM], rtol=0, atol=1.e-6):
        raise ValueError("Not the public vented module")
    x, y = (xy - corner).T
    return [float(top[np.argmin(np.hypot(x - module.COLS_X[2], y - at))])
            for at in module.thermocouple_y()]


def readings(path: Path, case: str):
    doc = load_run(path)
    result = doc["results"]
    model = doc["model"]
    ambient = result["ambient_c"]
    parts = result["parts"]
    count, power, room = {"vented": (40, .33, module.AMBIENT_C), "populated15": (15, 3., 13.2),
                          "jedec": (1, .988, 25.), "semi": (1, 3., 17.),
                          "semi_wind": (1, 3., 17.)}[case]
    if (not math.isclose(ambient, room) or len(parts) != count
            or any(not math.isclose(part["power_w"], power) for part in parts.values())):
        raise ValueError(f"Different load or ambient in {path}")
    forced = case == "semi_wind"
    if "physics" in doc:
        p = doc["physics"]
        if (p["h_mode"] != ("forced" if forced else "natural") or not p["radiation"] or
                (forced and (p["air_input"] != "speed" or p["air_speed_m_s"] != 2 or
                             p["flow_angle_deg"] != 0)) or
                p["orientation"] != ("horizontal" if case == "jedec" else "vertical")):
            raise ValueError(f"Different flow conditions in {path}")
    if case == "vented":
        with np.load(path.with_suffix(".npz")) as a:
            tc = thermocouples(a["xy"], a["t_nodes"][0])
        values = [(float(np.mean(tc)) - ambient, module.MEASURED[power])]
    elif case == "populated15":
        values = [(parts[k]["t_junction_c"], val) for k, val in MEASURED_ALL.items()]
    else:
        junction = parts["U1"]["t_junction_c"]
        values = ([((junction - ambient) / power, 40.5)] if case == "jedec"
                  else [(junction, MEASURED[2. if forced else 0.])])
    if not np.isfinite(values).all():
        raise ValueError(f"Invalid result in {path}")
    note = ("provisional" if not model["converged"] or model.get("air_stopped") == "limit"
            or model.get("air_board_cells") == 0 else "")
    actual, target = np.asarray(values).T
    return actual, target, note


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    print("| Run | JEDEC K/W | SEMI °C | Wind °C | Populated mean / worst absolute K | Vented rise K |")
    print("|---|---:|---:|---:|---:|---:|")
    for folder in args.runs:
        for tag in ("correlations_cpu", "solved_gpu", "solved_cpu"):
            cells = []
            for case in ("jedec", "semi", "semi_wind", "populated15", "vented"):
                path = folder / f"{case}_{tag}.json"
                if not path.is_file():
                    cells.append("–")
                    continue
                actual, target, flag = readings(path, case)
                err = np.abs(actual - target)
                value = (f"{actual[0]:.2f} ({actual[0] - target[0]:+.2f})" if len(err) == 1 else
                         f"{err.mean():.2f} / {err.max():.2f}")
                cells.append((value + " " + flag).strip())
            if set(cells) != {"–"}:
                print("|", folder.name, tag, "|", " | ".join(cells), "|")
    print("\nBrackets show FYTA minus the reference. Use the original validation designs and loads.")


if __name__ == "__main__":
    main()
