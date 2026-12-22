"""Reproduce the solve-time study, one fresh process at a time.

    python -m studies.solve_times.matrix --out runs/standard
    python -m studies.solve_times.matrix --out runs/draft --quality draft --mode gpu cpu
    python -m studies.solve_times.matrix --out runs/trees --profile --case vented --mode gpu
    python -m studies.solve_times.matrix --out runs/device --device-timings --case vented

Use a separate output directory for each version, variant and repetition.
Sampled runs need pyinstrument on PYTHONPATH. Unprofiled timings do not.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from studies.solve_times.trial import VARIANTS
from tools.compare_solve import load_run

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "ExampleDesigns"
INTERNAL = ROOT / "InternalTestDesigns"
CASES = {
    "qfn_altium": EXAMPLES / "QFN_10W/QFN_10W.PrjPcb",
    "qfn_kicad": EXAMPLES / "KiCad_QFN_10W/KiCad_QFN_10W.kicad_pro",
    "sandbox": EXAMPLES / "Sandbox_Board/Sandbox_Board.fyta",
    "jedec": EXAMPLES / "Validation_JEDEC_PowerPAD/JEDEC_PowerPAD.kicad_pro",
    "populated15": EXAMPLES / "Validation_Populated_15PQFP/Populated_15PQFP.kicad_pro",
    "semi": EXAMPLES / "Validation_SEMI_PQFP/SEMI_PQFP.kicad_pro",
    "semi_wind": EXAMPLES / "Validation_SEMI_PQFP/SEMI_PQFP.kicad_pro",
    "vented": EXAMPLES / "Validation_Vented_Module/Vented_Module.kicad_pro",
    "internal_altium": INTERNAL / "Altium/InternalTestDesign.PrjPcb",
    "internal_kicad": INTERNAL / "KiCad/KiCad_InternalTestDesign.kicad_pro",
}
POWERS = {"internal_kicad": ["U1=0.5", "U2=0.5"],
          "internal_altium": [f"J{i}=1" for i in range(1, 7)]}
#: Cases where a small change to the method moved the answer most in the
#: first round: a design above, with other conditions. Not part of a plain
#: run of the matrix. Name them with --case.
SENSITIVITY = {
    "vented_35": ("vented", ["--power-scale", "0.35"]),
    "vented_52c": ("vented", ["--set", "ambient_c=52"]),
    "vented_flat_half": ("vented", ["--set", "orientation=horizontal", "--power-scale", "0.5"]),
    "semi_wind_1": ("semi_wind", ["--set", "air_speed_m_s=1"]),
    "semi_wind_4": ("semi_wind", ["--set", "air_speed_m_s=4"]),
}
#: A change made in the application after a first solve, which the second
#: solve starts from: the option for the change, the same conditions from
#: rest (a reference has no first solve), and the amount.
EDITS = {"power": ("--then-power-scale", "--power-scale", "1.2"),
         "ambient": ("--then-ambient-rise", "--ambient-rise", "10")}


def command(name: str, mode: str, out: Path, *, quality: str, profile: bool, trial: str | None,
            edit: str | None = None):
    """Build a single command without changing a saved project."""
    if mode in ("correlations", "board-gpu"):
        air, device = "correlations", "gpu" if mode == "board-gpu" else "cpu"
    else:
        air, device = "solved", mode
    label = f"{name}_{air}_{device}" if edit is None else f"{name}-{edit}_{air}_{device}"
    name, conditions = SENSITIVITY.get(name, (name, []))
    if edit is not None:
        warm, cold, amount = EDITS[edit]
        conditions = [*conditions, cold if trial in ("reference", "long-reference") else warm,
                      amount]
    tool = (["-m", "studies.solve_times.trial", trial] if trial else
            [str(ROOT / "tools/profile_solve.py")])
    args = [sys.executable, *tool, str(CASES[name]), "--label", label, "--out", str(out),
            "--air", air, "--device", device, *conditions]
    if air == "solved" and not trial:
        args.extend(["--set", f"air_quality={quality}"])
    if not profile:
        args.append("--no-profile")
    if name == "semi_wind":
        args.extend(["--project", str(CASES[name].with_name("SEMI_PQFP_wind_tunnel.fyta"))])
    for power in POWERS.get(name, ()):
        args.extend(["--power", power])
    return label, args


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case", choices=(*CASES, *SENSITIVITY), nargs="+", default=tuple(CASES))
    p.add_argument("--mode", choices=("gpu", "cpu", "correlations", "board-gpu"), nargs="+",
                   help="GPU and CPU select solved air. Correlations use CPU, board-gpu requests "
                        "GPU correlations and rejects a processor fallback.")
    p.add_argument("--edit", choices=tuple(EDITS),
                   help="Time a second solve after this change, started from the first. "
                        "With --trial reference: the changed conditions solved from rest.")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--air-fields", action="store_true",
                   help="Save fluid temperature and velocity samples outside the timed run")
    p.add_argument("--device-timings", action="store_true",
                   help="Time the equations on the GPU. Use separate runs for wall times.")
    p.add_argument("--app-start", action="store_true",
                   help="Import FYTA before NumPy as the desktop launcher does")
    p.add_argument("--warm-start", action="store_true",
                   help="Finish the air warm-up before timing, as the application does while "
                        "a solved-air project is open")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--quality", choices=("draft", "standard", "fine"), default="standard")
    group.add_argument("--trial", choices=VARIANTS, help="Change a single setting for this study")
    args = p.parse_args()
    only_air = args.trial or args.edit or args.quality != "standard"
    if args.device_timings and (args.trial or args.profile or args.mode not in (None, ["gpu"])):
        p.error("--device-timings needs an unprofiled GPU run without --trial")
    modes = args.mode or (("gpu",) if args.device_timings else
                          ("gpu", "cpu") if only_air else ("gpu", "cpu", "correlations"))
    if only_air and {"correlations", "board-gpu"}.intersection(modes):
        p.error("Only solved air has a quality level or experimental settings")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    commands = [command(name, mode, out, quality=args.quality, profile=args.profile,
                        trial=args.trial, edit=args.edit) for mode in modes for name in args.case]
    if len({label for label, _ in commands}) != len(commands):
        p.error("Choose each case and mode only once")
    for label, _ in commands:
        extensions = ("json", "npz", "html", "pyisession", "device.csv")
        if any((out / f"{label}.{ext}").exists() for ext in extensions):
            p.error(f"Results already exist for {label}. Choose a fresh --out directory.")
    for label, cmd in commands:
        if args.device_timings:
            cmd[1:2] = ["-m", "studies.solve_times.device"]
        if args.app_start:
            cmd.append("--app-start")
        if args.warm_start:
            cmd.append("--warm-start")
        if args.air_fields:
            cmd.append("--air-fields")
        subprocess.run(cmd, cwd=ROOT, check=True)
        run = load_run(out / f"{label}.json")
        if run["air"] == "solved":
            actual = run["model"].get("air_quality") or "standard"
            expected = (f"trial-{args.trial}"
                        if args.trial not in (None, "double", "no-nesting", "nudge")
                        else args.quality)
            if actual != expected:
                raise RuntimeError(f"{label} used {actual} instead of {expected}")


if __name__ == "__main__":
    main()
