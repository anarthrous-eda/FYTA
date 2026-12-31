# Copied from FYSA (github.com/anarthrous-eda/FYSA) packaging/ci_part.py at commit
# 0468bec, with FYTA's own times. AGPL-3.0-or-later; see NOTICE.
"""The test files that one of several parallel CI jobs runs.

    uv run python packaging/ci_part.py 1 3               # the first of three parts
    uv run python packaging/ci_part.py times times.xml   # how long each file took

Run by .github/workflows/ci.yml. Every ``test_*.py`` under tests/ goes to
exactly one part, so a new test file is picked up without being listed
anywhere. The longest files are dealt out first, each to the part with the
least work so far, and printed first: ci.yml has pytest start them in that order
(``--no-loadscope-reorder``), so that no long one is left running at the end.
"""
from __future__ import annotations

import sys
from pathlib import Path
from xml.etree import ElementTree

REPO = Path(__file__).resolve().parent.parent

# Seconds per file, only to keep the parts about equally long: a wrong or missing
# number never leaves a test out. Measured 2026-12-31 on Linux with four cores,
# files over 5 s. To bring them up to date, copy the times that each part of a CI
# run prints after its tests.
SECONDS = {
    "tests/test_cfd_air_physics.py": 124,
    "tests/test_air_quality.py": 90,
    "tests/test_gui_sandbox.py": 73,
    "tests/test_cfd_coupling.py": 69,
    "tests/test_gui.py": 68,
    "tests/test_cfd_fv2d.py": 58,
    "tests/test_air_preview.py": 51,
    "tests/test_validation_examples.py": 50,
    "tests/test_chassis.py": 38,
    "tests/test_bench.py": 32,
    "tests/test_jedec.py": 32,
    "tests/test_heatsinks.py": 27,
    "tests/test_scenario_setup.py": 26,
    "tests/test_cfd_nest.py": 23,
    "tests/test_fem_closed_form.py": 23,
    "tests/test_cfd_gpu_fallback.py": 22,
    "tests/test_solver_ahead.py": 21,
    "tests/test_psi.py": 20,
    "tests/test_dense_boards.py": 20,
    "tests/test_balance_guess.py": 16,
    "tests/test_gui_versions.py": 16,
    "tests/test_qfn_example.py": 16,
    "tests/test_gui_chassis.py": 14,
    "tests/test_gui_realistic.py": 12,
    "tests/test_cooling_extras.py": 12,
    "tests/test_bodies.py": 10,
    "tests/test_scenarios.py": 9,
    "tests/test_update_ui.py": 9,
    "tests/test_fem_exchange.py": 9,
    "tests/test_sandbox_board.py": 8,
    "tests/test_scenario_stop.py": 8,
    "tests/test_scenario_start.py": 8,
    "tests/test_pad_tie.py": 8,
    "tests/test_heatsink_generator.py": 7,
    "tests/test_chassis_fixtures.py": 7,
    "tests/test_air_model_visibility.py": 7,
    "tests/test_mesh_quality.py": 7,
    "tests/test_cfd_turbulence.py": 7,
    "tests/test_3d_mouse_nav.py": 6,
    "tests/test_board_start.py": 6,
    "tests/test_mesh_restore.py": 6,
    "tests/test_cli.py": 6,
    "tests/test_fypa_heat.py": 6,
    "tests/test_release_history.py": 5,
    "tests/test_gui_coins.py": 5,
    "tests/test_sun.py": 5,
}
DEFAULT_SECONDS = 1
# The lint, type check and multithreaded solver tests that part 1 also runs: about
# 28 s, in which its four processes could have run four times as much of the tests.
PART_1_SECONDS = 112


def test_files() -> list[str]:
    """Every test file, relative to the repository."""
    return sorted(p.relative_to(REPO).as_posix() for p in (REPO / "tests").rglob("test_*.py"))


def split(files: list[str], parts: int) -> list[list[str]]:
    """*files* dealt out to *parts* lists of about the same running time."""
    out: list[list[str]] = [[] for _ in range(parts)]
    load = [0.0] * parts
    load[0] = PART_1_SECONDS
    for f in sorted(files, key=lambda f: (-SECONDS.get(f, DEFAULT_SECONDS), f)):
        i = load.index(min(load))
        out[i].append(f)
        load[i] += SECONDS.get(f, DEFAULT_SECONDS)
    return out


def file_times(junit_xml: str) -> dict[str, float]:
    """Seconds per test file in a pytest --junitxml report, longest first."""
    total: dict[str, float] = {}
    for case in ElementTree.parse(junit_xml).iter("testcase"):
        # "tests.test_x", or "tests.test_x.TestClass" for a test in a class.
        module = ".".join(case.get("classname", "").split(".")[:2])
        name = module.replace(".", "/") + ".py"
        total[name] = total.get(name, 0.0) + float(case.get("time", 0))
    return dict(sorted(total.items(), key=lambda t: -t[1]))


def main(part: int, parts: int) -> int:
    if not 1 <= part <= parts:
        raise SystemExit(f"There is no part {part} of {parts}.")
    print("\n".join(split(test_files(), parts)[part - 1]))
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "times":
        for file, seconds in file_times(sys.argv[2]).items():
            if seconds >= 5:
                print(f'    "{file}": {seconds:.0f},')
        sys.exit(0)
    sys.exit(main(int(sys.argv[1]), int(sys.argv[2])))
