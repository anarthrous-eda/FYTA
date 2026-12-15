"""Import only the design parser this process needs."""
from __future__ import annotations

import subprocess
import sys

from fyta.importers.altium import extract
from tests.conftest import INTERNAL_TEST_DESIGN, KICAD_INTERNAL_TEST_DESIGN, REPO


def test_kicad_cli_does_not_load_altium(tmp_path):
    # A fresh interpreter avoids import state left by the Altium fixtures.
    code = """
import sys
from pathlib import Path

sys.modules.update(cupy=None, pynavlib=None)
import fyta.analysis
import fyta.board
from fyta.cli import main

fyta.board.CACHE_ROOT = Path(sys.argv[1])
assert main(["summary", sys.argv[2], "--clean"]) == 0
assert "altium_monkey" not in sys.modules
"""
    p = subprocess.run([sys.executable, "-c", code, str(tmp_path),
                        str(KICAD_INTERNAL_TEST_DESIGN)], cwd=REPO,
                       capture_output=True, encoding="utf-8")
    assert p.returncode == 0, p.stderr
    assert "Copper layers: 2" in p.stdout


def test_altium_selector_and_schematic(tmp_path):
    design = INTERNAL_TEST_DESIGN
    target = design.with_suffix(".PcbDoc")
    assert extract._target_pcbdoc_path_from_project(design, target.stem) == target.resolve()
    first = extract.extract_project(design, pcbdoc_selector=target.stem, cache_dir=tmp_path)
    assert first.pads and first.sch_components
    again = extract.extract_project(design, pcbdoc_selector=target.name, cache_dir=tmp_path)
    assert again.pads == first.pads
    assert again.sch_components == first.sch_components
