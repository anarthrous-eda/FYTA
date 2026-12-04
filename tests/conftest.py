# Copied from FYSA (github.com/anarthrous-eda/FYSA) tests/conftest.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
from __future__ import annotations

import os

# As fyta/__init__.py: one OpenBLAS thread (set before anything imports numpy).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from fyta.board import Board, load_board  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SANDBOX = REPO / "ExampleDesigns" / "Sandbox" / "Sandbox.PrjPcb"
KICAD_SANDBOX = REPO / "ExampleDesigns" / "KiCad_Sandbox" / "KiCad_Sandbox.kicad_pcb"


@pytest.fixture(scope="session")
def sandbox() -> Board:
    return load_board(SANDBOX, use_cache=False)


@pytest.fixture(scope="session")
def kicad_sandbox() -> Board:
    return load_board(KICAD_SANDBOX, use_cache=False)
