# The document conventions (header, verdict, NaN-free numbers) follow FYSA's
# fysa/cli_json.py (github.com/anarthrous-eda/FYSA, commit 4999f4b).
# AGPL-3.0-or-later; see NOTICE.
"""Machine-readable results for the command line (``--json``).

Every document carries ``command``, ``design``, ``fyta_version``, a
``verdict`` (``PASS`` / ``WARN`` / ``FAIL`` / ``UNCHECKED``), the
``assumptions`` the numbers rest on, and the rows. Temperatures are in deg C,
powers in W, lengths in mm, as their keys say.
"""
from __future__ import annotations

import json
import math
from typing import Any

PASS, WARN, FAIL, UNCHECKED = "PASS", "WARN", "FAIL", "UNCHECKED"


def _num(v: Any) -> Any:
    """JSON has no NaN or infinity: those become null."""
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set, frozenset)):
        return [_clean(v) for v in o]
    if hasattr(o, "item") and callable(o.item) and getattr(o, "shape", None) == ():
        return _num(o.item())
    return _num(o)


def dumps(doc: dict) -> str:
    return json.dumps(_clean(doc), indent=2, ensure_ascii=False)


def header(command: str, board) -> dict:
    from fyta import __version__
    return {"command": command, "design": str(board.path), "fyta_version": __version__,
            "variant": board.variant.label if board.variant is not None else None}


def verdict_of(counts: dict[str, int]) -> str:
    if counts.get("fail"):
        return FAIL
    if counts.get("warn") or counts.get("unchecked"):
        return WARN
    if counts.get("pass"):
        return PASS
    return UNCHECKED


def run_doc(board, analysis, gaps=None) -> dict:
    out = header("run", board)
    out.update(analysis.to_dict())
    out["verdict"] = verdict_of(analysis.counts)
    if out["verdict"] == PASS and out.get("air_warnings"):
        out["verdict"] = WARN
    if gaps is not None:
        from fyta.checklist import gaps_to_dict
        out["checklist"] = gaps_to_dict(gaps)
    return out
