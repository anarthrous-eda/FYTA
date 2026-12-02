# Copied from TYSA (github.com/anarthrous-eda/TYSA) tysa/accuracy.py at commit
# 4999f4b, with names changed for HETA. AGPL-3.0-or-later; see NOTICE.
"""How far a result typically is from its reference.

Every impedance HETA shows comes from the 2D field solver; what differs is
how well that kind of cross-section has been validated. The figures are the
spread seen in ``docs/validation.md`` (rounded up), not a guarantee:

* stripline, thin or thick: within 0.3 % of Cohn's exact results and of
  Wheeler's thick-strip formula;
* microstrip with a thin strip: within 0.3 % of Hammerstad and Jensen;
* microstrip with a thick strip over a dielectric (every outer-layer board
  trace): within 0.9 % of Wheeler's formula, itself quoted to about 2 %.

They cover the solve only. What the model leaves out is not in the number:
reference planes are taken as solid, traces as rectangles, and the stackup's
Dk as exact. A Dk the design did not store widens it (:data:`ASSUMED_DK_PCT`).
"""
from __future__ import annotations

from dataclasses import dataclass

FIELD_SOLVER = "field solver"
ESTIMATE = "estimate"

STRIPLINE_PCT = 0.5
MICROSTRIP_THIN_PCT = 0.5
MICROSTRIP_THICK_PCT = 1.0
#: A strip thicker than this share of its height counts as thick.
THICK_RATIO = 0.02
#: Extra spread when a dielectric's Dk is a default: Z0 goes as 1/sqrt(Dk),
#: and FR-4 grades span about 3.8 to 4.8 around the 4.5 default.
ASSUMED_DK_PCT = 5.0
#: A via's impedance is a reduced model, not a field solve.
VIA_PCT = 25.0


@dataclass(frozen=True)
class Accuracy:
    level: str
    pct: float
    note: str = ""

    def text(self) -> str:
        return f"{self.level} ±{self.pct:g} %"


def impedance_accuracy(kind: str, thickness_mm: float, height_mm: float,
                       dk_assumed: bool = False) -> Accuracy:
    """Typical deviation of a trace impedance of this *kind* ("microstrip" /
    "stripline")."""
    if kind == "stripline":
        pct, note = STRIPLINE_PCT, "stripline"
    elif height_mm > 0 and thickness_mm / height_mm > THICK_RATIO:
        pct, note = MICROSTRIP_THICK_PCT, "thick-strip microstrip"
    else:
        pct, note = MICROSTRIP_THIN_PCT, "microstrip"
    if dk_assumed:
        return Accuracy(ESTIMATE, pct + ASSUMED_DK_PCT, note + ", Dk assumed")
    return Accuracy(FIELD_SOLVER, pct, note)
