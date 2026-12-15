# The Report / ReportSettings / Finding pattern and the verdict follow FYSA's
# fysa/report/model.py (github.com/anarthrous-eda/FYSA, commit 4999f4b); the
# content is FYTA's. AGPL-3.0-or-later; see NOTICE.
"""The numbers a FYTA design report shows, independent of its format."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
UNCHECKED = "UNCHECKED"
INFO = "INFO"

_STATUS = {"pass": PASS, "warn": WARN, "fail": FAIL, "unchecked": UNCHECKED}


def severity_of(status: str) -> str:
    """The report severity of an :mod:`fyta.analysis` status."""
    return _STATUS.get(status, UNCHECKED)


@dataclass
class ReportSettings:
    """What the user chose for a design's reports; kept in its project file."""
    author: str = ""
    revision: str = ""
    #: Draw a temperature map of every copper layer (one figure each).
    figures: bool = True
    #: ``"html"``, ``"pdf"`` or ``"both"`` (fyta.report.files.FORMATS).
    fmt: str = "html"
    #: Also write the numbers beside the report, as ``<name>.json``.
    json: bool = False
    #: The folder reports are saved in, as fyta.report.files.folder_setting
    #: keeps it; empty is ``Reports`` beside the design.
    folder: str = ""
    #: The viewer's choices: include the scenarios, open the report when done.
    scenarios: bool = True
    open_after: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> ReportSettings:
        d = d or {}
        fmt = str(d.get("fmt", "html")).lower()
        return cls(author=str(d.get("author", "")), revision=str(d.get("revision", "")),
                   figures=bool(d.get("figures", True)),
                   fmt=fmt if fmt in ("html", "pdf", "both") else "html",
                   json=bool(d.get("json", False)), folder=str(d.get("folder") or ""),
                   scenarios=bool(d.get("scenarios", True)),
                   open_after=bool(d.get("open_after", True)))


@dataclass
class Finding:
    severity: str
    title: str
    detail: str


@dataclass
class PlyRow:
    name: str
    kind: str
    thickness_mm: float
    material: str
    k_xy: float
    k_z: float
    assumed: bool
    source: str


@dataclass
class Figure:
    caption: str
    png: bytes = field(repr=False)


@dataclass
class Report:
    project_name: str
    #: The design's file name. Not its path: a report is passed round, and
    #: the folder it had on one machine means nothing on another.
    design_file: str
    tool: str
    variant: str
    generated: str
    fyta_version: str
    settings: ReportSettings
    board_size_mm: tuple[float, float]
    board_area_cm2: float
    board_thickness_mm: float
    layer_count: int
    part_count: int
    hot_count: int
    total_power_w: float
    ambient_c: float
    t_max_c: float
    counts: dict[str, int]
    parts: list[dict]                  # fyta.analysis.PartRow.to_dict()
    inputs: list[dict]                 # each hot part's inputs and their sources
    layers: list[dict]                 # fyta.analysis.LayerRow.to_dict()
    routes: list[tuple[str, float, float]]
    convection: list[str]
    solver: dict[str, Any]
    conditions: list[tuple[str, str]]
    stackup: list[PlyRow]
    gaps: list[dict]
    findings: list[Finding]
    assumptions: list[str]
    accuracy: list[str]
    figures: list[Figure] = field(default_factory=list)
    #: fyta.scenarios.ScenarioResult.to_dict() of each scenario included.
    scenarios: list[dict] = field(default_factory=list)
    #: fyta.analysis.SinkRow.to_dict() of each heatsink.
    heatsinks: list[dict] = field(default_factory=list)
    #: ``(distance, temperature)`` it is shown in (fyta.display_units): the
    #: units in use when it was built. Its numbers stay SI.
    units: tuple[str, str] = ("metric", "C")
    #: SHA-256 of the design's files and of the setup (fyta.report.files):
    #: what this report is of, wherever the design is kept.
    design_hash: str = ""
    setup_hash: str = ""
    #: Each design file: ``{"name", "sha256", "modified", "size"}``.
    design_files: list[dict] = field(default_factory=list)

    def fingerprint(self) -> str:
        """``design 3fa9c2d1e07b · setup 91ab04c7d2e5``, as the header shows it."""
        from fyta.report.files import SHORT
        if not self.design_hash:
            return ""
        return (f"design {self.design_hash[:SHORT]} · setup {self.setup_hash[:SHORT]}")

    def count(self, severity: str) -> int:
        return sum(1 for f in self.findings if f.severity == severity)

    def verdict(self) -> tuple[str, str, str]:
        """``(severity, headline, why)`` for the summary banner, in the
        report's units."""
        from fyta import display_units as du
        with du.using(*self.units):
            severity, headline, why = self._verdict()
            if self.solver.get("air_board_cells") == 0:
                if severity == PASS:
                    severity = WARN
                headline = "Air grid missed the board - " + headline
                why = "Refine the air grid and rerun before using these results. " + why
            if self.solver.get("air_stopped") == "limit":
                if severity == PASS:
                    severity = WARN
                headline = "Air iteration limit reached - " + headline
                why = "The board temperatures had not settled. " + why
            if self.solver.get("air_quality") == "draft":
                if severity == PASS:
                    severity = WARN
                headline = "Draft air (reduced accuracy) - " + headline
                why = "Check these results with Standard or Fine. " + why
            return severity, headline, why

    def _verdict(self) -> tuple[str, str, str]:
        from fyta import display_units as du
        hot = (f"Hottest point {du.fmt(self.t_max_c, du.TEMP)} at "
               f"{du.fmt_g(self.ambient_c, du.TEMP)} ambient.")
        c = self.counts
        if c.get("fail"):
            return (FAIL, f"{c['fail']} part(s) over their junction limit", hot)
        if c.get("warn"):
            return (WARN, f"{c['warn']} part(s) over 85 % of their thermal budget",
                    "Within limits, with little margin.")
        if c.get("unchecked"):
            return (WARN, f"{c['unchecked']} hot part(s) without a junction model",
                    "Their junction temperature is not known: the board under them is "
                    "reported instead.")
        if c.get("pass"):
            return (PASS, "Every modelled part within its limit", hot)
        return (UNCHECKED, "Nothing to judge", "No part has a power.")


def report_to_json(report: Report) -> str:
    from fyta import cli_json
    d = asdict(report)
    d.pop("figures", None)
    d["figures"] = [f.caption for f in report.figures]
    sev, head, why = report.verdict()
    d["verdict"] = {"severity": sev, "headline": head, "why": why}
    return cli_json.dumps(d)
