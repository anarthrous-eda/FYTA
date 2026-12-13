"""A report as a record to keep and share: its name and folder, never over
an older one, the design and setup fingerprints in place of a local path,
both formats at once, and the command line's defaults."""
from __future__ import annotations

import datetime as dt
import json
import shutil

import pytest

from fyta.report import ReportSettings
from fyta.report import files as rf
from tests.conftest import KICAD_INTERNAL_TEST_DESIGN

DAY = dt.date(2026, 12, 6)


def _copy_design(folder):
    for f in KICAD_INTERNAL_TEST_DESIGN.parent.iterdir():
        if f.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(f, folder / f.name)
    return folder / KICAD_INTERNAL_TEST_DESIGN.name


def _setup(design):
    from fyta.project_file import load_beside, save_beside
    pf = load_beside(design)
    pf.parts["U1"] = {"power_w": 0.5, "package": "SOT-223"}
    pf.thermal_settings = {"mesh_max_area_mm2": 4.0}
    save_beside(pf, design)
    return pf


# --- names and places -----------------------------------------------------------

def test_file_name():
    assert rf.report_file_name("Sandbox", "B", "pdf", DAY) == "Sandbox_FYTA_RevB_2026-12-06.pdf"
    assert rf.report_file_name("Sandbox", "", "html", DAY) == "Sandbox_FYTA_2026-12-06.html"
    # "Rev" is not doubled, and nothing a file name can't hold gets through.
    assert rf.report_file_name("My Board", "rev 2/a", "html", DAY) == \
        "My-Board_FYTA_rev-2-a_2026-12-06.html"


def test_folder_default_chosen_and_remembered(tmp_path):
    design = tmp_path / "proj" / "board.kicad_pcb"
    design.parent.mkdir()
    assert rf.report_dir(design) == design.parent / "Reports"
    # The default is kept as nothing, a folder under the design as relative
    # (the project file moves with the design), any other as it is.
    assert rf.folder_setting(design, design.parent / "Reports") == ""
    assert rf.folder_setting(design, design.parent / "docs" / "thermal") == "docs/thermal"
    assert rf.report_dir(design, "docs/thermal") == design.parent / "docs" / "thermal"
    other = tmp_path / "shared"
    kept = rf.folder_setting(design, other)
    assert rf.report_dir(design, kept) == other.resolve()


def test_new_report_never_takes_an_older_ones_name(tmp_path):
    design = tmp_path / "board.kicad_pcb"
    first = rf.default_report_path(design, "A", "both", date=DAY)
    assert first == tmp_path / "Reports" / "board_FYTA_RevA_2026-12-06.html"
    first.parent.mkdir()
    first.with_suffix(".pdf").write_bytes(b"")      # only the PDF is there
    second = rf.default_report_path(design, "A", "both", date=DAY)
    assert second.name == "board_FYTA_RevA_2026-12-06_2.html"
    assert rf.default_report_path(design, "A", "html", date=DAY) == first


def test_settings_round_trip():
    s = ReportSettings(author="A. N. Other", revision="C", fmt="both", json=True,
                       folder="docs", scenarios=False, open_after=False, figures=False)
    assert ReportSettings.from_dict(s.to_dict()) == s
    # An older project file has only some of them; an unknown format is html.
    old = ReportSettings.from_dict({"author": "x", "fmt": "docx"})
    assert (old.author, old.fmt, old.folder, old.figures) == ("x", "html", "", True)


# --- fingerprints ---------------------------------------------------------------

def test_design_fingerprint_follows_the_files_not_the_folder(tmp_path):
    a, b = tmp_path / "a", tmp_path / "elsewhere" / "b"
    a.mkdir()
    b.mkdir(parents=True)
    da, db = _copy_design(a), _copy_design(b)
    ha, files = rf.design_fingerprint(da)
    assert ha == rf.design_fingerprint(db)[0]
    assert KICAD_INTERNAL_TEST_DESIGN.name in {f["name"] for f in files}
    assert all(len(f["sha256"]) == 64 for f in files)
    with open(db, "ab") as f:
        f.write(b"\n")
    assert rf.design_fingerprint(db)[0] != ha


def test_setup_fingerprint_follows_the_setup_only(tmp_path):
    design = _copy_design(tmp_path)
    pf = _setup(design)
    h = rf.setup_fingerprint(pf, design)
    pf.report_settings = {"author": "someone else"}     # not part of the setup
    pf.viewer_settings = {"theme": "dark"}
    assert rf.setup_fingerprint(pf, design) == h
    pf.parts["U1"]["power_w"] = 0.6
    assert rf.setup_fingerprint(pf, design) != h


# --- the report itself and the command line -----------------------------------------

@pytest.fixture(scope="module")
def design(tmp_path_factory):
    d = _copy_design(tmp_path_factory.mktemp("report"))
    _setup(d)
    return d


def test_cli_default_name_folder_and_both_formats(design, capsys):
    from fyta.cli import main
    args = ["report", str(design), "--format", "both", "--json", "--no-figures",
            "--author", "A. N. Other", "--revision", "B"]
    assert main(args) == 0
    today = dt.date.today().isoformat()
    stem = f"{design.stem}_FYTA_RevB_{today}"
    folder = design.parent / "Reports"
    assert sorted(p.name for p in folder.iterdir()) == [
        stem + ".html", stem + ".json", stem + ".pdf"]
    assert (folder / (stem + ".pdf")).read_bytes()[:4] == b"%PDF"
    html = (folder / (stem + ".html")).read_text(encoding="utf-8")
    doc = json.loads((folder / (stem + ".json")).read_text(encoding="utf-8"))
    # Who, which revision and which design: the name and a fingerprint, and
    # nowhere the folder it had on this machine.
    assert "A. N. Other" in html and "Fingerprint" in html and "Design files" in html
    assert doc["design_file"] == design.name and "design_path" not in doc
    assert doc["design_hash"] == rf.design_fingerprint(design)[0]
    assert doc["design_hash"][:rf.SHORT] in html and doc["setup_hash"][:rf.SHORT] in html
    assert str(design.parent) not in html
    assert str(design.parent) not in json.dumps(doc)
    assert "Temperature maps" in html and "<img" not in html       # --no-figures
    capsys.readouterr()
    # Again: beside the first, not over it.
    assert main(args) == 0
    assert f"{stem}_2.html" in capsys.readouterr().out
    assert (folder / f"{stem}_2.pdf").is_file()


def test_cli_output_file_or_folder(design, tmp_path, capsys):
    from fyta.cli import main
    assert main(["report", str(design), "-o", str(tmp_path / "r.pdf"), "--no-figures"]) == 0
    assert (tmp_path / "r.pdf").read_bytes()[:4] == b"%PDF"
    # A folder: the standard name in it (made when it is not there).
    out = tmp_path / "shared" / "thermal"
    assert main(["report", str(design), "-o", str(out), "--no-figures"]) == 0
    (written,) = out.iterdir()
    assert written.name.startswith(f"{design.stem}_FYTA_") and written.suffix == ".html"
