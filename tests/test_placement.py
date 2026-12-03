"""Pick-and-place and BOM readers, on small synthetic files in each layout."""
from __future__ import annotations

import pytest

from heta.importers.bom import expand_designators, parse_bom, read_bom
from heta.importers.placement import normalise_side, parse_placement, read_placement

KICAD_ASCII = """\
### Footprint positions - created on 2026-01-01 12:00:00 ###
### Printed by KiCad version 8.0.0
## Unit = mm, Angle = deg.
## Side : All
# Ref     Val       Package                 PosX       PosY       Rot  Side
C1        100n      C_0402_1005Metric     100.0000   -50.0000   90.0000  top
U1        LM317     SOT-223-3_TabPin2     110.5000   -55.2500  180.0000  bottom
## End
"""

KICAD_CSV = """\
Ref,Val,Package,PosX,PosY,Rot,Side
"C1","100n","C_0402_1005Metric",100.0000,-50.0000,90.0000,top
"R1","10k, 1%","R_0603_1608Metric",101.0000,-51.0000,0.0000,bottom
"""

ALTIUM_TXT_MM = """\
Altium Designer Pick and Place Locations
C:\\Projects\\Demo\\Demo.PcbDoc

========================================================================================================================
File Design Information:

Date:       01/01/26
Time:       12:00
Revision:   Not in VersionControl
Variant:    No variations
Units used: mm

"Designator","Comment","Layer","Footprint","Center-X(mm)","Center-Y(mm)","Rotation","Description"
"U1","TPS54331","TopLayer","SOIC-8","12.700","25.400","90","Buck converter"
"R7","10k","BottomLayer","0603","3.000","4.000","270","Resistor"
"""

ALTIUM_CSV_MIL = """\
Altium Designer Pick and Place Locations
Units used: mil

"Designator","Footprint","Pad-X(mil)","Pad-Y(mil)","Ref-X(mil)","Ref-Y(mil)","Center-X(mil)","Center-Y(mil)","Layer","Rotation","Comment"
"Q1","SOT-23","990","1990","995","1995","1000","2000","T","45","BSS138"
"""

EAGLE_MNB = """\
C5 12.70 25.40 90 100nF C0805
R9 1.00 2.00 0  R0603
"""

GENERIC_SEMICOLON = """\
Board: demo, assembly side both
Part;X;Y;Angle;Side;Package
D1;1,5;2,5;180;Front;LED_0805
D2;3;4;0;B.Cu;LED_0805
;5;6;0;Top;LED_0805
D3;abc;6;0;Top;LED_0805
D1;7;8;0;Top;LED_0805
"""


def test_kicad_ascii(tmp_path):
    f = tmp_path / "demo-all.pos"
    f.write_text(KICAD_ASCII, encoding="utf-8")
    r = read_placement(f)
    assert r.source_format == "KiCad .pos (ASCII)"
    assert r.units == "mm"
    c1, u1 = r.placements
    assert (c1.designator, c1.value, c1.footprint) == ("C1", "100n", "C_0402_1005Metric")
    assert (c1.x_mm, c1.y_mm, c1.rotation_deg, c1.side) == (100.0, -50.0, 90.0, "top")
    assert (u1.x_mm, u1.y_mm, u1.side) == (110.5, -55.25, "bottom")
    assert not any("assumed" in n for n in r.notes)


def test_kicad_csv_assumes_mm(tmp_path):
    f = tmp_path / "demo-pos.csv"
    f.write_text(KICAD_CSV, encoding="utf-8")
    r = read_placement(f)
    assert r.source_format == "KiCad .pos (CSV)"
    assert r.units == "mm"
    assert r.placements[1].value == "10k, 1%"        # quoted comma kept
    assert r.placements[1].side == "bottom"
    assert any("no units" in n for n in r.notes)


def test_altium_txt_mm_with_preamble():
    r = parse_placement(ALTIUM_TXT_MM, name="Pick Place for Demo.txt")
    assert r.source_format == "Altium Pick Place"
    assert r.units == "mm"
    u1, r7 = r.placements
    assert (u1.x_mm, u1.y_mm, u1.rotation_deg, u1.side) == (12.7, 25.4, 90.0, "top")
    assert (u1.value, u1.footprint, u1.description) == ("TPS54331", "SOIC-8", "Buck converter")
    assert r7.side == "bottom"
    assert r.notes == ()


def test_altium_csv_mil_prefers_centre():
    r = parse_placement(ALTIUM_CSV_MIL, name="Pick Place for Demo.csv")
    assert r.source_format == "Altium Pick Place"
    assert r.units == "mil"
    (q1,) = r.placements
    assert q1.x_mm == pytest.approx(1000 * 0.0254)   # Center-X, not Pad-X/Ref-X
    assert q1.y_mm == pytest.approx(2000 * 0.0254)
    assert (q1.side, q1.rotation_deg, q1.value) == ("top", 45.0, "BSS138")


def test_old_altium_spaced_header_and_value_units():
    text = ("Designator Footprint Mid X Mid Y Ref X Ref Y Pad X Pad Y TB Rotation Comment\n"
            "\n"
            "U2 SO8 100mil 200mil 90mil 190mil 80mil 180mil B 90 Op amp dual\n")
    r = parse_placement(text)
    (u2,) = r.placements
    assert u2.x_mm == pytest.approx(2.54)
    assert u2.y_mm == pytest.approx(5.08)
    assert u2.side == "bottom"
    assert u2.value == "Op amp dual"
    assert r.units == "mil"


def test_eagle_mnb_bottom(tmp_path):
    f = tmp_path / "demo.mnb"
    f.write_text(EAGLE_MNB, encoding="utf-8")
    r = read_placement(f)
    assert r.source_format.startswith("Eagle")
    assert r.units == "mm"
    c5, r9 = r.placements
    assert (c5.x_mm, c5.y_mm, c5.rotation_deg) == (12.7, 25.4, 90.0)
    assert (c5.value, c5.footprint, c5.side) == ("100nF", "C0805", "bottom")
    assert (r9.value, r9.footprint, r9.side) == ("", "R0603", "bottom")


def test_generic_semicolon_side_column_and_notes(tmp_path):
    f = tmp_path / "placement.csv"
    f.write_text(GENERIC_SEMICOLON, encoding="utf-8")
    r = read_placement(f)
    assert r.source_format == "CSV (semicolon)"
    assert [p.designator for p in r.placements] == ["D1", "D2"]
    d1, d2 = r.placements
    assert (d1.x_mm, d1.y_mm, d1.side, d1.rotation_deg) == (1.5, 2.5, "top", 180.0)
    assert d2.side == "bottom"
    assert d1.footprint == "LED_0805"
    text = "\n".join(r.notes)
    assert "no units" in text                       # assumed mm
    assert "Line 5: no designator" in text          # skipped row
    assert "Line 6 (D3)" in text                    # bad coordinate
    assert "duplicate designator D1" in text        # first kept
    assert d1.x_mm == 1.5                            # ... and it is the first


def test_unit_header_line_and_inch_column():
    r = parse_placement("Unit: mil\nRef,X,Y,Rot,Layer\nR1,100,200,0,Top\n")
    assert r.placements[0].x_mm == pytest.approx(2.54)
    r = parse_placement("RefDes\tX (in)\tY (in)\nR1\t1\t0.5\n")
    assert r.units == "inch"
    assert (r.placements[0].x_mm, r.placements[0].y_mm) == (25.4, 12.7)
    assert any("rotation" in n for n in r.notes)    # no rotation column


@pytest.mark.parametrize("text,side", [
    ("Top", "top"), ("TopLayer", "top"), ("T", "top"), ("F.Cu", "top"), ("Front", "top"),
    ("Bottom", "bottom"), ("BottomLayer", "bottom"), ("B", "bottom"), ("B.Cu", "bottom"),
    ("Back", "bottom"), ("inner1", None), ("", None),
])
def test_normalise_side(text, side):
    assert normalise_side(text) == side


def test_unrecognised_placement_raises():
    with pytest.raises(ValueError):
        parse_placement("hello world\nnothing here\n")


def test_workbook_refused(tmp_path):
    f = tmp_path / "pp.xlsx"
    f.write_bytes(b"PK\x03\x04")
    with pytest.raises(ValueError, match="CSV"):
        read_placement(f)


# --- BOM ----------------------------------------------------------------------

BOM_COMMA = """\
Project: Demo
Generated by hand

"Comment","Description","Designator","Footprint","Quantity","Manufacturer 1","Manufacturer Part Number 1","Supplier Part Number 1","Part Number"
"100nF","Capacitor","C1, C2, C3","0402","3","Murata","GRM155R71C104KA88D","490-1532-1-ND","INT-0001"
"10k","Resistor","R1-R4, R7","0603","4","Yageo","RC0603FR-0710KL","311-10.0KHRCT-ND","INT-0002"
"","Fiducial","","FID","1","","","",""
"""

BOM_TAB = (
    "Ref\tQty\tValue\tPackage\tMPN\tMfr\n"
    "U1 U2\t2\tLM358\tSOIC-8\tLM358DR\tTI\n"
    "C10-12;C15\t4\t1u\t0603\tCL10A105KB8NNNC\tSamsung\n"
)


def test_bom_comma_with_title_block(tmp_path):
    f = tmp_path / "bom.csv"
    f.write_text(BOM_COMMA, encoding="utf-8")
    b = read_bom(f)
    assert len(b.lines) == 2
    caps, res = b.lines
    assert caps.designators == ("C1", "C2", "C3")
    assert caps.mpn == "GRM155R71C104KA88D"         # not the Digi-Key or internal number
    assert caps.manufacturer == "Murata"
    assert (caps.value, caps.footprint, caps.description) == ("100nF", "0402", "Capacitor")
    assert res.designators == ("R1", "R2", "R3", "R4", "R7")
    notes = "\n".join(b.notes)
    assert "quantity 4 but 5 designator(s)" in notes
    assert "no designator" in notes
    by = b.by_designator()
    assert by["R3"].mpn == "RC0603FR-0710KL"
    assert by["C2"] is caps


def test_bom_tab():
    b = parse_bom(BOM_TAB, name="bom.tsv")
    u, c = b.lines
    assert u.designators == ("U1", "U2")
    assert (u.mpn, u.manufacturer, u.quantity) == ("LM358DR", "TI", 2)
    assert c.designators == ("C10", "C11", "C12", "C15")
    assert c.footprint == "0603"
    assert b.notes == ()


def test_bom_generic_part_number_used_and_noted():
    b = parse_bom("Designator;Part Number;Qty\nR1;ERJ-3EKF1001V;1\n")
    assert b.lines[0].mpn == "ERJ-3EKF1001V"
    assert any("Part Number" in n for n in b.notes)


def test_bom_duplicate_designator_first_wins():
    b = parse_bom("Ref,MPN\nR1,AAA\nR1,BBB\n")
    assert b.by_designator()["R1"].mpn == "AAA"
    assert any("already listed" in n for n in b.notes)


@pytest.mark.parametrize("text,expected", [
    ("R1, R2", ("R1", "R2")),
    ("R1 R2", ("R1", "R2")),
    ("R1;R2", ("R1", "R2")),
    ("R1-R4", ("R1", "R2", "R3", "R4")),
    ("R1-4", ("R1", "R2", "R3", "R4")),
    ("C10-C12, C15", ("C10", "C11", "C12", "C15")),
    ("R1 - R3", ("R1", "R2", "R3")),
    ("R01-R03", ("R01", "R02", "R03")),
    ("U1-A, U1-B", ("U1-A", "U1-B")),               # unit suffixes, not ranges
    ("J1-R2", ("J1-R2",)),                          # different prefixes
    ("R4-R1", ("R4-R1",)),                          # descending: literal
    ("R1, R1", ("R1",)),
    ("", ()),
])
def test_expand_designators(text, expected):
    assert expand_designators(text) == expected


def test_bom_without_header_raises():
    with pytest.raises(ValueError):
        parse_bom("just,some,cells\n1,2,3\n")
