"""Part power and package resolution, with origins."""
from __future__ import annotations

import pytest

from fyta.parts import (
    FROM_DESIGN,
    FROM_GUESS,
    FROM_LIBRARY,
    FROM_USER,
    PartSetup,
    guess_package,
    parse_quantity,
    resolve_part,
)


@pytest.mark.parametrize("text,unit,value", [
    ("0.5", "W", 0.5), ("500mW", "W", 0.5), ("1.2 W", "W", 1.2), ("2,5W", "W", 2.5),
    ("45", "C/W", 45.0), ("45C/W", "C/W", 45.0), ("45 °C/W", "C/W", 45.0),
    ("45K/W", "C/W", 45.0), ("125", "C", 125.0), ("125 °C", "C", 125.0),
    ("abc", "W", None), ("5V", "W", None), ("3A", "C/W", None),
])
def test_parse_quantity(text, unit, value):
    got = parse_quantity(text, unit)
    assert got == (pytest.approx(value) if value is not None else None)


@pytest.mark.parametrize("fp,key", [
    ("SOIC-8_3.9x4.9mm_P1.27mm", "SOIC-8"),
    ("SOT-23", "SOT-23-3"),
    ("SOT-23-5", "SOT-23-5"),
    ("TO-263-3_TabPin2", "TO-263 (D2PAK)"),
    ("test_connector_footprint", None),
    ("R0603", None),
])
def test_guess_package(fp, key):
    assert guess_package(fp) == key


def test_origins_user_beats_design_beats_library():
    params = {"FYTA_POWER": "250mW", "FYTA_THETA_JB": "20", "FYTA_PACKAGE": "SOIC-8"}
    r = resolve_part("U1", "SOIC-8", "TOP", True, params, PartSetup(theta_jc=10.0))
    assert (r.power_w, r.power_from) == (0.25, FROM_DESIGN)
    assert (r.theta_jc, r.theta_jc_from) == (10.0, FROM_USER)
    assert (r.theta_jb, r.theta_jb_from) == (20.0, FROM_DESIGN)
    assert r.package is not None and r.package_from == FROM_DESIGN
    assert (r.tj_max_c, r.tj_max_from) == (150.0, FROM_LIBRARY)
    assert r.two_resistor and r.dissipates


def test_guessed_package_values_are_marked_guessed():
    r = resolve_part("U2", "SOIC-8_3.9x4.9mm", "TOP", True, {}, None)
    assert r.package_from == FROM_GUESS
    assert r.theta_jc_from == FROM_GUESS
    assert r.power_w is None and not r.dissipates


def test_generic_power_parameter_is_not_read():
    """A 'Power' parameter is a rating, not a dissipation."""
    r = resolve_part("R1", "R0603", "TOP", True, {"Power": "0.1W"}, None)
    assert r.power_w is None


def test_bad_parameter_is_noted():
    r = resolve_part("U3", "X", "TOP", True, {"FYTA_POWER": "lots"}, None)
    assert r.power_w is None and r.notes


def test_part_number_first_listed_parameter_wins_and_user_beats_design():
    params = {"Part Number": "INTERNAL-1", "mfr. part number": "TPS62840DLCR",
              "Comment": "=Value", "Value": "10k"}
    r = resolve_part("U1", "X", "TOP", True, params, None)
    # "Mfr Part Number" comes before "Part Number"; case and punctuation ignored.
    assert (r.part_number, r.part_number_from) == ("TPS62840DLCR", FROM_DESIGN)
    r = resolve_part("U1", "X", "TOP", True, params, PartSetup(part_number="LM358DR"))
    assert (r.part_number, r.part_number_from) == ("LM358DR", FROM_USER)
    # Comment and Value are never read as one; placeholders are skipped.
    r = resolve_part("R1", "X", "TOP", True, {"Value": "10k", "MPN": "*"}, None)
    assert r.part_number == "" and r.part_number_from == ""


def test_part_number_keys_follow_the_users_list():
    from fyta.parts import DEFAULT_PART_NUMBER_KEYS, part_number_of, set_part_number_keys
    params = {"MPN": "AAA", "My PN": "BBB"}
    try:
        set_part_number_keys(["my_pn", "MPN"])
        assert part_number_of(params) == "BBB"
        set_part_number_keys([])
        assert part_number_of(params) == ""
    finally:
        set_part_number_keys(None)
    assert part_number_of(params) == "AAA" and "Part Name" in DEFAULT_PART_NUMBER_KEYS
    assert PartSetup.from_dict(PartSetup(part_number="X1").to_dict()).part_number == "X1"


def test_altium_comment_text_is_the_comment_parameter():
    """A PcbDoc keeps a component's Comment as its comment text, not a
    parameter: it is read as one, unless a parameter already has it."""
    import dataclasses
    from pathlib import Path

    from fyta.board import Board
    from fyta.importers.altium.extract import Pt2D, RawText
    from fyta.parts import part_number_of
    from tests.design_builder import DesignBuilder

    def text(s, ci, comment=True):
        return RawText(text=s, center=Pt2D(0, 0), height_mm=1.0, rotation_deg=0.0,
                       layer_id=33, component_index=ci, is_designator=not comment,
                       is_comment=comment, is_mirrored=False)
    d = (DesignBuilder().part("R1", "", {"1": "A"}).part("R2", "", {"1": "A"},
                                                          params={"Comment": "OWN"})
         .part("R3", "", {"1": "A"}))
    x = dataclasses.replace(d.project(), texts=(
        text("CRCW12100000ZSTA", 0), text("R1", 0, comment=False), text("NOT-USED", 1),
        text(".Comment", 2)))
    by = {c.designator: c for c in Board(path=Path("synthetic.PcbDoc"), kind="altium",
                                         extract=x).components}
    assert by["R1"].parameters["Comment"] == "CRCW12100000ZSTA"
    assert by["R2"].parameters["Comment"] == "OWN"
    assert "Comment" not in by["R3"].parameters          # a special string, not text
    assert part_number_of(by["R1"].parameters, ["MPN", "Comment"]) == "CRCW12100000ZSTA"


def test_setup_round_trip():
    s = PartSetup(power_w=1.5, package="SOT-223", excluded=True)
    assert PartSetup.from_dict(s.to_dict()) == s
    assert PartSetup().is_empty()
