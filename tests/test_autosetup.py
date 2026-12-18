"""Auto setup: supply sinks, regulator losses and thermal values from a
synthetic design and synthetic data sheets (laid out as TI's are, with
made-up part numbers and values), and the part model's sinks mode."""
from __future__ import annotations

import pytest

from fyta.autosetup import ROLE_LDO, ROLE_LOAD, ROLE_SMPS, apply_suggestions, run_autosetup
from fyta.autosetup.datasheets import junction_limit, supply_currents, thermal_tables
from fyta.parts import (
    FROM_DATASHEET,
    FROM_SINKS,
    FROM_USER,
    POWER_SIMPLE,
    PartSetup,
    Sink,
    resolve_part,
    sinks_power,
)
from tests.design_builder import DesignBuilder

LDO_TEXT = """HX1117 500-mA Low-Dropout Linear Regulator
1 Features
• Low dropout
6.3 Recommended Operating Conditions
MIN NOM MAX UNIT
VIN Input voltage 2.5 15 V
Junction temperature (TJ) –40 125 °C
6.4 Thermal Information
HX1117
THERMAL METRIC(1) UNITDBV
(SOT-23)
DRV
(WSON)
5 PINS 6 PINS
RθJA Junction-to-ambient thermal resistance 180.0 70.1 °C/W
RθJC(top) Junction-to-case (top) thermal resistance 100.0 80.2 °C/W
RθJB Junction-to-board thermal resistance 50.0 35.3 °C/W
ψJT Junction-to-top characterization parameter 10.0 2.1 °C/W
ψJB Junction-to-board characterization parameter 49.0 35.0 °C/W
RθJC(bot) Junction-to-case (bottom) thermal resistance — 12.5 °C/W
(1) For more information about thermal metrics, see the application report.
6.5 Electrical Characteristics
IGND Ground current IOUT = 0 mA 25 50 µA
ISHDN Shutdown current EN = 0 V 0.1 1 µA
"""

MCU_TEXT = """HX456 Mixed-Signal Microcontroller
6.1 Absolute Maximum Ratings
Junction temperature, TJ 150 °C
6.3 Recommended Operating Conditions
Operating junction temperature –40 105 °C
6.4 Thermal Information
THERMAL METRIC(1) RGZ (VQFN) UNIT
48 PINS
RθJA Junction-to-ambient thermal resistance 30.0 °C/W
RθJC(top) Junction-to-case (top) thermal resistance 20.0 °C/W
RθJB Junction-to-board thermal resistance 10.0 °C/W
RθJC(bot) Junction-to-case (bottom) thermal resistance 2.0 °C/W
6.5 Electrical Characteristics
IDD VDD supply current fCLK = 16 MHz, TA = 25°C 8 12 mA
IDD(SLEEP) VDD sleep current TA = 25°C 2 5 µA
IDDIO VDDIO supply current no load 1 2 mA
"""

# Maxim's layout: theta_JA and a plain theta_JC, then theta_JA again on the
# evaluation kit.
FC_QFN_TEXT = """HX2081 Dual-Phase Step-Down Regulator
Package Information
16 FC2QFN
Package Code F164HX+2
Thermal Resistance, Four-Layer Board:
Junction to Ambient (θJA) 48.0°C/W
Junction to Case (θJC) 10.0°C/W
Junction to Ambient (θJA) on HX2081EVKIT# (no heat sink,
no airflow)
18.0°C/W
Electrical Characteristics
"""

OPA_TEXT = """HX789 Dual, 36-V Operational Amplifier
6.5 Electrical Characteristics
IQ Quiescent current per amplifier VS = ±15 V, IO = 0 A 1.5 2.0 mA
"""

BUCK_TEXT = """HX321 4.5-V to 17-V Input, 2-A Synchronous Step-Down Converter
1 Features
• 92% efficiency
2 Applications
• DC/DC converters
6.3 Recommended Operating Conditions
Operating junction temperature, TJ –40 125 °C
6.4 Thermal Information
THERMAL METRIC(1) DDC (SOT) UNIT
6 PINS
RθJA Junction-to-ambient thermal resistance 90.0 °C/W
RθJC(top) Junction-to-case (top) thermal resistance 45.0 °C/W
RθJB Junction-to-board thermal resistance 15.0 °C/W
6.5 Electrical Characteristics
IQ Operating quiescent current EN = 5 V, device not switching 20 30 µA
"""

TEXTS = {"HX1117-33.pdf": LDO_TEXT, "HX456.pdf": MCU_TEXT, "HX789.pdf": OPA_TEXT,
         "HX321.pdf": BUCK_TEXT}


def _board():
    b = DesignBuilder()
    b.part("J1", "conn", {"1": "+5V", "2": "GND"})
    b.part("U1", "LDO", {"1": "+5V", "2": "GND", "3": "EN_3V3", "5": "+3V3"},
           names={"1": "IN", "2": "GND", "3": "EN", "5": "OUT"},
           params={"Manufacturer Part Number": "HX1117-33DBVR"}, footprint="SOT-23-5")
    b.part("U2", "MCU", {"1": "+3V3", "2": "+1V8", "3": "GND", "4": "PA0"},
           names={"1": "VDD", "2": "VDDIO", "3": "VSS", "4": "PA0"},
           params={"Manufacturer Part Number": "HX456RGZ"}, footprint="VQFN-48")
    b.part("U3", "opamp", {"4": "-12V", "8": "+12V", "1": "OUT_A", "2": "IN_A"},
           names={"4": "V-", "8": "V+", "1": "OUTA", "2": "INA-"},
           params={"Manufacturer Part Number": "HX789D"})
    b.part("U4", "buck", {"1": "GND", "2": "SW_1V8", "3": "+5V", "4": "FB_1V8", "5": "EN",
                          "6": "BST"},
           names={"1": "GND", "2": "SW", "3": "VIN", "4": "FB", "5": "EN", "6": "VBST"},
           params={"Manufacturer Part Number": "HX321DDCR"}, footprint="SOT-23-6")
    b.part("L1", "2.2uH", {"1": "SW_1V8", "2": "+1V8"})
    b.part("U5", "no data sheet", {"1": "VCC_AUX", "2": "GND"}, names={"1": "VCC", "2": "GND"})
    return b.board()


@pytest.fixture
def result(tmp_path):
    for name in TEXTS:
        (tmp_path / name).write_bytes(b"")
    texts = {name.lower(): t for name, t in TEXTS.items()}
    return run_autosetup(_board(), datasheet_dir=tmp_path,
                         text_reader=lambda p: texts[p.name.lower()])


def _by(result):
    return {s.designator: s for s in result.suggestions}


def test_thermal_table_columns_and_limits():
    cols = thermal_tables(LDO_TEXT)
    assert [(c.package, c.pins) for c in cols] == [("SOT-23", 5), ("WSON", 6)]
    assert cols[0].values == {"theta_ja": 180.0, "theta_jc": 100.0, "theta_jb": 50.0,
                              "psi_jt": 10.0, "psi_jb": 49.0}
    assert cols[1].values["theta_jc_bot"] == 12.5
    tj = junction_limit(MCU_TEXT)
    assert tj is not None and tj.value == 105.0 and "recommended" in tj.evidence
    rows = supply_currents(MCU_TEXT)
    # The sleep row is not a worst case; the two running rows are.
    assert [(sorted(r.rails), round(r.worst_a, 6)) for r in rows] == [
        (["VDD"], 0.012), (["VDDIO"], 0.002)]


def test_plain_theta_jc_is_the_top():
    cols = thermal_tables(FC_QFN_TEXT)
    assert len(cols) == 1
    # The first theta_JA row is the JEDEC board's; the kit's is not taken.
    assert cols[0].values == {"theta_ja": 48.0, "theta_jc": 10.0}
    # A face named in brackets is not read as the top.
    cols = thermal_tables(LDO_TEXT.replace("RθJC(top)", "RθJC(back)"))
    assert "theta_jc" not in cols[0].values


def test_load_with_two_rails(result):
    u2 = _by(result)["U2"]
    assert u2.role == ROLE_LOAD
    got = {k.net: (k.voltage_v, k.current_a) for k in u2.sinks}
    assert got == {"+3V3": (3.3, pytest.approx(0.012)), "+1V8": (1.8, pytest.approx(0.002))}
    assert u2.power_w == pytest.approx(3.3 * 0.012 + 1.8 * 0.002)
    vals = u2.thermal_values()
    assert vals["theta_jc"][0] == 20.0 and vals["theta_jb"][0] == 10.0
    assert vals["theta_jc_bot"][0] == 2.0 and vals["tj_max_c"][0] == 105.0


def test_split_supply_and_channels(result):
    u3 = _by(result)["U3"]
    got = {k.net: (k.voltage_v, k.current_a) for k in u3.sinks}
    # 2.0 mA per amplifier x 2 ("Dual"), flowing from +12 V to -12 V.
    assert got == {"+12V": (12.0, pytest.approx(0.004)), "-12V": (-12.0, pytest.approx(0.004))}
    assert u3.power_w == pytest.approx(24 * 0.004)


def test_regulators_from_their_loads(result):
    s = _by(result)
    ldo, buck = s["U1"], s["U4"]
    assert ldo.role == ROLE_LDO and (ldo.in_net, ldo.out_net) == ("+5V", "+3V3")
    # Output: U2's 12 mA on +3V3; input adds the 50 uA ground current.
    assert ldo.power_w == pytest.approx((5 - 3.3) * 0.012 + 5 * 50e-6)
    col = ldo.column
    assert col is not None and col.package == "SOT-23"      # matched the footprint
    assert buck.role == ROLE_SMPS and buck.out_net == "+1V8"   # through L1
    pout = 1.8 * 0.002
    assert buck.power_w == pytest.approx(pout / 0.92 - pout + 5 * 30e-6)
    assert "92%" in buck.sinks[0].note


def test_missing_data_sheet_leaves_it_to_the_user(result):
    u5 = _by(result)["U5"]
    assert u5.sinks[0].voltage_v is None and u5.sinks[0].current_a is None
    assert u5.power_w is None
    assert any("no data sheet matched" in n for n in u5.notes)


def test_apply_respects_hand_entries(result):
    setups = {"U2": {"power_w": 0.5}, "U1": {"theta_jb": 33.0}}
    out = apply_suggestions(setups, result.suggestions)
    u2 = PartSetup.from_dict(out["U2"])
    assert u2.mode == POWER_SIMPLE and u2.power_w == 0.5     # the user's figure stays...
    assert len(u2.sinks) == 2                                # ...but the sinks are there
    u1 = PartSetup.from_dict(out["U1"])
    assert u1.theta_jb == 33.0 and "theta_jb" not in u1.auto
    assert u1.theta_jc == 100.0 and "theta_jc" in u1.auto
    r = resolve_part("U1", "SOT-23-5", "TOP", True, {}, u1)
    assert r.power_from == FROM_SINKS and r.theta_jc_from == FROM_DATASHEET
    assert r.theta_jb_from == FROM_USER
    over = PartSetup.from_dict(apply_suggestions(setups, result.suggestions,
                                                 overwrite=True)["U2"])
    assert over.mode != POWER_SIMPLE


def test_sinks_power_and_round_trip():
    sinks = [Sink("+5V", 5.0, 0.1), Sink("+3V3", 3.3, 0.1, delivers=True)]
    assert sinks_power(sinks)[0] == pytest.approx(0.17)
    p, why = sinks_power([Sink("+5V", None, 0.1)])
    assert p is None and "voltage" in why[0]
    s = PartSetup(sinks=sinks, auto={"sinks": "x"})
    assert PartSetup.from_dict(s.to_dict()) == s
    r = resolve_part("U9", "", "TOP", True, {}, PartSetup(power_w=1.0, sinks=sinks,
                                                          power_mode=POWER_SIMPLE))
    assert r.power_w == 1.0 and r.power_from == FROM_USER    # the switch picks simple
    r = resolve_part("U9", "", "TOP", True, {}, PartSetup(sinks=[Sink("X", None, 1.0)]))
    assert r.power_w is None and "no voltage" in r.sink_problems[0]


def test_real_pdf_round_trip(tmp_path):
    """A PDF written with reportlab is read back through pypdf."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    pdf = tmp_path / "HX456.pdf"
    c = canvas.Canvas(str(pdf), pagesize=A4)
    y = 800
    c.setFont("Helvetica", 9)
    for line in MCU_TEXT.splitlines():
        c.drawString(40, y, line)
        y -= 12
    c.save()
    s = _by(run_autosetup(_board(), datasheet_dir=tmp_path))["U2"]
    assert s.datasheet == pdf
    assert {k.net: k.current_a for k in s.sinks} == {"+3V3": pytest.approx(0.012),
                                                      "+1V8": pytest.approx(0.002)}


def test_cli(tmp_path, capsys):
    import json
    import shutil
    from pathlib import Path

    from fyta.cli import main
    src = Path(__file__).resolve().parents[1] / "InternalTestDesigns" / "KiCad"
    work = tmp_path / "k"
    shutil.copytree(src, work, ignore=shutil.ignore_patterns("*.fyta", "__*"))
    design = work / "KiCad_InternalTestDesign.kicad_pro"
    assert main(["autosetup", str(design), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["suggestions"] == [] and not doc["applied"]
    assert any("no pin names" in n for n in doc["notes"])
    assert main(["autosetup", str(design), "--datasheets", str(work / "none")]) == 2
