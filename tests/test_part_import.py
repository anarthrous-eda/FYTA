"""Import Part Data: tables, headings, the three layouts, the plan and
applying it (:mod:`fyta.importers.tables`, :mod:`fyta.importers.part_data`)."""
from __future__ import annotations

import pytest

from fyta import display_units as du
from fyta.importers import part_data as pd
from fyta.importers.tables import parse_text, read_table, sheet_names
from fyta.parts import POWER_SIMPLE, POWER_SINKS, PartSetup, Sink, resolve_part

NETS = ("+3V3", "+1V8", "+5V", "GND", "SW_P3V3", "NRST")


def _parts(setups=None, names=("U1", "U2", "U3")):
    setups = setups or {}
    return [resolve_part(n, "SOIC-8_3.9x4.9mm", "top", True, {},
                         PartSetup.from_dict(setups.get(n))) for n in names]


def _plan(text, setups=None, **kw):
    table = parse_text(text)
    cmap = pd.detect(table, nets=NETS)
    for key in ("layout", "power_from"):
        if key in kw:
            if key == "layout":
                cmap = pd.detect(table, nets=NETS, layout=kw.pop(key))
            else:
                cmap.power_from = kw.pop(key)
    assert pd.map_problems(cmap) == []
    data = pd.extract(table, cmap)
    return cmap, pd.plan(data, _parts(setups), setups or {}, nets=NETS,
                         power_from=cmap.power_from, **kw)


# --- headings and units -----------------------------------------------------------

def test_default_headings_belong_to_one_parameter_each():
    assert pd.heading_conflicts(pd.default_headings()) == []


@pytest.mark.parametrize("text,key,unit", [
    ("Power (mW)", "power", "mW"), ("θJC (°C/W)", "thetajc", "°C/W"),
    ("θJC, K/W", "thetajc", "K/W"), ("Rail (net)", "railnet", ""),
    ("TJ(max)", "tjmax", ""), ("Tj max (°C)", "tjmax", "°C"), ("tj_max", "tjmax", ""),
    ("+3V3 [mA]", "3v3", "mA"), ("Rth(j-c)", "rthjc", ""), ("  Ref Des ", "refdes", ""),
])
def test_heading_key(text, key, unit):
    assert pd.heading_key(text) == (key, unit)


def test_heading_conflicts_and_owner():
    heads = pd.default_headings()
    heads[pd.RAIL_POWER].append("power")            # the Power parameter's
    (shown, owners), = pd.heading_conflicts(heads)
    assert shown.lower() == "power" and set(owners) == {pd.POWER_W, pd.RAIL_POWER}
    assert pd.heading_owner(pd.default_headings(), "POWER (W)") == pd.POWER_W
    assert pd.heading_owner(pd.default_headings(), "Power", but=pd.POWER_W) is None
    assert pd.heading_owner(pd.default_headings(), "Watts per part") is None


@pytest.mark.parametrize("text,kind,unit,value", [
    ("0.5", pd.POWER, "", 0.5), ("500mW", pd.POWER, "", 0.5), ("500", pd.POWER, "mW", 0.5),
    ("1,5", pd.POWER, "", 1.5), ("1.2 W", pd.POWER, "mW", 1.2),
    ("200", pd.CURRENT, "mA", 0.2), ("12 µA", pd.CURRENT, "A", 12e-6),
    ("12uA", pd.CURRENT, "", 12e-6), ("3.3V", pd.VOLTAGE, "", 3.3),
    ("45", pd.TRES, "", 45.0), ("45 K/W", pd.TRES, "", 45.0), ("257", pd.TEMP, "°F", 125.0),
    ("~0.5", pd.POWER, "", 0.5),
])
def test_parse_value(text, kind, unit, value):
    assert pd.parse_value(text, kind, unit) == pytest.approx(value)


@pytest.mark.parametrize("text,kind", [("abc", pd.POWER), ("5V", pd.POWER),
                                       ("3A", pd.TRES), ("1.2 W", pd.CURRENT)])
def test_parse_value_refuses(text, kind):
    with pytest.raises(ValueError):
        pd.parse_value(text, kind)


def test_bare_temperatures_follow_the_shown_unit():
    with du.using(temperature=du.FAHRENHEIT):
        assert pd.parse_value("257", pd.TEMP) == pytest.approx(125.0)
        assert pd.parse_value("125C", pd.TEMP) == pytest.approx(125.0)
        assert pd.default_unit(pd.TEMP) == "°F"
    assert pd.parse_value("125", pd.TEMP) == pytest.approx(125.0)


# --- tables -------------------------------------------------------------------------

def test_text_tables():
    t = parse_text('Ref,Power\r\nU1,"1,5"\r\n="U2",0.3\r\n\r\n')
    assert t.rows == [["Ref", "Power"], ["U1", "1,5"], ["U2", "0.3"]]
    assert parse_text("Ref\tPower\nU1\t0.5\n").rows[1] == ["U1", "0.5"]
    assert parse_text("Ref;Power\nU1;0,5\n").rows[1] == ["U1", "0,5"]
    # One column of names with spaces stays one column.
    assert parse_text("TO-263 (D2PAK)\nSOIC-8\n").rows == [["TO-263 (D2PAK)"], ["SOIC-8"]]


def test_workbook(tmp_path):
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "Power"
    ws.append(["Ref", "Power (mW)", "Fitted"])
    ws.append(["U1", 500, True])
    ws.append(["U2", 12.5, None])
    ws.append(["U3", "=B2+B3", None])       # written by a tool: no saved value
    other = wb.create_sheet("Notes")
    other.append(["nothing here"])
    wb.active = 0
    f = tmp_path / "power.xlsx"
    wb.save(f)
    assert sheet_names(f) == ("Power", "Notes")
    t = read_table(f)
    assert t.sheet == "Power" and t.sheets == ("Power", "Notes")
    assert t.rows[:3] == [["Ref", "Power (mW)", "Fitted"], ["U1", "500", "TRUE"],
                          ["U2", "12.5", ""]]
    assert t.rows[3] == ["U3", "", ""]
    assert any("formula" in n for n in t.notes)
    assert read_table(f, "Notes").rows == [["nothing here"]]
    with pytest.raises(ValueError, match="no worksheet"):
        read_table(f, "Missing")


def test_old_workbooks_refused(tmp_path):
    f = tmp_path / "power.xls"
    f.write_bytes(b"\xd0\xcf\x11\xe0")
    with pytest.raises(ValueError, match="xlsx"):
        read_table(f)


# --- finding the layout ---------------------------------------------------------------

def test_detect_a_row_per_part_under_a_title_block():
    t = parse_text("Power budget,,\nRev B,,\n\nRefDes,Power (mW),Theta JC,Comment\n"
                   "U1,500,8,cpu\nU2,30,25,\n")
    m = pd.detect(t, nets=NETS)
    assert (m.header_row, m.layout) == (3, pd.LAYOUT_PART)
    assert [c.param for c in m.columns] == [pd.DESIGNATOR, pd.POWER_W, "theta_jc", None]
    assert m.columns[1].unit == "mW" and m.columns[1].known
    assert m.columns[3].name == "D: Comment"
    assert pd.map_problems(m) == []


def test_detect_a_row_per_rail():
    t = parse_text("Ref,Rail,Voltage,Current (mA)\nU1,3V3,3.3,200\nU1,1V8,1.8,150\n")
    m = pd.detect(t, nets=NETS)
    assert m.layout == pd.LAYOUT_ROWS
    assert [c.param for c in m.columns] == [pd.DESIGNATOR, pd.RAIL, pd.VOLTS, pd.AMPS]
    # A Power column beside rails and no current is each rail's power.
    t = parse_text("Ref,Rail,Power\nU1,3V3,0.66\nU1,1V8,0.27\n")
    assert pd.detect(t, nets=NETS).columns[2].param == pd.RAIL_POWER
    # With a current it is the part's total, unless it differs row to row.
    t = parse_text("Ref,Rail,Current,Power\nU1,3V3,0.2,0.93\nU1,1V8,0.15,0.93\n")
    assert pd.detect(t, nets=NETS).columns[3].param == pd.POWER_W
    t = parse_text("Ref,Rail,Current,Power\nU1,3V3,0.2,0.66\nU1,1V8,0.15,0.27\n")
    assert pd.detect(t, nets=NETS).columns[3].param == pd.RAIL_POWER


def test_detect_a_column_per_rail():
    t = parse_text("Part\t3V3 (mA)\t+1V8 (mA)\t5V (mW)\tTotal (W)\tOwner\n"
                   "U1\t200\t150\t\t0.93\tann\n")
    m = pd.detect(t, nets=NETS)
    assert m.layout == pd.LAYOUT_COLUMNS
    assert [(c.param, c.rail, c.unit) for c in m.columns] == [
        (pd.DESIGNATOR, "", ""), (pd.AMPS, "3V3", "mA"), (pd.AMPS, "+1V8", "mA"),
        (pd.RAIL_POWER, "5V", "mW"), (pd.POWER_W, "", "W"), (None, "", "")]
    # Forced to a row per part, the rail columns are not imported.
    m = pd.detect(t, nets=NETS, layout=pd.LAYOUT_PART)
    assert [c.param for c in m.columns] == [pd.DESIGNATOR, None, None, None, pd.POWER_W, None]


def test_no_headings_and_map_problems():
    t = parse_text("U1,0.5\nU2,0.3\n")
    m = pd.detect(t, nets=NETS)
    assert m.header_row is None and all(c.param is None for c in m.columns)
    assert any("designator" in p for p in pd.map_problems(m))
    pd.set_column(m, m.columns[0], pd.DESIGNATOR)
    pd.set_column(m, m.columns[1], pd.POWER_W)
    assert pd.map_problems(m) == []
    # Two columns for one value.
    t = parse_text("Ref,Power,Watts\nU1,0.5,0.6\n")
    m = pd.detect(t)
    assert m.columns[2].param is None           # the first took it
    pd.set_column(m, m.columns[2], pd.POWER_W)
    assert any("2 columns" in p and "B, C" in p for p in pd.map_problems(m))
    # Names over numbers are headings even when none is known.
    t = parse_text("Thing,Heat\nU1,0.5\n")
    assert pd.detect(t).header_row == 0


# --- a row per part ---------------------------------------------------------------------

def test_plan_new_changed_same_error_unmatched():
    setups = {"U2": {"power_w": 0.3}, "U3": {"power_w": 0.75, "theta_jc": 10.0}}
    _m, plan = _plan("Designator,Power (mW),θJC,Tj max,Package,Exclude\n"
                     "U1,500,8,125,so8,\n"
                     "U2,300,,abc,QFN-999,yes\n"
                     "U3,800,10,,,\n"
                     "U9,100,,,,\n"
                     "\"U4, U5\",1,,,,\n", setups)
    by = {p.designator: p for p in plan.parts}
    assert plan.unmatched == [("U9", 5), ("U4", 6), ("U5", 6)]
    u1 = by["U1"].fields
    # The SOIC-8 footprint guess already gives θJC, Tj max and the package.
    assert u1[pd.POWER_W].status == pd.NEW and u1[pd.POWER_W].new == pytest.approx(0.5)
    assert u1["theta_jc"].status == pd.CHANGED and not u1["theta_jc"].old_user
    assert u1[pd.PKG].new == "SOIC-8" and u1[pd.PKG].status == pd.SAME
    assert u1[pd.EXCLUDED].status == pd.BLANK
    u2 = by["U2"].fields
    assert u2[pd.POWER_W].status == pd.SAME
    assert u2["tj_max_c"].status == pd.ERROR and "abc" in u2["tj_max_c"].error
    assert u2[pd.PKG].status == pd.ERROR and "library" in u2[pd.PKG].error
    assert u2[pd.EXCLUDED].new is True and u2[pd.EXCLUDED].status == pd.CHANGED
    u3 = by["U3"].fields
    assert u3[pd.POWER_W].status == pd.CHANGED and u3[pd.POWER_W].old_user
    assert u3["theta_jc"].status == pd.SAME
    assert plan.counts()[pd.ERROR] == 2
    assert all(p.ticked for p in plan.parts)

    out, n = pd.apply(setups, plan)
    assert n == 3
    assert out["U1"] == {"power_w": pytest.approx(0.5), "theta_jc": 8.0, "tj_max_c": 125.0}
    assert out["U2"] == {"power_w": 0.3, "excluded": True}       # the errors were left out
    assert out["U3"] == {"power_w": pytest.approx(0.8), "theta_jc": 10.0}
    assert setups["U3"]["power_w"] == 0.75                         # a new dict


def test_blank_cells_leave_alone_or_clear():
    setups = {"U1": {"power_w": 0.5, "theta_jc": 9.0}}
    text = "Ref,Power,θJC,θJB\nU1,,12,\n"
    _m, plan = _plan(text, setups)
    f = plan.parts[0].fields
    assert f[pd.POWER_W].status == pd.BLANK and f["theta_jb"].status == pd.BLANK
    out, _n = pd.apply(setups, plan)
    assert out["U1"] == {"power_w": 0.5, "theta_jc": 12.0}
    _m, plan = _plan(text, setups, blank_clears=True)
    f = plan.parts[0].fields
    # Only a value the user entered can be cleared: θJB is the library's.
    assert f[pd.POWER_W].status == pd.CLEARED and f["theta_jb"].status == pd.BLANK
    out, _n = pd.apply(setups, plan)
    assert out["U1"] == {"theta_jc": 12.0}


def test_an_exported_table_read_back_changes_nothing():
    setups = {"U1": {"power_w": 1.23456, "theta_jc": 8.123}}
    parts = _parts(setups)
    u1 = parts[0]
    # As the Parts tab shows them.
    text = ("Part,Power (W),Package,θJC (°C/W),θJB (°C/W),Tj max (°C),Exclude\n"
            f"U1,{u1.power_w:.4g},{u1.package.name},{u1.theta_jc:.3g},{u1.theta_jb:.3g},"
            f"{u1.tj_max_c:.0f},FALSE\n")
    _m, plan = _plan(text, setups)
    assert {c.status for c in plan.parts[0].fields.values()} == {pd.SAME}
    assert not plan.parts[0].ticked
    assert pd.apply(setups, plan) == (setups, 0)


def test_part_number_column_is_imported():
    setups = {"U2": {"part_number": "OLD-1"}, "U3": {"part_number": "SAME-1"}}
    m, plan = _plan("Ref,MPN,Power\nU1,TPS62840DLCR,0.5\nU2,NEW-2,\nU3,SAME-1,\n", setups)
    assert m.first(pd.PART_NUMBER) is not None and m.first(pd.PART_NUMBER).known
    by = {p.designator: p.fields[pd.PART_NUMBER] for p in plan.parts}
    assert by["U1"].status == pd.NEW and by["U1"].new == "TPS62840DLCR"
    assert by["U2"].status == pd.CHANGED and by["U2"].old == "OLD-1" and by["U2"].old_user
    assert by["U3"].status == pd.SAME
    pd.edit_field(by["U1"], "  LM358DR ")
    assert by["U1"].new == "LM358DR" and by["U1"].status == pd.NEW
    out, _n = pd.apply(setups, plan)
    assert out["U1"]["part_number"] == "LM358DR" and out["U2"] == {"part_number": "NEW-2"}
    # The design's own part number is what a sheet's is compared with.
    part = resolve_part("U1", "X", "top", True, {"MPN": "TPS62840DLCR"}, None)
    data = pd.extract(parse_text("Ref,MPN\nU1,TPS62840DLCR\n"),
                      pd.detect(parse_text("Ref,MPN\nU1,TPS62840DLCR\n")))
    c = pd.plan(data, [part]).parts[0].fields[pd.PART_NUMBER]
    assert c.status == pd.SAME and not c.old_user


def test_unticked_parts_are_left():
    _m, plan = _plan("Ref,Power\nU1,0.5\nU2,0.3\n")
    plan.parts[1].ticked = False
    out, n = pd.apply({}, plan)
    assert n == 1 and list(out) == ["U1"]


def test_a_total_makes_a_part_with_sinks_simple():
    setups = {"U1": {"sinks": [{"net": "+3V3", "voltage_v": 3.3, "current_a": 0.1}]}}
    _m, plan = _plan("Ref,Power\nU1,0.5\n", setups)
    assert plan.parts[0].fields[pd.POWER_W].status == pd.CHANGED       # 0.33 W now
    out, _n = pd.apply(setups, plan)
    s = PartSetup.from_dict(out["U1"])
    assert s.mode == POWER_SIMPLE and s.power_w == 0.5 and len(s.sinks) == 1
    # The same figure as its sinks give now changes nothing.
    _m, plan = _plan("Ref,Power\nU1,0.33\n", setups)
    assert pd.apply(setups, plan) == (setups, 0)


# --- rails ----------------------------------------------------------------------------------

def test_a_row_per_rail_becomes_sinks():
    _m, plan = _plan("Ref,Rail,Voltage,Current\n"
                     "U1,3V3,,200mA\n"
                     ",1V8,1.85,0.15\n"                # the part named once, above
                     "U2,+5V,,-0.4\n"                  # negative: an output
                     "U2,VIN,,0.5\n"                   # no voltage anywhere
                     "U3,+5V,,lots\n")
    by = {p.designator: p for p in plan.parts}
    a, b = by["U1"].sinks
    assert (a.net, a.rail, a.voltage, a.current, a.status) == ("+3V3", "3V3", 3.3, 0.2, pd.NEW)
    assert (b.net, b.voltage, b.current) == ("+1V8", 1.85, 0.15)
    assert by["U1"].rails_power == pytest.approx(3.3 * 0.2 + 1.85 * 0.15)
    assert by["U1"].to_sinks
    out5, vin = by["U2"].sinks
    assert out5.delivers and out5.current == 0.4
    assert vin.voltage is None and any("no voltage" in n for n in vin.notes)
    assert any("not a net" in n for n in vin.notes)
    assert by["U2"].rails_power is None
    assert by["U3"].sinks[0].status == pd.ERROR

    out, n = pd.apply({}, plan)
    assert n == 2 and "U3" not in out
    s = PartSetup.from_dict(out["U1"])
    assert s.mode == POWER_SINKS
    assert [(k.net, k.voltage_v, k.current_a, k.delivers) for k in s.sinks] == [
        ("+3V3", 3.3, 0.2, False), ("+1V8", 1.85, 0.15, False)]
    assert PartSetup.from_dict(out["U2"]).sinks[0].delivers


def test_rails_merge_by_net_or_replace():
    setups = {"U1": {"power_mode": "sinks", "sinks": [
        {"net": "+3V3", "voltage_v": 3.45, "current_a": 0.1, "pins": "VDD"},
        {"net": "+5V", "voltage_v": 5.0, "current_a": 0.02}]}}
    text = "Ref,Rail,Current\nU1,3v3,0.2\nU1,1V8,0.15\n"
    _m, plan = _plan(text, setups)
    a, b = plan.parts[0].sinks
    # The voltage the sink has (a worst case the user set) is kept.
    assert (a.status, a.voltage, a.current) == (pd.CHANGED, 3.45, 0.2)
    assert b.status == pd.NEW and not plan.parts[0].to_sinks
    out, _n = pd.apply(setups, plan)
    sinks = PartSetup.from_dict(out["U1"]).sinks
    assert [(k.net, k.voltage_v, k.current_a, k.pins) for k in sinks] == [
        ("+3V3", 3.45, 0.2, "VDD"), ("+5V", 5.0, 0.02, ""), ("+1V8", 1.8, 0.15, "")]
    out, _n = pd.apply(setups, plan, replace_sinks=True)
    sinks = PartSetup.from_dict(out["U1"]).sinks
    assert [(k.net, k.pins) for k in sinks] == [("+3V3", "VDD"), ("+1V8", "")]


def test_a_column_per_rail_with_a_total_to_check():
    text = ("Part\t3V3 (mA)\t1V8 (mA)\tTotal (W)\n"
            "U1\t200\t150\t0.93\n"            # 0.66 + 0.27
            "U2\t100\t\t0.50\n"               # 0.33: the total disagrees
            "U3\t\t\t0.25\n")                 # no rails: the total is its power
    m, plan = _plan(text)
    assert m.layout == pd.LAYOUT_COLUMNS
    by = {p.designator: p for p in plan.parts}
    assert [(k.net, k.current) for k in by["U1"].sinks] == [("+3V3", 0.2), ("+1V8", 0.15)]
    assert pd.POWER_W not in by["U1"].fields and by["U1"].notes == []
    assert len(by["U2"].sinks) == 1 and any("0.5 W" in n and "0.33 W" in n
                                            for n in by["U2"].notes)
    assert by["U3"].sinks == [] and by["U3"].fields[pd.POWER_W].new == 0.25
    out, n = pd.apply({}, plan)
    assert n == 3
    assert PartSetup.from_dict(out["U1"]).mode == POWER_SINKS
    assert out["U3"] == {"power_w": 0.25}
    # Asked for the total instead, the rails are not imported.
    _m, plan = _plan(text, power_from=pd.POWER_TOTAL)
    assert all(not p.sinks for p in plan.parts)
    assert pd.apply({}, plan)[0]["U1"] == {"power_w": 0.93}


def test_rail_power_gives_the_current():
    _m, plan = _plan("Ref,Rail,Power (mW)\nU1,3V3,660\nU1,VIN,100\n")
    a, b = plan.parts[0].sinks
    assert a.current == pytest.approx(0.2) and a.status == pd.NEW
    assert b.status == pd.ERROR and "voltage" in b.error
    # A voltage typed for the rail settles it.
    table = parse_text("Ref,Rail,Power (mW)\nU1,VIN,100\n")
    cmap = pd.detect(table, nets=NETS)
    data = pd.extract(table, cmap)
    rails = pd.match_rails(data.rails, NETS)
    rails["VIN"].voltage, rails["VIN"].entered = 12.0, True
    plan = pd.plan(data, _parts(), {}, rails=rails, nets=NETS)
    assert plan.parts[0].sinks[0].current == pytest.approx(0.1 / 12)


def test_a_rail_named_twice_is_added():
    table = parse_text("Ref,Rail,Current\nU1,3V3,0.2\nU1,3V3,0.05\n")
    data = pd.extract(table, pd.detect(table, nets=NETS))
    assert data.parts[0].rails[0].current.value == pytest.approx(0.25)
    assert any("rows 2, 3" in n for n in data.notes)


def test_match_rails():
    r = pd.match_rails(["3V3", "1.8V", "VBAT", "12V"], NETS)
    assert (r["3V3"].net, r["3V3"].in_design, r["3V3"].voltage) == ("+3V3", True, 3.3)
    assert r["1.8V"].net == "+1V8"                  # the only 1.8 V supply
    assert (r["VBAT"].net, r["VBAT"].in_design, r["VBAT"].voltage) == ("VBAT", False, None)
    assert r["12V"].voltage == 12.0 and not r["12V"].in_design


def test_part_without_a_pin_on_the_rail_is_noted():
    table = parse_text("Ref,Rail,Current\nU1,3V3,0.2\n")
    data = pd.extract(table, pd.detect(table, nets=NETS))
    plan = pd.plan(data, _parts(), {}, nets=NETS, part_nets={"U1": {"+5V", "GND"}})
    assert plan.parts[0].sinks[0].notes == ["the part has no pin on it"]
    assert plan.parts[0].sinks[0].status == pd.NEW          # a warning, still imported


# --- editing the review ------------------------------------------------------------------

def test_edit_field_and_sink():
    setups = {"U1": {"power_w": 0.5}}
    _m, plan = _plan("Ref,Power,Tj max,Package\nU1,0.5,abc,nothing\n", setups)
    f = plan.parts[0].fields
    pd.edit_field(f["tj_max_c"], "140")
    assert (f["tj_max_c"].status, f["tj_max_c"].new, f["tj_max_c"].edited) == (
        pd.CHANGED, 140.0, True)
    pd.edit_field(f[pd.PKG], "SOT-223")
    assert f[pd.PKG].status == pd.CHANGED and f[pd.PKG].new == "SOT-223"
    pd.edit_field(f[pd.POWER_W], "700mW")
    assert f[pd.POWER_W].new == pytest.approx(0.7)
    pd.edit_field(f[pd.POWER_W], "nonsense")
    assert f[pd.POWER_W].status == pd.ERROR
    pd.edit_field(f[pd.POWER_W], "")
    assert f[pd.POWER_W].status == pd.BLANK and f[pd.POWER_W].edited
    out, _n = pd.apply(setups, plan)
    assert out["U1"] == {"power_w": 0.5, "tj_max_c": 140.0, "package": "SOT-223"}

    _m, plan = _plan("Ref,Rail,Current\nU1,VIN,0.5\n")
    k = plan.parts[0].sinks[0]
    pd.edit_sink(k, "voltage", "12")
    assert k.voltage == 12.0 and k.notes == ["not a net of this design"]
    pd.edit_sink(k, "current", "250mA")
    assert k.current == 0.25 and k.edited == {"voltage", "current"}
    pd.edit_sink(k, "current", "x")
    assert k.status == pd.ERROR


# --- remembering headings ------------------------------------------------------------------

def test_remembered_headings():
    table = parse_text("Ref,Heat (mW),Junction limit,3V3 (mA)\nU1,500,125,20\n")
    cmap = pd.detect(table, nets=NETS)
    heads = pd.default_headings()
    assert pd.remembered(heads, cmap) is None            # nothing was set by hand
    pd.set_column(cmap, cmap.columns[1], pd.POWER_W)
    pd.set_column(cmap, cmap.columns[2], "tj_max_c")
    new = pd.remembered(heads, cmap)
    assert new is not None
    assert new[pd.POWER_W][-1] == "Heat" and new["tj_max_c"][-1] == "Junction limit"
    assert "3V3" not in new[pd.AMPS]                     # a rail, not a heading
    assert pd.heading_conflicts(new) == []
    # A heading pointed at another parameter moves to it.
    table = parse_text("Ref,Rail,Power\nU1,3V3,0.5\n")
    cmap = pd.detect(table, nets=NETS, layout=pd.LAYOUT_ROWS)
    pd.set_column(cmap, cmap.columns[2], pd.RAIL_POWER)
    new = pd.remembered(heads, cmap)
    assert new is not None and "Power" in new[pd.RAIL_POWER] and "Power" not in new[pd.POWER_W]
    assert pd.detect(table, new, nets=NETS).columns[2].known


def test_sink_dataclass_untouched_by_a_plan():
    setups = {"U1": {"sinks": [{"net": "+3V3", "voltage_v": 3.3, "current_a": 0.1}]}}
    _m, plan = _plan("Ref,Rail,Current\nU1,3V3,0.3\n", setups)
    assert isinstance(plan.parts[0].sinks[0].old, Sink)
    assert setups["U1"]["sinks"][0]["current_a"] == 0.1


# --- spread power rows ------------------------------------------------------------------

def test_spread_rows_add_up_into_the_spread_power():
    _m, plan = _plan("Designator,Power (mW)\n"
                     "U1,500\n"
                     "Other,1200\n"
                     "MISC.,300\n"                     # case and punctuation ignored
                     "Other parts,\n")                 # blank: adds nothing
    sp, u1 = plan.parts                                # the spread line first
    assert sp.spread and sp.designator == pd.SPREAD_PART
    assert [n for n, _t in sp.spread_rows] == [3, 4, 5]
    c = sp.fields[pd.POWER_W]
    assert c.status == pd.NEW and c.new == pytest.approx(1.5) and sp.ticked
    assert "spread power" in sp.notes[0]
    assert plan.unmatched == [] and u1.designator == "U1"
    out, n = pd.apply({}, plan)
    assert n == 1 and set(out) == {"U1"}               # the spread is not a part setup
    assert pd.spread_power(plan) == pytest.approx(1.5)
    sp.ticked = False
    assert pd.spread_power(plan) is None


def test_spread_compared_with_what_there_is():
    text = "Ref,Power\nREST,2\n"
    _m, plan = _plan(text, spread_now=2.0)
    assert plan.parts[0].fields[pd.POWER_W].status == pd.SAME
    assert pd.spread_power(plan) is None and not plan.parts[0].ticked
    _m, plan = _plan(text, spread_now=1.0)
    c = plan.parts[0].fields[pd.POWER_W]
    assert c.status == pd.CHANGED and c.old == 1.0 and c.old_user
    assert pd.spread_power(plan) == 2.0
    _m, plan = _plan("Ref,Power\nREST,\n", spread_now=1.0, blank_clears=True)
    assert plan.parts[0].fields[pd.POWER_W].status == pd.CLEARED
    assert pd.spread_power(plan) == 0.0


def test_spread_row_with_rails_and_errors():
    _m, plan = _plan("Ref,Rail,Voltage,Current\n"
                     "U1,3V3,,0.1\n"
                     "Misc,3V3,,0.2\n"
                     ",+5V,,100mA\n")                  # still the spread row, below it
    sp = next(p for p in plan.parts if p.spread)
    assert sp.fields[pd.POWER_W].new == pytest.approx(3.3 * 0.2 + 5 * 0.1)
    assert sp.sinks == []                              # no supply sinks for the spread
    _m, plan = _plan("Ref,Power\nOTHER,lots\n")
    c = plan.parts[0].fields[pd.POWER_W]
    assert c.status == pd.ERROR and pd.spread_power(plan) is None


def test_spread_names_are_the_callers_and_a_part_wins():
    table = parse_text("Ref,Power\nPASSIVES,0.4\nOTHER,0.2\n")
    cmap = pd.detect(table, nets=NETS)
    data = pd.extract(table, cmap, ["Passives"])
    plan = pd.plan(data, _parts(), {}, nets=NETS)
    assert pd.spread_power(plan) == pytest.approx(0.4)
    assert plan.unmatched == [("OTHER", 3)]            # not a spread name here
    # A design part of that name is a part, not the spread.
    data = pd.extract(table, cmap, ["Passives"])
    plan = pd.plan(data, _parts(names=("U1", "PASSIVES")), {}, nets=NETS)
    assert not any(p.spread for p in plan.parts)
