"""Export / Import Settings (fyta.viewer.settings_file): a round trip, and the
files it refuses or reads in part. Settings live in a temporary INI store."""
from __future__ import annotations

import json

import pytest


@pytest.fixture
def store(tmp_path):
    """Point FYTA's settings at an empty INI store for one test."""
    from PySide6.QtCore import QSettings

    from fyta import display_units as du
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                      str(tmp_path / "qsettings"))
    yield
    du.set_units(du.METRIC, du.CELSIUS)


def test_round_trip(store, tmp_path):
    from fyta import display_units as du
    from fyta.viewer import prefs
    from fyta.viewer import settings_file as sf
    prefs.save_units(du.IMPERIAL, du.FAHRENHEIT)
    prefs.save_orthographic_3d(True)
    prefs.save_ic_designators(["U?", "Q?"])
    headings = prefs.load_import_headings()
    headings["power_w"] = ["Watts dissipated"]
    prefs.save_import_headings(headings)
    prefs.add_recent_design("C:/designs/private.PrjPcb")
    f = sf.export_settings(tmp_path / "team.json")
    text = f.read_text(encoding="utf-8")
    assert "private" not in text                                # personal state stays out
    doc = json.loads(text)
    assert doc["format"] == "fyta-settings" and doc["version"] == 1
    assert doc["settings"]["units"] == {"distance": "imperial", "temperature": "F"}

    # Back to the defaults, then import.
    prefs.save_units(du.METRIC, du.CELSIUS)
    prefs.save_orthographic_3d(False)
    prefs.save_ic_designators(None)
    prefs.save_import_headings(None)
    parsed = sf.read_settings_file(f)
    assert not parsed.notes
    assert len(parsed.changes) == len(sf.SETTINGS)
    assert {c.setting.path for c in parsed.differing} == {
        "units.distance", "units.temperature", "view.orthographic_3d",
        "parts.ic_designators", "import_headings.power_w"}
    assert prefs.load_units() == (du.METRIC, du.CELSIUS)        # reading changes nothing
    done = sf.apply_changes(parsed.differing)
    assert len(done) == 5
    assert prefs.load_units() == (du.IMPERIAL, du.FAHRENHEIT)
    assert du.current().distance == du.IMPERIAL                 # the windows are told
    assert prefs.load_orthographic_3d() is True
    assert prefs.load_ic_designators() == ["U?", "Q?"]
    assert prefs.load_import_headings()["power_w"] == ["Watts dissipated"]
    assert not sf.read_settings_file(f).differing               # all the same now


def test_canvas_captions_round_trip(store, tmp_path):
    from fyta.viewer import prefs
    from fyta.viewer import settings_file as sf

    assert not prefs.load_toolbar_captions()
    prefs.save_toolbar_captions(True)
    saved = sf.export_settings(tmp_path / "appearance.json")
    prefs.save_toolbar_captions(False)
    changes = sf.read_settings_file(saved).differing
    assert [c.setting.path for c in changes] == ["appearance.toolbar_captions"]
    sf.apply_changes(changes)
    assert prefs.load_toolbar_captions()


def test_colour_scheme_is_independent_of_the_theme(store, tmp_path):
    from fyta.viewer import prefs
    from fyta.viewer import settings_file as sf

    assert (prefs.load_theme_mode(), prefs.load_colour_scheme()) == ("dark", "original")
    prefs.save_colour_scheme("blue")
    saved = sf.export_settings(tmp_path / "appearance.json")
    prefs.save_theme_mode("light")
    prefs.save_colour_scheme("invalid")
    assert prefs.load_colour_scheme() == "original"
    changes = sf.read_settings_file(saved).differing
    assert {c.setting.path for c in changes} == {"appearance.theme", "appearance.colour_scheme"}
    sf.apply_changes([c for c in changes if c.setting.name == "colour_scheme"])
    assert (prefs.load_theme_mode(), prefs.load_colour_scheme()) == ("light", "blue")


def test_ic_designators_back_on_the_defaults_forget_the_saved_list(store, tmp_path):
    from fyta.viewer import prefs
    from fyta.viewer import settings_file as sf
    prefs.save_ic_designators(["X?"])
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"format": "fyta-settings", "version": 1, "settings": {
        "parts": {"ic_designators": ["u?", "ic?"]}}}), encoding="utf-8")
    sf.apply_changes(sf.read_settings_file(f).differing)
    assert prefs._settings().value(prefs._IC_DESIGNATORS_QS_KEY) is None


def test_unknown_names_and_bad_values_are_skipped(store, tmp_path):
    from fyta.viewer import settings_file as sf
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"format": "fyta-settings", "version": 7, "settings": {
        "units": {"distance": "furlongs", "temperature": "K"},
        "view": {"orthographic_3d": "yes"},
        "solver": {"magic": 1},
        "loose": 3}}), encoding="utf-8")
    parsed = sf.read_settings_file(f)
    assert [c.setting.path for c in parsed.changes] == ["units.temperature"]
    notes = "\n".join(parsed.notes)
    assert "newer FYTA" in notes
    assert "Units: distance" in notes and "View: orthographic 3D" in notes
    assert "'solver.magic'" in notes and "'loose'" in notes


@pytest.mark.parametrize("content, says", [
    ("not json", "not valid JSON"),
    ("[1, 2]", "not a FYTA settings file"),
    ('{"format": "fypa-settings", "version": 1, "settings": {}}', "import it in that tool"),
    ('{"format": "other", "settings": {}}', "not a FYTA settings file"),
])
def test_files_that_are_not_fyta_settings(store, tmp_path, content, says):
    from fyta.viewer import settings_file as sf
    f = tmp_path / "s.json"
    f.write_text(content, encoding="utf-8")
    with pytest.raises(sf.SettingsFileError, match=says):
        sf.read_settings_file(f)
    with pytest.raises(sf.SettingsFileError, match="Could not read"):
        sf.read_settings_file(tmp_path / "missing.json")
