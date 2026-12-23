"""Export and import FYTA's settings as a file, so they can be shared with
another computer or another user.

Only the settings worth sharing are written, from the list below
(:data:`SETTINGS`): theme, units, table export, the 3D view choices, the
editor's snap grid, whether the setup chooser opens, whether help tips show, the IC designators and the import
heading names. Recent designs, the hidden tips and other personal state stay out. Each setting has a stable name in the file (``units.distance``),
not the name it is stored under, so the store can change without breaking an
old file.

The file is JSON::

    {"format": "fyta-settings", "version": 1, "app": "FYTA 0.1.0",
     "exported": "2026-12-05T10:00:00", "settings": {"units": {"distance": ...}}}

Importing is two steps: :func:`read_settings_file` checks the file and
compares it with the current settings (nothing changes yet), then
:func:`apply_changes` saves the ones the user chose. Unknown names are
skipped and reported; a bad value is reported and never saved.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from fyta import __version__
from fyta import display_units as du
from fyta.atomic_write import write_text
from fyta.importers.part_data import PARAMS, clean_headings
from fyta.viewer import prefs
from fyta.viewer import realistic as _rl

FORMAT = "fyta-settings"
VERSION = 1
SUFFIX = ".json"
DEFAULT_NAME = "FYTA settings.json"
FILE_FILTER = "FYTA settings (*.json);;All files (*)"
#: A settings file is a few kB; anything this big is not one.
MAX_BYTES = 1_000_000

log = logging.getLogger(__name__)


class SettingsFileError(ValueError):
    """The file cannot be read as FYTA settings (the message says why)."""


# --- value checks ------------------------------------------------------------------

def _bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    raise ValueError("expected true or false")


def _choice(*allowed: str) -> Callable[[Any], str]:
    def check(v: Any) -> str:
        if isinstance(v, str) and v in allowed:
            return v
        raise ValueError("expected one of " + ", ".join(allowed))
    return check


def _str_list(v: Any) -> list[str]:
    if isinstance(v, list) and all(isinstance(s, str) for s in v):
        return [s.strip() for s in v if s.strip()]
    raise ValueError("expected a list of text")


def _grid_pitch(v: Any) -> float:
    from fyta.viewer.snap_grid import MAX_PITCH_MM, MIN_PITCH_MM, valid_pitch
    if isinstance(v, (int, float)) and not isinstance(v, bool) and valid_pitch(float(v)):
        return float(v)
    raise ValueError(f"expected a spacing in mm from {MIN_PITCH_MM:g} to {MAX_PITCH_MM:g}")


def _on_off(v: bool) -> str:
    return "On" if v else "Off"


def _list_text(v: list[str]) -> str:
    return ", ".join(v) if v else "(none)"


# --- what is shared ----------------------------------------------------------------

@dataclass(frozen=True)
class Setting:
    """One shareable setting: where it lives in the file, how it is shown in
    the import preview, and how it is read, checked and saved."""
    group: str
    name: str
    label: str
    read: Callable[[], Any]
    write: Callable[[Any], None]
    check: Callable[[Any], Any]
    show: Callable[[Any], str] = str

    @property
    def path(self) -> str:
        return f"{self.group}.{self.name}"


def _write_distance(v: str) -> None:
    prefs.save_units(v, prefs.load_units()[1])


def _write_temperature(v: str) -> None:
    prefs.save_units(prefs.load_units()[0], v)


def _write_ic_designators(v: list[str]) -> None:
    # Back on the defaults: forget the saved list, as the Settings tab does.
    same = [s.lower() for s in v] == [s.lower() for s in prefs.DEFAULT_IC_DESIGNATORS]
    prefs.save_ic_designators(None if same else v)


def _write_spread_names(v: list[str]) -> None:
    """Back on the built-in list: forget the saved one (as Settings does)."""
    same = [s.lower() for s in v] == [s.lower() for s in prefs.default_spread_names()]
    prefs.save_spread_names(None if same else v)


def _write_look(**change: str) -> None:
    """One of the realistic board's colours, the others kept."""
    from dataclasses import replace
    prefs.save_realistic_look(replace(prefs.load_realistic_look(), **change))


def _rl_label(table, key: str) -> str:
    return next((label for k, label, _c in table if k == key), key)


def _heading_setting(key: str, label: str) -> Setting:
    def read() -> list[str]:
        return prefs.load_import_headings()[key]

    def write(v: list[str]) -> None:
        merged = prefs.load_import_headings()
        merged[key] = v
        prefs.save_import_headings(merged)

    def check(v: Any) -> list[str]:
        return clean_headings({key: _str_list(v)})[key]

    return Setting("import_headings", key, f"Import heading names: {label}",
                   read, write, check, _list_text)


SETTINGS: tuple[Setting, ...] = (
    Setting("appearance", "theme", "Theme", prefs.load_theme_mode, prefs.save_theme_mode,
            _choice(*prefs.THEME_MODES), str.capitalize),
    Setting("appearance", "colour_scheme", "Colour scheme",
            prefs.load_colour_scheme, prefs.save_colour_scheme,
            _choice(*prefs.COLOUR_SCHEMES), str.capitalize),
    Setting("appearance", "toolbar_captions", "Show toolbar captions",
            prefs.load_toolbar_captions, prefs.save_toolbar_captions, _bool, _on_off),
    Setting("appearance", "air_arrows_3d", "Air velocity arrows: 3D",
            prefs.load_air_arrows_3d, prefs.save_air_arrows_3d, _bool, _on_off),
    Setting("appearance", "realistic_mask", "Realistic board: solder mask",
            lambda: prefs.load_realistic_look().mask, lambda v: _write_look(mask=v),
            _choice(*(k for k, _l, _c in _rl.MASK_COLOURS)), lambda v: _rl_label(_rl.MASK_COLOURS, v)),
    Setting("appearance", "realistic_finish", "Realistic board: surface finish",
            lambda: prefs.load_realistic_look().finish, lambda v: _write_look(finish=v),
            _choice(*(k for k, _l, _c in _rl.FINISHES)), lambda v: _rl_label(_rl.FINISHES, v)),
    Setting("appearance", "realistic_silk", "Realistic board: silkscreen",
            lambda: prefs.load_realistic_look().silk, lambda v: _write_look(silk=v),
            _choice(*(k for k, _l, _c in _rl.SILK_COLOURS)), lambda v: _rl_label(_rl.SILK_COLOURS, v)),
    Setting("units", "distance", "Units: distance", lambda: prefs.load_units()[0],
            _write_distance, _choice(*du.DISTANCES), lambda v: v.capitalize()),
    Setting("units", "temperature", "Units: temperature", lambda: prefs.load_units()[1],
            _write_temperature, _choice(*du.TEMPERATURES),
            lambda v: {du.CELSIUS: "°C", du.FAHRENHEIT: "°F"}.get(v, v)),
    Setting("table_export", "plain_numbers", "Table export: plain numbers",
            prefs.load_table_export_plain_numbers, prefs.save_table_export_plain_numbers,
            _bool, _on_off),
    Setting("table_export", "excel_text", "Table export: keep text as text in Excel",
            prefs.load_table_export_excel_text, prefs.save_table_export_excel_text,
            _bool, _on_off),
    Setting("view", "orthographic_3d", "View: orthographic 3D",
            prefs.load_orthographic_3d, prefs.save_orthographic_3d, _bool, _on_off),
    Setting("view", "realistic_board", "View: realistic board",
            prefs.load_realistic_board, prefs.save_realistic_board, _bool, _on_off),
    Setting("view", "model_colours", "View: model colours",
            prefs.load_model_colours, prefs.save_model_colours, _bool, _on_off),
    Setting("view", "show_relief_axis", "View: relief axis",
            prefs.load_show_relief_axis, prefs.save_show_relief_axis, _bool, _on_off),
    Setting("view", "show_board_origin", "View: board origin",
            prefs.load_show_board_origin, prefs.save_show_board_origin, _bool, _on_off),
    Setting("view", "show_scale_bar", "View: scale bar",
            prefs.load_show_scale_bar, prefs.save_show_scale_bar, _bool, _on_off),
    Setting("editor", "snap_grid", "Editor: snap to grid",
            prefs.load_snap_grid, prefs.save_snap_grid, _bool, _on_off),
    Setting("editor", "grid_pitch_mm", "Editor: grid spacing",
            prefs.load_grid_pitch_mm, prefs.save_grid_pitch_mm, _grid_pitch,
            lambda v: du.fmt_g(v, du.LENGTH)),
    Setting("startup", "setup_chooser", "Show the setup chooser for a design with no powers",
            prefs.load_show_setup_chooser, prefs.save_show_setup_chooser, _bool, _on_off),
    Setting("help_tips", "show", "Show help tips",
            prefs.load_help_tips, prefs.save_help_tips, _bool, _on_off),
    Setting("parts", "ic_designators", "IC designators", prefs.load_ic_designators,
            _write_ic_designators, _str_list, _list_text),
    Setting("parts", "spread_rows", "Spread power rows", prefs.load_spread_names,
            _write_spread_names, _str_list, _list_text),
    *(_heading_setting(p.key, p.label) for p in PARAMS),
)


# --- export ------------------------------------------------------------------------

def current_settings() -> dict[str, dict[str, Any]]:
    """The shareable settings as the file holds them, by group."""
    out: dict[str, dict[str, Any]] = {}
    for s in SETTINGS:
        out.setdefault(s.group, {})[s.name] = s.read()
    return out


def export_settings(path: str | Path) -> Path:
    """Write the shareable settings to *path* (``.json`` added when it has
    no suffix). Returns the path written."""
    p = Path(path)
    if not p.suffix:
        p = p.with_suffix(SUFFIX)
    doc = {"format": FORMAT, "version": VERSION, "app": f"FYTA {__version__}",
           "exported": datetime.now().isoformat(timespec="seconds"),
           "settings": current_settings()}
    write_text(p, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    return p


# --- import ------------------------------------------------------------------------

@dataclass
class Change:
    """One setting in the file, beside its current value."""
    setting: Setting
    current: Any
    incoming: Any

    @property
    def differs(self) -> bool:
        return self.current != self.incoming


@dataclass
class SettingsFile:
    """A settings file read and compared with the current settings."""
    path: Path
    app: str = ""
    exported: str = ""
    changes: list[Change] = field(default_factory=list)
    #: Things in the file that are skipped: unknown names, bad values.
    notes: list[str] = field(default_factory=list)

    @property
    def differing(self) -> list[Change]:
        return [c for c in self.changes if c.differs]


def read_settings_file(path: str | Path) -> SettingsFile:
    """Read *path* and compare it with the current settings. Saves nothing.
    Raises :class:`SettingsFileError` when it is not a FYTA settings file."""
    p = Path(path)
    try:
        if p.stat().st_size > MAX_BYTES:
            raise SettingsFileError(f"{p.name} is too big to be a settings file.")
        doc = json.loads(p.read_text(encoding="utf-8-sig"))
    except SettingsFileError:
        raise
    except OSError as e:
        raise SettingsFileError(f"Could not read {p.name}: {e.strerror or e}.") from e
    except (ValueError, UnicodeDecodeError) as e:
        raise SettingsFileError(f"{p.name} is not a settings file (not valid JSON).") from e
    if not isinstance(doc, dict) or not isinstance(doc.get("settings"), dict):
        raise SettingsFileError(f"{p.name} is not a FYTA settings file.")
    fmt = doc.get("format")
    if fmt != FORMAT:
        other = (f" It is a {str(fmt).split('-')[0].upper()} settings file: import it in "
                 f"that tool." if isinstance(fmt, str) and fmt.endswith("-settings") else "")
        raise SettingsFileError(f"{p.name} is not a FYTA settings file.{other}")
    out = SettingsFile(p, app=str(doc.get("app", "")), exported=str(doc.get("exported", "")))
    version = doc.get("version")
    if isinstance(version, int) and version > VERSION:
        out.notes.append(f"Written by a newer FYTA (file version {version}); settings this "
                         "FYTA doesn't know are skipped.")
    known = {s.path: s for s in SETTINGS}
    given: dict = doc["settings"]
    for group, values in given.items():
        if not isinstance(values, dict):
            out.notes.append(f"Skipped '{group}': not a group of settings.")
            continue
        for name, value in values.items():
            s = known.get(f"{group}.{name}")
            if s is None:
                out.notes.append(f"Skipped '{group}.{name}': not a FYTA setting.")
                continue
            try:
                incoming = s.check(value)
            except ValueError as e:
                out.notes.append(f"Skipped {s.label}: {e}.")
                continue
            out.changes.append(Change(s, s.read(), incoming))
    order = {s.path: i for i, s in enumerate(SETTINGS)}
    out.changes.sort(key=lambda c: order[c.setting.path])
    return out


def apply_changes(changes: list[Change]) -> list[str]:
    """Save each change's incoming value. Returns the labels of those saved.
    The windows follow the units and lists by themselves (their listeners);
    the caller re-applies the rest (:meth:`FytaWindow.apply_saved_prefs`)."""
    done: list[str] = []
    for c in changes:
        try:
            c.setting.write(c.incoming)
            done.append(c.setting.label)
        except Exception as e:  # noqa: BLE001 - one bad setting must not stop the rest
            log.warning("Could not save %s: %s", c.setting.label, e)
    if any(c.setting.group == "units" for c in changes):
        d, t = prefs.load_units()
        du.set_units(d, t)
    return done
