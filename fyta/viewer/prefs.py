# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/prefs.py at commit
# 4999f4b, with names changed for FYTA and separate theme and colour scheme settings.
# AGPL-3.0-or-later; see NOTICE.
"""Persisted viewer preferences (QSettings), as FYPA keeps them
(:mod:`fypa.viewer.prefs`), under FYTA's own application name so the two
products' settings stay apart.

Only the preferences the FYTA viewer uses are here: theme, units, table export,
recent designs, the IC designators, the import heading names, and the
aggressor / victim colours.
"""
from __future__ import annotations

import logging

_THEME_QS_ORG = "CopperTree"
_THEME_QS_APP = "FYTA"
#: The application name before the rename to FYTA (the tool was HETA).
_LEGACY_QS_APP = "HETA"
_THEME_QS_KEY = "ui/theme"
_COLOUR_SCHEME_QS_KEY = "ui/colour_scheme"
THEME_MODES = ("dark", "light")
COLOUR_SCHEMES = ("original", "blue")

_TABLE_EXPORT_PLAIN_QS_KEY = "ui/table_export_plain_numbers"
_TABLE_EXPORT_EXCEL_QS_KEY = "ui/table_export_excel_text"
_SHOW_RELIEF_AXIS_QS_KEY = "ui/show_relief_axis"
_SHOW_BOARD_ORIGIN_QS_KEY = "ui/show_board_origin"
_SHOW_SCALE_BAR_QS_KEY = "ui/show_scale_bar"
_ORTHOGRAPHIC_3D_QS_KEY = "ui/orthographic_3d"
_MODEL_COLOURS_QS_KEY = "ui/model_colours"
_ARROWS_3D_QS_KEY = "ui/air_arrows_3d"
_REALISTIC_QS_KEY = "ui/realistic_board"
_REALISTIC_LOOK_QS_PREFIX = "ui/realistic_"
_RECENT_QS_KEY = "files/recent_designs"
_SETUP_CHOOSER_QS_KEY = "ui/show_setup_chooser"
_FIND_ZOOM_QS_KEY = "ui/find_zoom_to"
_HELP_TIPS_QS_KEY = "ui/help_tips"
_HIDDEN_TIPS_QS_KEY = "ui/hidden_tips"
_SIDEBAR_COLLAPSED_QS_PREFIX = "ui/sidebar_collapsed/"
_ALLOWED_SHARES_QS_KEY = "files/allowed_shares"
RECENT_MAX = 10

log = logging.getLogger(__name__)


def _settings():
    """FYTA's settings store. Built with the *default format* rather than the
    ``QSettings(org, app)`` shortcut, which always uses the native store
    (the registry on Windows) - so a test that points the default format at
    a temporary INI file really keeps its settings out of the user's."""
    from PySide6.QtCore import QSettings
    return QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope,
                     _THEME_QS_ORG, _THEME_QS_APP)


def migrate_legacy_settings() -> bool:
    """Copy the preferences saved under the old name (HETA) to FYTA's, once:
    only when FYTA has none yet. Returns True when anything was copied."""
    try:
        from PySide6.QtCore import QSettings
        new = _settings()
        if new.allKeys():
            return False
        old = QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope,
                        _THEME_QS_ORG, _LEGACY_QS_APP)
        keys = old.allKeys()
        for key in keys:
            new.setValue(key, old.value(key))
        new.sync()
        return bool(keys)
    except Exception:  # noqa: BLE001 - never stop the app over old settings
        log.debug("Could not copy the HETA settings", exc_info=True)
        return False


def _load_bool(key: str, default: bool) -> bool:
    try:
        val = _settings().value(key, default)
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in ("1", "true", "yes", "on")
        return bool(int(val))
    except Exception as e:  # noqa: BLE001 - a bad setting must not stop the app
        log.debug("Could not read preference %s (%s); using default.", key, e)
    return default


def _save(key: str, value) -> None:
    try:
        _settings().setValue(key, value)
    except Exception as e:  # noqa: BLE001
        log.debug("Could not persist preference %s (%s); ignoring.", key, e)


def load_allowed_shares() -> list[str]:
    """The servers' shares the user let designs name files on."""
    try:
        got = _settings().value(_ALLOWED_SHARES_QS_KEY, "")
        return [s for s in str(got or "").split("\n") if s]
    except Exception as e:  # noqa: BLE001 - asked again
        log.debug("Could not read the allowed shares (%s).", e)
        return []


def save_allowed_share(share: str) -> None:
    _save(_ALLOWED_SHARES_QS_KEY, "\n".join(sorted({*load_allowed_shares(), share})))


def _load_choice(key: str, choices: tuple[str, ...]) -> str:
    try:
        value = _settings().value(key, choices[0])
        if value in choices:
            return value
    except Exception as e:  # noqa: BLE001
        log.debug("Could not read preference %s (%s), using default.", key, e)
    return choices[0]


def load_theme_mode() -> str:
    return _load_choice(_THEME_QS_KEY, THEME_MODES)


def save_theme_mode(mode: str) -> None:
    _save(_THEME_QS_KEY, mode)


def load_toolbar_captions() -> bool:
    return _load_bool("bench/captions", False)


def save_toolbar_captions(on: bool) -> None:
    _save("bench/captions", on)


def load_colour_scheme() -> str:
    return _load_choice(_COLOUR_SCHEME_QS_KEY, COLOUR_SCHEMES)


def save_colour_scheme(scheme: str) -> None:
    _save(_COLOUR_SCHEME_QS_KEY, scheme)


_EDITOR_SNAP_ON_QS_KEY = "editor/snap_on"
_EDITOR_SNAP_MM_QS_KEY = "editor/snap_mm"
#: Editor mode's snap step by default (mm).
DEFAULT_SNAP_MM = 1.0


def load_editor_snap() -> tuple[bool, float]:
    """Editor mode's snapping: ``(on, step mm)``. Dragging the air region's
    walls (and later anything dragged) lands on multiples of the step from
    the board's origin; holding Alt drags freely. Default: on, 1 mm."""
    on = _load_bool(_EDITOR_SNAP_ON_QS_KEY, True)
    try:
        step = float(_settings().value(_EDITOR_SNAP_MM_QS_KEY, DEFAULT_SNAP_MM))
    except Exception:  # noqa: BLE001 - a bad setting must not stop the app
        step = DEFAULT_SNAP_MM
    if not 1e-3 <= step <= 1e4:
        step = DEFAULT_SNAP_MM
    return on, step


def save_editor_snap(on: bool, step_mm: float) -> None:
    _save(_EDITOR_SNAP_ON_QS_KEY, bool(on))
    _save(_EDITOR_SNAP_MM_QS_KEY, float(step_mm))


def load_table_export_plain_numbers() -> bool:
    """Whether table exports write plain numbers (default: as shown)."""
    return _load_bool(_TABLE_EXPORT_PLAIN_QS_KEY, False)


def save_table_export_plain_numbers(enabled: bool) -> None:
    _save(_TABLE_EXPORT_PLAIN_QS_KEY, bool(enabled))


def load_table_export_excel_text() -> bool:
    """Whether table exports protect text from Excel (default: yes)."""
    return _load_bool(_TABLE_EXPORT_EXCEL_QS_KEY, True)


def save_table_export_excel_text(enabled: bool) -> None:
    _save(_TABLE_EXPORT_EXCEL_QS_KEY, bool(enabled))


def load_show_relief_axis() -> bool:
    """Whether the ignoring-layers relief view shows its axis (the ruler
    beside the board), as FYPA's ``load_show_relief_axis``. Default: no."""
    return _load_bool(_SHOW_RELIEF_AXIS_QS_KEY, False)


def save_show_relief_axis(enabled: bool) -> None:
    _save(_SHOW_RELIEF_AXIS_QS_KEY, bool(enabled))


def load_sidebar_section_collapsed(key: str) -> bool:
    """Whether the sidebar section *key* (``layers``, ``features``,
    ``models``) is collapsed. Default: expanded."""
    return _load_bool(_SIDEBAR_COLLAPSED_QS_PREFIX + key, False)


def save_sidebar_section_collapsed(key: str, collapsed: bool) -> None:
    _save(_SIDEBAR_COLLAPSED_QS_PREFIX + key, bool(collapsed))


def load_show_board_origin() -> bool:
    """Whether the board view marks the board origin (0 mm, 0 mm), as
    FYPA's ``load_show_board_origin``. Default: no."""
    return _load_bool(_SHOW_BOARD_ORIGIN_QS_KEY, False)


def save_show_board_origin(enabled: bool) -> None:
    _save(_SHOW_BOARD_ORIGIN_QS_KEY, bool(enabled))


def load_show_scale_bar() -> bool:
    """Whether the 2D board view shows its scale bar. Default: yes."""
    return _load_bool(_SHOW_SCALE_BAR_QS_KEY, True)


def save_show_scale_bar(enabled: bool) -> None:
    _save(_SHOW_SCALE_BAR_QS_KEY, bool(enabled))


def load_orthographic_3d() -> bool:
    """Whether the 3D view is drawn orthographic rather than in
    perspective. Default: no (perspective)."""
    return _load_bool(_ORTHOGRAPHIC_3D_QS_KEY, False)


def save_orthographic_3d(enabled: bool) -> None:
    _save(_ORTHOGRAPHIC_3D_QS_KEY, bool(enabled))


def load_model_colours() -> bool:
    """Whether the 3D view draws the parts' STEP models in their own
    colours rather than plain grey. Default: yes."""
    return _load_bool(_MODEL_COLOURS_QS_KEY, True)


def save_model_colours(enabled: bool) -> None:
    _save(_MODEL_COLOURS_QS_KEY, bool(enabled))


def load_air_arrows_3d() -> bool:
    """Whether the 3D view draws the air velocity arrows solid (a cylinder
    for each shaft, a cone for each head) rather than as lines. Default:
    yes (solid)."""
    return _load_bool(_ARROWS_3D_QS_KEY, True)


def save_air_arrows_3d(enabled: bool) -> None:
    _save(_ARROWS_3D_QS_KEY, bool(enabled))


def load_realistic_board() -> bool:
    """Whether the board view draws the realistic board (View > Realistic
    Board). Default: no."""
    return _load_bool(_REALISTIC_QS_KEY, False)


def save_realistic_board(enabled: bool) -> None:
    _save(_REALISTIC_QS_KEY, bool(enabled))


def load_realistic_look():
    """The realistic board's colours (Settings > Appearance):
    :class:`fyta.viewer.realistic.RealisticLook`, VisualGerber's defaults
    (green mask, ENIG, white silkscreen) where none is saved."""
    from fyta.viewer.realistic import look_from_dict
    try:
        s = _settings()
        return look_from_dict({k: s.value(_REALISTIC_LOOK_QS_PREFIX + k)
                               for k in ("mask", "finish", "silk")})
    except Exception:  # noqa: BLE001 - a preference is never worth a crash
        return look_from_dict(None)


def save_realistic_look(look) -> None:
    for k in ("mask", "finish", "silk"):
        _save(_REALISTIC_LOOK_QS_PREFIX + k, str(getattr(look, k)))


def load_show_setup_chooser() -> bool:
    """Whether the setup chooser (fyta.viewer.setup_chooser) opens when a
    design loads with no part powers, as FYPA's. Default: yes."""
    return _load_bool(_SETUP_CHOOSER_QS_KEY, True)


def save_show_setup_chooser(enabled: bool) -> None:
    _save(_SETUP_CHOOSER_QS_KEY, bool(enabled))


def load_help_tips() -> bool:
    """Whether help tips (fyta.viewer.help_tips) show. Default: yes."""
    return _load_bool(_HELP_TIPS_QS_KEY, True)


def save_help_tips(enabled: bool) -> None:
    _save(_HELP_TIPS_QS_KEY, bool(enabled))


def load_hidden_tips() -> list[str]:
    """The keys of the help tips hidden with "Don't show again", oldest
    first. Keys this version does not know are kept: a newer one may."""
    import json
    try:
        raw = _settings().value(_HIDDEN_TIPS_QS_KEY, None)
        if raw is not None:
            val = json.loads(str(raw))
            if isinstance(val, list):
                return list(dict.fromkeys(str(k) for k in val if str(k).strip()))
    except Exception as e:  # noqa: BLE001
        log.debug("Could not read the hidden tips (%s); none hidden.", e)
    return []


def save_hidden_tips(keys) -> None:
    import json
    _save(_HIDDEN_TIPS_QS_KEY, json.dumps(list(dict.fromkeys(str(k) for k in keys))))


def load_find_zoom() -> bool:
    """Whether Find (fyta.viewer.find_bar) zooms to the part it finds.
    Default: yes."""
    return _load_bool(_FIND_ZOOM_QS_KEY, True)


def save_find_zoom(enabled: bool) -> None:
    _save(_FIND_ZOOM_QS_KEY, bool(enabled))


# --- snap grid -------------------------------------------------------------------
#
# The editor's grid for drawing on the board by hand (fyta.viewer.snap_grid):
# whether it snaps, and its spacing, always in mm whatever units are shown.

_SNAP_GRID_QS_KEY = "editor/snap_grid"
_GRID_PITCH_QS_KEY = "editor/grid_pitch_mm"


def load_snap_grid() -> bool:
    """Whether drawing in editor mode snaps to the grid. Default: yes."""
    return _load_bool(_SNAP_GRID_QS_KEY, True)


def save_snap_grid(enabled: bool) -> None:
    _save(_SNAP_GRID_QS_KEY, bool(enabled))


def load_grid_pitch_mm() -> float:
    """The snap grid's spacing in mm. Default 1 mm; a saved value out of
    range (fyta.viewer.snap_grid's limits) reads as the default."""
    from fyta.viewer.snap_grid import DEFAULT_PITCH_MM, valid_pitch
    try:
        val = float(_settings().value(_GRID_PITCH_QS_KEY, DEFAULT_PITCH_MM))
    except Exception as e:  # noqa: BLE001 - a bad setting must not stop the app
        log.debug("Could not read the grid spacing (%s); using the default.", e)
        return DEFAULT_PITCH_MM
    return val if valid_pitch(val) else DEFAULT_PITCH_MM


def save_grid_pitch_mm(pitch_mm: float) -> None:
    _save(_GRID_PITCH_QS_KEY, float(pitch_mm))


# --- units ---------------------------------------------------------------------
#
# What numbers are shown and typed in (fyta.display_units). For the app, not
# the project: project files are SI whatever is shown.

_UNITS_DISTANCE_QS_KEY = "ui/units_distance"
_UNITS_TEMPERATURE_QS_KEY = "ui/units_temperature"


def load_units() -> tuple[str, str]:
    """``(distance, temperature)``: ``metric`` / ``imperial`` and ``C`` /
    ``F`` / ``K``. Default metric and °C."""
    from fyta import display_units as du
    try:
        qs = _settings()
        d = str(qs.value(_UNITS_DISTANCE_QS_KEY, du.METRIC))
        t = str(qs.value(_UNITS_TEMPERATURE_QS_KEY, du.CELSIUS))
    except Exception as e:  # noqa: BLE001 - a preference is never worth a crash
        log.debug("Could not read the units (%s); using metric, °C.", e)
        return du.METRIC, du.CELSIUS
    return (d if d in du.DISTANCES else du.METRIC,
            t if t in du.TEMPERATURES else du.CELSIUS)


def save_units(distance: str, temperature: str) -> None:
    _save(_UNITS_DISTANCE_QS_KEY, distance)
    _save(_UNITS_TEMPERATURE_QS_KEY, temperature)


# --- IC designators ------------------------------------------------------------
#
# Which designators the Parts tab's "ICs only" filter treats as ICs, as Altium
# writes an unannotated designator: ``U?`` is U followed by its number (U1,
# U12, U3A), ``*`` any text. Case insensitive. Kept as a JSON list, as FYPA
# keeps its part-number parameter names.

DEFAULT_IC_DESIGNATORS = ("U?", "IC?")
_IC_DESIGNATORS_QS_KEY = "parts/ic_designators"
_IC_LISTENERS: list = []


def _clean_patterns(values) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for v in values:
        s = str(v).strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


def load_ic_designators() -> list[str]:
    """The IC designator patterns. An empty saved list is honoured (no part
    counts as an IC)."""
    import json
    try:
        raw = _settings().value(_IC_DESIGNATORS_QS_KEY, None)
        if raw is not None:
            val = json.loads(str(raw))
            if isinstance(val, list):
                return _clean_patterns(val)
    except Exception as e:  # noqa: BLE001
        log.debug("Could not read IC designators (%s); using the default.", e)
    return list(DEFAULT_IC_DESIGNATORS)


def save_ic_designators(patterns) -> None:
    """Persist the IC designator patterns (``None`` forgets the saved list,
    so the built-in default applies again) and tell the listeners."""
    import json
    try:
        qs = _settings()
        if patterns is None:
            qs.remove(_IC_DESIGNATORS_QS_KEY)
        else:
            qs.setValue(_IC_DESIGNATORS_QS_KEY, json.dumps(_clean_patterns(patterns)))
    except Exception as e:  # noqa: BLE001
        log.debug("Could not persist IC designators (%s); ignoring.", e)
    for cb in list(_IC_LISTENERS):
        try:
            cb()
        except RuntimeError:          # the listening widget is gone
            remove_ic_designators_listener(cb)
        except Exception as e:  # noqa: BLE001
            log.debug("IC-designators listener failed (%s); ignoring.", e)


def add_ic_designators_listener(callback) -> None:
    if callback not in _IC_LISTENERS:
        _IC_LISTENERS.append(callback)


def remove_ic_designators_listener(callback) -> None:
    try:
        _IC_LISTENERS.remove(callback)
    except ValueError:
        pass


def ic_designator_matcher(patterns=None):
    """A function telling whether a designator is an IC's, by *patterns*
    (default: the saved ones). ``?`` stands for the part's number (a digit,
    then anything: U1, U12, U3A); ``*`` for any text; the rest is literal."""
    import re
    pats = load_ic_designators() if patterns is None else _clean_patterns(patterns)
    parts = []
    for p in pats:
        rx = "".join(r"\d.*" if ch == "?" else ".*" if ch == "*" else re.escape(ch)
                     for ch in p)
        parts.append(f"(?:{rx})")
    if not parts:
        return lambda _des: False
    full = re.compile("|".join(parts), re.IGNORECASE)
    return lambda des: bool(full.fullmatch((des or "").strip()))


# --- spread power rows ----------------------------------------------------------
#
# Designator cells Import Part Data reads as the spread power rather than a
# part (OTHER, MISC ...; fyta.importers.part_data.DEFAULT_SPREAD_NAMES),
# compared ignoring case, spaces and punctuation. A JSON list; no saved list
# means the built-in one.

_SPREAD_NAMES_QS_KEY = "import/spread_names"


def default_spread_names() -> list[str]:
    from fyta.importers.part_data import DEFAULT_SPREAD_NAMES
    return list(DEFAULT_SPREAD_NAMES)


def load_spread_names() -> list[str]:
    """The spread-power row names. An empty saved list is honoured (no row
    is read as the spread)."""
    import json
    try:
        raw = _settings().value(_SPREAD_NAMES_QS_KEY, None)
        if raw is not None:
            val = json.loads(str(raw))
            if isinstance(val, list):
                return _clean_patterns(val)
    except Exception as e:  # noqa: BLE001
        log.debug("Could not read the spread row names (%s); using the default.", e)
    return default_spread_names()


def save_spread_names(names) -> None:
    """Persist the spread-power row names (``None`` forgets the saved list,
    so the built-in one applies again)."""
    import json
    try:
        qs = _settings()
        if names is None:
            qs.remove(_SPREAD_NAMES_QS_KEY)
        else:
            qs.setValue(_SPREAD_NAMES_QS_KEY, json.dumps(_clean_patterns(names)))
    except Exception as e:  # noqa: BLE001
        log.debug("Could not persist the spread row names (%s); ignoring.", e)


# --- small parts into the spread power -----------------------------------------
#
# Import Part Data's small-parts rule (fyta.importers.part_data.mark_small):
# whether it is on, and the power (W) under which a part goes into the spread
# power instead of being put in at the part.

_SMALL_PARTS_ON_QS_KEY = "import/small_parts_on"
_SMALL_PARTS_W_QS_KEY = "import/small_parts_w"
#: Under 10 mW: a ferrite bead's or a pull-up's heat, too small to show as a
#: hot spot of its own on any board FYTA is used for.
DEFAULT_SMALL_PARTS_W = 0.01


def load_small_parts() -> tuple[bool, float]:
    """``(on, below_w)``: the small-parts rule as last set (on, under
    :data:`DEFAULT_SMALL_PARTS_W`, by default)."""
    on, w = True, DEFAULT_SMALL_PARTS_W
    try:
        qs = _settings()
        raw = qs.value(_SMALL_PARTS_ON_QS_KEY, None)
        if raw is not None:
            on = str(raw).lower() in ("1", "true", "yes")
        raw = qs.value(_SMALL_PARTS_W_QS_KEY, None)
        if raw is not None:
            v = float(raw)
            if 0 < v < 1e6:
                w = v
    except Exception as e:  # noqa: BLE001
        log.debug("Could not read the small-parts rule (%s); using the default.", e)
    return on, w


def save_small_parts(on: bool, below_w: float) -> None:
    try:
        qs = _settings()
        qs.setValue(_SMALL_PARTS_ON_QS_KEY, "true" if on else "false")
        qs.setValue(_SMALL_PARTS_W_QS_KEY, float(below_w))
    except Exception as e:  # noqa: BLE001
        log.debug("Could not persist the small-parts rule (%s); ignoring.", e)


# --- import heading names ------------------------------------------------------
#
# The headings each parameter of Import Part Data goes by
# (fyta.importers.part_data.PARAMS), as a JSON object of the lists that differ
# from the built-in ones, so a later change to a built-in list still reaches
# a parameter the user never touched.

_IMPORT_HEADINGS_QS_KEY = "import/part_headings"
_HEADING_LISTENERS: list = []


def load_import_headings() -> dict[str, list[str]]:
    """Every parameter's headings: the saved lists, the built-in ones for the
    rest. A heading the user gave one parameter is taken off a built-in list
    that also has it, so no heading ever belongs to two."""
    import json

    from fyta.importers.part_data import clean_headings, default_headings, heading_key
    saved: dict = {}
    try:
        raw = _settings().value(_IMPORT_HEADINGS_QS_KEY, None)
        if raw is not None:
            val = json.loads(str(raw))
            if isinstance(val, dict):
                saved = {str(k): [str(h) for h in v] for k, v in val.items()
                         if isinstance(v, list)}
    except Exception as e:  # noqa: BLE001
        log.debug("Could not read the import headings (%s); using the defaults.", e)
    defaults = default_headings()
    saved = {k: v for k, v in saved.items() if k in defaults}
    mine = {heading_key(h)[0] for items in saved.values() for h in items}
    merged = {k: (saved[k] if k in saved
                  else [h for h in v if heading_key(h)[0] not in mine])
              for k, v in defaults.items()}
    return clean_headings(merged)


def save_import_headings(headings) -> None:
    """Persist the import headings (``None`` forgets them all, so the
    built-in lists apply again) and tell the listeners."""
    import json

    from fyta.importers.part_data import clean_headings, default_headings
    try:
        qs = _settings()
        changed = {}
        if headings is not None:
            defaults = clean_headings(default_headings())
            changed = {k: v for k, v in clean_headings(headings).items()
                       if v != defaults.get(k)}
        if changed:
            qs.setValue(_IMPORT_HEADINGS_QS_KEY, json.dumps(changed))
        else:
            qs.remove(_IMPORT_HEADINGS_QS_KEY)
    except Exception as e:  # noqa: BLE001
        log.debug("Could not persist the import headings (%s); ignoring.", e)
    sync_part_number_keys()
    for cb in list(_HEADING_LISTENERS):
        try:
            cb()
        except RuntimeError:          # the listening widget is gone
            remove_import_headings_listener(cb)
        except Exception as e:  # noqa: BLE001
            log.debug("Import-headings listener failed (%s); ignoring.", e)


def sync_part_number_keys() -> None:
    """Read part numbers from the parameters the Part number headings name
    (one list for a sheet's column and a component's parameter)."""
    from fyta.importers.part_data import PART_NUMBER
    from fyta.parts import set_part_number_keys
    set_part_number_keys(load_import_headings().get(PART_NUMBER))


def add_import_headings_listener(callback) -> None:
    if callback not in _HEADING_LISTENERS:
        _HEADING_LISTENERS.append(callback)


def remove_import_headings_listener(callback) -> None:
    try:
        _HEADING_LISTENERS.remove(callback)
    except ValueError:
        pass


# --- recent designs ------------------------------------------------------------
#
# As FYPA keeps its recent-projects list (fypa/viewer/prefs.py): a JSON list of
# entries, newest first, each ``{"kind": "design", "path": ...}``, and
# listeners so every Recent panel follows a change made anywhere. FYTA opens
# designs only (Altium projects / boards and KiCad boards); the chip shows
# which. The older plain list of paths is read and converted.

_RECENT_PROJECTS_QS_KEY = "projects/recent"
_RECENT_PANEL_EXPANDED_QS_KEY = "ui/launcher_recent_panel_expanded"
_RECENT_LISTENERS: list = []


def add_recent_projects_listener(callback) -> None:
    if callback not in _RECENT_LISTENERS:
        _RECENT_LISTENERS.append(callback)


def remove_recent_projects_listener(callback) -> None:
    try:
        _RECENT_LISTENERS.remove(callback)
    except ValueError:
        pass


def _notify_recent_listeners() -> None:
    for cb in list(_RECENT_LISTENERS):
        try:
            cb()
        except RuntimeError:          # the listening widget is gone
            remove_recent_projects_listener(cb)
        except Exception as e:  # noqa: BLE001
            log.debug("Recent-projects listener failed (%s); ignoring.", e)


def _key(path: str) -> str:
    return path.replace("\\", "/").lower()


def load_recent_projects() -> list[dict]:
    """The recent designs, newest first."""
    import json
    try:
        qs = _settings()
        raw = qs.value(_RECENT_PROJECTS_QS_KEY, None)
        if raw is None:
            old = qs.value(_RECENT_QS_KEY, [])      # the earlier plain list
            if isinstance(old, str):
                old = [old]
            return [{"kind": "design", "path": str(v)} for v in (old or []) if v][:RECENT_MAX]
        data = json.loads(raw) if isinstance(raw, str) else []
    except Exception as e:  # noqa: BLE001
        log.debug("Could not read recent designs (%s); using an empty list.", e)
        return []
    out = []
    for item in data if isinstance(data, list) else []:
        if isinstance(item, dict) and isinstance(item.get("path"), str) and item["path"]:
            out.append({"kind": "design", "path": item["path"]})
    return out[:RECENT_MAX]


def _save_recent_projects(entries: list[dict]) -> None:
    import json
    _save(_RECENT_PROJECTS_QS_KEY, json.dumps(entries[:RECENT_MAX]))
    _notify_recent_listeners()


def load_recent_designs() -> list[str]:
    """The recent designs' paths, newest first."""
    return [e["path"] for e in load_recent_projects()]


def add_recent_design(path: str) -> list[str]:
    """Put *path* at the top of the recent list; returns the new list."""
    entries = [e for e in load_recent_projects() if _key(e["path"]) != _key(path)]
    entries.insert(0, {"kind": "design", "path": path})
    _save_recent_projects(entries)
    return [e["path"] for e in entries[:RECENT_MAX]]


def remove_recent_project_entry(entry: dict) -> None:
    remove_recent_project_entries([entry])


def remove_recent_project_entries(entries) -> None:
    """Drop several entries in one write (one listener refresh)."""
    gone = {_key(e.get("path", "")) for e in entries}
    _save_recent_projects([e for e in load_recent_projects()
                           if _key(e["path"]) not in gone])


def clear_recent_projects() -> None:
    _save_recent_projects([])


def recent_entry_exists(entry: dict) -> bool:
    from pathlib import Path
    return Path(entry.get("path", "")).exists()


def recent_project_label(entry: dict) -> str:
    """``Board.PrjPcb - folder`` (FYPA's form)."""
    from pathlib import Path
    p = Path(entry["path"])
    parent = p.parent.name
    return f"{p.name} - {parent}" if parent else p.name


def recent_project_tooltip(entry: dict) -> str:
    return entry.get("path", "")


def load_recent_panel_expanded() -> bool:
    """Whether the launcher's Recent side panel was left expanded."""
    return _load_bool(_RECENT_PANEL_EXPANDED_QS_KEY, False)


def save_recent_panel_expanded(expanded: bool) -> None:
    _save(_RECENT_PANEL_EXPANDED_QS_KEY, bool(expanded))


# --- aggressor / victim colours ---------------------------------------------
#
# Provisional defaults, not yet settled: purple and yellow belong to
# driver and receiver markers and red is kept for violations, so aggressors
# are orange and victims sky blue - a pair that stays apart under red-green
# colour blindness. The net lists also mark the tag in text, not colour only.
DEFAULT_AGGRESSOR_COLOUR = "#ff8c1a"
DEFAULT_VICTIM_COLOUR = "#4da6ff"
DEFAULT_SELECTION_COLOUR = "#ffffff"
_COLOUR_QS_KEYS = {"aggressor": "colours/aggressor", "victim": "colours/victim"}
_COLOUR_DEFAULTS = {"aggressor": DEFAULT_AGGRESSOR_COLOUR, "victim": DEFAULT_VICTIM_COLOUR}


def load_tag_colour(tag: str) -> str:
    try:
        val = _settings().value(_COLOUR_QS_KEYS[tag], _COLOUR_DEFAULTS[tag])
        if isinstance(val, str) and val.startswith("#"):
            return val
    except Exception:  # noqa: BLE001
        pass
    return _COLOUR_DEFAULTS[tag]


def save_tag_colour(tag: str, colour: str) -> None:
    _save(_COLOUR_QS_KEYS[tag], colour)


# --- updates ---------------------------------------------------------------------
#
# Updates of an installed Windows copy (fyta.updates). They belong to this
# computer's copy, so Share settings leaves them out.

_UPDATE_CHANNEL_QS_KEY = "updates/channel"
_UPDATE_AUTO_CHECK_QS_KEY = "updates/check_automatically"
_UPDATE_OFFERED_QS_KEY = "updates/offered_version"
_UPDATE_OFFERED_AT_QS_KEY = "updates/offered_at"
_UPDATE_SKIPPED_QS_KEY = "updates/skipped_version"


def load_update_channel() -> str:
    """The update channel's key; Stable unless another valid one was saved."""
    from fyta.updates import CHANNELS
    return _load_choice(_UPDATE_CHANNEL_QS_KEY, tuple(CHANNELS))


def save_update_channel(key: str) -> None:
    _save(_UPDATE_CHANNEL_QS_KEY, key)


def load_update_auto_check() -> bool:
    """Whether an installed FYTA looks for updates by itself. Default: yes."""
    return _load_bool(_UPDATE_AUTO_CHECK_QS_KEY, True)


def save_update_auto_check(enabled: bool) -> None:
    _save(_UPDATE_AUTO_CHECK_QS_KEY, bool(enabled))


def load_offered_update() -> tuple[str, float]:
    """The version last offered, and when (seconds since 1970); 0 for never."""
    try:
        settings = _settings()
        return (str(settings.value(_UPDATE_OFFERED_QS_KEY, "") or ""),
                float(str(settings.value(_UPDATE_OFFERED_AT_QS_KEY, 0))))
    except Exception as e:  # noqa: BLE001 - a bad setting must not stop the app
        log.debug("Could not read the last update offer (%s); taken as never.", e)
        return "", 0.0


def save_offered_update(version: str, when: float) -> None:
    _save(_UPDATE_OFFERED_QS_KEY, version)
    _save(_UPDATE_OFFERED_AT_QS_KEY, float(when))


def load_skipped_update() -> str:
    try:
        return str(_settings().value(_UPDATE_SKIPPED_QS_KEY, "") or "")
    except Exception as e:  # noqa: BLE001
        log.debug("Could not read the skipped update (%s); none skipped.", e)
        return ""


def save_skipped_update(version: str) -> None:
    _save(_UPDATE_SKIPPED_QS_KEY, version)
