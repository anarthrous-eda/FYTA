# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/importers/netclasses.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
"""Net classes and differential pairs, read from the design.

FYTA uses them to pick signals by rule rather than by name: a project's
aggressors can be "every net in class X", and the channel analysis finds
differential pairs the designer already declared.

* **Altium:** the PcbDoc's ``Classes6/Data`` stream (net classes are kind
  0; Altium's own ``All Nets`` class is dropped) and
  ``DifferentialPairs6/Data`` (positive and negative net names), read with
  altium_monkey's record reader without parsing the rest of the board.
* **KiCad:** the ``.kicad_pro`` ``net_settings``: ``netclass_assignments``
  (net -> classes, KiCad 7+) and ``netclass_patterns`` (wildcard patterns
  matched against the board's nets). KiCad has no declared pairs; nets
  named ``X+``/``X-`` or ``X_P``/``X_N`` are paired as KiCad's router pairs
  them.
"""
from __future__ import annotations

import fnmatch
import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

#: Altium's built-in class holding every net; never useful as a rule.
_ALTIUM_ALL_NETS = "all nets"


@dataclass(frozen=True, slots=True)
class DiffPair:
    name: str
    positive: str
    negative: str


@dataclass(frozen=True)
class DesignClasses:
    net_classes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    diff_pairs: tuple[DiffPair, ...] = ()

    def nets_in(self, class_name: str) -> tuple[str, ...]:
        """Members of *class_name* (case-insensitive), or ``()``."""
        for k, v in self.net_classes.items():
            if k.lower() == class_name.lower():
                return v
        return ()

    def classes_of(self, net: str) -> list[str]:
        return [k for k, v in self.net_classes.items() if net in v]


def read_altium_classes(pcbdoc: str | Path) -> DesignClasses:
    from altium_monkey.altium_ole import AltiumOleFile
    from altium_monkey.altium_utilities import get_records_in_section
    ole = AltiumOleFile(str(pcbdoc))
    classes: dict[str, tuple[str, ...]] = {}
    pairs: list[DiffPair] = []
    try:
        if ole.exists(["Classes6", "Data"]):
            for r in get_records_in_section(ole, "Classes6/Data"):
                if str(r.get("KIND", "0")).strip() != "0":
                    continue
                name = str(r.get("NAME", "")).strip()
                if not name or name.lower() == _ALTIUM_ALL_NETS:
                    continue
                members = []
                i = 0
                while f"M{i}" in r:
                    members.append(str(r[f"M{i}"]))
                    i += 1
                classes[name] = tuple(members)
        if ole.exists(["DifferentialPairs6", "Data"]):
            for r in get_records_in_section(ole, "DifferentialPairs6/Data"):
                p, n = str(r.get("POSITIVENETNAME", "")), str(r.get("NEGATIVENETNAME", ""))
                if p and n:
                    pairs.append(DiffPair(str(r.get("NAME", "")) or p, p, n))
    finally:
        close = getattr(ole, "close", None)
        if close is not None:
            close()
    return DesignClasses(classes, tuple(pairs))


def read_kicad_classes(project: str | Path, nets: Iterable[str]) -> DesignClasses:
    path = Path(project)
    if path.suffix.lower() != ".kicad_pro":
        path = path.with_suffix(".kicad_pro")
    net_list = list(nets)
    classes: dict[str, list[str]] = {}
    if path.is_file():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            log.warning("Could not read %s (%s); no net classes.", path.name, e)
            doc = {}
        ns = doc.get("net_settings") or {}
        for c in ns.get("classes") or ():
            if isinstance(c, dict) and c.get("name") and c["name"] != "Default":
                classes.setdefault(str(c["name"]), [])
        for net, cls in (ns.get("netclass_assignments") or {}).items():
            for c in ([cls] if isinstance(cls, str) else cls or ()):
                if c != "Default":
                    classes.setdefault(str(c), []).append(str(net))
        for pat in ns.get("netclass_patterns") or ():
            if not isinstance(pat, dict):
                continue
            c, p = str(pat.get("netclass", "")), str(pat.get("pattern", ""))
            if not c or not p or c == "Default":
                continue
            for n in net_list:
                if fnmatch.fnmatchcase(n, p) or fnmatch.fnmatchcase(n.lstrip("/"), p):
                    classes.setdefault(c, []).append(n)
    return DesignClasses({k: tuple(dict.fromkeys(v)) for k, v in classes.items()},
                         tuple(pairs_by_name(net_list)))


_PAIR_SUFFIXES = (("+", "-"), ("_P", "_N"), ("_p", "_n"), ("P", "N"))


def pairs_by_name(nets: Iterable[str]) -> list[DiffPair]:
    """Pairs from net names: ``X+``/``X-``, ``X_P``/``X_N`` (and a bare
    trailing P/N when the stem ends in a digit or underscore)."""
    names = set(nets)
    out: list[DiffPair] = []
    seen: set[str] = set()
    for n in sorted(names):
        for p, q in _PAIR_SUFFIXES:
            if not n.endswith(p) or n in seen:
                continue
            stem = n[: -len(p)]
            if p == "P" and not re.search(r"[\d_]$", stem):
                continue
            other = stem + q
            if other in names:
                out.append(DiffPair(stem.rstrip("_") or n, n, other))
                seen.update((n, other))
                break
    return out


_CACHE: dict[tuple[str, float, int], DesignClasses] = {}


def design_classes(board) -> DesignClasses:
    """The board's classes and pairs (cached on the source file's mtime)."""
    if board.kind == "kicad":
        src = Path(board.path)
        stamp = src.with_suffix(".kicad_pro")
    else:
        stamp = Path(board.extract.pcbdoc_path)
    # The nets are part of the key: two boards built in memory share a path
    # that does not exist, and a variant can change the nets of a real one.
    nets_id = hash(tuple(board.nets))
    try:
        key = (str(stamp), stamp.stat().st_mtime, nets_id)
    except OSError:
        key = (str(stamp), 0.0, nets_id)
    if key in _CACHE:
        return _CACHE[key]
    try:
        if board.kind == "kicad":
            dc = read_kicad_classes(board.path, board.nets)
        elif board.kind in ("gerber", "sandbox"):
            # Gerber files carry nets (X2) but no classes; a sandbox board
            # has only its planes' nets.
            dc = DesignClasses({}, tuple(pairs_by_name(board.nets)))
        else:
            dc = read_altium_classes(stamp)
            if not dc.diff_pairs:
                dc = DesignClasses(dc.net_classes, tuple(pairs_by_name(board.nets)))
    except Exception as e:  # noqa: BLE001 - classes are optional
        log.warning("Could not read net classes (%s); none used.", e)
        dc = DesignClasses({}, tuple(pairs_by_name(board.nets)))
    _CACHE[key] = dc
    return dc


def match_nets(nets: Iterable[str], patterns: Iterable[str]) -> list[str]:
    """Nets matching any of *patterns*: shell wildcards (``*``, ``?``,
    ``[0-3]``), or a regular expression when the pattern starts with
    ``re:``. Case-sensitive."""
    pats = [p.strip() for p in patterns if p and p.strip()]
    out = []
    for n in nets:
        for p in pats:
            if p.startswith("re:"):
                if re.fullmatch(p[3:], n):
                    out.append(n)
                    break
            elif fnmatch.fnmatchcase(n, p):
                out.append(n)
                break
    return out
