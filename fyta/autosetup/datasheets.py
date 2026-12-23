# The PDF matching and reading (normalise_pn, read_pdf_text, DatasheetLibrary,
# _match_len) and the regulator facts (_RX, regulator_facts) are copied from
# FYPA (github.com/anarthrous-eda/FYPA) fypa/autosetup/datasheets.py at
# commit e37b443. The thermal table, junction limit and supply-current
# parsers are FYTA's. AGPL-3.0-or-later; see NOTICE.
# The file checks and size limits are from FYPA's fix/security-audit branch (from
# commit a0b699c).
"""Reading data sheets for auto setup.

A data-sheet folder is matched to parts by part number (file name first,
then the first page's text) and the first pages are read with ``pypdf``.
From the text FYTA pulls out:

* the **thermal information table** (theta_JA, theta_JC(top), theta_JB,
  psi_JT, psi_JB, theta_JC(bottom)), one column per package, with the
  package names and pin counts from its header (:func:`thermal_tables`); a
  plain theta_JC is read as theta_JC(top);
* the **junction limit**: the recommended operating maximum when the data
  sheet gives one, else the absolute maximum (:func:`junction_limit`);
* the **supply-current rows** of the electrical characteristics, each with
  its worst (largest) value, the supply it names (``IVM``, ``ICC``,
  ``VDDIO supply current``) and whether it is per channel
  (:func:`supply_currents`);
* for a regulator: LDO or switcher, efficiency, quiescent current, fixed
  output voltage (FYPA's rules, :func:`regulator_facts`).

Every value keeps the text it came from (``evidence``) so the review can
show why it was suggested. Data sheets are laid out for people and PDF text
comes out in table order only roughly, so this is best effort: a value not
found is absent, and every suggestion is reviewed before it is applied.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fyta.limits import MB, TooLargeError, check_size

log = logging.getLogger(__name__)

#: Pages read: the thermal and electrical tables are usually within the
#: first 10-20 pages; a microcontroller's can be later.
MAX_PAGES = 30
MAX_PDFS = 5000
MAX_PDF_BYTES = 200 * MB   # a full family data book is well below this
MAX_TEXT = 2_000_000       # characters of one data sheet that are searched
_MIN_KEY = 5            # shortest part-number prefix accepted as a match


def pdf_support_available() -> bool:
    try:
        import pypdf  # noqa: F401
    except ImportError:
        return False
    return True


def normalise_pn(text: str) -> str:
    """Upper-case alphanumerics only: ``MAX38913AATD+`` -> ``MAX38913AATD``."""
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


@dataclass
class Fact:
    value: Any
    evidence: str


def _snippet(text: str, start: int, end: int, width: int = 60) -> str:
    a = max(0, start - width)
    b = min(len(text), end + width)
    s = re.sub(r"\s+", " ", text[a:b]).strip()
    return ("…" if a else "") + s + ("…" if b < len(text) else "")


# --- reading PDFs (FYPA) ------------------------------------------------------

def read_pdf_text(path: Path, max_pages: int = MAX_PAGES) -> tuple[str, str | None]:
    """``(text of the first max_pages pages, None)``, or ``("", reason)``.

    Many vendor data sheets are encrypted against editing or printing only -
    an empty user password opens them - which pypdf handles with a crypto
    backend (``cryptography``). A real password, or a damaged file, gives a
    short reason instead of text."""
    try:
        from pypdf import PdfReader
    except ImportError:
        return "", "PDF reading unavailable (pypdf not installed)"
    # pypdf warns on every odd file; the reason is reported as a note instead.
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    try:
        check_size(path, MAX_PDF_BYTES)
        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            return "", "password protected"
        chunks = []
        for page in reader.pages[:max_pages]:
            try:
                chunks.append(page.extract_text() or "")
            except Exception:  # noqa: BLE001 - one bad page shouldn't lose the rest
                continue
        text = "\n".join(chunks)
        if not text.strip():
            return "", "no text layer (scanned image?)"
        return text, None
    except Exception as e:  # noqa: BLE001 - encrypted / corrupt / not a PDF
        reason = _short_reason(e)
        log.info("Auto setup: could not read %s (%s)", path, reason)
        return "", reason


def _short_reason(e: Exception) -> str:
    name = type(e).__name__
    msg = str(e).splitlines()[0] if str(e) else ""
    if isinstance(e, TooLargeError):
        return "too large to read"
    if name == "DependencyError":
        return f"needs a crypto library ({msg})"
    if name in ("PdfReadError", "PdfStreamError", "EmptyFileError"):
        return f"damaged or not a PDF ({msg})" if msg else "damaged or not a PDF"
    if name in ("FileNotFoundError", "PermissionError"):
        return msg or name
    return f"{name}: {msg}" if msg else name


class DatasheetLibrary:
    """PDFs under a folder, matched to parts by part number."""

    def __init__(self, folder: Path | str, *,
                 text_reader: Callable[[Path], str] | None = None) -> None:
        self.folder = Path(folder)
        self._read = text_reader or self._read_recording
        #: PDFs that could not be read, with why.
        self.unreadable: dict[Path, str] = {}
        self.pdfs: list[Path] = []
        if self.folder.is_dir():
            for p in sorted(self.folder.rglob("*")):
                if p.suffix.lower() == ".pdf" and p.is_file():
                    self.pdfs.append(p)
                    if len(self.pdfs) >= MAX_PDFS:
                        break
        self._stems = [(p, normalise_pn(p.stem)) for p in self.pdfs]
        self._text: dict[Path, str] = {}
        self._first_page: dict[Path, str] = {}
        self._facts: dict[Path, DatasheetFacts] = {}

    def __len__(self) -> int:
        return len(self.pdfs)

    def text(self, path: Path) -> str:
        if path not in self._text:
            self._text[path] = self._read(path)
        return self._text[path]

    def _first_page_text(self, path: Path) -> str:
        if path not in self._first_page:
            full = self._text.get(path)
            if full is None:
                try:
                    full = self._read_first_page(path)
                except Exception:  # noqa: BLE001
                    full = ""
            self._first_page[path] = normalise_pn(full[:4000])
        return self._first_page[path]

    def _read_recording(self, path: Path, max_pages: int = MAX_PAGES) -> str:
        text, reason = read_pdf_text(path, max_pages)
        if reason is not None:
            self.unreadable[path] = reason
        return text

    def _read_first_page(self, path: Path) -> str:
        if self._read != self._read_recording:
            return self._read(path)
        return self._read_recording(path, max_pages=1)

    def find(self, part_numbers: list[str]) -> Path | None:
        """Best PDF for any of ``part_numbers``: longest matching prefix in a
        file name, else in a first page's text."""
        keys = [k for k in (normalise_pn(pn) for pn in part_numbers) if len(k) >= _MIN_KEY]
        if not keys or not self.pdfs:
            return None
        best: tuple[int, int, Path] | None = None
        for path, stem in self._stems:
            for key in keys:
                n = _match_len(key, stem)
                if n and (best is None or (n, -len(stem)) > (best[0], best[1])):
                    best = (n, -len(stem), path)
        if best is not None:
            return best[2]
        # FYTA: a first-page match must look like a part number (letters and
        # a digit), or a value such as "SOURCE_5V" matches the word "source".
        probes = [k[: max(6, len(k) - 4)] for k in keys if len(k) >= 6]
        probes = [p for p in probes if re.search(r"\d", p) and re.search(r"[A-Z]", p)]
        for path, _stem in self._stems:
            page = self._first_page_text(path)
            for probe in probes:
                if probe in page:
                    return path
        return None

    def facts(self, path: Path) -> DatasheetFacts:
        if path not in self._facts:
            self._facts[path] = parse(self.text(path), path)
        return self._facts[path]


def _match_len(key: str, stem: str) -> int:
    """Length of the longest prefix of ``key`` (at least _MIN_KEY) found in
    ``stem``, also accepting a stem that is itself a prefix of the key
    (``INA238`` for ``INA238AQDGSRQ1``)."""
    if not stem:
        return 0
    for n in range(len(key), _MIN_KEY - 1, -1):
        if key[:n] in stem:
            return n
    return 0


# --- what is pulled out ------------------------------------------------------------

#: Thermal metrics FYTA reads, by its own names.
METRICS = ("theta_ja", "theta_jc", "theta_jb", "psi_jt", "psi_jb", "theta_jc_bot")
METRIC_LABELS = {"theta_ja": "θJA", "theta_jc": "θJC(top)", "theta_jb": "θJB",
                 "psi_jt": "ψJT", "psi_jb": "ψJB", "theta_jc_bot": "θJC(bot)"}


@dataclass
class ThermalColumn:
    """One package's column of a thermal information table."""
    package: str                     # "SOT-223", "" when the header was not read
    pins: int | None                 # pin count from the header
    values: dict[str, float]         # metric -> C/W
    evidence: str                    # the table's text

    @property
    def label(self) -> str:
        s = self.package or "package ?"
        return f"{s}, {self.pins} pins" if self.pins else s


@dataclass
class CurrentRow:
    """One supply-current row of the electrical characteristics."""
    label: str                       # "IVM VM operating supply current"
    rails: frozenset[str]            # supply names it mentions: {"VM"}
    worst_a: float                   # the largest value in the row, A
    n_values: int                    # how many values the row had
    per_channel: bool
    evidence: str

    @property
    def maybe_typical(self) -> bool:
        """One value only: it may be a typical, not a maximum."""
        return self.n_values < 2


@dataclass
class DatasheetFacts:
    path: Path
    thermal: list[ThermalColumn] = field(default_factory=list)
    tj_max: Fact | None = None              # C, with "recommended" / "absolute" in evidence
    currents: list[CurrentRow] = field(default_factory=list)
    channels: Fact | None = None            # amplifiers / channels in the package
    kind: Fact | None = None                # "LDO" | "SMPS"
    efficiency: Fact | None = None          # 0..1
    quiescent: Fact | None = None           # A
    vout_fixed: Fact | None = None          # V


_BLANKS = 40
_LONG_BLANK = re.compile(r"[^\S\n]{41,}|\n{41,}")


def parse(text: str, path: Path) -> DatasheetFacts:
    f = DatasheetFacts(path=path)
    if not text:
        return f
    # No long run of blanks, which the patterns' \s* would try from every place.
    text = _LONG_BLANK.sub(lambda m: m[0][:_BLANKS], text[:MAX_TEXT])
    f.thermal = thermal_tables(text)
    f.tj_max = junction_limit(text)
    f.currents = supply_currents(text)
    f.channels = channel_count(text)
    for k, v in regulator_facts(text).items():
        setattr(f, k, v)
    return f


# --- thermal information table ------------------------------------------------------

_METRIC_RX: tuple[tuple[str, re.Pattern], ...] = (
    ("theta_jc_bot", re.compile(r"R\s?θ\s?JC\s*\(\s*bot(?:tom)?\s*\)|θ\s?JC\s*\(\s*bot(?:tom)?\s*\)"
                                r"|R\s?θ\s?JC\s*\(\s*bot\w*\)", re.I)),
    # A plain theta_JC (Maxim's tables give only that and theta_JA) is read
    # as the top: a face named in brackets is left to the patterns for it.
    # RthJC is not, since power-device sheets use it for the tab.
    ("theta_jc", re.compile(r"R\s?θ\s?JC\s*\(\s*top\s*\)|θ\s?JC\s*\(\s*top\s*\)"
                            r"|(?:R\s?)?θ\s?JC\b(?!\s*\(\s*[A-Za-z])", re.I)),
    ("theta_ja", re.compile(r"R\s?θ\s?JA\b|θ\s?JA\b|R\s?th\s?\(?j-?a\)?\b|RthJA\b", re.I)),
    ("theta_jb", re.compile(r"R\s?θ\s?JB\b|θ\s?JB\b|RthJB\b", re.I)),
    ("psi_jt", re.compile(r"[ψΨ]\s?JT\b", re.I)),
    ("psi_jb", re.compile(r"[ψΨ]\s?JB\b", re.I)),
)
_THERMAL_HEAD = re.compile(r"THERMAL\s+METRIC|Thermal\s+Information|Thermal\s+Characteristics"
                           r"|Thermal\s+Resistance", re.I)
_ROW_END = re.compile(r"°\s?C\s?/\s?W|K\s?/\s?W|C/W")
_FOOTNOTE = re.compile(r"\(\s*\d{1,2}\s*\)")
_PLACEHOLDER = {"—", "–", "-", "N/A", "NA", "n/a", "−"}
_PKG_NAME = re.compile(r"\(\s*([A-Z][A-Za-z0-9\-. ]{1,24}?)\s*\)")
_PINS = re.compile(r"(\d{1,4})\s*-?\s*PINS?\b", re.I)


def _row_values(seg: str) -> list[float | None]:
    """The numbers (and N/A placeholders) of one table row's text."""
    seg = _FOOTNOTE.sub(" ", seg)
    out: list[float | None] = []
    for tok in seg.split():
        if tok in _PLACEHOLDER:
            out.append(None)
        elif re.fullmatch(r"\d+(?:\.\d+)?", tok):
            out.append(float(tok))
    return out


def _is_table(keys) -> bool:
    """Whether these metrics make a thermal table rather than prose that
    mentions them: three or more with theta_JA or theta_JB, or the pair
    theta_JA and theta_JC that Maxim's tables give."""
    keys = set(keys)
    if {"theta_ja", "theta_jc"} <= keys:
        return True
    return len(keys) >= 3 and bool({"theta_ja", "theta_jb"} & keys)


def thermal_tables(text: str) -> list[ThermalColumn]:
    """Every column of every thermal information table in *text*."""
    cols: list[ThermalColumn] = []
    seen: set[tuple] = set()
    done_to = -1
    for head in _THERMAL_HEAD.finditer(text):
        if head.start() < done_to:
            continue                    # inside a table already read
        block = text[head.start(): head.start() + 4000]
        hits: list[tuple[int, int, str]] = []
        for key, rx in _METRIC_RX:
            for m in rx.finditer(block):
                if not any(a <= m.start() < b for a, b, _ in hits):
                    hits.append((m.start(), m.end(), key))
        hits.sort()
        # The table's rows follow each other closely; prose that merely
        # mentions theta_JA further on is not part of it.
        run = hits[:1]
        for h in hits[1:]:
            if h[0] - run[-1][1] > 300:
                break
            run.append(h)
        hits = run
        if len(hits) < 2:
            continue
        rows: dict[str, list[float | None]] = {}
        last = hits[0][0]
        for i, (_a, b, key) in enumerate(hits):
            nxt = hits[i + 1][0] if i + 1 < len(hits) else min(len(block), b + 300)
            seg = block[b:nxt]
            if i + 1 == len(hits):
                # The last row: its values, not the prose after the table.
                seg = "\n".join(seg.split("\n")[:5])
            end = _ROW_END.search(seg)
            if end is not None:
                seg = seg[:end.start()]
            vals = _row_values(seg)
            if key not in rows and any(v is not None for v in vals):
                rows[key] = vals
                last = b + (end.end() if end else len(seg))
        if not _is_table(rows):
            continue
        done_to = head.start() + last
        ncol = max(len(v) for v in rows.values())
        header = block[: hits[0][0]]
        names = [n.strip() for n in _PKG_NAME.findall(header)
                 if not re.fullmatch(r"\d+", n.strip()) and n.strip().upper() != "TOP"]
        pins = [int(p) for p in _PINS.findall(header)]
        evidence = re.sub(r"\s+", " ", block[: min(last, 900)]).strip()
        for c in range(ncol):
            values: dict[str, float] = {}
            for k, v in rows.items():
                x = v[c] if c < len(v) else None
                if x is not None:
                    values[k] = x
            if not _is_table(values):
                continue
            pkg = names[c] if len(names) == ncol else ""
            npins = pins[c] if len(pins) == ncol else None
            key = (pkg, npins, tuple(sorted(values.items())))
            if key in seen:
                continue
            seen.add(key)
            cols.append(ThermalColumn(pkg, npins, values, evidence))
    return cols


# --- junction limit --------------------------------------------------------------------

_TJ_ROW = re.compile(r"(?:operating\s+)?(?:virtual[- ]?)?junction\s+temperature|\bT\s?J\s?\(?\s?max\b",
                     re.I)
_TJ_PROSE = re.compile(r"\bP\s?D\b|dissipation|although|affect|function|greater than|exceed"
                       r"|allowable|must|should|θ", re.I)
_RECOMMENDED = re.compile(r"Recommended\s+Operating\s+Conditions", re.I)
_ABSOLUTE = re.compile(r"Absolute\s+Maximum\s+Ratings", re.I)


def _tj_in(section: str) -> tuple[float, str] | None:
    for m in _TJ_ROW.finditer(section):
        line_end = section.find("\n", m.end())
        line = section[m.start(): line_end if line_end >= 0 else len(section)]
        if re.search(r"range|shutdown|ambient|storage", line[:60], re.I) \
                and not re.search(r"\bT\s?J\b", line):
            continue
        if _TJ_PROSE.search(line):
            continue            # a footnote or a sentence, not the table row
        body = _FOOTNOTE.sub(" ", line)
        body = re.sub(r"T\s?J\s?\(?\s?max\s?\)?|T\s?J\b", " ", body, flags=re.I)
        nums = [float(x) for x in re.findall(r"(?<![\w.])(\d{2,3})(?:\.\d+)?(?![\w.])", body)]
        nums = [n for n in nums if 70 <= n <= 250]
        if nums:
            return max(nums), re.sub(r"\s+", " ", line).strip()
    return None


def junction_limit(text: str) -> Fact | None:
    """The junction limit: the recommended operating maximum when given,
    else the absolute maximum rating."""
    for rx, what in ((_RECOMMENDED, "recommended operating maximum"),
                     (_ABSOLUTE, "absolute maximum rating")):
        for m in rx.finditer(text):
            got = _tj_in(text[m.end(): m.end() + 2500])
            if got is not None:
                return Fact(got[0], f"{what}: {got[1]}")
    return None


# --- supply currents --------------------------------------------------------------------

_SUPPLY_LABEL = re.compile(
    r"(?i:(?:supply|quiescent|operating|ground|active|run)\s+current|current\s+consumption)"
    r"|^I\s?(?:CC|DD|Q|S|GND|VM|VCC|VDD|VBAT|VS|DDIO|CCIO|DDA|DDD)[A-Z0-9()]*\b", re.M)
_NOT_WORST = re.compile(r"sleep|shut\s?down|stand\s?by|power[- ]?down|disabled|\boff\b|leakage"
                        r"|hibernat|low[- ]power mode|\bLPM\d|/\s?MHz|per\s+MHz|inrush|limit"
                        r"|short[- ]circuit|output current|load current|bias current|offset"
                        r"|source current|sink current|pin current", re.I)
#: A graph's axis title ("Quiescent Current (nA)"), not a table row.
_AXIS = re.compile(r"\(\s*(?:n|µ|μ|u|m)?A\s*\)")
#: A footnote or the page footer ends a row (its document number and year
#: are not currents).
_ROW_STOP = re.compile(r"^\s*\(\d{1,2}\)|www\.|Copyright|Submit Document|Product Folder"
                       r"|^\s*\d+\s*$|\b(?:19|20)\d\d\b")
_NEW_ROW = re.compile(r"^[A-Z][A-Za-z0-9(),]{0,14}\s+[A-Z][a-z]{2,}\b")
_CONDITION = re.compile(r"[A-Za-z][\w(),]*\s*(?:=|≤|≥|<|>|at)\s*[–\-−+]?\s*[\d.]+\s*[a-zA-Zµμ%°/Ω]*")
_TEMPERATURE = re.compile(r"[–\-−]?\d+(?:\.\d+)?\s*°\s*C")
_OTHER_UNIT = re.compile(r"\d+(?:\.\d+)?\s*(?:[kMG]?Hz|V\b|kΩ|Ω|pF|nF|µF|μF|%|ms|µs|ns|s\b)")
_CUR_UNIT = re.compile(r"(?<![A-Za-z])(nA|[µμu]A|mA)|(?<![A-Za-z])A$", re.M)
_NUMBER = re.compile(r"(?<![\w.\-–−/])(\d+(?:\.\d+)?)(?![\w.%°/])")
_SCALE = {"n": 1e-9, "µ": 1e-6, "μ": 1e-6, "u": 1e-6, "m": 1e-3, "A": 1.0}
_PER_CHANNEL = re.compile(r"per\s+(?:amplifier|channel|op\s?amp|comparator|driver|gate)|"
                          r"each\s+(?:amplifier|channel)|/\s?ch\b", re.I)


def _rails_in(label: str) -> frozenset[str]:
    """Supply names a row's label mentions: the symbol (``IVM`` -> VM,
    ``ICC`` -> VCC, ``IDDIO`` -> VDDIO) and supply words (``VDDIO``)."""
    out: set[str] = set()
    toks = re.findall(r"[A-Za-z][A-Za-z0-9+\-]*", label)
    if toks:
        sym = toks[0].upper()
        if sym.startswith("I") and 2 <= len(sym) <= 8 and sym not in ("IQ", "IS", "IN", "INPUT"):
            rest = sym[1:]
            if rest.startswith("V"):
                out.add(rest)
            elif rest[:2] in ("CC", "DD", "EE"):
                out.add("V" + rest)
            elif rest not in ("GND", "Q", "S"):
                out.add(rest)
    for t in toks[1:]:
        u = t.upper()
        if re.fullmatch(r"V(?:CC|DD|EE|M|S|BAT|IO|SYS|BB|IN|LED|P)\w{0,6}|V\+|V-", u) \
                and u not in ("VS", "VERSUS"):
            out.add(u)
    return frozenset(out)


def supply_currents(text: str) -> list[CurrentRow]:
    """Supply-current rows of the electrical characteristics, worst value
    each. Rows for sleep, shutdown, standby, leakage and per-MHz figures are
    skipped: auto setup wants the most a part draws when it runs."""
    start = 0
    if (m := re.search(r"Electrical\s+Characteristics", text, re.I)) is not None:
        start = m.start()
    lines = text[start:].splitlines()
    out: list[CurrentRow] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = _SUPPLY_LABEL.search(line)
        # A graph's title ("Quiescent Current vs Temperature"); "VS = 5 V"
        # is a condition, so "vs" only in lower case.
        if m is None or re.search(r"(?i:figure|versus)|\bvs\.?\s", line):
            i += 1
            continue
        window = [line]
        j = i + 1
        while j < len(lines) and j - i < 7:
            nxt = lines[j]
            if _SUPPLY_LABEL.search(nxt) or (_NEW_ROW.match(nxt) and "=" not in nxt[:20]) \
                    or _ROW_STOP.search(nxt):
                break
            window.append(nxt)
            j += 1
        text_w = "\n".join(window)
        label = re.split(r"\d", line, maxsplit=1)[0]
        if (cond := re.search(r"[=≤≥<>]", label)) is not None:
            # "IVM VM operating supply current VM = 5 V": the label ends
            # before the first test condition's name.
            label = label[:cond.start()].rstrip()
            label = label[: label.rfind(" ")] if " " in label else ""
            label = label.rstrip(" ,;")
        label = label.strip()
        prose = len(label.split()) > 10 or ". " in label
        if _NOT_WORST.search(text_w) or not label or prose or _AXIS.search(line):
            i = j
            continue
        body = _FOOTNOTE.sub(" ", text_w)
        for rx in (_CONDITION, _TEMPERATURE, _OTHER_UNIT):
            body = rx.sub(" ", body)
        body = body.replace(label, " ", 1)
        # The unit once the test conditions are gone: "IOUT = 0 mA" is a
        # condition, not the row's unit.
        unit = _CUR_UNIT.search(body)
        if unit is None:
            i = j
            continue
        u = unit.group(1) or "A"
        scale = _SCALE.get(u[0], 1.0)
        nums = [float(x) for x in _NUMBER.findall(body)]
        nums = [n for n in nums if 0 < n < 100000]
        if nums:
            worst = max(nums) * scale
            if 0 < worst <= 50.0:
                out.append(CurrentRow(label=label, rails=_rails_in(label), worst_a=worst,
                                      n_values=len(nums),
                                      per_channel=bool(_PER_CHANNEL.search(text_w)),
                                      evidence=re.sub(r"\s+", " ", text_w).strip()[:220]))
        i = j
    return out


def channel_count(text: str) -> Fact | None:
    """Amplifiers / channels in one package, from the title page ("dual",
    "quad", "four amplifiers")."""
    head = text[:3000]
    for rx, n in ((r"\bquad\b|\bfour\s+(?:amplifiers|channels)", 4),
                  (r"\bdual\b|\btwo\s+(?:amplifiers|channels)", 2),
                  (r"\bsingle\b", 1)):
        if (m := re.search(rx, head, re.I)) is not None:
            return Fact(n, _snippet(head, m.start(), m.end()))
    return None


# --- regulators (FYPA's rules) ----------------------------------------------------------

_NUM = r"(\d{1,9}(?:\.\d{1,9})?)"
_CUR = r"(nA|[µμu]A|mA|A)\b"
_RX = {
    "ldo": re.compile(r"\b(LDO|low[- ]?dropout|linear regulator)\b", re.I),
    "smps": re.compile(
        r"\b(step[- ]down|step[- ]up|buck|boost|switching regulator|switch(?:ing|-mode) "
        r"(?:converter|power)|DC[-/ ]?DC|power module|synchronous rectif\w*|"
        r"inverting (?:converter|regulator)|charge pump)\b", re.I),
    "eff": re.compile(
        rf"(?:{_NUM}\s?%\s*(?:peak\s+|maximum\s+|max\.?\s+|typical\s+)?efficiency)|"
        rf"(?:efficiency\s*(?:of|up to|as high as|reaches|:|>|≥)?\s*{_NUM}\s?%)", re.I),
    "vfixed": re.compile(rf"fixed output(?: voltages?)?\s*(?:of|:)?\s*{_NUM}\s?V", re.I),
    "iq": re.compile(
        rf"(?:quiescent current\s*(?:\(I\s?Q\))?\s*(?:of|is|:)?\s*(?:only\s*)?{_NUM}\s?{_CUR})|"
        rf"(?:{_NUM}\s?{_CUR}\s+(?:typical\s+|low\s+)?quiescent current)|"
        rf"(?:\bI\s?Q\s*[:=]\s*{_NUM}\s?{_CUR})", re.I),
}


def _amps(value: str, unit: str) -> float:
    return float(value) * _SCALE.get(unit.strip()[:1], 1.0)


def regulator_facts(text: str) -> dict[str, Fact]:
    """LDO or switcher, efficiency, quiescent current and fixed output, from
    the title and features (FYPA's rules)."""
    flat = re.sub(r"\s+", " ", text)
    head = flat[:6000]
    if (m := re.search(r"\b\d?\s?Applications\b", flat[80:6000])) is not None:
        head = flat[: 80 + m.start()]
    out: dict[str, Fact] = {}
    ldo = list(_RX["ldo"].finditer(head))
    smps = list(_RX["smps"].finditer(head))
    if ldo or smps:
        first_ldo = ldo[0].start() if ldo else 10**9
        first_smps = smps[0].start() if smps else 10**9
        if len(smps) > len(ldo) * 2 or (smps and first_smps < first_ldo
                                         and len(smps) >= len(ldo)):
            out["kind"] = Fact("SMPS", _snippet(flat, smps[0].start(), smps[0].end()))
        else:
            out["kind"] = Fact("LDO", _snippet(flat, ldo[0].start(), ldo[0].end()))
    if (m := _RX["eff"].search(flat)) is not None:
        v = float(next(g for g in m.groups() if g is not None))
        if 30 <= v <= 99.9:
            out["efficiency"] = Fact(v / 100.0, _snippet(flat, m.start(), m.end()))
    if (m := _RX["vfixed"].search(flat)) is not None:
        out["vout_fixed"] = Fact(float(m.group(1)), _snippet(flat, m.start(), m.end()))
    if (m := _RX["iq"].search(flat)) is not None:
        g = [x for x in m.groups() if x is not None]
        out["quiescent"] = Fact(_amps(g[0], g[1]), _snippet(flat, m.start(), m.end()))
    return out
