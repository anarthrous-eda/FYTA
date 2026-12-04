# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/design_watch.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
"""Noticing that the design changed on disk, and saying so (as FYPA does).

FYTA works from the design as it read it, so after a save in Altium or
KiCad the board and results on screen are for the older design. When a
design is loaded the files it came from are recorded (path -> modified time
and size). Whenever FYTA comes back to the front those files are looked at
again, off the GUI thread, and if any differ a chip appears at the
right-hand end of the menu bar and a toast says so::

    File  View  Reports  Help                          DESIGN CHANGED  Reload

A click reloads the design (File > Reload Design). The chip is FYPA's
(``fypa/viewer/design_watch.py`` at commit 9a991e6, AGPL-3.0-or-later; see
NOTICE); the record of files is FYTA's own, for the design kinds it opens.
"""
from __future__ import annotations

import logging
import re
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QWidget

from fyta.viewer.fypa_copies.theme import _T

_log = logging.getLogger(__name__)

#: How many file names the chip's tooltip lists before "and N more".
_MAX_NAMES = 6


def design_source_files(path: str | Path) -> list[Path]:
    """The files a design is read from: an Altium project and every
    document it lists (or a lone board), or a KiCad board with its project
    and schematic sheets beside it."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".fyta", ".heta"):
        # An imported Gerber design: its Gerber files, not the .fyta (which
        # every setup change rewrites).
        from fyta.importers.gerber.design import gerber_source_files
        return sorted(gerber_source_files(p), key=lambda q: str(q).lower())
    files = {p}
    if suffix == ".prjpcb":
        for ext in (".PrjPcbStructure", ".Annotation", ".PrjPcbVariants"):
            files.add(p.with_suffix(ext))
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            text = ""
        for m in re.finditer(r"^\s*DocumentPath\s*=\s*(.+?)\s*$", text, re.MULTILINE):
            files.add((p.parent / m.group(1)).resolve())
    elif suffix in (".kicad_pcb", ".kicad_pro"):
        board = p.with_suffix(".kicad_pcb")
        files |= {board, p.with_suffix(".kicad_pro")}
        files |= set(p.parent.glob("*.kicad_sch"))
    return sorted(files, key=lambda q: str(q).lower())


def _stat(p: Path) -> tuple[float, int] | None:
    try:
        st = p.stat()
    except OSError:
        return None
    return (st.st_mtime, st.st_size)


def snapshot(path: str | Path) -> dict[str, tuple[float, int] | None]:
    """``{file: (modified time, size)}`` for the design's files now (``None``
    for a listed file that is missing)."""
    return {str(f): _stat(f) for f in design_source_files(path)}


def changed_design_files(baseline: dict, path: str | Path) -> list[str]:
    """Names of the design's files that differ from *baseline*: modified,
    added or removed. Empty when nothing changed, and when it can't be
    told (no record, or the design itself is not reachable)."""
    if not baseline or not Path(path).exists():
        return []
    now = snapshot(path)
    changed = [p for p in set(baseline) | set(now) if baseline.get(p) != now.get(p)]
    return sorted({Path(p).name for p in changed}, key=str.lower)


def design_changed_tooltip(names) -> str:
    names = list(names)
    shown = ", ".join(names[:_MAX_NAMES])
    if len(names) > _MAX_NAMES:
        shown += f" and {len(names) - _MAX_NAMES} more"
    return ("Changed on disk since FYTA read the design: "
            f"{shown}.\nThe board and results on screen are for the design as it was "
            "read. Click to read it again (File > Reload Design); results are cleared.")


class DesignChangedChip(QWidget):
    """"DESIGN CHANGED  Reload" on the menu bar; hidden while the design on
    disk is the one FYTA read. :attr:`reload_requested` on a click."""

    reload_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("fysaDesignChangedChip")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 2, 6, 2)
        lay.setSpacing(6)
        self._caption = QLabel("DESIGN CHANGED", self)
        cap_font = QFont(self.font())
        cap_font.setPointSizeF(7.0)
        cap_font.setBold(True)
        cap_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.0)
        self._caption.setFont(cap_font)
        self._action = QLabel("Reload", self)
        act_font = QFont(self.font())
        act_font.setBold(True)
        self._action.setFont(act_font)
        for w in (self._caption, self._action):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            lay.addWidget(w, 0, Qt.AlignmentFlag.AlignVCenter)
        self._names: tuple[str, ...] = ()
        self.setVisible(False)

    def file_names(self) -> tuple[str, ...]:
        return self._names

    def set_files(self, names) -> None:
        self._names = tuple(names)
        self.setToolTip(design_changed_tooltip(self._names) if self._names else "")
        self.restyle()
        self.setVisible(bool(self._names))

    def restyle(self) -> None:
        t = _T()
        warn = t["warn"]
        self._caption.setStyleSheet(f"QLabel {{ color: {warn}; }}")
        self._action.setStyleSheet(f"QLabel {{ color: {warn}; }}")
        self.setStyleSheet(
            f"QWidget#fysaDesignChangedChip {{ border: 1px solid {warn};"
            f" border-radius: 3px; background: transparent; }}"
            f"QWidget#fysaDesignChangedChip:hover {{ background: {t['bg_hover']}; }}")
        self.adjustSize()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt name
        if event.button() == Qt.MouseButton.LeftButton:
            self.reload_requested.emit()
            event.accept()
            return
        super().mousePressEvent(event)


class _CheckSignaller(QObject):
    done = Signal(int, object)      # (check number, changed file names)


class DesignWatch(QObject):
    """The window's side: record on load, check on return to the front."""

    def __init__(self, window, on_reload) -> None:
        super().__init__(window)
        self._window = window
        self._on_reload = on_reload
        self._path: Path | None = None
        self._baseline: dict = {}
        self._check_no = 0
        self.changed: tuple[str, ...] = ()
        self.chip: DesignChangedChip | None = None
        self._signaller = _CheckSignaller(self)
        self._signaller.done.connect(self._on_done, Qt.ConnectionType.QueuedConnection)
        app = QApplication.instance()
        if app is not None and hasattr(app, "applicationStateChanged"):
            app.applicationStateChanged.connect(self._on_app_state)  # ty: ignore[unresolved-attribute]

    def record(self, path: str | Path) -> None:
        """The design as just read."""
        self._path = Path(path)
        self._baseline = snapshot(path)
        self._set(())

    def check(self) -> None:
        """Compare the files with the record, off the GUI thread."""
        self._check_no += 1
        if self._path is None or not self._baseline:
            self._set(())
            return
        path, baseline, no = self._path, dict(self._baseline), self._check_no
        sig = self._signaller

        def work() -> None:
            try:
                names = changed_design_files(baseline, path)
            except Exception:  # noqa: BLE001 - a hint, never an error
                _log.debug("design-changed check failed", exc_info=True)
                return
            try:
                sig.done.emit(no, names)
            except RuntimeError:        # the window went away meanwhile
                pass

        threading.Thread(target=work, name="fyta-design-watch", daemon=True).start()

    def _on_app_state(self, state) -> None:
        if state == Qt.ApplicationState.ApplicationActive:
            self.check()

    def _on_done(self, no: int, names) -> None:
        if no == self._check_no:
            self._set(tuple(names or ()))

    def _set(self, names: tuple[str, ...]) -> None:
        newly = bool(names) and not self.changed
        self.changed = names
        self._sync_chip()
        if newly:
            try:
                self._window.notify("The design changed on disk - File > Reload Design "
                                    "reads it again.", 15000)
            except RuntimeError:
                pass

    def _sync_chip(self) -> None:
        if self.chip is None:
            if not self.changed:
                return
            self.chip = DesignChangedChip(self._window.menuBar())
            self.chip.reload_requested.connect(self._on_reload)
        self.chip.set_files(self.changed)
        self.position()

    def position(self) -> None:
        """At the right-hand end of the menu bar."""
        chip = self.chip
        if chip is None or chip.isHidden():
            return
        try:
            mb = self._window.menuBar()
            chip.adjustSize()
            h = min(chip.sizeHint().height(), max(1, mb.height() - 2))
            w = chip.sizeHint().width()
            chip.resize(w, h)
            chip.move(max(0, mb.width() - w - 8), max(0, (mb.height() - h) // 2))
            chip.raise_()
        except RuntimeError:
            pass
