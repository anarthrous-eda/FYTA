"""The heading names Import Part Data reads a sheet by: for each parameter,
the list of headings its column may go by.

One :class:`HeadingNamesEditor` is on the Settings tab's Part import page and another is the
window Import Part Data opens (:class:`HeadingNamesDialog`); both edit the
same saved lists (:mod:`fyta.viewer.prefs`) and follow each other. A heading
may belong to one parameter only, so adding one another parameter has is
refused, naming the parameter that has it.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from fyta.importers.part_data import PARAM, PARAMS, default_headings, heading_owner
from fyta.viewer.fypa_copies.string_list_editor import StringListEditor
from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.plain_text import plain
from fyta.viewer.prefs import (
    add_import_headings_listener,
    load_import_headings,
    save_import_headings,
)


class HeadingNamesEditor(QWidget):
    """The parameters on the left, the chosen one's headings on the right
    (the IC designators' list control)."""

    #: The lists changed here (already saved).
    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._headings = load_import_headings()
        self._saving = False
        t = _T()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.params = QListWidget()
        self.params.setFixedWidth(150)
        self.params.setStyleSheet(
            f"QListWidget {{ background-color: {t['bg_input']};"
            f"  border: 1px solid {t['border']}; }}"
            f"QListWidget::item:selected {{ background-color: {t['bg_selection']}; }}")
        self.stack = QStackedWidget()
        self.editors: dict[str, StringListEditor] = {}
        for p in PARAMS:
            self.params.addItem(p.label)
            page = QWidget()
            pl = QVBoxLayout(page)
            pl.setContentsMargins(0, 0, 0, 0)
            tip = QLabel(p.tip)
            tip.setWordWrap(True)
            tip.setStyleSheet(f"QLabel {{ color: {t['fg_label']}; }}")
            pl.addWidget(tip)
            ed = StringListEditor(self._headings[p.key], defaults=p.headings,
                                  placeholder=f"Heading, e.g. {p.headings[0]}", parent=page)
            ed.list.setMinimumHeight(120)
            ed.list.setMaximumHeight(200)
            ed.changed.connect(lambda items, key=p.key: self._on_edited(key, items))
            self.editors[p.key] = ed
            pl.addWidget(ed, 0, Qt.AlignmentFlag.AlignLeft)
            pl.addStretch(1)
            self.stack.addWidget(page)
        row.addWidget(self.params, 0, Qt.AlignmentFlag.AlignTop)
        row.addWidget(self.stack, 1)
        lay.addLayout(row)
        self.warning = QLabel("")
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet(f"QLabel {{ color: {t['warn_fg']}; }}")
        self.warning.setVisible(False)
        lay.addWidget(self.warning)
        foot = QHBoxLayout()
        self.reset_all = QPushButton("Reset All to Defaults")
        self.reset_all.setToolTip("Every parameter's headings back to the built-in lists")
        self.reset_all.clicked.connect(self._on_reset_all)
        foot.addWidget(self.reset_all)
        foot.addStretch(1)
        lay.addLayout(foot)
        self.params.currentRowChanged.connect(self._on_param)
        self.params.setCurrentRow(0)
        self.params.setFixedHeight(
            self.params.sizeHintForRow(0) * len(PARAMS) + 2 * self.params.frameWidth() + 4)
        add_import_headings_listener(self._on_saved_elsewhere)

    # --- public ---------------------------------------------------------------------

    def headings(self) -> dict[str, list[str]]:
        return {k: list(v) for k, v in self._headings.items()}

    def select(self, key: str) -> None:
        """Show parameter *key*'s list."""
        for i, p in enumerate(PARAMS):
            if p.key == key:
                self.params.setCurrentRow(i)

    def add(self, key: str, heading: str) -> bool:
        """Add *heading* to parameter *key* as if typed; False (with the
        warning shown) when another parameter has it."""
        ed = self.editors[key]
        ed.add_edit.setText(heading)
        ed._add_from_edit()
        return heading in self._headings[key]

    # --- internals ------------------------------------------------------------------

    def _on_param(self, row: int) -> None:
        self.stack.setCurrentIndex(max(row, 0))
        self._warn("")

    def _warn(self, text: str) -> None:
        self.warning.setText(plain(text))
        self.warning.setVisible(bool(text))

    def _on_edited(self, key: str, items: list[str]) -> None:
        """A list changed: keep only the headings no other parameter has,
        saying which were refused, and save."""
        kept, refused = [], []
        for h in items:
            owner = heading_owner(self._headings, h, but=key)
            if owner is None:
                kept.append(h)
            else:
                refused.append(f"'{h}' is already a heading of {PARAM[owner].label}")
        if refused:
            self.editors[key].set_items(kept)
            self._warn("; ".join(refused) + ". A heading can belong to one parameter "
                       "only: remove it there first.")
        else:
            self._warn("")
        self._headings[key] = kept
        self._save()

    def _on_reset_all(self) -> None:
        self._headings = default_headings()
        for key, ed in self.editors.items():
            ed.set_items(self._headings[key])
        self._warn("")
        self._save()

    def _save(self) -> None:
        self._saving = True
        try:
            save_import_headings(self._headings)
        finally:
            self._saving = False
        self.changed.emit()

    def _on_saved_elsewhere(self) -> None:
        if self._saving:
            return
        self._headings = load_import_headings()
        for key, ed in self.editors.items():
            ed.set_items(self._headings[key])


HELP_TEXT = ("The headings each value's column may go by in a spreadsheet you import. Case, "
             "spaces and punctuation are ignored, and a unit in brackets is read as the "
             "column's unit (Power (mW)). A heading can belong to one parameter only. "
             "The Part number list is also the component parameters a part's number is "
             "read from in the design, top to bottom, first match wins.")


class HeadingNamesDialog(QDialog):
    """The heading names, from the import window."""

    def __init__(self, parent: QWidget | None = None, select: str | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import Heading Names")
        lay = QVBoxLayout(self)
        note = QLabel(HELP_TEXT + " The same lists are on Settings > Part import.")
        note.setWordWrap(True)
        lay.addWidget(note)
        self.editor = HeadingNamesEditor(self)
        if select:
            self.editor.select(select)
        lay.addWidget(self.editor, 1)
        foot = QHBoxLayout()
        foot.addStretch(1)
        close = QPushButton("Close")
        close.setDefault(True)
        close.clicked.connect(self.accept)
        foot.addWidget(close)
        lay.addLayout(foot)
        self.resize(560, 470)
