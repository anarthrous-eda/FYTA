"""The Stackup tab on several plies at once, on a copy of the public Altium
internal_test_design (a symmetric nine-ply stack: soldermask, four coppers, three
dielectrics), off screen: the key selecting a kind's plies or those that
differ from their mirror, an edit of one selected ply going to them all,
Auto mirror, and the table keeping a selection of several on a plain click."""
from __future__ import annotations

import os
import shutil

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests.conftest import INTERNAL_TEST_DESIGN  # noqa: E402


@pytest.fixture(scope="module")
def qapp(tmp_path_factory):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                      str(tmp_path_factory.mktemp("qsettings")))
    app = QApplication.instance() or QApplication([])
    from fyta.viewer.prefs import save_show_setup_chooser
    save_show_setup_chooser(False)
    yield app


@pytest.fixture(scope="module")
def window(qapp, tmp_path_factory):
    from fyta.viewer.window import FytaWindow
    d = tmp_path_factory.mktemp("internal_test_design")
    for f in INTERNAL_TEST_DESIGN.parent.iterdir():
        if f.is_file():
            shutil.copy(f, d / f.name)
    w = FytaWindow()
    w.show()
    w.open_design(d / INTERNAL_TEST_DESIGN.name)
    assert w.wait_loaded(120000) and w.board is not None
    yield w
    w.editor._baseline = None
    w.close()


@pytest.fixture
def tab(window):
    """The Stackup tab, filled, and put back as it was afterwards."""
    from fyta.viewer.setup_tabs import AUTO_MIRROR_KEY
    st = window.stackup_tab
    st.fill()
    yield st
    window.project.ply_materials.clear()
    window.project.viewer_settings.pop(AUTO_MIRROR_KEY, None)
    st._on_reset()
    st.fill()


def _rows(st, kind: str) -> set[int]:
    from fyta.viewer.stackup_view import KIND_ROLE
    return {r for r in range(st.table.rowCount())
            if st.table.item(r, st.C_PLY).data(KIND_ROLE) == kind}


def _names(st) -> list[str]:
    return [st.table.item(r, st.C_PLY).text() for r in range(st.table.rowCount())]


def _message(window) -> str:
    return window.statusBar().currentMessage()


def test_the_stack(tab):
    assert len(_rows(tab, "dielectric")) == 3 and len(_rows(tab, "copper")) == 4
    assert len(_rows(tab, "soldermask")) == 2 and tab.table.rowCount() == 9


def test_key_selects_a_kind(tab):
    """A click selects the kind's plies and draws the entry selected; again
    clears; Ctrl adds a kind or takes it out. The cross-section follows."""
    from fyta.viewer.stackup_view import ASYM_KEY
    t, key = tab.table, tab.key
    diel, cu = _rows(tab, "dielectric"), _rows(tab, "copper")
    assert ASYM_KEY not in key._available and "soldermask" in key._available
    key.picked.emit("dielectric", False)
    assert t.selected_rows() == diel and tab.section._selected == diel
    assert key._active == {"dielectric"}
    key.picked.emit("dielectric", False)
    assert t.selected_rows() == set() and not key._active
    key.picked.emit("dielectric", False)
    key.picked.emit("copper", True)
    assert t.selected_rows() == diel | cu and key._active == {"dielectric", "copper"}
    key.picked.emit("copper", True)
    assert t.selected_rows() == diel
    # A plain click on another kind's entry selects that kind alone.
    key.picked.emit("copper", True)
    key.picked.emit("soldermask", False)
    assert t.selected_rows() == _rows(tab, "soldermask")
    # Ctrl-click in the cross-section adds a ply or takes it out.
    tab.section.plyToggled.emit(2)
    assert 2 in t.selected_rows()
    tab.section.plyToggled.emit(2)
    assert 2 not in t.selected_rows()


def test_material_on_several(tab, window):
    """A material chosen on one selected ply goes to every one, with one
    save, and the selection outlives the refill; copper in the selection
    keeps its conductor and is said to."""
    from fyta.viewer.stackup_view import CHOICE_ROLE
    t, names = tab.table, _names(tab)
    diel, sm = _rows(tab, "dielectric"), _rows(tab, "soldermask")
    saves = []

    def saved() -> None:
        saves.append(1)
    tab.changed.connect(saved)
    try:
        tab.key.picked.emit("dielectric", False)
        tab.key.picked.emit("soldermask", True)
        d = min(diel)
        t.item(d, tab.C_MAT).setData(CHOICE_ROLE, "Isola 370HR")
        assert set(window.project.ply_materials) == {names[r] for r in diel | sm}
        assert len(saves) == 1 and t.selected_rows() == diel | sm
        assert "Material set on 5 plies" in _message(window)
        tab.key.picked.emit("copper", True)
        t.item(d, tab.C_MAT).setData(CHOICE_ROLE, tab.DEFAULT)
        assert not window.project.ply_materials
        assert "4 copper plies left as they were" in _message(window)
    finally:
        tab.changed.disconnect(saved)


def test_same_choice_then_wider(tab, window):
    """Choosing what a ply already has changes nothing, and choosing it again
    for a wider selection still counts."""
    from PySide6.QtWidgets import QApplication

    from fyta.viewer.stackup_view import CHOICE_ROLE
    t, names = tab.table, _names(tab)
    diel = _rows(tab, "dielectric")
    d = min(diel)
    tab.table_select(d)
    t.item(d, tab.C_MAT).setData(CHOICE_ROLE, "Isola 370HR")
    assert set(window.project.ply_materials) == {names[d]}
    t.item(d, tab.C_MAT).setData(CHOICE_ROLE, "Isola 370HR")
    QApplication.processEvents()            # the refill a change of nothing asks for
    tab.key.picked.emit("dielectric", False)
    t.item(d, tab.C_MAT).setData(CHOICE_ROLE, "Isola 370HR")
    assert set(window.project.ply_materials) == {names[r] for r in diel}


def test_thickness_and_reset_on_several(tab, window):
    from fyta.viewer.stackup_view import EDITED_ROLE
    t, names = tab.table, _names(tab)
    cu = _rows(tab, "copper")
    tab.key.picked.emit("copper", False)
    t.item(min(cu), tab.C_TH).setText("0.07")
    ov = window.project.stackup_overrides
    assert {names[r] for r in cu} == set(ov)
    assert all(ov[names[r]]["thickness_mm"] == pytest.approx(0.07) for r in cu)
    assert all(t.item(r, tab.C_TH).data(EDITED_ROLE) for r in cu)
    assert "Thickness set on 4 plies" in _message(window)
    assert "Symmetric" in tab.t_symmetry.value.text()
    # ↺ on any one of them puts the design's back on all of them.
    tab._reset_row(max(cu))
    assert not window.project.stackup_overrides
    assert "Design thickness put back on 4 plies" in _message(window)


def test_key_selects_the_asymmetric(tab, window):
    from fyta.viewer.stackup_view import ASYM_KEY
    t = tab.table
    cu = sorted(_rows(tab, "copper"))
    tab.table_select(cu[0])
    t.item(cu[0], tab.C_TH).setText("0.07")
    assert set(window.project.stackup_overrides) == {_names(tab)[cu[0]]}
    assert ASYM_KEY in tab.key._available
    tab.key.picked.emit(ASYM_KEY, False)
    assert t.selected_rows() == {cu[0], cu[-1]} and tab.key._active == {ASYM_KEY}
    tab._on_reset()
    assert ASYM_KEY not in tab.key._available


def test_auto_mirror(tab, window):
    """Kept with the project; a change goes to the mirror ply too, a ↺ as
    well; the middle ply has no mirror; with several selected each one's
    mirror joins."""
    from fyta.viewer.setup_tabs import AUTO_MIRROR_KEY
    from fyta.viewer.stackup_view import CHOICE_ROLE
    t, names, n = tab.table, _names(tab), tab.table.rowCount()
    ov = window.project.stackup_overrides
    tab.mirror_btn.setChecked(True)
    assert window.project.viewer_settings[AUTO_MIRROR_KEY] is True
    tab.table_select(1)
    t.item(1, tab.C_TH).setText("0.07")
    assert set(ov) == {names[1], names[n - 2]}
    assert "Symmetric" in tab.t_symmetry.value.text()
    tab._reset_row(n - 2)
    assert not ov
    # The middle ply has no mirror.
    mid = n // 2
    tab.table_select(mid)
    t.item(mid, tab.C_TH).setText("0.5")
    assert set(ov) == {names[mid]}
    tab._on_reset()
    # A material, with the top half's dielectrics selected.
    tab.table.select_rows({2, mid}, 2)
    t.item(2, tab.C_MAT).setData(CHOICE_ROLE, "Isola 370HR")
    assert set(window.project.ply_materials) == {names[2], names[mid], names[n - 3]}
    # Off again, and the button follows the project on a refill.
    tab.mirror_btn.setChecked(False)
    assert AUTO_MIRROR_KEY not in window.project.viewer_settings
    window.project.viewer_settings[AUTO_MIRROR_KEY] = True
    tab.fill()
    assert tab.mirror_btn.isChecked()
    window.project.viewer_settings.pop(AUTO_MIRROR_KEY)
    tab.fill()
    assert not tab.mirror_btn.isChecked()


def test_mirror_of_another_kind_left_alone(tab, window):
    """A mirror ply of another kind is not changed, and the status bar says
    so (faked: the internal_test_design's stack is symmetric in kind)."""
    from types import SimpleNamespace
    n = tab.table.rowCount()
    real = tab._plies
    tab.mirror_btn.setChecked(True)
    try:
        tab._plies = [SimpleNamespace(name=p.name, kind=p.kind) for p in real]
        tab._plies[-1] = SimpleNamespace(name=real[-1].name, kind="copper")
        tab.table_select(0)
        rows, skipped = tab._targets(0)
        assert rows == [0] and skipped == [(0, n - 1)]
        tab._report("Thickness set on", 1, skipped)
        assert (f"{real[-1].name}, the mirror of {real[0].name}, is copper, not "
                "soldermask: left as it was." in _message(window))
    finally:
        tab._plies = real


def test_ply_table_keeps_a_selection_of_several(qapp):
    """A plain click inside a selection of several keeps it (and a
    double-click there opens the editor); Ctrl-click takes a row out; a
    plain click outside selects that row alone."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QTableWidgetItem

    from fyta.viewer.stackup_view import PlyTable
    t = PlyTable(6, 3)
    for r in range(6):
        for c in range(3):
            t.setItem(r, c, QTableWidgetItem(f"{r},{c}"))
    t.resize(400, 300)
    t.show()
    QTest.qWaitForWindowExposed(t)
    vp, left = t.viewport(), Qt.MouseButton.LeftButton
    none, ctrl = Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ControlModifier

    def at(row):
        return t.visualRect(t.model().index(row, 1)).center()
    t.select_rows({1, 3, 5}, 1)
    QTest.mouseClick(vp, left, none, at(3))
    assert t.selected_rows() == {1, 3, 5} and t.currentRow() == 3
    QTest.mouseClick(vp, left, none, at(5))
    QTest.mouseDClick(vp, left, none, at(5))
    assert t.state() == t.State.EditingState and t.selected_rows() == {1, 3, 5}
    QTest.keyClick(t.focusWidget(), Qt.Key.Key_Escape)
    QTest.mouseClick(vp, left, ctrl, at(3))
    assert t.selected_rows() == {1, 5}
    QTest.mouseClick(vp, left, none, at(2))
    assert t.selected_rows() == {2}
    t.close()


def test_kind_key_clicks(qapp):
    """Each entry of the key is a button: a click emits its key and whether
    Ctrl was held; an entry with no plies does nothing."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from fyta.viewer.stackup_view import ASYM_KEY, KindKey
    key = KindKey()
    key.resize(key.minimumWidth(), key.height())
    key.show()
    QTest.qWaitForWindowExposed(key)
    got = []
    key.picked.connect(lambda k, add: got.append((k, add)))
    key.set_state(set(), {"copper", "dielectric", "soldermask"})
    where = {k: whole.center() for k, _n, _b, whole in key._layout(key.fontMetrics())}
    left = Qt.MouseButton.LeftButton
    QTest.mouseClick(key, left, Qt.KeyboardModifier.NoModifier, where["dielectric"])
    QTest.mouseClick(key, left, Qt.KeyboardModifier.ControlModifier, where["copper"])
    QTest.mouseClick(key, left, Qt.KeyboardModifier.NoModifier, where[ASYM_KEY])
    assert got == [("dielectric", False), ("copper", True)]
    assert key.tip(ASYM_KEY) == "Every ply matches its mirror"
    assert "every soldermask ply" in key.tip("soldermask")
    key.close()


def test_toggle_switch(qapp):
    """The switch and its words are one button: a click on either flips it,
    and so does Space with the focus on it."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from fyta.viewer.toggle_switch import ToggleSwitch
    sw = ToggleSwitch("Auto mirror")
    sw.resize(sw.sizeHint())
    sw.show()
    QTest.qWaitForWindowExposed(sw)
    assert sw.isCheckable() and not sw.isChecked()
    assert sw.sizeHint().width() > sw.fontMetrics().horizontalAdvance("Auto mirror")
    flips = []
    sw.toggled.connect(flips.append)
    left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    mid = sw.height() // 2
    QTest.mouseClick(sw, left, none, QPoint(sw.PAD + 4, mid))                  # the track
    QTest.mouseClick(sw, left, none, QPoint(sw.width() - sw.PAD - 4, mid))     # the words
    sw.setFocus()
    QTest.keyClick(sw, Qt.Key.Key_Space)
    assert flips == [True, False, True] and sw.isChecked()
    sw.grab()                                                                  # paints
    sw.close()
