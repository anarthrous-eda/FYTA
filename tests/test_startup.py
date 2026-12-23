# Adapted from FYPA (github.com/anarthrous-eda/FYPA) tests/test_startup.py at commit
# db028e9, with names and the ways into a design changed for FYTA.
# AGPL-3.0-or-later; see NOTICE.
"""The launcher opens before the board window and the solver are loaded
(:mod:`fyta.startup`), and everything that needs them waits for them."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from fyta import startup  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

# Runs the real start-up in a process of its own (this one has everything
# imported already) and reports what it saw. Settings go to an INI file.
_RUN = """
import json, sys
from PySide6 import QtCore
real = QtCore.QSettings
class Settings(real):
    def __init__(self, *a):
        super().__init__(sys.argv[2], real.Format.IniFormat)
QtCore.QSettings = Settings
from pathlib import Path
from fyta import startup
from fyta.viewer import app, launcher
heavy = ("numpy", "scipy", "shapely", "matplotlib", "OpenGL", "fyta.board",
         "fyta.cli", "fyta.viewer.window")
seen = {}
show = launcher.LauncherWindow.show
def shown(self):
    show(self)
    seen["at_show"] = [m for m in heavy if m in sys.modules]
    def use():
        if sys.argv[1] == "open":
            import fyta.viewer
            class Window:
                def show(self): pass
                def open_design(self, path, clean=False):
                    seen["opened"] = [str(path), clean]
            startup.finish_loading()
            fyta.viewer.window.FytaWindow = Window
            self.open_design(Path("board.kicad_pcb"), clean=True)
        elif sys.argv[1] == "exit":
            launcher._main_windows(QtWidgets.QApplication.instance())
        elif sys.argv[1] == "quit":
            self.close()
            return
        elif startup._thread is not None:
            QtCore.QTimer.singleShot(50, use)
            return
        seen["missing"] = [m for m in heavy if m not in sys.modules]
        self.close()
    # Just after the load has begun.
    QtCore.QTimer.singleShot(app._LOAD_DELAY_MS + 30, use)
from PySide6 import QtWidgets
launcher.LauncherWindow.show = shown
seen["exit"] = startup.show_launcher()
seen["load_error"] = repr(startup.load_error)
print(json.dumps(seen))
"""


@pytest.mark.parametrize("use", ["wait", "open", "exit", "quit"])
def test_launcher_opens_before_the_rest_is_loaded(tmp_path, use):
    out = subprocess.run(
        [sys.executable, "-c", _RUN, use, str(tmp_path / "s.ini")],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=120,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen",
             "LOCALAPPDATA": str(tmp_path)})
    assert out.returncode == 0, out.stderr
    seen = json.loads(out.stdout.splitlines()[-1])
    assert seen["exit"] == 0
    assert seen["at_show"] == []
    assert seen["load_error"] == "None"
    if use != "quit":
        assert seen["missing"] == []
    if use == "open":
        assert seen["opened"] == ["board.kicad_pcb", True]


def test_finish_loading_without_a_load_does_nothing():
    startup.finish_loading()


def test_packaged_build_keeps_the_font_list(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("MPLCONFIGDIR", "temporary")
    startup.keep_matplotlib_cache()
    assert os.environ["MPLCONFIGDIR"] == "temporary"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    startup.keep_matplotlib_cache()
    assert Path(os.environ["MPLCONFIGDIR"]) == tmp_path / "FYTA" / "matplotlib"


def test_card_pictures_match_their_svgs():
    from PySide6.QtGui import QImage

    from fyta.viewer import assets
    for name, width in assets.CARD_ART_WIDTHS.items():
        image = QImage(str((assets.ASSETS / name).with_suffix(".png")))
        assert image.width() == width * assets.CARD_ART_SCALE, name
        assert image.text(assets.CARD_ART_HASH_KEY) == assets.card_art_hash(
            assets.ASSETS / name), f"{name} changed: run tools/build_card_art.py"
