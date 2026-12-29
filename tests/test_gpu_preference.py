"""An installed FYTA asks Windows for the fast graphics card."""
from __future__ import annotations

import sys
import uuid

import pytest

from fyta import gpu_preference
from fyta.gpu_preference import prefer_fast_card, with_fast_card


def test_a_choice_of_graphics_card_in_windows_is_left_alone():
    assert with_fast_card(None) == "GpuPreference=2;"
    assert with_fast_card("AppStatus=4;") == "AppStatus=4;GpuPreference=2;"
    assert with_fast_card("GpuPreference=1;") is None


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows setting")
def test_only_an_installed_fyta_saves_the_preference(monkeypatch):
    import winreg
    path = rf"Software\FYTA-test-{uuid.uuid4().hex}"
    monkeypatch.setattr(gpu_preference, "_KEY", path)

    def saved() -> str | None:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path) as key:
                return str(winreg.QueryValueEx(key, sys.executable)[0])
        except FileNotFoundError:
            return None

    try:
        prefer_fast_card()
        assert saved() is None              # run from source: Python's own setting
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        prefer_fast_card()
        assert saved() == "GpuPreference=2;"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path, 0, winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, sys.executable, 0, winreg.REG_SZ, "GpuPreference=1;")
        prefer_fast_card()
        assert saved() == "GpuPreference=1;"
    finally:
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, path)
        except FileNotFoundError:
            pass
