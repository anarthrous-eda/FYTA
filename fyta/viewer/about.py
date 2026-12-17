"""Help > About FYTA, shared by the main window and the launcher."""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from PySide6.QtWidgets import QMessageBox, QWidget

from fyta import __version__


def altium_monkey_version() -> str:
    """The altium_monkey release FYTA reads Altium designs with.

    Read from the package metadata, which the packaged build copies
    (packaging/FYTA.spec), because importing altium_monkey to ask it takes
    seconds.
    """
    try:
        return version("altium-monkey")
    except PackageNotFoundError:
        return "unknown"


def about_text() -> str:
    return (
        f"<b>FYTA</b> {__version__} - FEM Ψ-parameter Thermal Analyser<br>"
        "PCB thermal analysis for Altium, KiCad, Allegro and Gerber designs.<br><br>"
        f"Altium designs are read with altium_monkey {altium_monkey_version()}.<br><br>"
        "Free software under the GNU AGPL v3 or later. Contains code from FYPA and "
        "FYSA; see NOTICE.")


def show_about(parent: QWidget | None) -> None:
    QMessageBox.about(parent, "About FYTA", about_text())
