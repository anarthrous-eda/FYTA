"""Help > About FYTA and the links to the website, shared by the main window
and the launcher."""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from PySide6.QtCore import QUrl
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import QMenu, QMessageBox, QWidget

from fyta import __version__
from fyta.viewer.plain_text import plain

#: FYTA's page on the website, its documentation there, and the source code.
WEBSITE_URL = "https://anarthrous-eda.github.io/fyta/"
WEBSITE_DOCS_URL = "https://anarthrous-eda.github.io/fyta/docs/"
GITHUB_URL = "https://github.com/anarthrous-eda/FYTA"


def open_web_page(parent: QWidget | None, url: str) -> None:
    """Open *url* in the default browser; show the address if that fails."""
    if not QDesktopServices.openUrl(QUrl(url)):
        QMessageBox.warning(
            parent, "Open web page",
            plain(f"Couldn't open the web browser.\n\nThe address is:\n{url}"))


def add_website_actions(menu: QMenu, window: QWidget) -> None:
    """Add "FYTA website" and "Online documentation" to a Help menu, and a
    separator below them."""
    for label, url in (("FYTA &website", WEBSITE_URL),
                       ("Online &documentation", WEBSITE_DOCS_URL)):
        act = QAction(label, window)
        act.setToolTip(plain(f"Open {url} in your web browser"))
        act.triggered.connect(lambda _checked=False, u=url: open_web_page(window, u))
        menu.addAction(act)
    menu.addSeparator()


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
        f"<a href='{WEBSITE_URL}'>{WEBSITE_URL}</a><br>"
        f"<a href='{GITHUB_URL}'>{GITHUB_URL}</a><br><br>"
        "Free software under the GNU AGPL v3 or later. Contains code from FYPA and "
        "FYSA; see NOTICE.")


def show_about(parent: QWidget | None) -> None:
    QMessageBox.about(parent, "About FYTA", about_text())
