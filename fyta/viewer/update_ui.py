# Adapted from FYPA (github.com/anarthrous-eda/FYPA) fypa/viewer/update_ui.py,
# from the feature/velopack-installer working tree based on commit 31298a6 (not
# committed there yet), for FYTA's windows, background work and Settings
# layout.
# AGPL-3.0-or-later; see NOTICE.
"""The user interface of :mod:`fyta.updates`: the automatic check, Help >
Check for updates, the update prompt and the Updates settings.

Nothing is installed without a click on "Update and restart", and never while
work could be lost: see :meth:`UpdateSession._install`.
"""
from __future__ import annotations

import concurrent.futures.thread
import logging
import queue
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressDialog,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from fyta import update_guard, updates
from fyta.viewer import prefs

log = logging.getLogger(__name__)

_FIRST_CHECK_MS = 8_000
_RETRY_PROMPT_MS = 5_000
_CHECK_INTERVAL_S = 24 * 3600
_POLL_MS = 100
_NOTES_LIMIT = 20_000
#: How long threads that are ending may take once the windows are closed.
_SETTLE_S = 15.0
_CHECK_THREAD = "FYTA update check"

UPDATE, LATER, SKIP = "update", "later", "skip"


def _size_text(size: int) -> str:
    if size < 1_000_000:
        return f"{max(1, round(size / 1000))} KB"
    return f"{round(size / 1_000_000)} MB"


def _alive(widget: QWidget | None) -> QWidget | None:
    """*widget*, unless Qt has deleted it."""
    try:
        if widget is not None:
            widget.isVisible()
        return widget
    except RuntimeError:
        return None


class UpdatePrompt(QDialog):
    """A newer version is available: update, later or skip it. Closing the
    window means later. For an older version (a change of channel) the
    choices are to go back to it or not."""

    def __init__(self, parent: QWidget | None, update: updates.Update,
                 channel: updates.Channel) -> None:
        super().__init__(parent)
        self.choice = LATER
        self.setWindowTitle("Go back to an older version?" if update.is_downgrade
                            else "Update available")
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        if update.is_downgrade:
            text = (f"The newest version on the {channel.label} channel is "
                    f"{update.version}. It is older than the version you have, "
                    f"{update.installed}.\n\nProjects saved with "
                    f"{update.installed} may not open fully in {update.version}.")
        else:
            text = (f"FYTA {update.version} is available. You have "
                    f"{update.installed}.")
        # Plain text everywhere: the version and the notes come from the
        # network, so no markup, link or image in them may do anything.
        self.summary = QLabel(text)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.size_label = QLabel(
            f"Channel: {channel.label}. Download: {_size_text(update.download_size)}.")
        self.size_label.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.size_label)
        self.notes = QPlainTextEdit()
        self.notes.setReadOnly(True)
        self.notes.setAccessibleName("Release notes")
        notes = update.notes.strip()
        if len(notes) > _NOTES_LIMIT:
            notes = notes[:_NOTES_LIMIT] + "\n…"
        self.notes.setPlainText(notes or "This version has no release notes.")
        layout.addWidget(self.notes, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        if update.is_downgrade:
            choices = ((f"Keep {update.installed}", LATER),
                       (f"Go back to {update.version}", UPDATE))
        else:
            choices = (("Skip this version", SKIP), ("Later", LATER),
                       ("Update and restart", UPDATE))
        self.buttons: dict[str, QPushButton] = {}
        for label, choice in choices:
            button = QPushButton(label)
            button.clicked.connect(lambda _=False, c=choice: self._choose(c))
            row.addWidget(button)
            self.buttons[choice] = button
        default = LATER if update.is_downgrade else UPDATE
        for choice, button in self.buttons.items():
            button.setAutoDefault(choice == default)
            button.setDefault(choice == default)
        layout.addLayout(row)
        self.resize(560, 380)

    def _choose(self, choice: str) -> None:
        self.choice = choice
        self.accept()


#: Threads whose work nobody would miss: they only load code ahead of a run
#: (:mod:`fyta.cfd.warmup`) or look for changed design files.
_HARMLESS = ("fyta-air-load", "fyta-design-watch")


def _window_work(window: QWidget) -> str:
    """What *window* is busy with, or ``""``."""
    scenarios = getattr(window, "scenarios_tab", None)
    for busy, what in (
            (getattr(window, "_solve_thread", None), "a run"),
            (getattr(scenarios, "_thread", None), "a scenario run"),
            (getattr(window, "_report_job", None), "a report"),
            (getattr(window, "_thread", None), "opening a design")):
        if busy is not None:
            return what
    return ""


def _own_work() -> str:
    """What this process is busy with, or ``""``: a run, a report, or any
    thread but this one that is running Python code.

    The threads cover Qt's as well as Python's, and the worker processes,
    which a thread here waits for: Auto Setup, imports and any work added
    later. Pool threads that are waiting for a job are idle. FYTA keeps
    several pools for as long as it runs.
    """
    for window in _main_windows():
        if what := _window_work(window):
            return what
    waiting = concurrent.futures.thread._worker.__code__
    frames = sys._current_frames()
    names = {t.ident: t for t in threading.enumerate()}
    for ident, frame in frames.items():
        thread = names.get(ident)
        name = thread.name if thread is not None else ""
        if (ident in (threading.get_ident(), threading.main_thread().ident)
                or frame.f_code is waiting
                or name in (_CHECK_THREAD, "QueueFeederThread")
                or name.startswith(_HARMLESS)
                # A process pool's own thread, with nothing left to do.
                or getattr(thread, "pending_work_items", None) == {}):
            continue
        log.debug("Busy thread: %s", name)
        return "another task"
    return ""


def _main_windows() -> list[Any]:
    """The board windows and launchers on screen."""
    from fyta.viewer import launcher
    app = QApplication.instance()
    return launcher._main_windows(app) if isinstance(app, QApplication) else []


def _open_dialog() -> str:
    """The title of a dialog still on screen, which could hold text that was
    typed and not yet used, or ``""``."""
    for widget in QApplication.topLevelWidgets():
        if isinstance(widget, QDialog) and widget.isVisible():
            return widget.windowTitle() or "A dialog"
    return ""


def blockers() -> str:
    """Why FYTA can't be updated right now, or ``""``. An empty answer covers
    every process of this install, but not unsaved changes in this one. When
    it can't be told, that is a reason too."""
    try:
        return _blockers()
    except Exception:  # noqa: BLE001 - not knowing must never let an update through
        log.exception("Could not tell whether FYTA can be updated")
        return ("FYTA could not tell whether anything is still running. Close every "
                "FYTA window, start FYTA again, then try again.")


def _blockers() -> str:
    if what := _own_work():
        return (f"FYTA is still busy with {what}. Wait for it to finish, or stop "
                "it, then try again.")
    if title := _open_dialog():
        return f"\u201c{title}\u201d is still open. Close it, then try again."
    root = updates.install_root()
    if root is None:
        return "This copy of FYTA was not set up by its Windows installer."
    try:
        others = update_guard.other_processes(root)
    except (update_guard.ProcessesUnknown, OSError) as exc:
        log.warning("Could not list the running programs: %s", exc)
        return ("FYTA could not tell whether another FYTA window is open. Close "
                "the others, then try again.")
    if others:
        log.info("Update held back by %s", [(p.pid, p.name) for p in others])
        n = len(others)
        what = ("Another FYTA window or command is" if n == 1
                else f"{n} other FYTA windows or commands are")
        return (f"{what} running. Updating would close "
                f"{'it' if n == 1 else 'them'} and lose any run or changes "
                f"not applied. Finish there and close "
                f"{'it' if n == 1 else 'them'}, then try again.")
    return ""


@dataclass
class _Task:
    step: Callable[[], None]
    interval: float
    due: float


class UpdateSession(QObject):
    """One per program: runs the checks and the update."""

    def __init__(self) -> None:
        super().__init__()
        self._busy = False
        # One timer for the life of the program, and plain functions for it to
        # call. A timer per task would sit in a reference cycle with its
        # function, which Python may free from the checking thread: a crash.
        self._tasks: list[_Task] = []
        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._tick)

    # --- checking -------------------------------------------------------------

    def start_automatic(self) -> None:
        """Look for an update shortly after start-up, at most once a day.
        Only an installed copy ever does; a failure is only logged."""
        if updates.is_installed() and prefs.load_update_auto_check():
            QTimer.singleShot(_FIRST_CHECK_MS, self._automatic_check)

    def _automatic_check(self) -> None:
        now = time.time()
        last = prefs.load_update_last_check()
        # A time in the future means the clock was changed: look again.
        if (self._busy or not prefs.load_update_auto_check()
                or 0 <= now - last < _CHECK_INTERVAL_S):
            return
        prefs.save_update_last_check(now)
        channel = prefs.load_update_channel()

        def finished(update, error) -> None:
            if error is not None:
                log.info("The automatic update check failed: %s", error)
            elif (update is not None and not update.is_downgrade
                    and update.version != prefs.load_skipped_update()):
                self._prompt_when_idle(update, channel)

        self._check(channel, finished)

    def _check(self, channel: str, finished: Callable) -> Callable[[], None]:
        """Run :func:`fyta.updates.check` off the GUI thread, then call
        ``finished(update, error)`` on it. Returns a function that abandons
        the check."""
        answers: queue.SimpleQueue = queue.SimpleQueue()

        def run() -> None:
            try:
                answers.put((updates.check(channel), None))
            except Exception as exc:  # noqa: BLE001 - shown or logged
                answers.put((None, exc))

        # A daemon: a server that never answers must not keep FYTA open.
        threading.Thread(target=run, daemon=True, name=_CHECK_THREAD).start()

        def poll() -> None:
            try:
                update, error = answers.get_nowait()
            except queue.Empty:
                return
            self._stop(task)
            finished(update, error)

        task = self._poll(poll, _POLL_MS)
        return lambda: self._stop(task)

    def _poll(self, step: Callable[[], None], interval_ms: int) -> _Task:
        """Call *step* about every *interval_ms* until :meth:`_stop`."""
        task = _Task(step, interval_ms / 1000, time.monotonic() + interval_ms / 1000)
        self._tasks.append(task)
        self._timer.start()
        return task

    def _stop(self, task: _Task) -> None:
        self._tasks = [t for t in self._tasks if t is not task]
        if not self._tasks:
            self._timer.stop()

    def _tick(self) -> None:
        for task in list(self._tasks):
            now = time.monotonic()
            if now >= task.due and any(t is task for t in self._tasks):
                task.due = now + task.interval
                task.step()

    def _prompt_when_idle(self, update: updates.Update, channel: str) -> None:
        """Show the prompt once no dialog is open and nothing is running, so
        it never interrupts a solve or lands on top of another question."""
        def ready() -> bool:
            return (QApplication.activeModalWidget() is None
                    and QApplication.activePopupWidget() is None
                    and not self._busy and not _own_work())

        def show() -> None:
            if ready():
                self._stop(task)
                self._offer(QApplication.activeWindow(), update, channel)

        task = self._poll(show, _RETRY_PROMPT_MS)
        show()

    def check_now(self, parent: QWidget) -> None:
        """Help > Check for updates. Says how it went, whatever it finds, and
        offers a skipped version again."""
        if self._busy:
            return
        if not updates.is_installed():
            self._message(
                parent, "This copy of FYTA doesn't update itself. Only one set "
                "up with the Windows installer does.", link=True)
            return
        self._busy = True
        channel = prefs.load_update_channel()
        progress = QProgressDialog("Checking for updates…", "Cancel", 0, 0, parent)
        progress.setWindowTitle("Check for updates")
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)

        def finished(update, error) -> None:
            self._busy = False
            progress.canceled.disconnect()
            progress.close()
            progress.deleteLater()
            owner = _alive(parent)
            if error is not None:
                log.warning("The update check failed: %s", error)
                self._message(
                    owner, "FYTA couldn't check for updates. Check the internet "
                    "connection and try again.", detail=str(error), link=True,
                    warning=True)
            elif update is None:
                self._message(
                    owner, "FYTA is up to date on the "
                    f"{updates.CHANNELS[channel].label} channel.")
            else:
                self._offer(owner, update, channel)

        def cancelled() -> None:
            self._busy = False
            abandon()

        abandon = self._check(channel, finished)
        progress.canceled.connect(cancelled)
        progress.show()

    def _message(self, parent, text: str, *, detail: str = "", link: bool = False,
                 warning: bool = False) -> None:
        box = QMessageBox(parent)
        box.setWindowTitle("Check for updates")
        box.setIcon(QMessageBox.Icon.Warning if warning
                    else QMessageBox.Icon.Information)
        if link:
            box.setTextFormat(Qt.TextFormat.RichText)
            text += (f"<br><br>All versions: <a href='{updates.RELEASES_PAGE}'>"
                     f"{updates.RELEASES_PAGE}</a>")
        box.setText(text)
        if detail:
            box.setDetailedText(detail)
        box.exec()

    # --- updating -------------------------------------------------------------

    def _offer(self, parent, update: updates.Update, channel: str) -> None:
        self._busy = True
        try:
            prompt = UpdatePrompt(parent, update, updates.CHANNELS[channel])
            prompt.exec()
            choice = prompt.choice
            prompt.deleteLater()
            if choice == SKIP:
                prefs.save_skipped_update(update.version)
            elif choice == UPDATE:
                self._install(parent, update, channel)
        finally:
            self._busy = False

    def _clear(self, parent) -> bool:
        """Wait for the user to deal with what blocks the update; ``False``
        when they give up."""
        while reason := blockers():
            box = QMessageBox(parent)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Can't update yet")
            box.setText(reason)
            retry = box.addButton("Try again", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Cancel update", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if box.clickedButton() is not retry:
                return False
        return True

    def _save_work(self) -> bool:
        """Ask about part edits that were not applied and save each window's
        setup; ``False`` when the user cancels or a save fails."""
        for window in _main_windows():
            editor = getattr(window, "editor", None)
            if editor is not None and not editor.confirm_leave():
                return False
            if (getattr(window, "project", None) is not None
                    and window._save_project() is None):
                self._message(
                    window, "FYTA was not updated: the setup could not be saved. "
                    "Use File > Save Project As\u2026 to keep it, then try again.",
                    warning=True)
                return False
        return True

    def _install(self, parent, update: updates.Update, channel: str) -> bool:
        """Download *update*, make sure nothing can be lost, and hand over to
        Velopack. It ends every process of this install, so what could be
        lost is checked before the download, after it, and once more right
        before the hand-over."""
        if not self._clear(parent) or not self._download(parent, update, channel):
            return False
        if not self._clear(parent) or not self._save_work():
            return False
        # Saving may have taken a while, or have started something.
        if not self._clear(parent):
            return False
        # Closing the windows runs their own clean-up. A window may still
        # refuse to close, and then nothing is updated.
        app = QApplication.instance()
        quits = QApplication.quitOnLastWindowClosed()
        QApplication.setQuitOnLastWindowClosed(False)
        if all(window.close() for window in _main_windows()):
            self._settle()
            reason = blockers()
        else:
            reason = "A FYTA window could not be closed."
        detail = ""
        if not reason:
            try:
                updates.apply_after_exit(channel, update)
            except Exception as exc:  # noqa: BLE001 - said below
                log.exception("The updater could not be started")
                reason, detail = "The updater could not be started.", str(exc)
        if not reason:
            log.info("Updating from %s to %s", update.installed, update.version)
            if app is not None:
                app.exit(0)
            return True
        self._reopen()
        QApplication.setQuitOnLastWindowClosed(quits)
        self._message(QApplication.activeWindow(), "FYTA was not updated. " + reason,
                      detail=detail, link=bool(detail), warning=True)
        return False

    def _settle(self) -> None:
        """Give the closed windows' last threads a moment to end."""
        end = time.monotonic() + _SETTLE_S
        while _own_work() and time.monotonic() < end:
            QApplication.processEvents()
            time.sleep(0.05)

    def _reopen(self) -> None:
        """Show the launcher when the update fell through after the last
        window was closed."""
        from fyta.viewer import launcher
        if not _main_windows():
            window = launcher.LauncherWindow()
            window.show()
            launcher._launchers.append(window)

    def _download(self, parent, update: updates.Update, channel: str) -> bool:
        progress = QProgressDialog(
            f"Downloading FYTA {update.version}…", "Cancel", 0, 100, parent)
        progress.setWindowTitle("Updating FYTA")
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        try:
            download = updates.Download(channel, update)
        except OSError as exc:
            progress.close()
            self._message(parent, "The download could not be started.",
                          detail=str(exc), link=True, warning=True)
            return False
        result: dict[str, str | None] = {}

        def step() -> None:
            for kind, value in download.poll():
                if kind == "progress":
                    # Velopack counts up again while it applies a delta.
                    progress.setValue(max(progress.value(), min(int(value), 100)))
                elif not result:
                    result[kind] = value
                    progress.accept()

        task = self._poll(step, _POLL_MS)
        progress.canceled.connect(progress.reject)
        try:
            progress.exec()
        finally:
            self._stop(task)
            download.close()
            progress.deleteLater()
        if "error" in result:
            log.warning("The update download failed: %s", result["error"])
            self._message(parent, "The update could not be downloaded. FYTA was "
                          "not changed.", detail=str(result["error"]), link=True,
                          warning=True)
        return "done" in result


_session: UpdateSession | None = None


def update_session() -> UpdateSession:
    global _session
    if _session is None:
        _session = UpdateSession()
    return _session


def add_update_controls(form: QFormLayout, window: QWidget) -> QComboBox:
    """The launcher and the design window offer the same update settings: the
    channel and the automatic check."""
    installed = updates.is_installed()
    only_installed = ("" if installed else "This copy of FYTA doesn't update itself. "
                      "Only one set up with the Windows installer does. ")
    combo = QComboBox()
    combo.setObjectName("updateChannel")
    combo.setAccessibleName("Update channel")
    for channel in updates.CHANNELS.values():
        combo.addItem(channel.label, channel.key)
        combo.setItemData(combo.count() - 1, channel.description,
                          Qt.ItemDataRole.ToolTipRole)
    combo.setCurrentIndex(combo.findData(prefs.load_update_channel()))
    combo.setToolTip(only_installed + "Which versions FYTA offers. " + " ".join(
        f"{c.label}: {c.description}" for c in updates.CHANNELS.values()))
    combo.currentIndexChanged.connect(
        lambda _i: prefs.save_update_channel(combo.currentData()))
    form.addRow("Update channel", combo)
    auto = QCheckBox("Check for updates automatically")
    auto.setObjectName("updateAutoCheck")
    auto.setChecked(prefs.load_update_auto_check())
    auto.setToolTip(only_installed + "At most once a day, FYTA asks GitHub for its list "
                    "of releases shortly after it starts. Nothing is downloaded or "
                    "installed until you choose to.")
    auto.toggled.connect(prefs.save_update_auto_check)
    form.addRow(auto)
    check = QPushButton("Check for updates")
    check.setToolTip("Look for a newer version on this channel now. A version you "
                     "skipped is offered again.")
    check.clicked.connect(lambda: update_session().check_now(window))
    row = QHBoxLayout()                 # as wide as its text, not as the form
    row.addWidget(check)
    row.addStretch(1)
    form.addRow(row)
    combo.setEnabled(installed)
    auto.setEnabled(installed)
    return combo


def update_settings_status() -> str:
    """The word beside the Updates page's name in Settings."""
    if not updates.is_installed():
        return "not installed"
    return updates.CHANNELS[prefs.load_update_channel()].label.lower()
