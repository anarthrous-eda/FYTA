# Adapted from FYPA (github.com/anarthrous-eda/FYPA) fypa/viewer/update_ui.py
# at commit 3b5aaeb, for FYTA's windows, background work and Settings
# layout. What the message about other windows says is from commit 0c7b011.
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
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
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
from fyta.viewer.plain_text import plain

log = logging.getLogger(__name__)

_FIRST_CHECK_MS = 8_000
_RETRY_PROMPT_MS = 5_000
#: How long an update that was offered, and not taken, stays quiet. Only the
#: offer waits: a version released since is found at the next start.
_REMIND_AFTER_S = 24 * 3600
_POLL_MS = 100
_NOTES_LIMIT = 20_000
#: The download speed is the average over this long, and the text under the bar
#: changes this often: fast enough to follow, slow enough to read.
_SPEED_WINDOW_S = 5.0
_SPEED_TEXT_S = 0.5
#: How long threads that are ending may take once the windows are closed.
_SETTLE_S = 15.0
_CHECK_THREAD = "FYTA update check"
#: How many of the processes that hold an update back are listed, and how much
#: of a window's title.
_LISTED = 5
_TITLE_LIMIT = 100

UPDATE, LATER, SKIP = "update", "later", "skip"


def _size_text(size: int) -> str:
    if size < 1_000_000:
        return f"{max(1, round(size / 1000))} KB"
    return f"{round(size / 1_000_000)} MB"


def _time_text(seconds: float) -> str:
    if seconds < 60:
        n, unit = max(1, round(seconds)), "second"
    elif seconds < 3600:
        n, unit = round(seconds / 60), "minute"
    else:
        n, unit = round(seconds / 3600), "hour"
    return f"{n} {unit}{'' if n == 1 else 's'}"


class _Speed:
    """The recent speed of a download, in bytes per second."""

    def __init__(self) -> None:
        self._samples: deque[tuple[float, int]] = deque()

    def add(self, now: float, done: int) -> float | None:
        """Take in how much has arrived by *now*. ``None`` until there is
        enough to go by."""
        samples = self._samples
        if samples and done < samples[-1][1]:       # it has started again
            samples.clear()
        samples.append((now, done))
        while len(samples) > 2 and now - samples[1][0] >= _SPEED_WINDOW_S:
            samples.popleft()
        elapsed = now - samples[0][0]
        return (done - samples[0][1]) / elapsed if elapsed >= 1 else None


def _download_text(progress: updates.Progress, speed: float | None) -> str:
    """Such as "84.2 MB of 345 MB, 12.3 MB/s, about 21 seconds left"."""
    done, total = progress
    arrived = (f"{done / 1000:.0f} KB" if total < 1_000_000
               else f"{done / 1_000_000:.1f} MB")
    text = f"{arrived} of {_size_text(total)}"
    if speed is None:
        return text
    text += (f", {speed / 1000:.0f} KB/s" if speed < 1_000_000
             else f", {speed / 1_000_000:.1f} MB/s")
    # No guess while nothing arrives.
    return (f"{text}, about {_time_text((total - done) / speed)} left"
            if speed >= 1 else text)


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
                    f"v{update.version}. It is older than the version you have, "
                    f"v{update.installed}.\n\nProjects saved with "
                    f"v{update.installed} may not open fully in v{update.version}.")
        else:
            text = (f"FYTA v{update.version} is available. You have "
                    f"v{update.installed}.")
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
            choices = ((f"Keep v{update.installed}", LATER),
                       (f"Go back to v{update.version}", UPDATE))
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


class _HeldBack(str):
    """Why FYTA can't be updated, with the window to show for it, if any."""

    window: update_guard.Window | None = None


def _describe(process: update_guard.Process, titles: list[str] | None,
              now: datetime) -> str:
    """One process that holds the update back, so that the user can find it.
    *titles* are those of its windows, ``None`` when they couldn't be read."""
    start = process.start_time()
    when = ""
    if start is not None:
        when = f" at {start:%H:%M}"
        if start.date() != now.date():
            when = f" on {start.day} {start:%B %Y}{when}"
    if titles:
        # A title is another program's text: one line of it, and not too long.
        names = []
        for title in dict.fromkeys(" ".join(t.split()) for t in titles):
            if len(title) > _TITLE_LIMIT:
                title = title[:_TITLE_LIMIT] + "…"
            names.append(f'"{title}"' if title else "a window without a title")
        text = ", ".join(names)
        if names == ['"FYTA"']:
            text += " (a window with no design open)"
        return text + (f", opened{when}" if when else "")
    command = process.subcommand()
    text = f'{process.name}, command "{command}"' if command else process.name
    if titles is not None:
        text += ", running in the background with no window"
    if when:
        text += f", started{when}"
    return f"{text} (process ID {process.pid} in Task Manager)"


def _others_text(others: list[update_guard.Process]) -> _HeldBack:
    """What the user is told about the processes in *others*."""
    windows: list[update_guard.Window] | None
    try:
        windows = update_guard.windows_of(p.pid for p in others)
    except OSError as exc:
        log.warning("Could not list the open windows: %s", exc)
        windows = None
    now = datetime.now()
    lines = [
        "- " + _describe(p, None if windows is None else
                         [w.title for w in windows if w.pid == p.pid], now)
        for p in others[:_LISTED]]
    if len(others) > _LISTED:
        lines.append(f"- and {len(others) - _LISTED} more")
    n = len(others)
    what = ("Another FYTA window or command is" if n == 1
            else f"{n} other FYTA windows or commands are")
    it = "it" if n == 1 else "them"
    text = _HeldBack(
        f"{what} running:\n\n" + "\n".join(lines) + "\n\n"
        f"Updating would close {it} and lose any run or changes not "
        f"applied. Finish there and close {it}, then try again.")
    # The first one listed that has a window.
    text.window = next((w for p in others for w in windows or ()
                        if w.pid == p.pid), None)
    return text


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
        return _others_text(others)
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
        """Look for an update shortly after every start.
        Only an installed copy ever does; a failure is only logged."""
        if updates.is_installed() and prefs.load_update_auto_check():
            QTimer.singleShot(_FIRST_CHECK_MS, self._automatic_check)

    def _automatic_check(self) -> None:
        if self._busy or not prefs.load_update_auto_check():
            return
        channel = prefs.load_update_channel()

        def finished(update, error) -> None:
            if error is not None:
                log.info("The automatic update check failed: %s", error)
            elif update is not None and self._worth_offering(update):
                self._prompt_when_idle(update, channel)

        self._check(channel, finished)

    @staticmethod
    def _worth_offering(update: updates.Update) -> bool:
        """Whether to offer *update* without being asked: not an older version,
        a skipped one, or one that was offered less than a day ago."""
        if update.is_downgrade or update.version == prefs.load_skipped_update():
            return False
        version, when = prefs.load_offered_update()
        # A time in the future means the clock was changed: offer it again.
        return (version != update.version
                or not 0 <= time.time() - when < _REMIND_AFTER_S)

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
            if not ready():
                return
            self._stop(task)
            # Another FYTA, or Check for updates, may have offered it meanwhile.
            if self._worth_offering(update):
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
        else:
            text = plain(text)
        box.setText(text)
        if detail:
            box.setDetailedText(detail)
        box.exec()

    # --- updating -------------------------------------------------------------

    def _offer(self, parent, update: updates.Update, channel: str) -> None:
        self._busy = True
        prefs.save_offered_update(update.version, time.time())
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
        checked = ""
        while reason := blockers():
            box = QMessageBox(parent)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Can't update yet")
            box.setText(plain(checked + reason))
            retry = box.addButton("Try again", QMessageBox.ButtonRole.AcceptRole)
            window = getattr(reason, "window", None)
            if window is not None:
                self._add_show_button(box, window)
            box.addButton("Cancel update", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(retry)
            box.exec()
            again = box.clickedButton() is retry
            box.deleteLater()
            if not again:
                return False
            # Without this, the same answer looks like a button that does nothing.
            checked = (f"Checked again at {datetime.now():%H:%M:%S}. "
                       "FYTA still can't update.\n\n")
        return True

    @staticmethod
    def _add_show_button(box: QMessageBox, window: update_guard.Window) -> None:
        """A button that brings *window* in front of *box*, which stays open."""
        show = box.addButton("Show that window", QMessageBox.ButtonRole.ActionRole)
        show.clicked.disconnect()       # any button of a message box closes it

        def clicked() -> None:
            box.setInformativeText(
                "" if update_guard.show_window(window) else
                "FYTA couldn't show that window. It may have been closed or "
                "have stopped responding. Click Try again, or look for it on "
                "the taskbar.")

        show.clicked.connect(clicked)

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
            plain(f"Downloading FYTA {update.version}…"), "Cancel", 0, 100, parent)
        progress.setWindowTitle("Updating FYTA")
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        label = QLabel()
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # The version comes from the network: see UpdatePrompt.
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setText(f"Downloading FYTA v{update.version}…\n")
        progress.setLabel(label)
        progress.setMinimumWidth(400)       # room for the longest text
        try:
            download = updates.Download(channel, update)
        except OSError as exc:
            progress.close()
            self._message(parent, "The download could not be started.",
                          detail=str(exc), link=True, warning=True)
            return False
        result: dict[str, str | None] = {}
        speed = _Speed()
        next_text = 0.0

        def show(value: updates.Progress) -> None:
            nonlocal next_text
            now = time.monotonic()
            rate = speed.add(now, value.done)
            if value.done >= value.total:
                # Velopack doesn't say how far it is with this part.
                progress.setRange(0, 0)
                label.setText(f"Preparing FYTA v{update.version}…\n"
                              f"{_size_text(value.total)} downloaded")
                next_text = 0.0
                return
            progress.setRange(0, 100)
            if now >= next_text:
                next_text = now + _SPEED_TEXT_S
                label.setText(f"Downloading FYTA v{update.version}…\n"
                              + _download_text(value, rate))
            progress.setValue(value.done * 100 // value.total)

        def step() -> None:
            for kind, value in download.poll():
                if kind == "progress":
                    show(value)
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
    combo.setToolTip(plain(only_installed + "Which versions FYTA offers. " + " ".join(
        f"{c.label}: {c.description}" for c in updates.CHANNELS.values())))
    combo.currentIndexChanged.connect(
        lambda _i: prefs.save_update_channel(combo.currentData()))
    form.addRow("Update channel", combo)
    auto = QCheckBox("Check for updates automatically")
    auto.setObjectName("updateAutoCheck")
    auto.setChecked(prefs.load_update_auto_check())
    auto.setToolTip(plain(only_installed + "FYTA asks GitHub for its list of releases "
                    "shortly after it starts. Nothing is downloaded or installed "
                    "until you choose to."))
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
