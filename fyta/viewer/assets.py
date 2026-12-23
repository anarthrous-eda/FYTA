# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/assets.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
# The Win32 icon functions below are copied from FYPA
# (github.com/anarthrous-eda/FYPA) fypa/viewer/assets.py at commit a2c931c;
# only the AppUserModelID, the icon path and the log prefix differ.
# The mode cards' pictures are adapted from FYPA fypa/viewer/product_mode.py at
# commit e56d595.
# AGPL-3.0-or-later; see NOTICE.
"""App icon and logo images.

* **Taskbar / window icon** (as FYPA does it): the process gets its own
  AppUserModelID before the first window, so Windows groups FYTA under its
  own icon rather than python.exe's; each window then gets the multi-size
  ``assets/icon.ico`` through Win32 ``WM_SETICON`` and the same ID through
  its property store.
* **Logo pixmaps** for the launcher: the mark and wordmark drawn as vectors
  (:mod:`fyta.viewer.logo`), so they are smooth at any size with a truly
  transparent background. In the dark theme the wordmark's black letters
  are drawn in the theme's text colour, which they would otherwise
  disappear against.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QIcon, QImage, QPixmap

ASSETS = Path(__file__).resolve().parents[2] / "assets"
_ICON_PATH_ICO: Path = ASSETS / "icon.ico"
_ICON_PATH_ICO_TITLE: Path = ASSETS / "icon.ico"
_AUMID: str = "cutreedesigns.fyta.viewer"
_HICONS: dict[tuple[str, int], int] = {}


def native_windows() -> bool:
    """Whether Qt draws real Win32 windows. The offscreen and minimal
    platforms (tests, CI) number their windows 1, 2, 3...: such an id
    must never reach a Win32 or COM call."""
    if sys.platform != "win32":
        return False
    from PySide6.QtGui import QGuiApplication
    return QGuiApplication.platformName() == "windows"


def native_hwnd(widget) -> int | None:
    """*widget*'s Win32 window handle, without making one: None off the
    Windows platform, before Qt has created the native window, or once
    Windows no longer knows it."""
    if not native_windows():
        return None
    hwnd = int(widget.internalWinId())
    if not hwnd:
        return None
    import ctypes
    from ctypes import wintypes
    is_window = ctypes.WinDLL("user32").IsWindow
    is_window.argtypes = (wintypes.HWND,)
    is_window.restype = wintypes.BOOL
    return hwnd if is_window(hwnd) else None


# Each picture's width on the card, in px.
CARD_ART_WIDTHS = {"modes/mark_board.svg": 40, "modes/mark_sandbox.svg": 40,
                   "modes/hero_board.svg": 260, "modes/hero_sandbox.svg": 260}
# The PNGs are this many times larger, so they stay sharp on a 400 % display.
CARD_ART_SCALE = 4
CARD_ART_HASH_KEY = "Source SHA-256"


def card_art_hash(svg: Path) -> str:
    """The hash of *svg* that its PNG carries, whatever its line endings."""
    import hashlib
    return hashlib.sha256(svg.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def draw_svg(path: Path, width: int) -> QImage | None:
    """*path* drawn ``width`` px wide (aspect kept) as a QImage, or ``None``
    when the file or the SVG module is missing. The mode artwork is plain SVG
    (no clip paths), which QSvgRenderer draws faithfully."""
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QPainter

    try:
        from PySide6.QtSvg import QSvgRenderer
    except ImportError:
        return None
    if not path.is_file():
        return None
    r = QSvgRenderer(str(path))
    size = r.defaultSize()
    if not r.isValid() or size.width() <= 0:
        return None
    h = round(width * size.height() / size.width())
    image = QImage(width, h, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    p = QPainter(image)
    r.render(p, QRectF(0, 0, width, h))
    p.end()
    return image


def card_pixmap(name: str) -> QPixmap | None:
    """The mode-card picture ``assets/<name>`` at its width on the card,
    high-DPI sharp. Read from the PNG ``tools/build_card_art.py`` drew, which
    is far quicker than drawing the SVG; from the SVG if that is missing."""
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance()
    dpr = app.devicePixelRatio() if isinstance(app, QGuiApplication) else 1.0
    width = round(CARD_ART_WIDTHS[name] * dpr)
    image = QImage(str(ASSETS / name.replace(".svg", ".png")))
    if image.isNull():
        image = draw_svg(ASSETS / name, width)
        if image is None:
            return None
    else:
        image = image.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)
    pm = QPixmap.fromImage(image)
    pm.setDevicePixelRatio(dpr)
    return pm


def load_app_icon() -> QIcon | None:
    if _ICON_PATH_ICO.is_file():
        icon = QIcon(str(_ICON_PATH_ICO))
        if not icon.isNull():
            return icon
    return None


def apply_window_icon(window) -> None:
    """Qt icon, then the native ones (call from ``showEvent``).

    ``showEvent`` runs just before Windows shows the window, and setting the
    per-window AppUserModelID makes the taskbar regroup it. Now and then the
    taskbar builds its button after our ``WM_SETICON``, finds no icon and
    shows a generic one for the life of the window. So the native icons are
    pushed again once the window is up, and again whenever Qt recreates the
    native window (a new HWND has neither icon nor AUMID).
    """
    icon = load_app_icon()
    if icon is not None:
        window.setWindowIcon(icon)
    if not native_windows():
        return
    _apply_native(window)
    from PySide6.QtCore import QTimer
    for ms in (0, 300, 1500):
        # The window as context: a timer for a closed window is dropped.
        QTimer.singleShot(ms, window, lambda w=window: _force_native_window_icon(w))
    if not getattr(window, "_fyta_winid_filter", None):
        window._fyta_winid_filter = _WinIdWatcher(window)
        window.installEventFilter(window._fyta_winid_filter)


def _apply_native(window) -> None:
    _set_window_aumid(window)
    _force_native_window_icon(window)


class _WinIdWatcher(QObject):
    """Re-applies the native icon and AUMID when the window gets a new HWND."""

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt override)
        if event.type() == QEvent.Type.WinIdChange:
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, obj, lambda w=obj: _apply_native(w))
        return False


def mark_pixmap(height: int) -> QPixmap | None:
    """The mark, *height* px square, drawn as vectors (:mod:`fyta.viewer.logo`)."""
    from fyta.viewer.logo import mark_pixmap as draw
    return draw(height)


def wordmark_pixmap(height: int, dark: bool, text_colour: str = "#e6e6e6") -> QPixmap | None:
    """The wordmark: black letters on a light theme, the theme's
    *text_colour* with a black outline on a dark one (the fins keep their
    ramp)."""
    from fyta.viewer.logo import wordmark_pixmap as draw
    if dark:
        return draw(height, text_colour, outline="#000000")
    return draw(height, "#000000")


def _set_windows_app_user_model_id() -> None:
    """Tell Windows we are our own app (not python.exe).

    Without an explicit AppUserModelID, Windows groups the taskbar
    entry under the host interpreter (``python.exe``) and shows its
    icon there. Must be called BEFORE the first window appears.

    Silent no-op on non-Windows platforms. Logs to stderr on failure
    so the icon-not-changing case is debuggable instead of mysterious.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(_AUMID)
    except Exception as e:
        sys.stderr.write(
            f"[fyta] AppUserModelID setup failed ({e}); "
            "taskbar may show python.exe's icon.\n"
        )


def _force_native_window_icon(window) -> None:
    """Push the ``assets/icon.ico`` file straight into the window via
    Win32 ``WM_SETICON`` - bypasses Qt's ``setWindowIcon`` path entirely.

    Qt's setWindowIcon does the equivalent on most setups, but in some
    Python-host configurations it ends up sending an empty/wrong icon
    handle and the taskbar falls back to python.exe's snake. Calling
    ``LoadImageW(.ico)`` + ``WM_SETICON`` ourselves is the documented
    Win32 way and is bulletproof.

    Sizing strategy: load *larger* frames than the bare system metrics
    suggest (256×256 for ICON_BIG). ICON_SMALL, the title bar's, is loaded
    at exactly the size Windows draws it, so its hinted .ico frame is used.
    The taskbar in Windows 10/11 paints icons in slots that are bigger
    than the legacy ICON_SMALL metric (~16px) - pulling a 256/64 frame
    from our multi-res .ico lets Windows scale **down** (sharp) instead
    of scaling our 32/16 frame up (blurry). Override with the env var
    ``FYSA_ICON_BIG`` / ``FYSA_ICON_SMALL`` if needed.

    Must be called AFTER ``window.show()`` so ``winId()`` returns a
    valid HWND.
    """
    hwnd = native_hwnd(window)
    if hwnd is None or not _ICON_PATH_ICO.is_file():
        return
    debug = bool(os.environ.get("FYSA_ICON_DEBUG"))
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        user32.LoadImageW.restype = wintypes.HANDLE
        user32.LoadImageW.argtypes = [
            wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
            ctypes.c_int, ctypes.c_int, wintypes.UINT,
        ]
        user32.SendMessageW.restype = ctypes.c_ssize_t
        user32.SendMessageW.argtypes = [
            wintypes.HWND, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t,
        ]
        LR_LOADFROMFILE = 0x0010
        IMAGE_ICON = 1
        WM_SETICON = 0x0080
        ICON_SMALL = 0
        ICON_BIG = 1
        ICON_SMALL2 = 2

        # Default to the largest frame in the .ico for ICON_BIG and a
        # comfortable mid-size for ICON_SMALL. Windows scales down
        # smoothly; scaling up from 32×32 is what produced the blocky
        # taskbar icon users were seeing.
        try:
            big_size = int(os.environ.get("FYSA_ICON_BIG", "256"))
        except ValueError:
            big_size = 256
        # ICON_SMALL is the title bar's icon: loaded at the size Windows
        # draws it (SM_CXSMICON at the window's DPI, 20 px at 125 %), so it
        # uses the .ico frame drawn for that size (bolder, its letters on the
        # pixel grid) instead of Windows shrinking the 64 px frame, which
        # left the A thin and lopsided.
        try:
            small_size = int(os.environ.get("FYSA_ICON_SMALL", "0"))
        except ValueError:
            small_size = 0
        if small_size <= 0:
            SM_CXSMICON = 49
            try:
                user32.GetDpiForWindow.restype = wintypes.UINT
                user32.GetDpiForWindow.argtypes = [wintypes.HWND]
                user32.GetSystemMetricsForDpi.restype = ctypes.c_int
                user32.GetSystemMetricsForDpi.argtypes = [ctypes.c_int, wintypes.UINT]
                small_size = user32.GetSystemMetricsForDpi(
                    SM_CXSMICON, user32.GetDpiForWindow(hwnd) or 96)
            except AttributeError:  # before Windows 10 1607
                small_size = user32.GetSystemMetrics(SM_CXSMICON)
            if small_size <= 0:
                small_size = 16
        ico_big = str(_ICON_PATH_ICO)
        # ICON_SMALL drives the title bar bitmap; use the text-only
        # wordmark when available so the title bar reads "FYPA" while
        # the taskbar (ICON_BIG) still gets the fang logo.
        ico_small = (str(_ICON_PATH_ICO_TITLE)
                     if _ICON_PATH_ICO_TITLE.is_file() else ico_big)
        # Loaded once and kept: the icon is pushed to each window several
        # times, and the window does not own (or free) the handles.
        def load(path: str, size: int):
            key = (path, size)
            if not _HICONS.get(key):
                _HICONS[key] = user32.LoadImageW(
                    None, path, IMAGE_ICON, size, size, LR_LOADFROMFILE,
                )
            return _HICONS[key]
        hicon_big = load(ico_big, big_size)
        hicon_small = load(ico_small, small_size)
        if debug:
            sys.stderr.write(
                f"[fyta] icon: hwnd=0x{hwnd:x} "
                f"big={big_size}px (hicon={hicon_big!r}) "
                f"small={small_size}px (hicon={hicon_small!r})\n"
            )
        if hicon_big:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon_big)
        if hicon_small:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon_small)
        # ICON_SMALL2 keeps the 64 px frame: the taskbar draws it larger than
        # the title bar (about 30 px at 125 %), so it must scale down from a
        # big frame to stay sharp, not up from the title bar's 20 px one.
        hicon_small2 = load(ico_small, 64)
        if hicon_small2:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL2, hicon_small2)
    except Exception as e:
        sys.stderr.write(
            f"[fyta] native WM_SETICON failed ({e}); "
            "taskbar icon may not update.\n"
        )


def _set_window_aumid(window) -> None:
    """Bind the window's :data:`_AUMID` via ``SHGetPropertyStoreForWindow``
    + ``PKEY_AppUserModel_ID``. Per-window AUMID overrides the process
    AUMID for taskbar grouping; some Windows versions need this for the
    icon override to take effect for non-pinned launches.

    Must run AFTER ``window.show()`` - needs a valid HWND.
    """
    hwnd = native_hwnd(window)
    if hwnd is None:
        return
    try:
        import ctypes
        from ctypes import wintypes, POINTER, byref, c_void_p

        # COM constants and types ---------------------------------------
        # IPropertyStore IID  886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99
        IID_IPropertyStore = (ctypes.c_ubyte * 16)(
            0xEB, 0x8E, 0x6D, 0x88,
            0xF2, 0x8C, 0x46, 0x44,
            0x8D, 0x02, 0xCD, 0xBA,
            0x1D, 0xBD, 0xCF, 0x99,
        )
        # PROPERTYKEY: fmtid (GUID) + pid (DWORD). For
        # System.AppUserModel.ID the fmtid is
        # 9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3, pid = 5
        class PROPERTYKEY(ctypes.Structure):
            _fields_ = [
                ("fmtid", ctypes.c_ubyte * 16),
                ("pid", wintypes.DWORD),
            ]
        pkey = PROPERTYKEY()
        pkey.fmtid[:] = (
            0x55, 0x28, 0x4C, 0x9F,
            0x79, 0x9F, 0x39, 0x4B,
            0xA8, 0xD0, 0xE1, 0xD4,
            0x2D, 0xE1, 0xD5, 0xF3,
        )
        pkey.pid = 5

        # PROPVARIANT for VT_LPWSTR. The struct is 16 bytes total; we
        # just need the first 8 to encode the discriminator and pad,
        # then a pointer to the wide-string.
        VT_LPWSTR = 31
        class PROPVARIANT(ctypes.Structure):
            _fields_ = [
                ("vt", wintypes.USHORT),
                ("wReserved1", wintypes.USHORT),
                ("wReserved2", wintypes.USHORT),
                ("wReserved3", wintypes.USHORT),
                ("pwszVal", wintypes.LPWSTR),
                ("padding", wintypes.LARGE_INTEGER),
            ]

        SHGetPropertyStoreForWindow = ctypes.windll.shell32.SHGetPropertyStoreForWindow
        SHGetPropertyStoreForWindow.argtypes = [
            wintypes.HWND, c_void_p, POINTER(c_void_p),
        ]
        SHGetPropertyStoreForWindow.restype = ctypes.HRESULT

        store_ptr = c_void_p()
        hr = SHGetPropertyStoreForWindow(
            hwnd, ctypes.cast(IID_IPropertyStore, c_void_p), byref(store_ptr),
        )
        if hr != 0 or not store_ptr:
            return
        # IPropertyStore vtable layout:
        #   0: QueryInterface  1: AddRef  2: Release
        #   3: GetCount  4: GetAt  5: GetValue
        #   6: SetValue(REFPROPERTYKEY, REFPROPVARIANT)  7: Commit
        vtable = ctypes.cast(
            store_ptr.value, POINTER(POINTER(c_void_p)),  # ty: ignore[invalid-argument-type]
        )[0]
        Release = ctypes.WINFUNCTYPE(ctypes.c_ulong, c_void_p)(vtable[2])
        try:
            SetValue = ctypes.WINFUNCTYPE(
                ctypes.HRESULT, c_void_p,
                POINTER(PROPERTYKEY), POINTER(PROPVARIANT),
            )(vtable[6])
            Commit = ctypes.WINFUNCTYPE(ctypes.HRESULT, c_void_p)(vtable[7])
            pv = PROPVARIANT()
            pv.vt = VT_LPWSTR
            pv.pwszVal = _AUMID
            SetValue(store_ptr, byref(pkey), byref(pv))
            Commit(store_ptr)
        except Exception as e:
            sys.stderr.write(
                f"[fyta] per-window AUMID setup failed ({e}); "
                "ignoring.\n"
            )
        finally:
            # The store is ours to release whether or not SetValue worked.
            Release(store_ptr)
    except Exception as e:
        sys.stderr.write(
            f"[fyta] SHGetPropertyStoreForWindow lookup failed "
            f"({e}); ignoring.\n"
        )
