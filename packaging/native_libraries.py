"""Build and check FYTA's two compiled libraries for a release.

    python packaging/native_libraries.py build             # before PyInstaller
    python packaging/native_libraries.py bundle dist/FYTA  # after it

FYTA runs without fyta/thermal/_board_setup and fyta/geometry/_clipper_native,
only slower, and PyInstaller leaves them out without a word when they are
missing. The release workflows run both commands so that such a build fails.

``build`` runs the two scripts in tools/ with the Visual C++ compiler it finds,
or with ``--compiler`` and the path to zig.exe, then loads both libraries the
way FYTA does. ``bundle`` checks that PyInstaller took those same files.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import sysconfig
import tempfile
import time
import tomllib
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
_SUFFIX = sysconfig.get_config_var("EXT_SUFFIX")
LIBRARIES = (f"fyta/thermal/_board_setup{_SUFFIX}", f"fyta/geometry/_clipper_native{_SUFFIX}")
_LICENCE = "licenses/clipper2/Clipper2-LICENSE.txt"

# FYTA's own loaders decide, as they do at run time: board_setup() compares the
# library with its sources, and the copper union needs the matching pyclipr.
# The plain imports come first because the loaders hide why one failed.
_PROBE = """
import logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
import fyta.thermal._board_setup, fyta.geometry._clipper_native
from fyta.geometry import _clipper_fuse
from fyta.thermal import _native
if _native.board_setup() is None:
    raise SystemExit("FYTA refuses the board library")
if _clipper_fuse._native_fuse is None:
    raise SystemExit("FYTA refuses the copper union library")
"""


class NativeError(Exception):
    """A library is missing, does not load or is not the one expected."""


def visual_cpp_environment() -> dict[str, str]:
    """The environment of an x64 Native Tools prompt of the newest Visual
    Studio. vswhere is at this fixed path whatever the edition or year."""
    vswhere = (Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
               / "Microsoft Visual Studio" / "Installer" / "vswhere.exe")
    if not vswhere.is_file():
        raise NativeError("Visual Studio is not installed (or give --compiler a path to zig.exe)")
    found = subprocess.run(
        [vswhere, "-latest", "-products", "*", "-requires",
         "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath",
         "-utf8"], check=True, capture_output=True, encoding="utf-8").stdout.strip()
    if not found:
        raise NativeError("no Visual Studio with the x64 C++ tools was found")
    return batch_environment(Path(found) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat")


def batch_environment(script: Path) -> dict[str, str]:
    """The environment variables after running a batch file."""
    if not script.is_file():
        raise NativeError(f"{script} is missing")
    out = subprocess.run(f'cmd /d /s /c "call "{script}" >nul && set"', check=True,
                         capture_output=True, text=True).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line[1:])


def clipper_source_url() -> str:
    """Where uv.lock has pyclipr's source archive, which holds Clipper2."""
    lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))
    return next(p["sdist"]["url"] for p in lock["package"] if p["name"] == "pyclipr")


def _download(url: str, target: Path) -> None:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                target.write_bytes(response.read())
            return
        except OSError as exc:
            if attempt == 3:
                raise NativeError(f"could not download {url}: {exc}") from exc
            time.sleep(2 ** (attempt + 1))


def build(compiler: str | None) -> None:
    env = dict(os.environ) if compiler else visual_cpp_environment()
    env.pop("FYPA_DISABLE_NATIVE", None)
    choice = ["--compiler", compiler or "cl"]
    # A library left from an earlier build must not stand in for a failed one.
    for name in LIBRARIES:
        (REPO / name).unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="fyta-native-") as tmp:
        archive = Path(tmp) / "pyclipr.tar.gz"
        _download(clipper_source_url(), archive)
        for what, command in (
            ("board", ["tools/build_board_setup.py"]),
            # This script checks the archive's SHA-256 before it opens it.
            ("copper union", ["tools/build_clipper_native.py", "--sdist", str(archive)]),
        ):
            print(f"Building the {what} library", flush=True)
            if subprocess.run([sys.executable, *command, *choice], cwd=REPO, env=env).returncode:
                raise NativeError(f"the {what} library did not build; see the output above")
    # A new process without the compiler's folders on its path.
    clean = {k: v for k, v in os.environ.items() if k != "FYPA_DISABLE_NATIVE"}
    if subprocess.run([sys.executable, "-c", _PROBE], cwd=REPO, env=clean).returncode:
        raise NativeError("FYTA cannot use a library that was just built; see the output above")
    print("Both compiled libraries load and match their sources")


def check_bundle(folder: Path) -> None:
    """PyInstaller's output holds the libraries that ``build`` tested, the
    sources FYTA compares the board library with, and Clipper2's licence."""
    from fyta.thermal._native import source_id

    inside = folder / "_internal"
    for name in LIBRARIES:
        built, shipped = REPO / name, inside / name
        if not built.is_file():
            raise NativeError(f"{name} was not built")
        if not shipped.is_file():
            raise NativeError(f"{name} is missing from {folder}")
        if shipped.read_bytes() != built.read_bytes():
            raise NativeError(f"{name} in {folder} is not the one that was built")
    thermal = "fyta/thermal"
    if (not (inside / thermal / "_board_setup.cpp").is_file()
            or source_id(inside / thermal) != source_id(REPO / thermal)):
        raise NativeError(f"the board library's sources in {folder} are missing or differ, "
                          "so FYTA would not use it")
    if not (inside / _LICENCE).is_file():
        raise NativeError(f"Clipper2's licence is missing from {folder}")
    print(f"{folder} holds both compiled libraries")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build").add_argument(
        "--compiler", help="the path to zig.exe, instead of Visual C++")
    commands.add_parser("bundle").add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(REPO))
    try:
        if args.command == "build":
            build(args.compiler)
        else:
            check_bundle(args.folder)
    except (NativeError, OSError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
