"""Optionally build FYTA's parallel copper union extension (fyta.geometry._clipper_native).

The Clipper2 engine comes from the pyclipr 0.1.8 source archive pinned in
uv.lock, so the extension and the pyclipr wheel share one release. Download
the archive (see docs/developer-guide.md), then run with FYTA's Python in an
x64 Native Tools command prompt, or give --compiler the path to zig.exe:

    .venv\\Scripts\\python.exe tools\\build_clipper_native.py --sdist pyclipr-0.1.8.tar.gz

Neither compiler is needed at run time: without the extension the union runs
through pyclipr, as before.

The archive check, the extraction and the compiler flags follow FYPA's
scripts/build_native.py (github.com/anarthrous-eda/FYPA, commit 2a038cd).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SOURCE = _ROOT / "fyta" / "geometry" / "_clipper_native.cpp"
# The pyclipr 0.1.8 source distribution in uv.lock.
_SDIST_HASH = "ff8360330f827dc4801a57cd18d3bc925814b6a9a05f14be1e0f8f72cc27488f"
_SDIST_SIZE = 4_553_790


def _extract_engine(archive: Path, clipper: Path) -> None:
    """Use only the exact Clipper2 release used by the supported binding."""
    with archive.open("rb") as stream:
        data = stream.read(_SDIST_SIZE + 1)
    if hashlib.sha256(data).hexdigest() != _SDIST_HASH:
        raise ValueError("Expected the pyclipr 0.1.8 source archive pinned in uv.lock.")
    base = "pyclipr-0.1.8/external/clipper2/"
    lib = base + "CPP/Clipper2Lib/"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = member.name
            if name == base + "LICENSE":
                target = clipper / "LICENSE"
            elif name == lib + "src/clipper.engine.cpp":
                target = clipper / "clipper.engine.cpp"
            elif name.startswith(lib + "include/clipper2/") and name.endswith(".h"):
                target = clipper / "include/clipper2" / Path(name).name
            else:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            assert source is not None
            with source:
                target.write_bytes(source.read())


def _build(compiler: str, clipper: Path, output: Path) -> None:
    include = sysconfig.get_path("include")
    lib = Path(sys.base_prefix) / "libs" / f"python{sys.version_info.major}{sys.version_info.minor}.lib"
    sources = [str(_SOURCE), str(clipper / "clipper.engine.cpp")]
    if Path(compiler).stem.lower() == "zig":
        # Baseline instructions and strict floating point, as FYPA's build.
        cmd = [compiler, "c++", "-mcpu=baseline", "-shared", "-O3", "-ffp-contract=off",
               "-fno-fast-math", "-fno-strict-aliasing", "-std=c++17", "-DUSINGZ=1", "-DNDEBUG",
               "-I" + include, "-I" + np.get_include(), "-I" + str(clipper / "include"),
               *sources, str(lib), "-o", str(output)]
    else:
        # /MT: in a packaged FYTA, Qt's copy of MSVCP140.dll is already loaded
        # and may be older than this compiler, which Microsoft doesn't support.
        cmd = [compiler, "/nologo", "/std:c++17", "/EHsc", "/O2", "/fp:strict", "/MT", "/LD",
               "/DUSINGZ=1", "/DNDEBUG", "/I" + include, "/I" + np.get_include(),
               "/I" + str(clipper / "include"), *sources, str(lib), "/Fe:" + str(output)]
    subprocess.run(cmd, cwd=output.parent, check=True)
    # Import in a child so Windows releases the DLL before it is moved.
    subprocess.run([sys.executable, "-c", _PROBE], cwd=output.parent, check=True)


# Two overlapping squares in one bucket fuse to one 2 x 1 rectangle.
_PROBE = """
import numpy as np
import _clipper_native
xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0],
               [1, 0], [2, 0], [2, 1], [1, 1], [1, 0]], dtype=np.float64)
out = _clipper_native.fuse(xy, np.array([5, 10], np.intp), np.array([2], np.intp),
                           np.array([0], np.intp), 1_000_000)
coords, ring_offsets, offsets, owners = out
assert list(owners) == [0] and len(ring_offsets) == 2, out
x, y = np.asarray(coords).T
assert (x.min(), x.max(), y.min(), y.max()) == (0.0, 2.0, 0.0, 1.0), coords
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sdist", type=Path, required=True,
                        help="local pyclipr-0.1.8.tar.gz (the release pinned in uv.lock)")
    parser.add_argument("--compiler", default="cl",
                        help="cl (the default, from a Native Tools prompt) or the path to zig.exe")
    args = parser.parse_args()
    target = _SOURCE.with_name("_clipper_native" + sysconfig.get_config_var("EXT_SUFFIX"))
    # Not the system's temporary folder: it can be on another drive, and a file
    # cannot be renamed across drives.
    build = _ROOT / "build"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fyta-clipper-", dir=build) as tmp:
        work = Path(tmp)
        try:
            _extract_engine(args.sdist.resolve(), work / "clipper2")
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        built = work / target.name
        _build(args.compiler, work / "clipper2", built)
        built.replace(target)
    print(f"Built {target.relative_to(_ROOT)}")


if __name__ == "__main__":
    main()
