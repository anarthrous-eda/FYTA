"""Optionally build FYTA's Windows board extension.

Run with FYTA's Python in an x64 Native Tools command prompt, or give
--compiler the path to zig.exe. Neither compiler is needed at run time.
Keep IEEE rounding and order of operations consistent with _aggregation.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SOURCE = _ROOT / "fyta" / "thermal" / "_board_setup.cpp"


def _build(compiler: str, output: Path, fingerprint: str) -> None:
    include = sysconfig.get_path("include")
    lib = Path(sys.base_prefix) / "libs" / f"python{sys.version_info.major}{sys.version_info.minor}.lib"
    define = "FYTA_BOARD_BUILD=" + fingerprint
    if Path(compiler).stem.lower() == "zig":
        cmd = [compiler, "cc", "-D" + define, "-x", "c++", "-std=c++17", "-O3", "-march=baseline",
               "-fno-exceptions", "-fno-rtti", "-ffp-contract=off", "-fno-math-errno",
               "-nostdlib++", "-shared", "-I" + include, "-I" + np.get_include(),
               _SOURCE, "-x", "none", lib, "-o", output]
    else:
        cmd = [compiler, "/nologo", "/D" + define, "/std:c++17", "/O2", "/fp:strict", "/MD", "/LD",
               "/I" + include, "/I" + np.get_include(), _SOURCE, lib, "/Fe:" + str(output)]
    subprocess.run(cmd, cwd=output.parent, check=True)
    # Import in a child so Windows releases the DLL before it is moved.
    subprocess.run([sys.executable, "-c", _PROBE, fingerprint], cwd=output.parent, check=True)


_PROBE = """
import sys
import numpy as np
import _board_setup
if _board_setup.source_id != sys.argv[1]:
    raise ValueError("Mismatched FYTA board extension")
a = (np.array([0,2,4], np.int32), np.array([0,1,0,1], np.int32), np.array([2.,-1.,-1.,2.]))
out = np.empty(2)
_board_setup.matrix_vector(2, a, np.array([1., 3.]), out, None)
np.testing.assert_array_equal(out, [-1., 5.])
assert _board_setup.peak_change(2, out, None) == 5.
_board_setup.change_entries(2, a[2], np.array([0, 3], np.int64), out, None)
np.testing.assert_array_equal(out, [2., 2.])
face = (np.ones(2), np.ones(2), np.ones(2), np.zeros(2), np.ones(2), np.ones(2),
        np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2))
_board_setup.face_terms(2, 2, face, 1., 0.25, 0.)
np.testing.assert_array_equal(face[6], [1.e-6, 1.e-6])
_board_setup.finish_terms(2, 2, (face[0], face[1], face[10], face[8], face[9]))
np.testing.assert_array_equal(face[9], [1., 1.])
upper, ia, ja = _board_setup.upper_triangle(a[0], a[1], 2)
np.testing.assert_array_equal(upper, [0, 1, 3])
np.testing.assert_array_equal(ia, [1, 3, 4])
np.testing.assert_array_equal(ja, [1, 2, 2])
fourth = _board_setup.mean_fourth(np.array([[0, -1]], np.int32), np.array([1.]),
                                   np.full(6, 3.), 1., 2)
np.testing.assert_array_equal(fourth, [(16. + 81.) / 2.])
ip, jj, p, relax, m = _board_setup.prolongation(a, 2, 20, .30, .055)
np.testing.assert_array_equal(p, [1., 1.])
r = (np.array([0,2], np.int32), np.array([0,1], np.int32), p)
ci, cj, v = _board_setup.coarse_matrix(r, a, (ip,jj,p), 1, 2)
np.testing.assert_array_equal(v, [2.])
# Two copper nodes, two hidden sheets and no in-plane neighbours.
ip = np.array([0,1,2,5,8], np.int32)
jj = np.array([0,1,0,2,3,1,2,3], np.int32)
v = np.array([2.,2.,-1.,2.,-1.,-1.,-1.,2.])
plan = _board_setup.prepare_laminate((ip,jj,v), 2, 1, 0, 2)
out = np.empty(4)
_board_setup.laminate_product(plan, 2, v[:2], np.arange(4.), out, None)
np.testing.assert_array_equal(out, [0.,2.,1.,3.])
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", help="cl.exe or zig.exe, including a path if needed")
    args = parser.parse_args()
    if sys.platform != "win32" or sysconfig.get_platform() != "win-amd64":
        parser.error("The compiled setup uses the Windows x64 thread pool")
    compiler = (shutil.which(args.compiler) if args.compiler else
                shutil.which("cl.exe") or shutil.which("zig.exe"))
    if not compiler or Path(compiler).stem.lower() not in ("cl", "zig"):
        parser.error("Run in an x64 Native Tools prompt or use --compiler with a path to zig.exe")
    output = _SOURCE.with_name(_SOURCE.stem + sysconfig.get_config_var("EXT_SUFFIX"))
    sys.path.insert(0, str(_ROOT))
    from fyta.thermal._native import source_id
    build = _ROOT / "build"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build) as directory:
        built = Path(directory) / output.name
        _build(str(Path(compiler).resolve()), built, source_id(_SOURCE.parent))
        built.replace(output)
    print("Built and tested", output)


if __name__ == "__main__":
    main()
