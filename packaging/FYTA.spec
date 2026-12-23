# -*- mode: python ; coding: utf-8 -*-
#
# PyInstaller spec for FYTA  --  onedir build (FYPA's packaging/FYPA.spec,
# adapted)
#
# Run via packaging/build_dist.bat, or manually from the project root:
#   uv run pyinstaller packaging/FYTA.spec
#
# This spec lives in packaging/, but the project files it references sit one
# level up at the repo root. SPECPATH (injected by PyInstaller) is this file's
# own directory, so _REPO_ROOT below resolves correctly no matter what the
# current working directory is.

import glob
import os
import sys
from importlib.machinery import EXTENSION_SUFFIXES

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_delvewheel_libs_directory,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

_REPO_ROOT = os.path.abspath(os.path.join(SPECPATH, os.pardir))

# The optional board library is imported by name only when a solve needs it.
_board_imports = ['fyta.thermal._board_setup'] if any(
    os.path.isfile(os.path.join(_REPO_ROOT, 'fyta', 'thermal', '_board_setup' + ext))
    for ext in EXTENSION_SUFFIXES
) else []
_board_sources = [
    (path, 'fyta/thermal')
    for pattern in ('_board_setup.cpp', '_board_*.h')
    for path in glob.glob(os.path.join(_REPO_ROOT, 'fyta', 'thermal', pattern))
] if _board_imports else []

# The optional parallel copper union (tools/build_clipper_native.py), imported
# by name in fyta/geometry/_clipper_fuse.py when present. Clipper2's licence
# ships with it, as FYPA's build does.
_clipper_imports = ['fyta.geometry._clipper_native'] if any(
    os.path.isfile(os.path.join(_REPO_ROOT, 'fyta', 'geometry', '_clipper_native' + ext))
    for ext in EXTENSION_SUFFIXES
) else []
_clipper_notices = [
    (os.path.join(SPECPATH, 'Clipper2-LICENSE.txt'), 'licenses/clipper2'),
] if _clipper_imports else []

# altium_monkey loads ~16 submodules via importlib.import_module at package
# import time (_mark_declared_public_surfaces) plus more in its lazy __getattr__.
# Static analysis misses these, so pull the whole package in explicitly.
_altium_monkey_submodules = collect_submodules('altium_monkey')
# Its dist-info, so Help > About and the extract cache's key can read the
# release FYTA was built with (importlib.metadata) without importing it.
_altium_monkey_metadata = copy_metadata('altium-monkey')

# The window icon, the launcher's logo and the splash panel's - named file by file, so working
# folders under assets/logo (drafts, references) never ship.
_assets = [(os.path.join(_REPO_ROOT, 'assets', 'icon.ico'), 'assets'),
           (os.path.join(_REPO_ROOT, 'assets', 'icon_editmode.svg'), 'assets')] + [
    (os.path.join(_REPO_ROOT, 'assets', 'logo', name), os.path.join('assets', 'logo'))
    for name in ('fyta_mark.svg', 'fyta_wordmark.svg', 'fyta_wordmark_mono.svg',
                 'copperhead_gem.svg', 'copperhead_wordmark.svg')
] + [
    # The launcher's mode cards (marks and hero images).
    (p, os.path.join('assets', 'modes'))
    for p in glob.glob(os.path.join(_REPO_ROOT, 'assets', 'modes', '*'))
] + [
    # The material, package, heatsink, sandbox stackup and chassis material libraries
    # (fyta/thermal/materials.py and fyta/chassis/setup.py read them from fyta/data,
    # under _MEIPASS when frozen).
    (os.path.join(_REPO_ROOT, 'fyta', 'data', name), os.path.join('fyta', 'data'))
    for name in ('materials.json', 'packages.json', 'heatsinks.json', 'stackups.json',
                 'chassis_materials.json')
] + [
    # The example designs the launcher opens (fyta/examples.py): the shipped
    # source files only, never a project file or cache left beside them.
    # FYPA's test boards (InternalTestDesigns/) are for the tests and are not shipped.
    (p, os.path.join('ExampleDesigns', 'QFN_10W'))
    for ext in ('SchDoc', 'SchLib', 'PcbDoc', 'PcbLib', 'PrjPcb')
    for p in glob.glob(os.path.join(_REPO_ROOT, 'ExampleDesigns', 'QFN_10W', '*.' + ext))
] + [
    (p, os.path.join('ExampleDesigns', 'KiCad_QFN_10W', *sub))
    for sub, pattern in (((), '*.kicad_*'), ((), '*-lib-table'),
                         (('QFN_10W.pretty',), '*.kicad_mod'), (('3dmodels',), '*.step'))
    for p in glob.glob(os.path.join(_REPO_ROOT, 'ExampleDesigns', 'KiCad_QFN_10W', *sub,
                                    pattern))
] + [
    # The validation boards (tools/make_validation_examples.py): their projects
    # ship too, as they hold the measured conditions and the parts' setup.
    (p, os.path.join('ExampleDesigns', os.path.basename(os.path.dirname(p))))
    for d in glob.glob(os.path.join(_REPO_ROOT, 'ExampleDesigns', 'Validation_*'))
    for pattern in ('*.kicad_pcb', '*.kicad_pro', '*.fyta', 'README.md')
    for p in glob.glob(os.path.join(d, pattern))
] + [
    # The sandbox board example (tools/make_sandbox_example.py): its .fyta is the design.
    (p, os.path.join('ExampleDesigns', 'Sandbox_Board'))
    for pattern in ('*.fyta', 'README.md')
    for p in glob.glob(os.path.join(_REPO_ROOT, 'ExampleDesigns', 'Sandbox_Board', pattern))
]

# pypardiso calls Intel MKL's PARDISO through ctypes (mkl_rt), which static
# analysis cannot see. The mkl wheel puts its DLLs in the environment's
# Library\bin, not in a package, and pypardiso looks for mkl_rt under
# sys.prefix (the bundle's root when frozen): ship them to Library\bin there.
# mkl_rt picks the threading layer (Intel OpenMP) and the kernels for the
# processor it runs on (def, mc3, avx2, avx512, avx10) as it loads; the
# cluster, VML and offload libraries are never used. Without these the
# solver falls back to SciPy's SuperLU, correct but several times slower.
_mkl_dir = os.path.join(sys.prefix, 'Library', 'bin')
_mkl_binaries = [
    (p, os.path.join('Library', 'bin'))
    for name in ('mkl_rt.*.dll', 'mkl_core.*.dll', 'mkl_intel_thread.*.dll',
                 'mkl_sequential.*.dll', 'mkl_def.*.dll', 'mkl_mc3.*.dll',
                 'mkl_avx2.*.dll', 'mkl_avx512.*.dll', 'mkl_avx10.*.dll', 'libiomp5md.dll')
    for p in glob.glob(os.path.join(_mkl_dir, name))
]

# cascadio (STEP models, fyta/geometry/step_model.py) is a delvewheel wheel:
# its OpenCASCADE DLLs sit in site-packages/cascadio.libs, beside the
# package, where collect_dynamic_libs does not look. cascadio/__init__.py
# adds that folder to the DLL search path when it exists.
_cascadio_datas, _cascadio_binaries = collect_delvewheel_libs_directory('cascadio')
# Its version is part of the STEP mesh caches' keys, and those outlive an update.
_cascadio_datas += copy_metadata('cascadio')

# Solved air on an NVIDIA graphics card (fyta/cfd/gpu.py, gpu_fv3d.py): CuPy
# (the gpu extra, which the build syncs) and the two CUDA libraries FYTA's
# kernels need: the runtime (cudart) and the compiler that builds the kernels
# when a run starts (NVRTC). CuPy's compiled modules import one another out
# of sight of the analysis, and NVRTC compiles CuPy's own operations from its
# headers, so the whole package and its data go. (The gpu extra installs
# only these two of CUDA's libraries: the maths ones, cuBLAS, cuSOLVER and
# the rest, about 2 GB, are never called.) The card's driver is the user's own.
# Built without CuPy (no gpu extra), the build still works: solved air then
# runs on the processor.
try:
    import cupy  # noqa: F401
except ImportError:
    _cupy_imports, _cupy_datas, _cupy_binaries = [], [], []
else:
    _cupy_imports = [m for pkg in ('cupy', 'cupy_backends', 'cuda.pathfinder')
                     # (cupy.testing too: CuPy registers it, lazily, as it imports)
                     for m in collect_submodules(pkg)] + [
        'fastrlock', 'fastrlock.rlock',
        'graphlib',   # standard library, imported by CuPy's compiled code
    ]
    # NVRTC compiles CuPy's operations with the CUDA runtime's headers
    # (cuda.pathfinder finds them as a wheel has them: nvidia/cuda_runtime/
    # include, the bundle's root standing for site-packages; were they
    # missing, it would start sys.executable, here FYTA.exe, to look).
    _site = os.path.dirname(os.path.dirname(cupy.__file__))
    _cudart_include = os.path.join(_site, 'nvidia', 'cuda_runtime', 'include')
    _cupy_datas = (collect_data_files('cupy', excludes=['**/*.pyx', '**/*.pxd'])
                   + collect_data_files('cuda.pathfinder')
                   + [(p, os.path.join('nvidia', 'cuda_runtime', 'include',
                                       os.path.relpath(os.path.dirname(p), _cudart_include)))
                      for p in glob.glob(os.path.join(_cudart_include, '**', '*'),
                                         recursive=True)
                      if os.path.isfile(p)])
    # Kept in their wheel's folders (nvidia/<lib>/bin), where CuPy looks.
    _cupy_binaries = [b for lib in ('cuda_runtime', 'cuda_nvrtc')
                      for b in collect_dynamic_libs('nvidia.' + lib)]

a = Analysis(
    [os.path.join(_REPO_ROOT, 'FYTA.py')],
    pathex=[_REPO_ROOT],
    binaries=_mkl_binaries + _cascadio_binaries + _cupy_binaries,
    datas=(_assets + _cascadio_datas + _cupy_datas + _board_sources + _clipper_notices
           + _altium_monkey_metadata),
    hiddenimports=[
        # PyOpenGL resolves its platform backend and array handlers at runtime
        # via string-based imports - static analysis cannot see them.
        'OpenGL.platform.win32',
        'OpenGL.arrays.numpymodule',
        'OpenGL.arrays.ctypespointers',
        # The board view (FYPA's GL mesh viewer).
        'PySide6.QtOpenGL',
        'PySide6.QtOpenGLWidgets',
        # The launcher's mode-card artwork (QSvgRenderer, imported lazily).
        'PySide6.QtSvg',
        # scipy uses lazy sub-module loading; hooks sometimes miss these
        # (the thermal solver's fallback and preconditioned CG).
        'scipy.sparse.linalg',
        'scipy.sparse.csgraph',
        'scipy.spatial',
        # The thermal solver and mesher.
        'pypardiso',
        'triangle',
        # The Allegro .brd decoder, imported lazily by fyta/importers/allegro.
        *collect_submodules('allegro_brd'),
        # The report's temperature maps.
        'matplotlib.backends.backend_agg',
        # Excel workbooks (Import Part Data), imported lazily inside
        # fyta.importers.tables.read_workbook.
        'openpyxl',
        # Clipper2 fuse backend (compiled pybind11 ext) is imported behind a
        # try/except in fyta/geometry/_clipper_fuse.py, which PyInstaller's
        # analysis can skip - name it explicitly so the fast path ships.
        'pyclipr',
        # STEP reader (compiled nanobind ext), imported lazily inside
        # fyta.geometry.step_model.read_step.
        'cascadio',
        'cascadio._core',
        # 3Dconnexion SpaceMouse (optional extra: uv sync --extra spacemouse)
        'pynavlib',
        'pynavlib.pynavlib_interface',
        # KiCad import: reached through design-source dispatch - named so a
        # frozen build can't ship without it.
        'fyta.importers.kicad',
        'fyta.importers.kicad.extract',
        'fyta.importers.kicad.sexpr',
        'fyta.importers.design_source',
        # Installer and updater, imported inside functions in fyta/updates.py.
        'velopack', 'velopack.velopack',
    ] + _altium_monkey_submodules + _cupy_imports + _board_imports + _clipper_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # Trim ~400 MB of unused dependencies. altium_monkey has a deferred
    # `import cadquery` for STEP-file 3D-model bounds, which FYTA never
    # uses (it is guarded by try/except ImportError).
    excludes=[
        'tkinter',           # ~10 MB, never used
        # ---- cadquery / OpenCASCADE stack: ~370 MB ----
        'cadquery',
        'OCP',
        'cadquery_ocp',
        'vtk',
        'vtkmodules',
        'casadi',
        # ---- unused PySide6 modules: ~18 MB ----
        # FYTA uses QtCore / QtGui / QtWidgets / QtOpenGL / QtOpenGLWidgets.
        'PySide6.QtQml',
        'PySide6.QtQmlModels',
        'PySide6.QtQmlWorkerScript',
        'PySide6.QtQuick',
        'PySide6.QtQuickWidgets',
        'PySide6.QtPdf',
        'PySide6.QtPdfWidgets',
    ],
    noarchive=False,
    optimize=0,
    # Numba needs the original files to cache its air and board kernels.
    module_collection_mode={
        'fyta.cfd': 'pyz+py',
        'fyta.thermal._exchange': 'pyz+py',
        'fyta.thermal._aggregation': 'pyz+py',
        'fyta.thermal.gpu_board': 'pyz+py',
    },
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='FYTA',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    # GUI launcher - no terminal window. CLI subcommands still run but their
    # stdout/stderr is discarded. Set FYTA_CONSOLE=1 for a build that keeps
    # a terminal (to see the CLI's output when checking a build).
    console=os.environ.get('FYTA_CONSOLE') == '1',
    icon=os.path.join(_REPO_ROOT, 'assets', 'icon.ico'),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name='FYTA',
)
