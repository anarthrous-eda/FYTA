# Developer guide

Building the Windows executable and publishing a release, as FYPA does. To
run FYTA from source, see [Running from source](../README.md#running-from-source)
in the README.

## Building a standalone executable

The project can be packaged into a self-contained Windows folder using
[PyInstaller](https://pyinstaller.org). The recipient needs no Python
installation - they just extract a zip and double-click the `.exe`.

### Prerequisites

PyInstaller is in the opt-in `build` dependency group (not installed by
default `uv sync`) because it is only needed by whoever is doing the build,
not by users of the tool. Pull it in once:

```sh
uv sync --group build --extra spacemouse --extra gpu
```

### Optional native board calculations

The normal Python installation includes the portable solver. Windows x64
builds can also use a C++17 library for sparse assembly, the GPU board
preconditioner, repeated products, boundary terms and radiation. It uses
the existing Python and NumPy installation and the Windows thread pool.
Host residuals still sum each row in order, with double precision. The
compiled path uses NumPy's power when forming the radiation tangent.

Close running copies of FYTA before replacing a loaded library. From the
project root in an x64 Native Tools Command Prompt for Visual Studio, run

```powershell
.venv\Scripts\python.exe tools\build_board_setup.py
```

Alternatively run in PowerShell with a path to Zig. The benchmark build
used Zig 0.14.1.

```powershell
.venv\Scripts\python.exe tools\build_board_setup.py --compiler C:\tools\zig\zig.exe
.venv\Scripts\python.exe -m pytest tests/test_native_board.py tests/test_board_upper.py tests/test_native_product.py tests/test_native_radiation.py tests/test_native_fields.py tests/test_native_cache.py
```

The helper compiles in a temporary folder, tests the result in a new
process and puts the matching `.pyd` in `fyta/thermal`. Keep the build
flags in the helper. Fusing a multiply and an addition can change the
last bits of a temperature and affect later air exchanges. Build again
after a change of interpreter, NumPy ABI, C++ source or header.

The loader checks the compiled source signature once per process. A
missing, incompatible or stale library leaves the portable path active.
The solve cache includes the library and its sources. The PyInstaller
spec collects the matching Python extension and its source files when
the extension is present. Build it before packaging a native release.
Neither the installer nor an ordinary run downloads or invokes a compiler
for these board operations.

See [solve performance](solve-performance.md) for timings and the
[study commands](../studies/solve_times/README.md) for comparisons.

### Optional parallel copper union

The per-net copper union runs through pyclipr. A second, optional
extension (`fyta/geometry/_clipper_native`, as FYPA's) unions batches of
independent nets on up to four threads when at least 4 GiB of memory is
free. It speeds up the first opening of a large board and any rebuild of
its copper cache. The result is the same either way.

Download the [pyclipr 0.1.8 source archive](https://files.pythonhosted.org/packages/e3/96/c8049cfb9166c1f50d878535f2d1cdae1303e994dea7783a3f9075aa0679/pyclipr-0.1.8.tar.gz)
listed in `uv.lock`. The helper checks its SHA-256 digest and compiles
only the Clipper2 engine and headers from it, in a temporary folder. In
an x64 Native Tools Command Prompt, or with `--compiler` and a path to
Zig, run from the project root:

```powershell
.venv\Scripts\python.exe tools\build_clipper_native.py --sdist pyclipr-0.1.8.tar.gz
.venv\Scripts\python.exe tools\build_clipper_native.py --sdist pyclipr-0.1.8.tar.gz --compiler C:\tools\zig\zig.exe
.venv\Scripts\python.exe -m pytest tests/test_fast_geometry.py tests/test_pour_repair.py
```

The `.pyd` is ignored by Git. The PyInstaller spec collects it, with
Clipper2's licence, when it is present. Set `FYPA_DISABLE_NATIVE=1`
before launch to test the pyclipr path. The variable keeps FYPA's name,
like the rest of the copied geometry code.

### Import and copper worker processes

Two stages of opening a design can start worker processes:

- **Altium schematics.** For a large first import (a board file of 8 MB
  or more, no extract cache), one process reads the schematics while the
  board is parsed (`fyta/importers/altium/_schematic_worker.py`, from
  FYPA). Set `FYPA_PARALLEL_IMPORT=0` to read both in one process.
- **Copper triangles.** The viewer's copper is triangulated with Triangle
  (`fyta/geometry/copper_tris.py`, from FYPA). With 3,000 polygons or
  more, FYTA itself uses up to eight worker processes, leaving two cores
  free. Set `FYTA_COPPER_WORKERS` to choose the number, or `0` to keep
  the work in one process. A script that imports FYTA keeps the work in
  its own process unless it sets the variable, because spawned workers
  import the script again. A worker that fails or cannot start leaves its
  polygons to the main process.

Worker processes start with `spawn`. A script that sets
`FYTA_COPPER_WORKERS` or reads large Altium boards should guard its entry
point with `if __name__ == "__main__":`.

### Building

From the project root, double-click **`packaging\build_dist.bat`** (or run
it from a terminal). It will:

1. Sync the venv with the `build` group and the `spacemouse` and `gpu` extras
2. Wipe any previous `build/` and `dist/` folders
3. Run `pyinstaller packaging\FYTA.spec`
4. Copy `README.md` into the staged output so it travels with the bundle
5. Delete the intermediate `build/` folder
6. Zip the staged `dist\FYTA\` folder into a single distributable archive
7. Delete the unzipped staging folder so only the zip remains in `dist\`

The script includes the compiled libraries only if you have built them. To
build both at once, run `uv run python packaging\native_libraries.py build`
first, adding `--compiler` and a path to Zig if you don't have Visual Studio.

The first build takes about 5 minutes while PyInstaller scans all packages.
Subsequent builds are quicker. The final artefact is:

```
dist\
  FYTA.zip          ← share this single file
```

Inside the zip:

```
FYTA\
  FYTA.exe
  README.md
  _internal\
    [DLLs, .pyd files, Python runtime, ...]
    assets\
```

### Distributing

The standard distribution channel is **GitHub Releases**, and publishing one
is automated - pushing a version tag runs
[`.github/workflows/release.yml`](../.github/workflows/release.yml), which lints,
type-checks, tests, builds the compiled libraries, stamps the tag into
`__version__` (`fyta/__init__.py`), builds the PyInstaller bundle, packs it
with [Velopack](https://velopack.io), and uploads the installer, the update
packages and `FYTA_v<version>.zip` with [release notes](#release-notes).
The build and release notes jobs have read access. Only the publishing job
can write to the repository. It runs no code from the checkout.

```
git tag -a v0.1.0 -m "FYTA v0.1.0"
git push origin v0.1.0
```

Push `main` first, and check that its CI run passes, **before** tagging. The
release looks for a successful CI run from a push to `main` of exactly the
tagged commit (`packaging/ci_passed.py`), waiting up to 45 minutes for one
that is still going, and then builds without repeating the checks. With no
such run, a failed one or any trouble reading it, the release runs lint, type
check and all the tests itself. A failure there means no release is created
and the tag has to be deleted locally and on GitHub before the version number
can be reused:

```
git tag -d v0.1.0
git push origin :refs/tags/v0.1.0
```

Everything in the release must already be on `main`; the tag is only a
pointer to a commit. The release publishes live immediately (leave out
the last `gh release edit` command if you'd rather review first). The run is
under the repository's **Actions** tab on GitHub.

A tag with a suffix, such as `v1.8.0-beta.1` or `v1.8.0-rc.1`, becomes a
GitHub **pre-release**, offered only to people on the Pre-release channel. Put
a dot before the number: `rc.10` sorts after `rc.9`, but `rc10` sorts before
`rc9`. Always go up: FYTA offers a version only when it is higher than the
installed one, by the rules of [semver.org](https://semver.org/#spec-item-11).
Don't delete or rename a release's `.nupkg`, `.json` and `RELEASES` files:
installed copies read them.

[`.github/workflows/latest-commit.yml`](../.github/workflows/latest-commit.yml)
does the same for every push to `main`, for the Latest commit channel, unless
only documentation or screenshots changed. There is only ever one such release,
the pre-release tagged `latest-commit`, which each build replaces: Velopack
looks through the ten newest releases only. This workflow doesn't repeat CI's
checks and tests. It builds while CI runs, then publishes only if CI passed on
the same commit (`ci_passed.py --required`). If CI fails and passes when run
again, run this workflow's failed jobs again too. A newer push cancels an
unfinished build, and a build never replaces one of a newer commit.

Both workflows include the compiled [board](#optional-native-board-calculations)
and [copper union](#optional-parallel-copper-union) libraries. CI and a
release's own full test run are without them, and so test the portable code. Then
`packaging/native_libraries.py build` downloads the pyclipr source archive
listed in `uv.lock`, runs the two scripts in `tools/` with the runner's Visual
C++ and checks that FYTA accepts both libraries. Their own tests then run,
even when CI's result was used. After PyInstaller, `packaging/native_libraries.py bundle dist/FYTA`
checks that both are in the build. If any of this fails, nothing is published.

Both workflows start the release page with a download table (*Write the release
page*), so people can tell the installer and the zip from the updater's files.
Keep the table out of the update prompt. Installed copies get their notes
from the package and have no need for download links.

Users follow the [Download](../README.md#download) instructions in the
README.

To build and share a zip without publishing a release, run
`packaging\build_dist.bat` and send `dist\FYTA.zip` directly.

A packaged FYTA writes nothing beside `FYTA.exe`, because an installer
replaces that folder on every update. The caches go to
`%LOCALAPPDATA%\FYTA\cache`, and an example opens as a copy in
`%LOCALAPPDATA%\FYTA\ExampleDesigns` (`examples.working_copy`), which is
never overwritten once the user has changed it. A new release's version is
part of each cache's fingerprint, so a cache from an older release is
rebuilt rather than reused. Numba stamps its compiled loops with a hash of
`FYTA.exe`, so an update never runs loops compiled for another version.

### Release notes

Pushing a version tag starts the release notes job alongside the Windows
build. The release page gets a summary by subject and a link to the full
comparison. The Latest commit channel keeps its existing build notice.

GitHub and the update window use the same emoji headings. The generator
asks for British English, short labels and a single warning for each shared
limitation. The update window shows every upgrade step, then up to four
highlights from different areas. It omits empty sections and Markdown.

#### Preview a tag

In GitHub, open **Actions → Release → Run workflow**. Enter the **target**
tag, for example `v2.1.0`. Use **previous** to pick a starting tag, or leave
it blank for the highest earlier stable version in that tag's history.
The first release covers the whole project. A pre-release can be either
the target or an explicit starting tag. For `v1.5.0`, the job compares
the two released trees directly and counts commits after the replay of
`v1.4.0`, so that those earlier changes appear only once.

A manual run skips building and publishing. Read both previews in the run
summary or download the **release-notes** artifact within three days. To
preview locally without a network request, run this in a full checkout with
the version tags.

```sh
python packaging/release_notes.py v2.1.0 --previous v2.0.1 --offline
```

The job writes `build/release-notes/github.md` and
`build/release-notes/updater.txt` locally. It reads tagged history, including
merged branches. Later commits and uncommitted changes stay out of the notes.

#### Choose how to generate the summary

For grouped summaries, add an OpenAI API key as the repository secret
`RELEASE_NOTES_OPENAI_API_KEY` under **Settings → Secrets and variables →
Actions**. The optional `RELEASE_NOTES_MODEL` variable selects a model with
structured outputs. The default is `gpt-5-mini`. A release or preview using
the key makes a billable Responses API request.

The request includes up to 60,000 characters from commit messages, file
names and added Markdown in the README, docs and example designs. It
excludes archived release pages, binary file contents and program code.
The request sets `store` to `false`. The generator checks the structure
and evidence references of each item. Review the wording, particularly
any actions people need to take before upgrading.

Without the key, or if the request fails, the generator selects up to
five commit subjects and the publisher adds GitHub's own notes in a
collapsible section. If the whole notes job fails, the publisher asks
GitHub for notes and points the updater to the release page. A failed or
cancelled build still prevents publication.

#### Update published descriptions

Open **Actions → Regenerate release notes → Run workflow** on the default
branch. This [workflow](../.github/workflows/regenerate-release-notes.yml)
changes only the release description. It leaves tags, labels, downloads
and text embedded in installed packages unchanged.

1. Choose **preview** or **backup**. Set the scope to **single** with a
   tag in **first**, **range** with both **first** and **last** inclusive,
   or **all** with both fields blank. Only published stable releases count.
2. For a preview, **reviewed** uses the [saved Markdown](release-notes/)
   for the nine releases from `v1.0.0` to `v2.1.0`. For a later release, add
   its file or choose **ai** to generate new notes. That option needs the
   secret and makes one billable request per selected release. A missing
   reviewed page or failed generation stops the preview.
3. Download **release-note-plan** within 30 days. It includes a `backup/`
   directory with the original descriptions. A successful preview also
   includes complete proposed pages in `preview/` and a plan for applying
   or reversing those exact changes. A backup alone cannot be applied.
4. After review, run **apply** and enter the preview's numeric run ID in
   **preview_run**. Use **restore** with that same preview ID to undo the
   changes. Keep a local copy of the artifact if you may need to paste the
   original Markdown into GitHub after it expires.

The workflow checks every page before making the first change, then checks
each page immediately before and after saving it. Retry an interrupted
batch with the same preview ID. Pages already in the requested state are
skipped. If someone has edited a description independently, review that
edit and run a fresh preview.

Keep permanent text such as installation instructions outside
`<!-- FYTA release notes -->` and `<!-- /FYTA release notes -->`. On older
pages without these markers, the workflow replaces only the recognised
**Full Changelog** line. If the boundary is unclear, it stops.

### Updates

An installed copy updates itself through Velopack:

| File | Role |
|------|------|
| `fyta/updates.py` | The channels, the check, the download and the hand-over to Velopack. `REPOSITORY` is the only source; no setting, argument or environment variable changes it |
| `fyta/update_guard.py` | Finds every other process of this install, and the windows to name in the message about them |
| `fyta/viewer/update_ui.py` | The automatic check, *Help > Check for updates*, the prompt and *Settings > Updates* |
| `packaging/release_version.py` | Version numbers for release and latest-commit builds |

`updates.is_installed()` is true only for a packaged build in Velopack's
`current` folder beside its `Update.exe`. Everything else, such as a source
checkout or the zip, never contacts anything.

Velopack force-closes **every** process running from the install folder when it
applies an update. So FYTA hands over only when it is the only process of its
install, nothing is running in it and its windows are saved and closed. It
checks before the download, after it, and again right before the hand-over.
Another window or a command-line run holds the update back even when it is
idle: FYTA can't see from outside whether that one has changes that were not
applied. A process or thread it can't identify counts as one too. A window
that refuses to close stops the update. New background work needs nothing
added, unless it is a thread that may be stopped at any time
(`_HARMLESS` in `update_ui.py`).

Velopack can't stop a download once it has started, so the download runs in a
process of its own, which Cancel ends. Its own progress is coarse (steps of 5 %,
and for deltas nothing until each one is complete), so `updates._Meter` reads the
size of the `.partial` file it writes in the install's `packages` folder. That
gives the amount, speed and time left in the window. The window says *Preparing*
once everything has arrived and Velopack rebuilds the package from the deltas.

The Velopack package ID is `Anarthrous.FYTA`. **Never change it to `FYTA`**:
the package is installed in `%LOCALAPPDATA%\<package ID>` and uninstalling
deletes that folder, while `%LOCALAPPDATA%\FYTA` holds the user's data.

A latest-commit build is numbered from the last release and the commits since,
and the version it shows adds the commit: `v1.6.1-0.dev.12+gabcd1234`. The
caches are kept per version, so two builds must never share one.

### Continuous integration

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs the same lint,
type check and tests on every push to `main` and every pull request. The test
files are shared out over three jobs that run at the same time
([`packaging/ci_part.py`](../packaging/ci_part.py)). A new test file is picked up
by itself, and every test runs once. Each job prints how long its files took, for
the table in `ci_part.py` that keeps the jobs about equally long. Tests
marked `private` need a design that is not in the repository and skip
themselves there.

The same lint and type check run locally before every commit and push
(`.githooks/pre-commit`, `.githooks/pre-push`, both running
`.githooks/checks`; about a second each). The tests are left to CI: they
take minutes. Switch the hooks on once per clone:

```
git config core.hooksPath .githooks
```

### Customising the build

All PyInstaller settings live in **`packaging\FYTA.spec`**. Notable options:

| Setting | Default | Notes |
|---|---|---|
| `console` | `False` | No terminal window. CLI subcommands still run, but their output is not shown when launched from Explorer. Build with the environment variable `FYTA_CONSOLE=1` for one that keeps a console (errors on a crash, `FYTA.exe -v run <design>` showing "Solving on the graphics card (...)"). |
| `datas` | `assets/icon.ico`, the three `assets/logo/fyta_*.svg` files and the two `copperhead_*.svg` ones, `assets/modes/*` (the launcher's pictures: after changing an SVG, run `tools/build_card_art.py` to redraw its PNG), `fyta/data/materials.json` and `packages.json`, the example designs | Named file by file so working folders under `assets/logo` never ship. Add extra data files here if needed. |
| `binaries` | Intel MKL's DLLs, from the environment's `Library\bin` to the bundle's (the runtime, core, OpenMP threading and the kernels for each processor type); CUDA's runtime and NVRTC from their wheels' `nvidia\<lib>\bin` | pypardiso loads MKL through ctypes, looking under `sys.prefix`. Without them the solver falls back to SciPy's SuperLU: correct, about 25 times slower on the SEMI example (95 s against 3.6 s a solve). The CUDA maths libraries (cuBLAS, cuSOLVER, cuSPARSE, cuFFT, cuRAND: about 2 GB) are never called: the `gpu` extra does not install them. |
| `hiddenimports` | PyOpenGL, PySide6 GL, scipy, pypardiso, triangle, matplotlib's Agg backend, pyclipr, pynavlib, the KiCad reader, every `allegro_brd` module (imported lazily); all of CuPy, `cuda.pathfinder`, `fastrlock` and `graphlib` (CuPy's compiled modules import them unseen; `cupy.testing` too, which CuPy registers as it imports) | Extend if the app crashes on launch with `ModuleNotFoundError` - add the missing module name here. |
| `datas` (CuPy) | CuPy's own headers and data, `cuda.pathfinder`'s, and the CUDA runtime's headers at `nvidia\cuda_runtime\include` | NVRTC builds CuPy's operations from them when a run starts. Without the CUDA headers `cuda.pathfinder` starts `sys.executable` (here `FYTA.exe`) to look for them, which fails. |
| `excludes` | `tkinter`, `cadquery`/`OCP`/`vtk`/`casadi`, unused PySide6 modules | Trims ~400 MB by dropping the `altium_monkey` STEP-bounds 3D stack (never used by FYTA, which reads STEP with cascadio: about 43 MB of OpenCASCADE DLLs, collected with `collect_delvewheel_libs_directory`) and QML/PDF Qt modules. |

After editing the spec, re-run `packaging\build_dist.bat` to rebuild.

> Checked 2026-12-13 on a machine with an NVIDIA card: the bundle (about
> 1.2 GB unpacked) solves the SEMI validation example with solved air on
> the card and PARDISO for the board, the same temperatures as from source
> (76.6 °C) in the same time (about a minute). Built without the `gpu`
> extra it runs solved air on the processor. Not yet checked on a machine
> without Python: open an example, Run, and look in Messages for "pardiso"
> and "Solving on the graphics card".

## Architecture

```
FYTA.py                 thin entry point -> fyta.cli.main; syncs .venv first when
                        pyproject.toml / uv.lock changed (not in a frozen build)
fyta/
  cli.py, cli_json.py   command line; JSON documents for --json
  atomic_write.py       files written whole, and never through a link
  safe_paths.py         paths from a design or setup, tested as text before the disk
                        is touched: a file on another computer (`\\server\share`) is
                        asked about in the viewer and needs `--allow-share` on the
                        command line
  limits.py             the largest files, and the most work from one file, FYTA takes on
  spreadsheet.py        names from a design kept as text in CSV files and copied tables
  analysis.py           the compute core: resolve parts, build, solve, rows, margins
  checklist.py          what the design still needs (the Checklist tab, `FYTA gaps`)
  scenarios.py          saved what-ifs: a scenario's settings, parts, stackup, edits; compare
  autosetup/            Auto Setup: design.py (pins with names), datasheets.py (PDF
                        matching and the table parsers), classify.py (sinks, regulators,
                        thermal columns -> PartSuggestion), pins.py (pin-name rules)
  parts.py              each part's power / package / theta values and their origin
  settings.py           operating conditions (ambient, airflow and its direction,
                        warming air, surroundings, altitude, radiation, contacts, mesh)
  heatsinks.py          a part's heatsink: rating or fins, interface, spreading,
                        sink-to-air conductance, placement and drawing; the user's
                        own (Custom) sinks kept beside the library
  heatsink_shape.py     a sink's solid shape: the triangles drawn, and its STEP export
                        (one closed B-rep written directly, no geometry kernel)
  coins.py              copper coins and pedestals: solid metal through the board
                        (a rectangle, an outline or a part's pad or body; all of
                        it or a span of layers), bonded or press-fit; NCAB Group's
                        coin tips and pedestal rules (design_findings,
                        pedestal_findings)
  coin_layers.py        coins read from a drawing layer: an Altium mechanical layer,
                        a KiCad user layer, a Gerber file
  contacts.py           chassis contacts: board-face regions held at a temperature
                        or joined through a contact resistance
  chassis/              3D models around the board: model.py (STEP read part by
                        part), detect.py (the board and its parts in it),
                        contacts.py (facing faces), voxel.py (fill, inside / outside
                        air, conducting voxels), thermal.py (the solids as a
                        fem.Extra), enclosure.py (the box's air and radiation
                        nodes), run.py (hooked into analysis.run_analysis),
                        setup.py (roles, materials, contact choices), importer.py,
                        view.py (what the viewer draws)
  enclosure.py          the board in a box: the box's air from the power and walls
  cfd/                  solved air (Conditions: Air model): region.py (the air region,
                        one object with the box), mesh.py (Cartesian grids, nested
                        grids), geometry.py (board, bodies, sinks as grid solids),
                        fv3d.py (the 3D SIMPLEC solver, Numba), linsolve.py
                        (multigrid, CG, BiCGStab), nest.py (a fine grid in a coarse
                        one), turbulence.py (LVEL with Dhinsa's cap; numpy or CuPy), radiation.py (view factors by
                        rays), coupling.py (the exchange with the board model),
                        gpu.py (the linear solves on an NVIDIA card, CuPy) and
                        gpu_fv3d.py (the whole iteration there, laminar or LVEL);
                        fv2d.py is the phase-0 prototype the benchmarks ran on
  fans.py               a fan's curve against the system's resistance: the flow
  data/heatsinks.json   manufacturers' rated heatsinks (the sink library)
                        each entry sourced; makers' STEP models are linked
                        (model_url), never copied in: their terms do not allow it
  project_file.py       <design>.fyta beside the design (setup, never results); for
                        an imported Gerber set the .fyta is the design; a version
                        saved anywhere (Save Project As) names its design
  package.py            Save Package: the design, setup and files they read in a zip
  solve_cache.py        the last run, saved in the cache and shown on the next open
  board.py, stackup.py  the design as read (from FYSA)
  bodies.py             each part's 3D body: STEP model, design body, height, package
  placed.py             parts placed by hand (editor mode, pick-and-place) as components
  copper.py             per-(layer, net) copper polygons, cached (from FYSA)
  importers/, geometry/ Altium and KiCad readers, copper geometry (from FYPA via FYSA);
                        allegro/ (FYTA's: the Allegro .brd adapter over allegro-brd-decoder);
                        gerber/ (FYPA's, with X2/X3 and the job file), placement.py and
                        bom.py (pick-and-place and BOM readers), placement_parts.py;
                        tables.py (CSV, pasted text and .xlsx to a grid of cells) and
                        part_data.py (Import Part Data: headings, layouts, plan, apply);
                        geometry/step_model.py (STEP -> triangles, via cascadio)
  thermal/
    mesh.py             one Triangle mesh: conforming to every layer's copper, or by
                        copper share on a dense board; refined near the heat;
                        QUALITY_AREA sizes Draft, Standard and Fine
    fem.py              the layered P1 model, faces, barrels, 2R parts, solver
    barrels.py          vias and plated holes: kind, plating, fill -> BarrelSpec
    build.py            board + parts + settings -> ThermalModel
    convection.py, air.py  correlations and air properties (Incropera)
    materials.py        the material and package libraries (fyta/data/*.json)
    closed_form.py      reference solutions for the tests
    fypa_grid.py        FYPA's grid solver, for the cross-check test only
  report/               HTML / PDF report (collect -> model -> html / pdf); files.py:
                        its name, folder and the design / setup fingerprints
  startup.py            loads the solver and the board window before the first
                        window opens, and names each step on the splash panel
  splash.py             the panel itself: the Copperhead logo and a progress pill
  viewer/               the Qt application (window, board view, tabs, launcher);
                        report_dialog.py (Generate Report and its background build),
                        part_editor.py (editor mode), gerber_import.py (the import window),
                        layers_panel.py (FYSA's Physical layers rows),
                        realistic.py and lit_surface.py (the realistic board)
    fypa_copies/        FYPA's viewer modules, copied (GL mesh viewer, tab strip, ...)
```

**One compute core.** The window, `FYTA run` and the report all call
`fyta.analysis.run_analysis`, so their numbers cannot differ.

**Reports are records.** They are kept and passed round a team, so
`report/files.py` names them `<board>_FYTA_Rev<revision>_<date>` (suffixed
`_2`, `_3` … rather than overwrite), puts them in `Reports/` beside the design
unless the user chose a folder (kept in the project file's `report_settings`,
relative to the design when under it), and fingerprints what they are of: a
SHA-256 over the design files' names and contents, and one over the project
file's setup sections (not the viewer's, report's or scenarios' settings).
The header shows the design's file name, never its path. The header block
(design, tool, variant, revision, prepared by, generated, version, units,
fingerprint) and the file naming are meant to be the same in FYPA and FYSA.

**The model.** `thermal/mesh.py` meshes the board outline once, with every
copper edge of every layer as a constraint (so a triangle is either copper
or not on each layer) and every barrel's centre as a node, with a lattice of
seed vertices for small triangles within 3 mm of each hot part. The mesh's
quality (`settings.mesh_quality`: Draft, Standard, Fine) multiplies the area
of the automatic largest triangle and of the seeded triangles
(`mesh.QUALITY_AREA`: 8 and 2 for Draft, a half each for Fine); a largest
triangle that is given is used as it is. A board too
dense for that (more than 40 000 copper edge vertices: many layers with
thousands of vias make millions of triangles) is meshed by coverage instead:
the mesh follows the outline, the vias and the hot parts' pads and bodies,
and each triangle carries the exact share of its area that is copper on each
layer (`mesh.coverage`; per layer on worker processes for a large board when
FYTA itself is running, `mesh.PROCESS_SHARES_MIN`, `$FYTA_MESH_WORKERS`, else on
threads; the same values either way). Each barrel joins the layers over
the nodes inside its drilled hole (`build.disc_weights`): a barrel at one node
is a point contact, whose resistance grows as the mesh is refined. A barrel's
conductance is `k_Cu A / dz` with `A` from `thermal/barrels.py`: the plated
wall (plating per kind: through, blind, buried, micro, component hole) plus
the bore's fill as the copper that conducts the same (`A_bore k_fill / k_Cu`;
fills in `fyta/data/materials.json`, `via_fills`). The fill comes from the
via's IPC-4761 type and fill material, or a setting; a fitted through-hole
part's holes are solder-filled. `BuildInfo.barrels` keeps the specs, in the
model's order, for the board view (rings and 3D tubes) and the notes. Anything
laid on the board by a region (a part's pads, an exposed pad, a body, a
heatsink, a chassis contact) is taken by the area of each triangle it covers
(`build.area_weights`, `mesh.tri_share`), never by triangle centres, so the
result does not depend on how the mesh falls. `thermal/fem.py` assembles
one sheet per copper layer (copper plus its share of each neighbouring ply in
the plane), couples neighbouring layers node by node through the plies, adds
barrels and the two-resistor part nodes, and solves for the rise over
ambient. A part with no package model whose heat goes in through its pads
gets one node of its own (`PartThermal.pad_tie_k_per_w`, set by the build to
the fallback `fem.PAD_TIE_K_PER_W`, 1 K/W), joined to its pads by their
weights; its power goes in there. These tie nodes come after the bodies' own
nodes and before the heatsinks' (`ThermalModel._tie_base`). The report keeps
the pads' weighted temperature as such a part's temperature (the tie's own
P x 1 K/W rise is not a real one), and `power_density(result)` plots what
actually crosses each pad's link. Laminate thicker than `build.LAMINATE_SLAB_MM` between two layers
gets hidden sheets (`ThermalModel.inner_sheets`): unknowns after the
heatsinks', chained through the gap's resistance in equal steps, each with
a slab's in-plane conductance; they are not layers, and only
`ThermalResult.t_hidden` and `part_routes` see them. The board's edges
(`ThermalModel.edge_height_mm`, each layer's share of the thickness) lose
heat on the mesh's boundary nodes. The convection and radiation coefficients
depend on the face temperature, so the solve repeats until no unknown moves by more than the
tolerance (1 mK). It starts from the uniform rise at which the faces would shed
the power (`fem.START_GUESS`; not with a chassis or held regions), linearises
radiation by its tangent (`fem.NEWTON_RADIATION`; the routes add the tangent's
part, so the balance still closes), and mixes the last few steps (Anderson
acceleration, `fem._Anderson`); none of these moves the converged answer. The
first step factorises the matrix (MKL PARDISO through pypardiso, SciPy's
SuperLU otherwise; two steps when starting from the ambient), and later steps
run conjugate gradients preconditioned by it (`fem._pcg`), factorising again
only after a CG solve of more than `fem.REFACTOR_CG_STEPS` back-substitutions.
The pattern does not change between steps, so PARDISO's reordering is done once
(`fem._Pardiso`). A step that is not the last stops its CG solve at a
thousandth of the residual it started with (`fem.CG_FORCING`); the step that
passes the stopping test is solved on to a thousandth of the tolerance on the
largest rise (at most 1e-8), shifted uniformly so its residual sums to nothing
(`fem._close_balance`: the routes add up to the power), and tested again. Each
step's matrix is written into one fixed pattern (`fem._Merged`), and so is the
conduction matrix itself (`fem._Base` for the sheets and the laminate between
them, `fem._Structure` with a model's barrels and parts put in): the pattern
keeps an entry that comes to zero, so it does not depend on the values and is
known before them. PARDISO runs
with parallel METIS reordering, the two-level parallel factorisation and no
iterative refinement (`fem.PARDISO_IPARM`); a direct solve is refined once. Do
not hand PARDISO an ordering of your own (`iparm(5) = 1`) with the two-level
factorisation (`iparm(24) = 10`): MKL 2026.2 then returns wrong answers without
an error. The factorisation is kept for the next solve in the process
(`fem.KEEP_FACTOR`): a run with the same mesh and couplings (an edited power or
condition, a scenario) preconditions its CG solves with it from the first step,
with no reordering and no factorisation, and the same model again is solved
with it directly, to the same bits. It is kept only when it takes at most a
quarter of the free memory (`fem.KEEP_FACTOR_SHARE`; 3 GB at a million
unknowns), and released when another design is shown or the window closes
(`fem.release_kept`).
A first run does on threads what does not wait for anything else. A coverage
mesh comes back from `build_mesh(defer_shares=True)` as soon as it is
triangulated, and its copper shares are worked out while the parts are placed
(placing reads only the triangles; `ThermalMesh.finish` waits for the shares at
the end of the build, `abandon` drops them when the build is stopped). The
board's conduction pattern is found from the triangles and the stack over the
same time (`fem.start_structure`). When the model is ready, the pattern of the
first matrix the solve will factorise is foreseen from it and PARDISO's
reordering started (`ThermalModel.prepare`, `fem._Ahead`), so it runs while the
shares finish and the solve assembles its values; a solve not prepared for
starts the same thread itself. The solve uses that handle only for a matrix
with exactly the pattern reordered (any other is reordered afresh), and the
reordering reads no values, so the answer is the same to the bit
(`fem.ANALYSE_AHEAD` turns it off). None is started while a factorisation of as
many unknowns is kept, nor for held regions (their rows leave the matrix).
`tests/test_solver_ahead.py` has the checks.
A run after editing a power or a condition reuses the last run's copper union,
mesh, conduction matrix, triangle shares and body metrics, kept in memory by
what they are made from (`build.REUSE_MESH`); on a large board's first run the
copper is unioned and cleaned on worker processes while the part bodies are
read (`build.prefetch_copper`). Each stage's time goes to the log
(`analysis.StageTimer`), and STEP bodies are cached on disk by content
(`.cache/step-meshes`). `docs/validation.md` has the checks;
`tests/test_solver_speed.py` checks that the speed-ups give the same answers.

**Scenarios.** A scenario never edits the design. `fyta/scenarios.py` turns
one into the same inputs `run_analysis` already takes: merged
`ThermalSettings`, merged part setups, a board copy with stackup overrides
(`dataclasses.replace`), and `ModelEdits` (extra vias, layers filled with
copper) that `build_model` applies. So a scenario is solved by the same core
as the design, and `compare` lines the two results up part by part. The
Scenarios tab (`viewer/scenarios_tab.py`) solves on a deep copy of the
project in a worker thread, behind the base run's progress dialog
(`FytaWindow._open_solve_dialog`). A `ScenarioResult` keeps both full analyses, so
the Scenarios tables can always use the design as their reference.
The Board menu (`viewer/board_mode_menu.py`) pairs each numeric field with
Swipe and Change. `FytaWindow._board_reference_id` chooses an alternative
solved run for Board only. It falls back to the design when that result
becomes unavailable. `BoardView.field_mode` identifies the quantity on both
sides. `board_view.change_field` subtracts the reference from the active run
node by node when meshes match. Otherwise it interpolates the reference
linearly onto the active mesh (extra vias add nodes).
The selector shared by Parts, Stackup and Conditions
(`viewer/scenario_setup.py`) follows the selected row in Scenarios.
`FytaWindow.editing_scenario` is empty on load. With a scenario selected,
the setup controls read its effective settings, part setups and stackup.
Conditions records the displayed values after a refill and saves changes
relative to those readings, so rounding an inherited value creates no
override. Keep the `ConditionsTab.fields` keys in `CONDITION_LABELS` for
project round trips. Scenario edits invalidate that run alone. Base edits
clear all comparisons. The menu in `viewer/scenario_indicator.py` switches
the active design by ID without changing tabs. Setup, Board, Temperatures
and F5 follow this one selection. `FytaWindow.analysis` holds the base. `view.analysis` holds the
visible result, or nothing if a scenario still needs to run. A scenario
worker can also supply a missing base. Returning to it then needs no solve.

**Swipe.** With a compatible pair of copper layer stacks, `BoardView`
uploads both sets of triangles, even when the meshes have different node
counts. Each half uses its own mesh for point probes. The display bounds,
transform and colour scale are shared, as are isotherms for board temperature. `SwipeHandle` in
`viewer/swipe.py` passes a fraction of the canvas width to `GLMeshViewer`.
The latter clips the mesh, wireframe and per-run lines in the current GL
viewport, so supersampling and display scaling use the same divider.
Dragging changes the clip without rebuilding the geometry. The painter
clips role markers and layer peaks separately. Labels are drawn once.

**Paged tabs.** The Conditions and Settings tabs are `PagedTab`s
(`viewer/page_list.py`): a list of pages on the left and a stack on the
right. `add_page(key, title)` returns a page's scrolling layout, `show_page`
opens one by its key (the Checklist's *Open* goes through
`FytaWindow._go_to_tab`), and `set_status` puts the dimmed word beside each
name (`ConditionsTab._show_status`, `FytaWindow._show_settings_status`; the
Settings words are looked at again each time the tab is shown, as another
window may have changed a setting). A setting's widget stays an attribute of
the window (`theme_combo`, `distance_units`, `ic_designators_editor`, ...)
whatever page holds it.

**Input limits.** Every `QSpinBox` and `QDoubleSpinBox` (`UnitSpinBox`
included) says so when an entry is outside its range: the old value comes back
and a notice under the box names the limit (`viewer/input_limits.py`). The
application's one event filter (`viewer/wheel_guard.py`) sets this up before a
box is first shown, so a new form gets it by calling `setRange` alone. A limit
checked by hand, as in a table cell or a text field, needs its own message:
`show_notice`, or the window's status toast.

**Tab key in tables.** The same filter turns off `tabKeyNavigation` on every
table, which would otherwise keep the Tab key to itself. The arrow keys move
between cells, and Tab while editing one still opens the next.

**Number and drop-down box arrows.** `bench_style.sheet` gives these boxes a
border, and Qt then stops drawing their arrows, so the sheet draws them itself
(`_arrows`). A box with a border from any other sheet needs the same.

**Toasts and help tips.** `window.statusBar()` is a `ToastBar`
(`viewer/fypa_copies/toast.py`): status messages and `notify` cards stack in
the board view's bottom-right corner. `ToastBar.tip(key, text, ...)` adds a
help tip card, under an amber TIP strip, with *Don't show again* (the card
turns into "Tip hidden. Undo"), *Hide all tips* and *Got it*. It is as wide as a
status card with the same text (`card_width`), so the stack lines up. Its
timeout waits while the mouse is over it. The tips themselves, and what hiding
does, are in `viewer/help_tips.py`. `TIPS` maps a fixed key to the text, so
rewording a tip does not bring it back for someone who hid it. `show_tip(window,
key)` shows one unless tips are off or it is hidden; hiding all asks first. The
prefs are `load_help_tips` / `load_hidden_tips`; Settings > Help tips
(`FytaWindow._build_help_tips_page`, refreshed by `help_tips_changed`) turns
them on or off and lists the hidden ones. Only how-to notes are tips. A
message that says what happened, or why an action did nothing, stays a status
message: hiding it would leave the action silently doing nothing.

**Board view.** `viewer/board_view.py` drives FYPA's GL viewer
(`viewer/fypa_copies/gl_mesh_viewer.py`), whose shaders draw the heatmap and,
in 3D, the relief: each vertex is raised by its place on the colour scale.
The CPU side mirrors that lift wherever it must agree with the drawn surface:
the star (`relief_surface_z`), the outlines (mesh edges with the node values,
part bodies cut short and sampled) and the hover pick (a ray march, FYPA's
`_relief_ray_hit`). Without the relief, the 3D hover pick first casts the
cursor's ray (`_cursor_ray`, from the inverted MVP) at the part bodies and
heatsinks as drawn: `_body_fills` keeps their triangles and per-solid boxes
(`_pick_index`), and `_solid_hit` tests the boxes the ray crosses, nearest
first, then their triangles (Moller-Trumbore). A hit counts only in front of
the shown layer's plane where the ray meets it inside the board outline
(`_body_pick`), so the board hides what is behind it. The bodies' triangles,
model colours and facing light (`_body_geometry`) are kept in `_body_geo`
while the drawn solids are the same objects (a part's changed body or sink
is a new one) at the same layer spacing with the same outer layers shown;
the entry also keeps the pick index (while the same solids are pickable)
and the vertex colours drawn (while each solid's colour, opacity and
showing, the selection and Model Colours are the same), so a switch back to
3D or a recolour does not rebuild them. The colour strip is the sidebar's `ScaleController`'s
own bar, moved onto the view's corner as FYPA does. The 2D scale bar
(*View > Scale bar*) is FYTA's addition to the copied viewer
(`scale_bar_layout`, `_draw_scale_bar`); `viewer/scale_bar.py` picks its
round length, and the window tells the viewer the distance units and how far
the colour strip reaches (`set_bottom_left_inset`) so the bar keeps clear.
*View > Show Mesh* is FYPA's wireframe (`set_show_mesh_edges`,
`_draw_mesh_wireframe`: the shown triangles again with `GL_LINE`, dark grey);
`BoardView._push_mesh_edges` turns it on only after a run, as the board
before one is the outline's triangulation, not the thermal mesh. FYTA draws
it after the after-mesh copper, where FYPA draws it just after the mesh,
because the Copper view puts the exact copper over the meshed board; in 3D
that copper is lifted a hair, so the wireframe is too
(`set_mesh_edges_lift`) and is depth-tested with `LEQUAL`.

**The realistic board.** *View > Realistic Board* draws the board as made
(`viewer/realistic.py`, after VisualGerber's Realistic style, credited in
NOTICE). Every importer reads the solder mask into the extract:
`RawPad` / `RawVia` carry `mask_open_top` / `mask_open_bottom` (tenting) and
`mask_expansion_mm`; what a design draws on a mask layer goes on Altium's
Top / Bottom Solder layers (37 / 38) as tracks, arcs, fills and regions, and
the silkscreen on 33 / 34. Altium's come from altium_monkey's pad and via
records (tenting flags, the expansion as its exporters resolve it), KiCad's
from each pad's mask layers and margins, the board's or a via's
`(tenting …)` (KiCad 8's `viasonmask` plot option; KiCad's default, tented,
when nothing says) and the `F/B.Mask` and `F/B.SilkS` graphics, footprint
references and texts. A Gerber design's mask and silk files (roles 37 / 38 and
33 / 34, `design._art_regions`) become regions, and
`ExtractedProject.mask_from_layer` names the sides whose openings are the
mask file alone. `features.mask_openings` makes each side's openings (the
Solder mask row), and `features._holes` the drills each side shows, open or
tented. `RealisticBoard` builds the rest once a design (the bare copper is
the outer copper intersected with the openings through an STR tree: an
opening inside one copper polygon is taken as it is, and only the rest are
cut, each polygon once against all the openings it meets; the pad finish
is split off the same way, and only pieces that meet are unioned). The
board view builds it on a thread of its own the first time it is wanted,
drawing the plain board until it lands (`_on_realistic_built`, dropped if
the design changed meanwhile; `realistic_shown` is true only once built),
and hands it to the GL viewer's lit pass (`viewer/lit_surface.py`):
buffers of position, normal and bevel offset, drawn first in each scene with
a camera-borne key light, a fill and, for metals, a studio reflection in the
camera's frame. The outer copper is drawn from the viewer's own copper
buffers (`("copper", k)`), so it is not uploaded twice; the copper's edges are
strips whose normals lean outward, a pixel or two wide at any zoom, to read
as raised. In 3D the board's faces and edge are the depth-writing solid and
every other draw a decal over it (polygon offset, no depth write), so the
board hides what is behind it; the realistic board ignores the Layer spacing
(`_z_spacing` is 1x while it shows), so bodies sit on its true faces. The
lit pass is self-contained, meant to go to FYPA's viewer as it is.

**Overlay text and designators.** Texts are board geometry, never screen
labels: `viewer/text_geometry.py` (adapted from FYPA's `truetype_text.py` and
its loader's stroke-font layout) turns each `RawText` into its printed shape
in board mm. A stroke-font text is laid out from altium_monkey's glyph tables
and swept by a round pen of its stroke width; a TrueType text is outlined in
its face with Qt's font engine, sized by its character cell (ascent + descent)
and anchored by `box_anchor` (the glyphs' box corner) or else the cell's
bottom-left. KiCad text is centred on its anchor and kept readable. Free
overlay text joins the Overlay row's mesh and designators get their own
(`("designators", side)`), so all three views (2D, 3D, realistic:
`desig:<side>`) draw them like any other feature. Qt's font engine needs a
GUI application with fonts; without one (a script, the offscreen platform) a
TrueType text falls back to the Default stroke font. `_mesh_from`
triangulates rows of many shapes in threads (GEOS releases the GIL).

**Bench controls.** `viewer/view_toolbar.py` shares actions and the mode list
with the menu and keyboard shortcuts. It keeps the mode selector next to
Edit and centres the other controls in the space left by the editor panel.
The Parts bar uses the analysis currently shown, including a scenario.
`viewer/bench_widgets.py` also provides the scale marker and arrow spacing
popover. `viewer/bench_style.py` supplies the icons and widget styles.

The Air velocity eye and the canvas arrow share the project's
`surroundings.air_velocity` state. The cog edits `flow` through
`viewer/fypa_copies/flow_controls.py`. Older settings without a mode
use Grid. `viewer/airflow.py` samples `AirSolution.velocity_at` in board
millimetres and walks the cell faces of both grids, stopping at solids.
Plane streamlines use the in-plane components. Volume paths use all three.
The view caches the samples and sends arc coordinates to the flow shader
so motion and path visibility can change without another trace.

`viewer/bench_overlay.py` draws the background before the board. In Edit
the grid is projected onto the board plane in either view. Isotherms use
the same shader and field range in 2D and 3D, so they follow relief without
building another mesh. The interactive board starts with the FYTA
thermal ramp, which reports also use.

The Board Features panel keeps its layer rows in `viewer_settings.board_features`
and its Realistic Board rows in the optional `realistic` entry alongside them.
The panel selects the appropriate rows before each redraw, including when a
solve switches the view to Temperature. Realistic swatches inherit Appearance
colours until the user picks a project colour. Each face has separate buffers
for pad finish, other exposed metal and drills grouped by row, kind and tenting.
Changing visibility or transparency reuses those buffers. The mask blends the
colours of the opaque substrate and copper, so fading it cannot reveal the far
face in 3D. Wire features use the outline pass just above each face.

**Heatsinks and the air.** A part's `PartSetup.heatsink` (a
`heatsinks.Heatsink` dict) becomes a `fem.SinkNode` in `build._sinks`: one
unknown after the bodies', joined to the part's case or body node (or the
board under it, by area weights) through `link(g_air)` (interface plus Lee's
spreading series) and losing heat by `air(t_sink, t_air, t_surround)`, both
re-evaluated every iteration (`ThermalModel._sink_matrix`). Chassis contacts
are `fem.ContactNodes` (a Robin term) or `FixedRegion`s. Forced faces carry
`local_x_mm` (a local coefficient) and an `AirStream` (strips along the
flow); `ThermalModel._air_terms` makes each node's exchange with its air
implicit (symmetric, so the SPD solver still applies) and `AirStream.march`
updates the air after each solve, with Irons-Tuck extrapolation. Bodies and
sinks exchange over the nodes under them (`air_nodes` / `air_weights`).
`AirStream.march` goes down the flow in one order for all strips; with
`mix_mm` the strips diffuse sideways at slice boundaries (conservative,
explicit in stable sub-steps). `Face.h_factor` carries the wakes
(`build.wake_factors`). A shared sink is one `SinkNode` with `extra_links`
(`SinkLink`s); `ThermalResult.sink_parts` gives each part's heat into it.

**The heatsink dialog** (`viewer/heatsink_dialog.py`) holds no sink fields:
it keeps the chosen `Heatsink` (`set_sink`) and edits only what belongs to the
part (mounting, turn, offset, also-on, air, interface, drawing model).
`heatsink()` lays those over the chosen sink. A sink comes from the library
(`use_library`), the generator (`use_generated`) or the data-sheet form
(`viewer/heatsink_rated.py`, `use_rated`); *Edit…* reopens the generator
for a sink with no rating and the data-sheet form for one with. A rated sink
whose plate fins are described can be switched to computed (`compute_box`:
`kind` becomes `plate fin`, the rating kept in the dict).

**The heatsink generator** (`viewer/heatsink_generator.py`, *Create…* in
the heatsink dialog) works in the part's frame (`Design`: Length along X,
fins along either side) and hands the dialog a `Heatsink` in the sink's own
frame (x along the fins), turned 90° when the fins run along the Width
(`Design.heatsink`, `design_from`). Shape, drawing and STEP all come from
`heatsink_shape.shape_of`, so they cannot disagree. The STEP writer builds
the boundary itself: the base's top is the base less the fins' footprints
(shapely), and every edge where the base and a fin meet is split at every
corner on it, so each straight edge is used once each way
(`heatsink_shape.open_edges` checks; the tests also read each style back
through OpenCASCADE and compare volume and area). Elliptical-pin and
cross-cut sinks are `heatsinks.APPROXIMATED` until a sourced correlation for
each is in: the Checklist's *sink-approximated* gap says so. Its preview
(`SinkView`, on `OffscreenGLWidget`) takes the board view's mouse: right-drag
pans, Shift + right-drag orbits at `ROTATE_PX_PER_DEG`, middle-drag and the
wheel dolly.

**The user's library.** What the generator keeps, and rated sinks entered
from a data sheet, go to `custom_heatsinks.json` in the user's application
data (`heatsinks.save_user`, `user_library_path`; `FYTA_CUSTOM_HEATSINKS`
overrides it, and `tests/conftest.py` points it at a temporary file), merged
into `library()` after FYTA's own under each entry's manufacturer (`Custom`
by default for a generated one). `save_user` refuses a name FYTA's library
has (`builtin_library`), and `replaces` renames an entry in place.

**3D models (chassis).** `ThermalModel.extras` holds add-ons with unknowns of
their own after the hidden sheets' (`fem.Extra`: `size`, `conduction`,
`add_heat`, `iterate`, `report`); `chassis.thermal.ChassisSolids` is the
one there is. Its solids are one unknown each, or one per voxel; contacts
become constant couplings (to board nodes by area, to a body's node, to
another solid's unknowns, nearest-neighbour when both sides are many);
convection and radiation go on the diagonal each iteration, so the solver's
factorise-then-CG reuse still applies. As the enclosure it adds two
unknowns, the inside air and a mean radiant node (`box_nodes`): every
inside conductance (board faces and edges, bodies, sinks, the walls'
inward faces) is gathered in `solve` and referenced to them; they are not
in the matrix (a dense row with a fine voxel wall broke the direct solve)
but take their own balance after each linear solve, with Aitken steps, so
the routes still add up to the power. `chassis.run.prepare` builds it after
`build_model`; `chassis.run.solve` replaces `model.solve`.

**Solved air.** With `ThermalSettings.air_model == "solved"` (and no 3D
model), `analysis.run_analysis` calls `cfd.coupling.solve_coupled` instead
of `model.solve`. It grids the air region round the board's solids
(`cfd.geometry.board_solids`; by default a fine grid in a box round them
nested in a coarse one, `cfd.mesh.build_nested` and `cfd.nest`), then
alternates: the air solved for `EXCHANGE_EVERY` iterations with every solid
held at the board model's temperatures, then the board model solved with
each face node's, body's and sink's coefficient and local air from the air
(`Face.solved_h`, `solved_air_rise`, `solved_t_sur`; `PartBody.solved_g`;
`SinkNode.solved_g`), relaxed by `EXCHANGE_RELAX`. Standard stops on the
change still to come (`coupling.stop_test`): each watched temperature's
last steps give the ratio it is falling by, and so what is left
(`remaining_change`). Where the temperatures wander with a plume or wake,
it waits until the mean over 16 to 48 exchanges can be trusted
(`mean_doubt`) and solves the board once more against the mean air of
those exchanges (`AirSolution.averaged`). Where the air beside the board
moves as one slow mode, as between stacked boards, `coupling.Trend`
extrapolates it. Draft and Standard read the board's temperatures into the
air on the board model's own elements (`NodeWeights` with a `MeshLocator`);
Fine triangulates the nodes afresh. When the board is solved on the card
(`thermal.gpu_board`), its multigrid levels are kept after the run
(`thermal._board_cache.keep`), and a rerun on the identical conduction
matrix, after an edit to a power or a condition, takes them
(`_board_cache.take_same`). Draft and Fine stop when the board's
temperatures settle (`coupling.settled`). Every level stops at `air_max_iterations`. Each
exchange's readings are kept (`AirSolution.trace`), and
`studies/solve_times/budget.py` judges a change to any of this against
settled reference runs. Generated and STEP heatsinks conduct in the grid; the
air under a body the board model shades is filled (`geometry.shaded_underside`),
as the board model carries that gap. The window passes the last run's air
in (`run_analysis(air_start=)`) so a rerun starts from it. With CuPy (the
`gpu` extra, which `FYTA.py`'s `_sync_venv_if_stale` installs itself on a
computer with an NVIDIA card, `_nvidia_card`) and that card, `air_device` "auto" runs each iteration on
the card (`gpu_fv3d`, its CUDA kernels the Numba ones translated line for
line, checked against them in `tests/test_cfd_precision_gpu.py`) on one
grid; otherwise the processor, nested grids by default. LVEL's viscosity
there comes from `turbulence`'s own functions on CuPy arrays. After a run
the board view samples the air's velocity (`AirSolution.velocity_at`) on
the Surroundings panel's plane for the velocity arrows
(`air_region_view.plane_points`, `arrow_segments`; drawn by the viewer's
`set_arrows`, a colour per vertex). The matrices and
their solves are single precision by default (`air_precision`). The study, the
checks and the decisions are in `docs/cfd-engine-study.md` and
`docs/solved-air-report.md`.
With an enclosure, `analysis.run_analysis` solves the box first
(`enclosure.box_air`: all the power through its walls and vents), then the
board with the box's air as its ambient and the walls as its surroundings;
margins stay against the room (`Analysis.room_c`). The box's size only sets
its wall area, so the Checklist compares it with the board
(`enclosure.box_fit`): `box-too-small` when the board with its tallest parts
does not go inside the walls, `box-tight` when a wall is within
`TIGHT_GAP_MM` of a board face in still air. `box_standoff_mm` (the bottom
face's gap to its wall; 0: not given) places the board for both; without it
they take the best case.

**Part bodies.** `fyta/bodies.py` resolves each part's body (`BodyShape`:
plan outline, standoff, height, top / side / bottom areas, and the model's
triangles for drawing), in order: a STEP model assigned in `PartSetup`, the
design's model (`RawComponentBody.model`: `embedded:<id>` read from the
PcbDoc's Models streams, or a path, `${KIPRJMOD}` / `${KICADn_3DMODEL_DIR}`
expanded and `.wrl` looked for as `.step`), the design's extruded body or a
height entered, and for a two-resistor part the package's size. Areas come
from `step_model.body_metrics` (up-, side- and down-facing area by outward
normal); the gap is the area-weighted height of the downward faces.
They are worked out on the mesh before it is placed on the board
(`bodies._from_mesh`): turning, moving and mirroring in the board's plane
changes no area or height, so parts sharing a model and its 3D rotation
are measured once and only the outline is placed (`_place_outline`, the
same transform as `_place`). They are kept by the unplaced mesh's content
in memory and on disk (`.cache/body-metrics/<key>.json`); the key mixes in
the source of `step_model` and `_down_face_height` (FYTA's version in a
frozen build), so a change to how they are worked out is never answered
from old files.
`build._part_body` turns one into a `fem.PartBody`: the board's open share
under it set to 0, and the shaded nodes joined to the body node by
`convection.gap_h` (still air plus parallel-plate radiation) unless it is a
two-resistor part's case (theta_JB already contains that path; with it the
JEDEC comparison in docs/validation.md moved 10 to 25 % low). A body is a
two-resistor part's case node, else an unknown of its own after the parts'
(`ThermalModel.body_nodes`). STEP models are tessellated by cascadio
(OpenCASCADE) to GLB and read in `step_model`; the conversions are cached by
content hash, so a model used by fifty parts is read once. The STEP's colours
(a solid's styled item, a face's over it) come through as glTF materials in
linear light; `step_model` turns each back to sRGB per triangle
(`Mesh.colors`, NaN where a face has none), `bodies` keeps them as
`BodyShape.mesh_rgb`, and `BoardView._body_fills` draws them when View > Model
Colours is on (`BoardView.model_colours`) and the body is not coloured by its
temperature.

Before a run the 3D view draws the bodies from `bodies.preview_bodies`,
cached in the window by all a body is made from, so a dragged part is the
only one read again. `FytaWindow._read_preview_bodies` reads up to
`_BODIES_AT_ONCE` missing parts at once; more (a large design's first 3D
view) go to a worker thread (`preview_plan`, then `preview_read`, which leaves
the cache alone), and `_on_bodies_read` keeps the entries on the UI thread and
draws them unless another design has been opened since. A change made during
the read is read when it lands.

STEP conversions run in worker processes (spawned; `FYTA.py` calls
`freeze_support`). cascadio holds the GIL for a whole conversion, which
stalled the window once per model, and OpenCASCADE's reader settings are
process-wide, so one process converts one model at a time (`_convert_lock`,
still used when no process can be started). `step_model.read_step` hands a
conversion to one long-lived worker and waits; `bodies.part_bodies` first
gathers the model each part will read (`_prefetch_models`) and
`step_model.prefetch` converts the ones cached neither in memory nor on disk
on a pool of up to four workers, largest first. A worker that dies is
replaced and the model tried once more (another model in flight may have
killed it); a model that kills the second is reported unreadable
(`StepReadError`) instead of taking the application down.

**Placed parts and editor mode.** A placed part is a dict in the project's
`placed_parts`; `placed.with_placed_parts` returns a board copy with each as a
`RawPcbComponent` (marked `FYTA_PLACED`) and a body record of its rectangle,
so everything downstream treats it as a part. `build.part_shapes` gives a
placed part the copper under its rectangle on its mounting layer as pads. The
window keeps the board as read (`design_board`) and rebuilds `board` whenever
the placed parts change; the board view's mesh and copper are reused. Editor
mode (`viewer/part_editor.py`) uses the GL viewer's FYPA editor hooks: the
editor look, the marquee (`editorMarqueeSelected`) to draw a part, and the
drag signals with a hit test to move one.

**Snap grid.** `viewer/snap_grid.py` holds the grid for drawing on the board
by hand: `SnapGrid` (spacing, on/off, origin; `snap` to the nearest point,
`snap_step` for a move in whole steps, no Qt) and `GridControl` (the saved
state from `prefs.load_snap_grid` / `load_grid_pitch_mm`, Ctrl held as a
suspend through `snap_suspended`, the Ctrl+G menu, a `changed` signal). The
spacing is kept in mm; only the presets and texts follow the units. The
editor snaps in the host: `_on_marquee` snaps the corners before `place`, and
`_dragged_to` rounds the cursor's travel. The GL viewer only draws:
`set_snap_grid` draws the grid over the scene in 2D as thin white lines
(the RGBA overlay shader, blended) at `snap_line_step`, the spacing or the
smallest whole multiple of it (`grid_multiple`: 1, 5, 10, 50 ... times) that
keeps them apart, and only while the editor is placing or dragging with the
grid on (the editor-mode background grid never changes);
`set_marquee_snap` draws the band through the host's snap;
`editorMarqueeMoved` reports the band while it is dragged; and
`set_cursor_readout` draws the chip and crosshair beside the cursor. A later
tool that draws on the board (an enclosure, the air) makes its own
`GridControl`, which shares the saved grid, and calls the same viewer hooks.

**Supply rails and Auto Setup.** `PartSetup.sinks` (`fyta/parts.py`) holds a
part's supply rails (the class is still `Sink` and the saved key `sinks`; the
screen says "supply rails", as "sink" there would read as a heatsink); `power_mode` switches between them and the single `power_w`,
and `sinks_power` sums |V| × I with outputs subtracted. `PartSetup.auto` marks
the fields Auto Setup filled (field -> the data-sheet evidence), which
`resolve_part` reports as `FROM_DATASHEET`; editing a field removes its mark.
`fyta/autosetup` never writes the project itself: `run_autosetup` returns
`PartSuggestion`s and `apply_suggestions` turns the chosen ones into setups,
keeping hand-entered values unless told to overwrite. The data-sheet parsers
work on pypdf's text, which keeps table rows only roughly, so each value keeps
the text it came from. `tests/test_autosetup.py` uses synthetic data sheets
(made-up parts in TI's layout) through the `text_reader` hook, and one PDF
written with reportlab; never commit a vendor's data sheet.

**Import Part Data.** `fyta/importers/tables.py` reads a file, a workbook
sheet (openpyxl, imported only then) or pasted text to a `Table` of cell
texts and knows nothing of what the columns mean. `fyta/importers/part_data.py`
does the rest without Qt, in four steps the window shows one by one:
`detect` finds the heading row, the layout (a row per part, a row per part
and rail, a column per rail) and each column's parameter, by the heading
lists; `extract` turns any layout into the same records (a part, its fields,
its rails); `plan` matches them to the design's resolved parts and gives
every value a status (new, changed, same, cleared, error, blank) without
writing anything; `apply` writes the ticked parts' new and changed values as
ordinary `PartSetup`s. The review edits the plan (`edit_field`, `edit_sink`),
never the project. `PARAMS` is the list of what a column can hold and is the
only FYTA-specific part besides `apply`: FYPA's import is meant to be the same
file with its own parameters. Headings compare by `heading_key` (case and
punctuation dropped, a bracketed unit taken off as the column's unit), and
`heading_conflicts` is what keeps one heading to one parameter; the saved
lists are in `fyta/viewer/prefs.py` (only the lists that differ from the
built-in ones are stored). "Same" means "shows the same on the Parts tab"
(`same_value`), so the table's own export reads back as no change and a
library value is never turned into a user's by a round trip.
`fyta/viewer/part_import_dialog.py` is the two-step window,
`fyta/viewer/import_headings.py` the heading-names editor (Settings and the
window share it), and `PartsTab.paste_text` the paste: a block without
headings is given a `ColumnMap` from the table columns it lands on. The
pencil on an edited value is FYPA's (`fyta/viewer/edit_mark.py`).
A row whose designator cell is a spread name (`DEFAULT_SPREAD_NAMES`, or the
caller's list: Settings > Part import, `prefs.load_spread_names`) is
not a part: `extract` keeps each as its own `PartRow` with `spread` set,
`plan` adds them up into one `PartPlan` (`SPREAD_PART`, `spread_rows`) first
in the list, `apply` skips it and `spread_power` gives the watts to write
(the window's `set_spread`). A design part of that name stays a part.

**Spread power.** Three `ThermalSettings` fields (`spread_power_w`,
`spread_region`, `spread_sides`; `SPREAD_KEYS`): the low-power parts' heat as
one figure. `build.spread_heat` turns it into `ThermalModel.node_heat_w`
(heat per layer and node, already in the heat vector, the power total and the
power density): the outer copper layer of each side takes its share
(`spread_shares`: by the area of the unpowered parts' bodies on each side,
half, or one side), spread by lumped node area (evenly) or over those bodies
(`unpowered_bodies`, each by `area_weights` scaled by its area). It is
entered with the parts, not the conditions: the Parts tab's row and the
editor panel's board section are one widget (`viewer/spread_widgets.py`)
writing through `FytaWindow.set_spread`; the Conditions tab and the
`conditions-default` gap ignore it. Scenarios change it as conditions and
`power_scale` multiplies it (`run_analysis`); an enclosure's air counts it.
Import Part Data's small-parts rule (`part_data.mark_small`, its figure in
`prefs`) gives a part under the figure no power (and takes away any it had);
`spread_after` adds its power to `spread_power_w` instead and keeps each such
part's share in `ThermalSettings.spread_parts`, so the next import takes a
part's old share out before adding its new one and nothing is counted twice.

**FYPA heat files (`.fyheat`).** FYPA's *File > Export > Heat for FYTA…*
writes one file holding either or both of two things from a solved run:
each part's power (as supply rails, the way Import Part Data reads them) and
the I²R heat in the copper (planes, traces and vias). FYTA reads it with
*File > Import > FYPA Results…*; neither tool imports the other's code, so this
format is the whole contract and both developer guides carry it.

A `.fyheat` is a zip (deflate) holding:

* `manifest.json`, always:

  ```json
  {"format": "fyheat", "version": 1,
   "producer": "FYPA 1.2.3", "created": "2026-12-18T10:00:00Z",
   "design": {"name": "Board.PcbDoc", "sha256": "…or null"},
   "board_bounds_mm": [xmin, ymin, xmax, ymax],
   "run": "the run's label", "rails": ["+3V3", "GND"],
   "copper_temperature_c": 25.0,
   "layers": [{"id": 1, "name": "Top Layer"}, {"id": 32, "name": "Bottom Layer"}],
   "contents": {"parts": true, "copper": true},
   "totals_w": {"supplies": 12.0, "parts": 10.9, "copper": 0.9, "vias": 0.1}}
  ```

  `design.sha256` is of the board document the run read (the `.PcbDoc` or
  `.kicad_pcb`; null for Gerber designs); `board_bounds_mm` the board
  outline's bounds (null when unknown). `layers` lists every copper layer, top
  to bottom, by the importers' layer id (the same in both tools) and name.
  `copper_temperature_c` is the copper temperature the run's resistance used
  (null when FYPA's own electro-thermal loop set it per triangle). `totals_w`
  are for the energy check (supplies = parts + copper + vias, less what FYPA
  does not model); any may be null.
* `parts.csv`, when `contents.parts`: UTF-8, comma-separated, one header row,
  exactly the columns `Designator,Rail,Voltage (V),Current (A),Output,Power (W),Kind,Note`.
  A part has either rail rows or one total row, one designator per row:
  * a **rail row** gives `Rail` (the net), `Voltage (V)` (across the part's
    pins on that rail, as solved, positive), `Current (A)` (positive) and
    `Output` (`yes` for a rail the part feeds, else blank); `Power (W)` is
    blank. A load has one row per rail it draws from; a regulator a row for
    its input and an output row for what it delivers, so the part's power is
    its loss.
  * a **total row** gives `Power (W)` only: a series part's I²R or a diode's
    forward loss.

  `Kind` is `load`, `regulator`, `series` or `diode`; `Note` is free text.
  FYPA's supplies themselves are not listed (their power leaves the board).
* `copper.npz`, when `contents.copper` (numpy `savez_compressed`): for the
  copper layer at index *k* of `layers` (only those with heat),
  `layer<k>_tri_xy` float32 (M, 3, 2), each solved triangle's corners in mm,
  and `layer<k>_tri_w` float32 (M,), its heat in W (power density × area,
  all nets on the layer together). The vias: `via_xy` float32 (V, 2),
  `via_layers` int32 (V, 2), the indices into `layers` of the via's first and
  last copper layer, and `via_w` float32 (V,), its I²R in W.

A reader refuses another `format` or a higher `version`. Fields may be added
to the manifest in a later version 1 file; readers ignore what they do not
know.

FYTA's side: `fyta/importers/fyheat.py` reads it (no Qt), on a worker thread
with a progress toast (`FytaWindow.open_fypa_heat`), as is the copy below. The parts go to
Import Part Data as a table with a fixed `ColumnMap` (row-per-rail layout),
opened on the review. The copper is copied beside the project
(`<project>.copper.fyheat`, holding only the manifest and the copper) and
named in the project's `copper_heat` entry (`ProjectFile.copper_heat`: the
copy, on or off, and the source's details), so the export file can move.
`fyta/thermal/copper_heat.py` places it on the mesh, keeping the watts: each
layer is matched by id, then by name; a FYPA triangle's watts go to the
three nodes of the FYTA triangle its centre is in, by barycentric weight,
and a triangle much larger than the mesh's triangles there is split into
four (repeatedly) first; a point off the mesh goes to the nearest node; a
via's watts are shared evenly over the copper layers it spans. The result
is added to `node_heat_w` with the spread power. Watts on a layer FYTA has
no match for are left out and named in the build's notes. A scenario's
`power_scale` scales it by its square (I²R at the same resistance), and an
enclosure's air counts it.

**Heat routes.** `ThermalModel.part_routes` splits a part's power into net
flows out of its footprint on the mounting layer (case to air, vias, coin,
laminate, board face to air, and the rest sideways). They are net flows, so
heat from a neighbour passing through is mixed in.

**Copper coins.** A coin is a `fyta.coins.Coin` dict in
`ThermalSettings.coins` (the design's) or `Scenario.coins` (added by a
scenario, carried to the build as `ModelEdits.coins`). Only full-thickness
coins are modelled. `build.place_coins` makes each one's region, clipped to the
board, with no two overlapping (a later coin loses what an earlier one covers);
barrels inside a coin are dropped (its metal is there instead). The mesh follows
the coins: their outlines are merged into every layer's copper (a conforming
mesh) and added to `keep` (a coverage mesh), after the zone near the heat is
worked out so they do not widen it. A press-fit coin's side-wall band
(`coins.interface_band`, 0.1 mm or a tenth of its short side) has an inner
edge that is no copper edge, so `build_mesh(edges=...)` makes every mesh follow
it. `build.coin_blocks_on` turns each coin into a `fem.CoinBlock`:
`ThermalModel.sheet_conductance` mixes each triangle between the board and the
coin's metal by its share inside the coin (`k_coin h_l`, `h_l` the layer's
share of the board's thickness, `_Stack.edge_height_mm`), and `_joins` adds
the metal between neighbouring layers node by node, less the laminate already
there (`A (k / pitch - 1 / R'')`). In a press-fit band each layer's sheet
conducts across as the interface does (`w h_l / R''`, in series with the
band's metal), and `ThermalModel.inner_scale` takes the hidden laminate sheets'
in-plane conductance to zero there, so heat cannot go round the wall through
them. Every solver (CPU, GPU, solved air) takes the assembled matrix, so none
needs anything of its own. `BuildInfo.coin_regions` is what the board view
draws (an outline on every layer, and walls in 3D from `board_view.walls`);
the Checklist's `coin-*` gaps come from `checklist._coin_gaps`.

**Spans, metal bases and pedestals.** A coin's `top` / `bottom` (copper layer
names) give its span; `coins.coin_span` turns them into stack indices (None:
an unknown layer, a span of one layer, a pedestal with no base). Only coins
whose spans share a layer are kept from overlapping, so two may stack as a
stepped coin; a barrel is dropped only when its own span lies inside a coin's.
`build._span_heights` gives each layer's share of the board's thickness inside
the span (a span's end layer keeps the laminate on its far side), and a
`CoinBlock` touches only its `layers` and the gaps between them;
`ThermalModel.inner_scale(li)` cuts a press-fit wall's hidden sheets gap by
gap. `ThermalSettings.base_layer` / `base_metal` make one copper layer the
board's metal base: `build._stack` gives it the metal's k (in plane and in
the half-thickness terms of `r_between`), and `_build_model` makes it solid over
the whole board (as a filled layer). Its thickness is the stackup's, so the
Stackup tab's ply-thickness override sets it. A pedestal is a `Coin` with
`kind == "pedestal"`: its span runs from its circuit layer (`top`, else its
part's side) to the base, and `Coin.metal(settings)` is the base's metal.
`coins.pedestal_findings` checks NCAB's pedestal rules (A, B, D, E, F), and the
Checklist keeps coin tips and pedestal rules apart by kind.

`fyta/coin_layers.py` reads coins from a drawing layer without changing the
importers (which are kept close to FYPA's): Altium's mechanical-layer
primitives are already in the extract; a KiCad board's user layers are read
again from the `.kicad_pcb` with the importer's own helpers and its y flip;
a Gerber file is rendered with `render_gerber_to_shapely`. A drawn outline is
taken along its middle (`polygonize` of the centre lines; a stroked Gerber
outline's inner edge grown by half its stroke), and a shape covering most of
the board (its outline drawn on the same layer) is left out.

**Sources.** Every material and package value cites its source beside it in
`fyta/data/*.json`, and values FYTA assumes say so (`assumption`). The
correlations cite Incropera's equation numbers in `thermal/convection.py`.
Keep it that way: a number without a source is a bug.

**Threads.** OpenBLAS is held to one thread (`fyta/__init__.py`), as FYPA
does; MKL is left to choose. Loading and solving run in worker threads; the
window stays live and Stop cancels between steps.

**Caches.** The extract and copper caches live in `.cache\<design>_<hash>\`
in FYTA's own folder (beside `FYTA.py`), or under
`%LOCALAPPDATA%\FYTA\cache` in a packaged build or when that folder is
read-only. Each is
fingerprinted with FYTA's version, the code that builds it and the design
files' size and time, so a stale cache is rebuilt rather than reused.
The last run of each variant is saved there too (`solve_<variant>.pkl.gz`,
`solve_cache.py`; a project file saved away from the design is a version with
runs of its own, `solve_<variant>~<hash of its path>.pkl.gz`) and shown on the next open that isn't clean. Its key is in
two halves. A changed board, variant or solver code throws the run away. A
changed setup (`.fyta` solve inputs, the parts as resolved, the STEP files
read) shows it marked out of date. The conduction matrix and the mesh's
per-triangle caches are left out of the file and rebuilt on demand, which
cuts it to about a quarter (about 6 MB gzipped for 125k nodes).

**Clean open.** *Open Design (Clean)* (`open_design(clean=True)`, whose
`reset_setup` follows `clean` unless given) skips the caches and the saved run,
and, as FYPA's clean import does with its setup sidecar, renames the project
file beside the design to `.bak` first (`project_file.set_aside_beside`: the
`.fyta`, the legacy `.heta` and the per-user copy), along with that version's
saved runs (`solve_cache.set_aside_runs`), so the design opens with no setup.
A project file saved elsewhere, and a Gerber design or sandbox board (its own
project file), are kept. *Reload Design* and the design watch pass
`reset_setup=False`. The command line's `--clean` only skips the caches.

**Sandbox boards.** A fourth design kind beside Altium, KiCad and Gerber
(`design_source.SANDBOX`): a `.fyta` whose `source_kind` is `"sandbox"` and
whose `sandbox` section holds the board's width, height and stackup, one row
per copper layer (copper, the dielectric below, `solid` or `bare`)
(`fyta/importers/sandbox.py`). `kind_of_path` reads a `.fyta`'s `source_kind`
to tell it from a Gerber design; `is_project_design` holds for both, so the
setup is saved in the design file, Save a Copy makes a board of its own and a
package holds the file alone. `board_extract` builds the record the rest of
FYTA reads: the outline (rectangle, rounded or polygon), holes as board
cut-outs, the stackup and ply stack, and copper regions: the board's shape on
each solid or partial layer, the pours, and the copper each placed part stands
on (its body grown by `part_copper_mm`, net `<designator>_PAD`; parts are
placed parts). A partial layer is listed in the record's `copper_coverage`, and
`thermal.build._stack` gives that layer's copper the share of the conductor's
k. Its `pcbdoc_path` is an inputs stamp in the cache folder, rewritten only
when the board's definition or where its placed parts stand changes, so the
copper cache and the saved run follow the copper rather than every save of the
`.fyta`. When placed parts change or a pour is drawn (editor mode's Place
Copper), the window rebuilds the board and its copper in place
(`FytaWindow.refresh_sandbox_board`). The stackups offered are
`fyta/data/stackups.json`. *File > Edit Sandbox Board…* writes the Stackup
tab's ply thicknesses into the board and clears them from
`stackup_overrides`, then reloads.

**Allegro boards.** `fyta/importers/allegro/` adapts a `.brd` read by
[allegro-brd-decoder](https://github.com/anarthrous-eda/allegro-brd-decoder)
(`allegro_brd`, GPL-3.0-or-later; a git dependency pinned to a tag in
`[tool.uv.sources]`) into `ExtractedProject`. `is_allegro_path` checks the first
four bytes, since Eagle also uses `.brd`; `design_source.kind_of_path` returns
`ALLEGRO` and `extract_project` dispatches to `extract_allegro_project`, which
is not cached (fast enough, as KiCad). The decoder's model is already in mm,
y up, counter-clockwise angles, so nothing is mirrored. Layer ids are 1, 2..31,
32 top to bottom; more than 32 copper layers is refused. Through pads are
Multi-Layer with a `layer_variations` entry where the padstack changes (size 0
where it has no pad); chamfered and shape-symbol pads get a small record plus
the exact outline as a region, as KiCad's custom pads do. Negative plane layers
are turned into ordinary copper here (`_plane_regions`): each plane shape less
the antipads of pads and vias of other nets (an STRtree query per shape) less
the void lines; a pad or via joins a plane only inside a shape of its own net
(`_PlaneRegions`, so split planes work), and elsewhere it gets no ring there
(a size-0 variation, or the via's `unconnected_layer_ids`). The stack-up is
FYTA's default with the board's layer names, and a load note says so. To work
on the decoder alongside FYTA, `uv pip install -e ../allegro-brd-decoder`
replaces the pinned copy in the venv. `tests/test_allegro_import.py` covers a
board built in code, the decoder's public test boards when downloaded
(`ALLEGRO_BRD_TESTDATA`, or `testdata/kicad` in a decoder checkout beside FYTA),
and a private board named by `ALLEGRO_BRD_PRIVATE` (copied to a temporary
folder; nothing about it is asserted or printed).

**Tests.** `uv run pytest -n 4 --dist loadfile` runs everything on the internal
test designs and on synthetic cases, four files at a time. Keep `loadfile`:
some tests build on earlier ones in their file, and with `worksteal` they can
hang. Each of the four workers has one solver thread (`tests/conftest.py`),
because their threads would otherwise compete for the cores, so
`uv run pytest -m threads` runs the tests of the multithreaded Numba and
PARDISO code again with every thread. Mark a new test file of such code with
`pytestmark = pytest.mark.threads`. CI runs both commands. Plain
`uv run pytest` still runs everything one test at a time, with every thread,
and is the quickest way to run a single file. `tests/conftest.py` deletes the
windows a test leaves behind, so a test can't use a window that another test
made, only one from a shared fixture. The GUI tests run off screen
(`QT_QPA_PLATFORM=offscreen`) on a private copy of the KiCad internal test design, so no
project file is written into the repository.
