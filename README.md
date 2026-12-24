# FYTA - FEM Ψ-parameter Thermal Analyser

**Free, open-source thermal analysis for PCBs.** FYTA reads an Altium,
KiCad or Cadence Allegro design (or a set of Gerber files) directly and shows you how hot the board gets, where, and how
much margin each part's junction has, in still or moving air.

![FYTA board view](screenshots/viewer.png)

> **Disclaimer:** FYTA is a design-aid tool. Treat its results as guidance
> and validate against measurement. See [Validation](docs/validation.md) for
> how the solver compares with closed-form answers, and what has not been
> validated yet.

## What it does

- **Board temperatures**: a steady-state finite-element model of every copper
  layer as it is drawn (traces, pours, planes), the laminate between them and
  the vias, cooled by natural or forced convection and by radiation. Shown as
  a GPU heatmap per layer you can pan, zoom, probe and stack in 3D, or raise
  into a relief where each hotspot is a peak, with the thermal mesh drawn over
  it as a wireframe if you want to see how finely each place is meshed.
- **Heat flow and power density** views that show the paths the heat takes.
- **Part margins**: with a part's θJC and θJB (the JEDEC two-resistor model)
  FYTA estimates its junction temperature and the share of its thermal budget
  it uses, and flags parts over their limit or over 85 % of it. A part with an
  exposed pad or tab and a θJC(bottom) is joined to that pad instead.
- **Supply rails and Auto Setup**: a part's power can be one figure or the sum
  over the rails it draws from (|V| × worst-case I for each), with a
  regulator's output subtracted. Auto Setup finds each part's supply rails and
  regulators from the schematic's pin names, and with a folder of data sheets
  fills in the worst-case currents, θJC, θJB, θJC(bottom) and Tj max, each
  with the data-sheet text it came from, for you to review.
- **Import part data**: each part's power, supply rails and package values from
  an Excel workbook, a CSV file or cells pasted into the Parts table, whether
  the sheet gives one power per part, a row per rail or a column per rail. You
  review every value against what the part has, and can edit it, before it is
  applied; the heading names it reads by are yours to extend.
- **Spread power** (the "peanut butter"): enter the main hot parts one by one and
  the rest as one figure, spread over the board on top of their power: evenly, or
  over the bodies of the parts with no power, split between the sides by those
  parts' area (or half each, or one side). Entered on the Parts tab, in editor
  mode with no part selected, by an OTHER / MISC / REST row of an imported sheet,
  in a scenario, or with `--spread` on the command line.
- **Results from FYPA**: a heat file FYPA writes from a solved run brings in each
  part's power as its supply rails (a regulator's loss as input less output),
  reviewed as an import, and the I²R heat in the copper's planes, traces and vias,
  placed on each copper layer where FYPA solved it.
- **Part bodies in 3D**: each part's body loses heat from its top and sides, and
  the board under it is covered and joined to it across the air gap. Bodies come
  from STEP models (the design's own, embedded or linked, or one you assign), an
  Altium extruded body, a Gerber X3 height or a height you enter, and are drawn
  on the board in 3D coloured by their temperature, or in the STEP model's own
  colours (View > Model Colours).
- **Heatsinks** on any part: rated (a data sheet's θSA, or its curve against air
  speed) or computed from plate or pin fins, on the part's case through an interface
  or board-mounted, with the base's spreading resistance; drawn in 3D from the fins or
  a STEP model. Computed plate-fin sinks are checked against a manufacturer's ratings.
- **Airflow and surroundings**: the air's direction, a speed or a fan's volume through a
  duct, the bottom face's own air, a local coefficient along the flow, air that warms
  as it passes so parts downstream see warmer air, radiation surroundings at their own
  temperature, and altitude.
- **Chassis contacts**: regions of a board face held at a temperature or joined to a
  chassis through a contact resistance (a cold plate, a gap pad, a mounting hole), drawn
  out on the board in editor mode.
- **3D models around the board**: import a STEP enclosure, bracket or lid; FYTA finds the
  design's board in it (turned or upside down) and the parts the design replaces, or you
  place it by hand. Each other part is solved at one temperature or conducting on a voxel
  grid, with its material, joined to the board, the parts and each other through contacts
  found from the geometry; as the enclosure, its inside air and radiation come from their own
  balance. Listed, shown, hidden and faded in the sidebar's 3D models panel.
- **Enclosures and fans**: the board in a box (its air from the power and the walls), a
  fan's curve against the system's resistance, sideways mixing of the warming air and
  wakes behind tall parts.
- **Seeing the air**: air temperature and convection coefficient views, flow arrows, the
  air's paths, duct walls and animated particles.
- **Realistic board**: the board drawn as it is made, in 2D and 3D: solder mask over
  the copper, bare copper in its finish (ENIG, HASL or bare) where the mask is open,
  silkscreen and holes, lit so the gold catches the light. The solder mask is read from
  Altium, KiCad and Gerber designs, and has its own Board Features row.
- **More heatsinks**: a library of over 200 manufacturers' rated sinks (each with its
  source) that you browse by maker, style, size and rating, and of interface materials;
  a maker's STEP model fitted to the sink for drawing; sinks shared by several parts,
  sinks read from their STEP model, heat-pipe bases.
- **Heatsink generator**: design a plate-fin, round-pin, elliptical-pin or cross-cut
  sink by its size, material and fins with a live 3D preview, export it as a STEP
  solid, and keep it in your own library (under "Custom", or the maker of a sink you
  found and modelled); rated sinks from a data sheet are added to it the same way.
- **Editor mode** (as in FYPA): place parts by hand as rectangles whose pads are
  the copper under them, move them, and give any part a STEP model. Parts drawn and
  moved by hand snap to a grid from the board origin (1 mm at first; G turns it on or
  off, Ctrl+G sets the spacing, Ctrl held places freely).
- **Gerber, pick-and-place and BOM import**: a design from Gerber and drill files
  (with X2/X3 attributes and the `.gbrjob` stackup when there are), and parts from
  a pick-and-place file with their BOM values and part numbers.
- **Sandbox boards**: before there is a layout, a board made in FYTA from its
  outline (rectangle, rounded corners or a polygon, with mounting holes) and a
  standard 1.6 mm stackup (2, 4, 6 or 8 layers, each layer solid, partial or bare,
  any row changed), with parts placed by hand standing on copper of their own and
  copper pours drawn on any layer.
- **Where each part's heat goes**: the watts leaving through its case to the
  air, down its vias, through the laminate, from the board face under it and
  sideways through the copper.
- **Scenarios**: copies of the design with a hotter room, more power, other
  parts, a different stackup, a layer filled with copper or extra vias under
  a part, solved and compared with the design part by part, and shown on the
  board as temperatures or as the change from the design.
- **A package library** of common packages, each value taken from a named
  manufacturer data sheet (cited in the library), and a material library of
  laminates, copper and emissivities with their sources.
- **A Checklist** of what the design still leaves to defaults: parts without
  a power or a package model, assumed laminates, conditions not set.
- **A design report** (HTML, PDF or both) with temperature maps, margins,
  inputs and their sources, and every assumption: a record to file and share.
  It is saved in a `Reports` folder beside the design (or a folder you choose,
  remembered per design) as `<board>_FYTA_Rev<revision>_<date>`, never over
  an older one, and carries the design's and the setup's fingerprints
  (SHA-256) so anyone can tell which board it was made from. A **command
  line** with JSON output and exit codes for CI.

Every number says which model produced it: *FEM* (the board model) or
*FEM + 2R* (with the part's package model).

FYTA is the third tool in a family with
[FYPA](https://github.com/anarthrous-eda/FYPA) (power integrity) and
[FYSA](https://github.com/anarthrous-eda/FYSA) (signal integrity), and looks
and works like them. It is standalone: it reads designs itself and needs
neither installed. It uses
[altium_monkey](https://github.com/wavenumber-eng/altium_monkey) to read
Altium project files, [gerbonara](https://gitlab.com/gerbolyze/gerbonara) to
read Gerber files and [cascadio](https://github.com/trimesh/cascadio)
(OpenCASCADE) to read STEP models.

## Download

Windows, no Python needed. Every release is on the
[releases page](https://github.com/anarthrous-eda/FYTA/releases), the
[latest](https://github.com/anarthrous-eda/FYTA/releases/latest) first. Releases
after v1.6.0 have an installer; v1.6.0 and earlier have only the zip (see
*Without installing* below).

**Installing.** Download `Anarthrous.FYTA-win-Setup.exe` from the release and
run it. It installs FYTA for your user account, without administrator
rights, and adds shortcuts to the desktop and Start menu. It needs about 2 GB,
and about 3 GB while it updates.

- Windows SmartScreen may show a blue warning, because the installer is
  unsigned: click **More info**, then **Run anyway**.
- To uninstall, use *Windows Settings > Apps > Installed apps*. Your settings,
  heatsinks, caches and example copies stay.

**Updates.** An installed FYTA looks for a new version on GitHub each time
it starts, and asks before it downloads or installs anything. *Help > Check for
updates* looks straight away. *Settings > Updates* turns the automatic check
off and picks the channel:

| Channel | You are offered |
|---------|-----------------|
| Stable (the default) | Finished releases |
| Pre-release | Test versions of the next release, and finished releases |
| Latest commit | The newest code that passed the tests; it can be unfinished |

FYTA won't update while a run or another task is going, or while another FYTA
window or command is open. The message says which one and when it started, and
*Show that window* brings its window to the front.

**Without installing.** `FYTA_v<version>.zip`, in every release, is the whole
program: extract it somewhere permanent and double-click `FYTA.exe`. It doesn't
update itself. Or run FYTA from source (below).

## Quick start

1. **Open your design.** *File > Open Design…* (`Ctrl+O`): an Altium
   `.PrjPcb` / `.PcbDoc`, a KiCad `.kicad_pcb` / `.kicad_pro` or an Allegro
   `.brd` (Allegro 16.0 to 17.5; see the note below); or *File >
   Open Gerber Design…* to make one from Gerbers, or *File > New Sandbox
   Board…* to make one here before there is a layout.
2. **Say which parts get warm.** On the *Parts* tab, type each one's power
   (`0.8` or `800mW`) and pick its package, or enter θJC, θJB and Tj max from
   its data sheet.
3. **Set the conditions** on the *Conditions* tab: ambient, board orientation,
   still or moving air (its direction, speed or volume, whether it warms), radiation,
   altitude and any chassis contacts. Give a hot part a heatsink with *Heatsink…* on
   the Parts tab.
4. **Press Run** (`F5`). Read the heatmap, then the *Temperatures* tab for
   each part's margin, each layer's hotspot and where the heat goes.

The *Checklist* tab lists what is still assumed. Everything you enter is saved
in `<design>.fyta` beside the design; your design files are never changed.
*File > Save Project As…* keeps a version of the setup anywhere you like (each
version keeps its own last run), *Save a Copy…* saves a snapshot, and
*Save Package…* zips the design, its setup and the files they read for someone
who doesn't have the design. *File > Open Design…* opens any `.fyta`.
*File > Open Design (Clean)…* (`Ctrl+Shift+L`) starts again: it reads the
design without the caches and sets `<design>.fyta` aside as
`<design>.fyta.bak`, so only what the design carries is shown. *File > Reload
Design* reads the design again but keeps the setup.

To try it without your own board, open *File > Open Example*: *QFN 10 W*, a
100 × 100 mm four-layer board with one 10 W QFN-68 in the middle, as an Altium
project and as its KiCad twin (in [`ExampleDesigns/`](ExampleDesigns);
[`tools/make_thermal_example.py`](tools/make_thermal_example.py) writes both).
In still air its junction is well over its limit: a place to try heatsinks,
airflow and What-If scenarios.

The *Validation* examples are boards with published measurements, each set
up as it was measured, with a README of the measured values beside it: a
PQFP on the SEMI test board (still air, and a wind tunnel), fifteen PQFPs on
one board, one board of a vented eight-board module, and the JEDEC high-k
test board. [`docs/validation-report.md`](docs/validation-report.md) gives
FYTA's results on each and on the exact solutions and benchmarks, with the
reasons for the differences.


### Allegro boards

FYTA opens a Cadence Allegro `.brd` (16.0 to 17.5) with no Allegro or KiCad
install, through [allegro-brd-decoder](https://github.com/anarthrous-eda/allegro-brd-decoder).
The board's layer thicknesses and materials are not read yet: it opens with
FYTA's default stack-up (1 oz copper, 1.6 mm), so set the real one on the
*Stackup* tab. Negative plane layers are cut around other nets' pads and vias
using each padstack's antipad. There is no schematic, and no 3D models (the
file names them only). Newer (18.0+) and older (pre-16.0) files are refused by
name. Not affiliated with or endorsed by Cadence. Allegro is a trademark of
Cadence Design Systems.

## Documentation

| | |
|---|---|
| [Quick-start tutorial](docs/quick-start.md) | A first run step by step, with screenshots: open a design, enter the heat, set the cooling, read the results |
| [Validation](docs/validation.md) | FYTA against closed-form answers and FYPA's grid solver; what is not validated yet |
| [Developer guide](docs/developer-guide.md) | Architecture, building the executable, releases |
| [FYTA website](https://anarthrous-eda.github.io/fyta/) | Tutorials, user guide and verification results; *Help > FYTA website* and *Help > Online documentation* open it |
| Help tab | In the application: every tab, the model and its accuracy |

## Setting up in the schematic instead

Instead of the Parts tab, give a part these parameters in the schematic;
FYTA reads them on every load, and an entry on the Parts tab overrides them:

| Parameter | Example | Meaning |
|---|---|---|
| `FYTA_POWER` | `0.75W`, `750mW` | Power the part dissipates |
| `FYTA_PACKAGE` | `SOT-223` | A package from the library |
| `FYTA_THETA_JC` | `15 C/W` | Junction to the top of the case |
| `FYTA_THETA_JB` | `22 C/W` | Junction to the board |
| `FYTA_TJ_MAX` | `125C` | Maximum junction temperature |

A generic `Power` parameter is deliberately not read: it often means
something else (a rating, a supply).

FYTA was called HETA before. Parameters named `HETA_POWER`, `HETA_PACKAGE`
and so on are still read when there is no `FYTA_` parameter of the same name,
and a `<design>.heta` project file is still opened (the next save writes
`<design>.fyta`).

## How it models the board

Each copper layer is a conducting sheet on one triangle mesh that follows
every copper edge on every layer, so a 0.2 mm trace is a 0.2 mm strip of
copper. Neighbouring layers are joined through the laminate between them
(thick laminate cut by hidden sheets, so heat spreads through it), and
plated vias and through-hole pads join the layers they span. A part's heat
goes in through its pads, each pad linked to the part by its own area: to
the junction of a part with a package model, else to a node tied to all its
pads by a default 1 K/W, so the heat leaves by the pads with the best copper
behind them. The board's edges lose
heat as well as its faces. The faces
lose heat by convection, from textbook correlations at the face temperature
(Incropera; natural or forced air, optionally local along the flow) or from a
coefficient you give, to air that may warm as it crosses the board, and by
radiation to the room. A heatsink is a node joined to its part's case (or the
board) through its interface and base, losing heat by its rating or by its fins. A part with θJC and θJB becomes a junction node joined
to the board under its pads and to its own case. A part's body (its case)
loses heat from its top and sides; the board under it is covered and, for parts
without a two-resistor model, joined to it across the air gap.

Laminate conductivity, the convection coefficient and the package model
dominate the accuracy. FYTA says which values it assumed, and the report
lists them. [docs/validation.md](docs/validation.md) checks the model against
exact solutions (including spreading from a small source, in a thin plate
and through a thick disc), against FYPA's grid solver, and against data-sheet
θJA on a JEDEC JESD51-7 board, where FYTA comes within 0 to −19 % for leaded
packages and −4 to +25 % for exposed-pad packages with vias.

## Running from source

FYTA uses [uv](https://docs.astral.sh/uv/) for dependency and Python-version
management. Install uv once (Windows):

```sh
winget install astral-sh.uv          # or: pip install uv
```

> **First-time install: restart your terminal** so it sees `uv` on the
> `PATH` (in VS Code, restart VS Code itself). `uv --version` should then
> work.

Then clone and sync:

```sh
git clone git@github.com:anarthrous-eda/FYTA.git
cd FYTA
uv sync
```

`uv sync` reads `pyproject.toml` + `uv.lock`, fetches Python 3.12 if needed
(pinned in `.python-version`), creates `.venv\` and installs everything.

> **Python version: 3.12 only.** `altium_monkey` pins
> `requires-python = ">=3.12,<3.13"`.

Day-to-day commands:

```sh
uv run python FYTA.py                                 # the launcher
uv run python FYTA.py gui path\to\YourBoard.PrjPcb   # open a design
uv run pytest -n 4 --dist loadfile                    # tests, four files at a time
uv run pytest -m threads                              # the multithreaded solver tests again, with every thread
uv run ruff check .                                   # lint
uv run ty check                                       # type check
```

`uv run` brings `.venv\` up to date before each run. When `FYTA.py` is run
with `.venv\Scripts\python.exe` directly (as VS Code's Run button does), it
runs `uv sync --inexact` itself if `pyproject.toml` or `uv.lock` has changed
since the last sync, so a pull that adds a dependency does not stop it starting.
On a computer with an NVIDIA graphics card, `FYTA.py` also installs the `gpu`
extra (CuPy and the two CUDA libraries FYTA uses, about 180 MB to download, once) when it is missing,
so solved air runs on the card by default; if that fails, the processor solves,
and it is tried again after the next change to `pyproject.toml` or `uv.lock`.
The card must be NVIDIA: on other cards solved air runs on the processor.

### Choosing solved-air accuracy

In **Conditions → Air model**, select **Solved air (CFD)**. **Standard** keeps
the existing air grid and stopping tests. **Draft** reduces accuracy for a
quicker preview. The target is a change of at most 3% of each part's rise
above ambient on Standard. Larger differences are possible. Check part
temperatures and margins at Standard before using them for a decision.
**Fine** targets 20% smaller air cells with
tighter stopping tests. It takes more time and memory. All three keep the
board mesh, radiation and turbulence choices separate.

After a Draft run, open **Analysis → Switch to Standard and compare** (also on the air model chip's menu).
After Standard the same menu offers Fine. FYTA saves the tighter setting,
starts the air from rest, and shows where the largest changes occurred.
To check without changing the project use `run --check-air` below.

The results show which level ran. A run that reaches its iteration limit
may still be changing. If the grid missed the board, reduce **Smallest
cell** or run Fine. It refines the thickness direction where the two board
faces would merge. Check that the warning clears before using the results.
See [Solve performance](docs/solve-performance.md) for measurements.

## Command line

```sh
python FYTA.py summary YourBoard.PrjPcb     # layers, stackup, parts, outline
python FYTA.py stackup YourBoard.PrjPcb     # plies and their thermal materials
python FYTA.py parts   YourBoard.PrjPcb     # each part's power and package model, with sources
python FYTA.py gaps    YourBoard.PrjPcb     # the Checklist
python FYTA.py run     YourBoard.PrjPcb     # solve: temperatures and margins
python FYTA.py run     YourBoard.PrjPcb --air-quality draft --check-air
python FYTA.py run     YourBoard.PrjPcb --air-quality fine --air-device gpu
python FYTA.py scenarios YourBoard.PrjPcb   # solve the saved scenarios against the design
python FYTA.py autosetup YourBoard.PrjPcb --datasheets DIR   # propose sinks and theta values; --apply saves
python FYTA.py report  YourBoard.PrjPcb --format pdf --revision B   # into Reports/; -o FILE|FOLDER, --scenarios
python FYTA.py import-gerber *.gbr *.drl board.gbrjob -o Board.fyta   # a design from Gerbers
python FYTA.py new-sandbox -o Early.fyta --size 100x80 --preset 4-layer   # a sandbox board
python FYTA.py import-placement Board.fyta pnp.csv --bom bom.csv      # add parts from a PnP file
python FYTA.py gui     [YourBoard.PrjPcb]   # the viewer
```

`run` uses the setup saved beside the design and takes overrides for one
run: `--power U1=0.8` (repeatable), `--package U1=SOT-223`, `--ambient 40`,
`--orientation vertical`, `--h-mode forced --air-speed 2`, `--flow-angle 90`,
`--air-heating 20` (the air warms in a 20 mm channel), `--surround 40`,
`--altitude 2000`, `--heatsink U1=6:0.5` (a rated θSA and interface, °C/W;
repeatable), `--enclosure 200x150x60` (a closed box, mm), `--wakes`,
`--air-mixing 1`, `--no-radiation`, `--mesh-area 0.5`, `--mesh-quality draft`
(or `fine`). `run` and `gaps` take `--json` (the whole result, with its
assumptions, as one JSON document on stdout; progress on stderr). With
`--fail-exit`, `run` exits with status 1 when a part is over its limit.
Add `--fail-on-warn` to include parts over 85 % of budget, missing junction
models and solved-air warnings, including Draft. For `gaps`, `--fail-exit`
applies to open high-priority items. `scenarios` takes `--name` (repeatable) to
solve only some, and `--json`. A missing design or bad arguments exit
with 2.

For `run`, `scenarios` and `report`, `--air-model correlations` selects the
correlations. `--air-model solved` selects solved air. Either
`--air-quality draft|standard|fine` or `--air-device auto|cpu|gpu` also selects
solved air. These options leave the saved project alone.

With `run --check-air`, FYTA solves the same design a second time one level
tighter, from Draft to Standard or from Standard to Fine. It reports the
largest temperature change and the largest percentage of the tighter run's
rise above ambient. They can occur on different parts. With matching
board nodes it also checks the temperature change at every node on
every layer. `--json` includes the individual reported readings and the
location of the largest nodal change in `air_check`. For Draft the
`max_part_rise_percent` and `max_part_rise_at` fields identify the
largest relative change at a part. `draft_within_target` is true or false
for a valid comparison with Standard and null for an inconclusive check
or a different pair of levels. Signed changes are
the tighter reading minus the original. `--fail-exit` checks both runs.
The comparison measures sensitivity to the numerical settings. It cannot
verify the physical inputs or predict the error on a different board.

Units: every command on a design takes `--units metric|imperial` and
`--temp C|F|K` (default metric, °C). They set the text output, the report,
and how bare numbers in the options above are read (`--temp F --ambient 77`).
A unit typed with a value always wins (`--ambient 77F`, `--air-heating 0.4in`,
`--enclosure 8inx6inx2.4in`). JSON output stays SI, as its keys say. In the
viewer the same choice is under Settings > Units, saved for the app. Project
files are SI whatever is shown.

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the code
FYTA copies from FYPA and FYSA and the sources of its data.
