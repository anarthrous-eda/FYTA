# Repeating the solve study

Run from the FYTA repository root with the same interpreter, optional
solver libraries, project settings, CPU and GPU in both checkouts. Keep a
fresh folder per run. Use one benchmark process at a time. The GPU and
CPU can choose different air grids, so compare each with its own baseline.

## Whole analyses

The matrix uses the ten designs and part powers from
[the original profile](../../docs/solve-profile.md). It opens the wind
tunnel's project explicitly. It reads the saved projects without editing
them. A warm-up in each checkout separates a new compiler cache from the
cost of ordinary runs. A warm-up's limited result has no accuracy value.

```powershell
python tools/profile_solve.py InternalTestDesigns/KiCad/KiCad_InternalTestDesign.kicad_pro --air solved --device gpu --power U1=0.5 --power U2=0.5 --set air_max_iterations=50 --out runs/warm --label gpu --no-profile
python tools/profile_solve.py InternalTestDesigns/KiCad/KiCad_InternalTestDesign.kicad_pro --air solved --device cpu --power U1=0.5 --power U2=0.5 --set air_max_iterations=50 --out runs/warm --label cpu --no-profile
python -m studies.solve_times.matrix --out runs/standard
python -m studies.solve_times.matrix --out runs/draft --quality draft
python -m studies.solve_times.matrix --out runs/fine --quality fine
```

Use `--mode gpu` to restrict a run to the graphics card or `--case
qfn_altium vented` to select projects. Standard runs include correlations
unless a mode is specified. Other levels and trials use solved air.
An unavailable GPU or a mid-run GPU failure invalidates a GPU timing.

To measure the optional GPU board solver with correlations, run both
methods in fresh processes. The explicit comparison pairs each GPU run
with the same design on the CPU and rejects a fallback. Both sides use
the same board mesh, powers and convergence tests.

```powershell
python -m studies.solve_times.matrix --out runs/board --mode correlations board-gpu --case semi qfn_altium --app-start
python tools/compare_solve.py runs/board runs/board --board-gpu --limit-k 0.01
```

Add `--air-fields` to both runs to save temperature and velocity at
the centres of every fluid cell. This happens after timing. The report
compares only grids with identical face coordinates and fluid masks.
Nested runs count the fine region once. Velocity change is the length of
the difference of the two vectors, so a reversal counts even when the
speed stays the same. The root mean square gives each cell equal weight.
The air axes are unavailable when no displayed pair has matching samples.

The original profile imports NumPy before FYTA. Use `--app-start` in
**both** checkouts to repeat the comparison in desktop launch order.
Add `--warm-start` to finish the air warm-up before the timer starts, as
the application does while a solved-air project is open. Without it a
fresh process also times loading the card's kernels.
FYTA sets `OPENBLAS_NUM_THREADS` to one if unset. Starting NumPy first
can leave a different reduction order in effect. Keep the thread setting
identical between runs, particularly for an unsteady wake.

For the old checkout, use the original profiler's commands with
`--no-profile` and the same labels, or copy this study folder,
`tools/compare_solve.py` and the two profiler scripts there.
The driver sends `air_quality=standard` to a
Standard run. A checkout predating presets ignores that setting. An older
profiling script may need pyinstrument even with sampling off.

## Compare complete fields

Here `runs/original` contains JSON and NPZ pairs from the old checkout.
The first command checks reported values, every board node and the mesh.
Use `--subset` for a subset in the second directory. The second command
creates an offline HTML chart and CSV without a web server.

```powershell
python tools/compare_solve.py runs/original runs/standard --limit-k 0.01 --csv runs/check.csv
python -m studies.solve_times.results --before runs/original --standard runs/standard --draft runs/draft --fine runs/fine --out runs/report
```

Repeat any input option, for example `--standard runs/standard
--standard runs/standard2`, for the median and observed range. Use
alternating measurement order to reduce temperature and clock drift.
The first reference folder supplies the reference field. Reported
differences are maxima across candidate repetitions. Standard is compared
with the original. Each other level is compared with Standard at the
same reading, using its own rise over ambient. Inspect stop reasons,
heat balance and warnings as well as temperature changes.

### Compare with the validation readings

Use the supplied projects at their original loads and ambients. The
reference table reports the JEDEC junction rise per watt, the still and
forced SEMI junctions, the mean and worst absolute junction errors on
the populated board, and the mean rise at the nine thermocouple positions
on the vented board. The still-air SEMI reading calibrated the correlations.
See the [validation report](../../docs/validation-report.md) for the
experimental set-ups and the separate, finer validation grids.

```powershell
python -m studies.solve_times.references runs/original runs/standard runs/draft runs/fine
```

The `fine-double` trial changes only the air equation precision relative
to Fine on these single-precision projects. Use `--air-fields` for both
runs to include cell-by-cell changes.

```powershell
python -m studies.solve_times.matrix --out runs/fine-double --mode gpu --trial fine-double --air-fields
python tools/compare_solve.py runs/fine runs/fine-double --subset
```

## Judge a change against settled answers

A solved-air run stops on one exchange of many. On a plume or wake that
never stops moving, the exchange it stops on decides the answer, so two
runs that differ by rounding can report readings a few tenths of a kelvin
apart. Neither is the more correct. Compare each with a settled reference
instead.

The `reference` trial runs plain exchanges, with no extrapolation and no
early stop, until the board moves under 0.001 K per exchange or for 4,000
air iterations. `long-reference` allows 20,000 and gives the iterations
left over from a stretch that converged early to further exchanges. A
stack of boards that warms slowly needs it. Every run records its readings
at each exchange in its JSON, and `budget.py` works from those records.

```powershell
python -m studies.solve_times.matrix --out runs/ref --mode gpu --trial reference
python -m studies.solve_times.budget reference runs/ref
python -m studies.solve_times.budget check runs/ref runs/standard --today runs/before
```

`reference` reports how each reference was formed. Where the board
stopped, it is the last exchange, with the change still to come estimated
from the rate of fall. Where the board never stops, it is the mean of each
reading over the exchanges after the fall ended, with its doubt: the
larger of the drift between the two halves of those exchanges and twice
the standard error of the mean. A reference whose doubt is over half the
budget is marked and cannot judge anything.

`check` compares the board each run reports with its reference: the last
exchange's, or one solved against the mean air of several where the run
says so. The budget is 0.2 K or 0.25 % of the reading's rise over
ambient, whichever is larger, at every part and layer reading. With
`--today`, a run that is over the budget passes as "no worse" if the
present version is at least as far out at that reading.

Three more commands use the same records:

```powershell
python -m studies.solve_times.budget noise runs/standard runs/standard-app runs/nudge
python -m studies.solve_times.budget replay runs/ref
python -m studies.solve_times.budget phases runs/a runs/b runs/c
```

- `noise` gives the spread between runs that should agree. Make them with
  the two import orders (`--app-start`) and the `nudge` trial, which raises
  the ambient by 10⁻¹² K. A difference smaller than this spread means
  nothing on that design.
- `replay` applies a stopping rule to each reference run and reports the
  exchange it stops on and the error there. A rule can be tuned this way
  in seconds, with no solve. Add rules to `RULES` in `budget.py`.
- `phases` splits each run into model build, start-up (to the end of the
  first exchange) and the remaining exchanges, and takes the median over
  the folders given. Use three alternating repeats.

The cases where the first round found small changes moved the answer most
are not in a plain run of the matrix. Name them with `--case`:
`vented_35`, `vented_52c`, `vented_flat_half`, `semi_wind_1` and
`semi_wind_4`.

`--edit power` and `--edit ambient` time what the application does after a
change: a first solve, then the powers raised by 20 % or the ambient by
10 K, and a second solve in the same process from the first one's air.
The second solve is the one reported. With `--trial reference` the same
option solves the changed conditions from rest, which gives the edit its
reference under the same label.

```powershell
python -m studies.solve_times.matrix --out runs/ref --mode gpu --trial reference --edit power --case semi sandbox vented
python -m studies.solve_times.matrix --out runs/edit --mode gpu --edit power --case semi sandbox vented
python -m studies.solve_times.budget check runs/ref runs/edit
```

Four trials separate the parts of Standard's exchange. `plain-exchange`
turns off the stop on the change still to come and the trend, leaving the
tests Draft and Fine use. `plain-nudge` is the same with the ambient
raised by 10⁻¹² K. `no-trend` turns off only the extrapolation, and
`full-pressure` only the shorter pressure calculation on thin grids.

## Vary one setting

Use `python -m studies.solve_times.matrix --help` for the list of
experiments. These labels are private to the measurement process.
For example, `cadence` changes only the number of air iterations per
exchange to 15. `long-run` disables settling on temperature averages,
keeping the normal full convergence tests and allowing up to 3,000 air
iterations. The result is still provisional if it reaches its limit.

```powershell
python -m studies.solve_times.matrix --out runs/cadence --trial cadence
python -m studies.solve_times.matrix --out runs/long --trial long-run
python -m studies.solve_times.results --before runs/original --standard runs/standard --draft runs/draft --fine runs/fine --trial cadence=runs/cadence --trial long-run=runs/long --out runs/report
```

The extended comparison is a check on stopping early. A comparison across
grid sizes tests a different source of error. Neither measures agreement
with physical hardware.

## Profile separately

Put pyinstrument on the interpreter's import path for these commands.
The report generator rejects sampled timings in the speedup tables.

```powershell
python -m studies.solve_times.matrix --out runs/profile --profile
python tools/profile_report.py runs/profile
python tools/profile_report.py runs/profile --text qfn_altium_solved_gpu --depth 10
python tools/profile_report.py runs/profile --compare runs/original
```
