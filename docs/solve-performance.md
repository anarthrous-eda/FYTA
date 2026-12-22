# FYTA solve performance

**15 December 2026.** The implementation is in the local working tree on
`perf/solve-times`. The benchmark queue has stopped. The [remaining
checks](#remaining-checks) distinguish measurements on earlier versions
from the final build.

**19 December 2026.** A second round changed how Standard stops and
which board solvers it uses. This document describes Standard as the
first round left it. See [the second round](solve-performance-rnd2.md)
for the present behaviour and timings.

## Which setting to use

**Standard** is the default for new and existing projects. It keeps the
entered cell sizes, physics and original stopping tests. Select **Solved
air** and **GPU** for the largest time saving on the test machine. The
air runs on the graphics card. Eligible board systems also use the
card. Coupling, board assembly and some board solves still use the CPU.
Check the actual device in the results.

**Draft (reduced accuracy)** is for screening changes. It cuts the work
per exchange and can stop at a larger temperature change. It also uses
the board triangles for interpolation and a shorter pressure calculation
on suitable grids. Exchanges are not damped, the settling window is three
exchanges of 12 air iterations, and a stack may use predicted wall
temperatures between board solves. An apparently small change in the hottest reading
can hide larger changes at other positions. Repeat promising designs
on Standard and check the temperature margin at each part.

The Draft screening target is a change no larger than 3% of the
Standard rise at each part reading. Use **Analysis → Switch to
Standard and compare** or `run --air-quality draft --check-air`.
For example, a 40 K rise on Standard gives a target of 1.2 K. A cooler
part with a 5 K rise has a target of just 0.15 K. The check includes
the junction, case and board readings wherever available. A changed
reading at zero rise gives no percentage. The check is inconclusive if
either solve fails to settle or misses the board. Hitting the target
does not establish accuracy against a measurement.

**Fine** is a separate check. It scales both entered air cell sizes by
0.8, tightens the air and board tests, and tries to resolve thin boards
through their thickness. It also checks slow heating between stacked
boards more closely. The saved cell sizes and board mesh are unchanged.
Use `--check-air` to compare independent solves. Check all warnings,
especially a missed board or a run that reached its iteration limit.
The difference between two solves is a sensitivity check. It cannot
bound the error against a physical measurement.

Correlations have no air grid or air iterations and ignore these presets.
The processor is the default. To try a larger board on the graphics card,
choose **Conditions → Air model → Correlations → Solve on → Graphics card**
or pass `--board-device gpu`. The board solver uses double precision and
checks the residual on the processor. It can round differently. The same
temperature and heat balance tests apply. Smaller boards can be slower.
The Run tooltip and the CLI identify the device that finished. JSON
records `board_device` separately from `air_device`.

## Measured performance

The first complete comparison used ten example and internal designs,
one fresh process per design, with sampling off. Times include model
construction, all exchanges and result collection inside
`run_analysis`. They exclude opening the application and importing the
design. Hardware was a Core Ultra 7 265K and GeForce RTX 5080. These
are **interim** measurements. The air and correlation comparisons use
different development builds. Repeat the matrix on the final build
before using these figures as release benchmarks.

| Ten analyses, seconds | Original | Trial | Speed ratio |
|---|---:|---:|---:|
| Standard solved air, GPU | 350.25 | 90.81 | 3.86× |
| Standard solved air, CPU | 792.79 | 271.21 | 2.92× |
| Correlations, CPU | 32.47 | 28.17 | 1.15× |

The [individual air timings](solve-experiments.md#first-complete-paired-air-comparison)
include one CPU kernel compilation. The vented GPU solve fell from
136.17 to 16.30 s. The wind tunnel fell from 45.67 to 22.72 s. The
largest change across these ten designs at any reported reading was
0.000013 K on the GPU and 0.000049 K on the CPU. Every saved board
node was checked. The largest node change was below 0.000087 K.

In a separate Draft trial on the nine GPU designs whose air grid
included the board, the largest change from Standard was 0.651 K
at a reported reading, 0.983% of rise at a part and 1.521 K at a
board node. Draft missed the 2× speed target on JEDEC (1.81×) and
QFN KiCad (1.92×). These are examples, not limits on the error.

The final build ran the QFN Altium CLI check on the GPU. Draft and
Standard both settled. The largest change was 0.336 K and the largest
relative part change was 0.227% at the board under U1. Draft ran
first in 1.37 s and the independent Standard check took 1.87 s in
the same process. The second run could reuse the mesh and loaded
libraries, so these times cannot establish a fresh-process speed ratio.

## Remaining checks

The final native library built and passed its self-test. Ruff, ty and
158 focused tests passed on the combined tree. Pytest could not write
its local cache. An earlier full run passed 1,221 tests with four skips.
The last GPU changes included releasing private pools, grouping
pressure contributions with a double precision fallback, and staging
air fields in bounded page-locked memory. The C++ library now also
updates the board conjugate gradient vectors.

1. Run the complete suite again with the native library and with the
   portable fallback. Verify the packaged Windows application uses
   the matching library and falls back cleanly with a stale build.
2. Repeat the ten-design matrix using the [study commands](../studies/solve_times/README.md).
   Keep the import order, caches and hardware fixed. Record fresh
   process medians separately from live edits. Compare the final
   board nodes, air fields, heat balances and stopping reasons. Repeat
   CPU and GPU correlations, including a power edit. Generate the
   comparison page and CSVs only from complete matched sets.
3. Check the thin Internal Altium grid, the two sensitive wakes, and
   the horizontal vented stack against the long references. Finish
   the CPU Draft and double precision Fine comparisons. Confirm that
   live and reopened wind-tunnel edits each reproduce their own
   original result. Test the final transfers on full populated and
   vented runs.
4. Two optional trials remain outside the application. Reusing a
   bounded triangulation on a changed air grid needs full paired
   timings and invalidation tests. Overlapping board preparation with
   GPU warm-up helped one short JEDEC run but still needs failure and
   low-memory checks. Avoid the experimental lower precision pressure
   arithmetic on moving wakes. It caused large transient field changes.

Local research files are under `.cache/solve-lab`. The original unprofiled
matrix is in `before`. The interrupted repeats are incomplete. The
scratch queue honours `paused.txt` and has no running workers. The
documented study commands run independently of that queue.

## Limits on interpreting the figures

- The original air grid missed the 0.624 mm board in Internal Altium.
  Standard retains that grid and warns. Discard its thermal result.
  The nine other GPU runs took 339.32 s originally and 86.48 s in
  the trial, a factor of 3.92. Fine resolved 2,376 board cells in the
  thin-board test.
- These small changes apply to the named loads and settings. Changing
  the board preconditioner can shift the exchange at which a test passes.
  At 170% load on the vented module the difference reached 0.087 K
  (under 0.089% of rise). The wind tunnel and populated board retain
  the original board iteration on Standard.
- Air grids and arithmetic can differ between devices. Compare each
  with its own original solve, in the same process start-up order.
  Check grid refinement and settling independently on a sensitive design.
- The [experimental readings](solve-experiments.md#checking-against-the-published-examples)
  show much larger discrepancies than the numerical changes above.
  For example, the predicted wind-tunnel junction was 6.47 K below the
  measurement. See the [validation report](validation-report.md) for the
  test conditions.

## Reproduce and investigate

- [Study commands and comparison criteria](../studies/solve_times/README.md)
- [Original profile and proposed experiments](solve-profile.md)
- [Experiment log, including rejected changes](solve-experiments.md)
- [Air kernels and GPU timings](perf-gpu.md)
- [Board assembly, factorisation and repeated solves](perf-fem.md)
- [Model construction and reuse](perf-build.md)
