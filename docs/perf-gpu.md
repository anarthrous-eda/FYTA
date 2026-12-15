# Solved air on the RTX 5080

## What the timings cover

- [Paired runs on ten boards](#paired-timings-for-all-ten-captured-boards)
  measured the GPU air loop at **1.88× to 5.34×** its original speed
  with single-precision matrices. The five double-precision pairs measured
  **1.84× to 4.69×**. Every compared field and convergence history agreed.
  These were fixed-board runs, with graph recording included.
- [The optional thin-grid pressure choice](#full-vented-comparison-for-the-optional-draft-pressure-solve)
  changes the answer. It brought the vented module to 6.58 pressure
  iterations on average. That experiment held the board exchange schedule
  fixed. At [35% of the original load](solve-experiments.md#why-the-faster-pressure-method-is-limited-to-draft)
  the largest reported difference was 0.061172 K. Other choices in Draft
  can add further error.
- [Reusing the face calculations and scheduling pressure checks](#longer-runs-with-changing-boundaries)
  saved another 4.0–9.9% in tests that kept a plan for nine exchanges.
  These changed-boundary runs gave the same fields and stopping counts
  in both precisions.
- [Independent face products](#independent-face-products-in-the-final-single-precision-grid)
  cut a further 5.4% from the vented pressure recording. The checks
  cover exact rounding, changing loads and full air fields.
- [Releasing private graph memory](#releasing-memory-after-recording-cuda-graphs)
  covers repeated solves and cancellation on different workers.
- [A lower-precision Draft experiment](#pressure-accuracy-in-a-faster-draft-experiment)
  changed developing air temperatures by several kelvin on two boards.
  It was left out of the solver.
- [CUDA startup](#cuda-startup-and-first-use-on-windows) and
  [work reused between exchanges](#how-much-work-pays-for-recording-a-graph)
  affect short runs. The cold, warm and reused timings are separate.
- [The smoother](#board-checks-for-the-rounded-updates) saved a further
  9.6% at the median on the ten fixed boards with single matrices.
  The double-matrix solve kept its original divisions.
- [The LVEL study](#reusing-the-lvel-cap-on-a-fixed-grid) deliberately
  enabled turbulence. The original ten profiles used laminar flow.
  The Internal Altium grid missed every board cell, so its results are
  useful only as software checks.
- [The pressure kernels](#validation-of-the-smaller-pressure-change)
  saved a further 4.5% in single and 6.6% in double on the vented module.
  [Starting the first colour during restriction](#starting-the-first-colour-during-restriction)
  saved another 5.1% and 1.5% respectively. The two changes keep the
  Standard method and stopping counts.
- [Tracking changed cells on two planes](#when-a-two-plane-grid-can-stop-updating-individual-rows)
  saved a further 5.8% and 11.0% on the vented module with the device
  loop. This applies to a specific final-grid shape. It won all 16
  timed pairs and kept every compared field and history bit for bit.
- [Reusing directional terms and workspace](#reusing-directional-terms-fixed-values-and-workspace)
  lowered measured live device memory from 224.25 to 161.19 MB on
  the populated board in single precision and from 292.29 to 218.25 MB
  in double. It also won all 40 changed-load pairs on four boards.
- [Checking each proposed float update](#which-pressure-updates-benefit)
  saved another 9.8–12.8% in four single-precision air tests.
  A [simpler first-colour quotient](#the-first-colour-has-a-simpler-quotient)
  then won 28 of 32 timed pairs, saving 0.2–2.7% in the nested device loop.
  Both changes retain a double calculation for uncertain rows.

The sections below follow the experiments in order. Later tests build on
the earlier ones, and their speedups overlap.

## First measurements, 15 December 2026

The baseline is `8265ec8`. I ran `python -m studies.gpu_overhead.measure 2 1 0.5`
with the GPU alone. This case has a board with a heated part in a box and a
fixed air grid. It excludes all board re-solves. After 40 warm-up iterations,
I timed 60 more, using single precision for the matrices and double for the fields.

| Fine cell size | Cells | Time per iteration | Scalar dot products read back | V-cycles |
| --- | ---: | ---: | ---: | ---: |
| 2 mm | 67,228 | 9.58 ms | 35.25 | 4.13 |
| 1 mm | 186,517 | 13.11 ms | 38.00 | 5.00 |
| 0.5 mm | 397,854 | 16.33 ms | 45.20 | 7.40 |

I also saved the air state at the first exchange of five of the profile
designs to isolate GPU work. In the first 25 iterations the QFN example needed
four pressure steps per iteration on average and the vented module needed
15.84. Both took just one BiCGStab iteration for energy, often stopping after
the first half. That makes the overhead of starting the linear solve and
checking the first residual particularly important.

## Coarse sweep experiment

One block can hold the entire last grid (up to 512 cells). I put each
thread's matrix row in registers and the changing solution in shared memory.
Packing cells by colour makes half as many warps do arithmetic at each step.
When a colour leaves **every bit** unchanged, the other colour has already
used exactly these neighbours. The loop can then finish without omitting
any change. Both colours must have run once. A red-first RHS with the red
entries all zero tests this distinction.

As a diagnostic, the first 25 iterations on the vented case took 21.50 ms
per iteration with the packed kernel. Simply storing the row in registers
and sharing the solution had taken 30.53 ms. The five real air cases and
three box grids all matched the original single-precision velocity, pressure,
temperature and convergence histories bit for bit. The box grids ranged from
67,228 to 397,854 cells. Timing repeated calls with the **same, already
converged** coarse solution made this optimisation look much better than it
is in a solve. I discarded those microbenchmark timings.

## Where the time went inside the air solve

The NVIDIA code now records CUDA graphs on a private stream and replays them
in order on the solving stream. Matrix values and residuals are refreshed on
every solve. Five equations share one allocation. CuPy still multiplies in the
matrix precision and sums in double, with the result left on the card. The
CUDA C++ vector updates round the intermediate products just as the former
separate multiply and add did.

The pressure loop can queue three steps before checking status. All original
residual tests run on the device, **including the intermediate BiCGStab
test**. Once one passes, no queued step can change the answer. This preserves
the first converged iterate. The host still gets all five values needed for
the outer iteration and can cancel on every iteration.

The table shows ms per air iteration on the first 25 iterations with the
board state fixed. Each column adds to the preceding changes. These timings
include graph creation but exclude board exchanges, and are diagnostic
single samples. I compared all velocity components, pressure, temperature
and the convergence history to the version before this work.

| Case | Graphs for linear solves | Fused correction and properties | Graphs for assembly too | Largest absolute difference |
| --- | ---: | ---: | ---: | ---: |
| QFN Altium | 5.28 | 4.39 | 3.86 | 0 |
| Vented module | 10.68 | 9.63 | 9.22 | 0 |
| Populated 15-PQFP | 15.35 | 14.15 | 14.18 | 0 |
| SEMI wind tunnel | 13.39 | 12.46 | 12.11 | 0 |
| Internal KiCad | 3.47 | 2.42 | 1.91 | 0 |
| 2 mm box | 4.79 | 3.97 | 3.51 | 0 |
| 1 mm box | 8.13 | 7.38 | 6.86 | 0 |
| 0.5 mm box | 11.16 | 10.39 | 10.07 | 0 |

The double-precision reruns of QFN, vented and the 2 mm box also matched
exactly. The 14 initial tests in `tests/test_cfd_gpu_plan.py` compare the
CUDA updates with the original unfused arithmetic in both precisions,
including repeated solves on the same arrays, zero residuals, zero
denominators, the BiCGStab half step and partially filled warps.

At this point pressure still takes 6.46 ms of vented's 9.22 ms and 6.16 ms
of the populated board's 14.18 ms. Reducing pressure iterations or shortening
each multigrid cycle is therefore the next experiment.

## Thin-grid experiments

The vented grid has 43,540 fixed rows out of 146,850. Their diagonal is
one. A typical fluid diagonal in one early pressure system was 0.00017.
On the coarsest grid a mixed block could have a diagonal of 276, while
typical fluid blocks were near 0.005. I tried omitting isolated unit rows
only when constructing the pressure preconditioner, keeping the original
fine system and checking the same 0.1 relative residual. I also tried
holding the ten z cells through the hierarchy (semi-coarsening).

| Changes to the preconditioner | PCG steps at air iterations 8 / 14 / 23 | Wall ms per pressure solve, same order |
| --- | --- | --- |
| Original, 60 sweeps each way | 13 / 15 / 8 | 5.69 / 5.75 / 3.46 |
| Omit isolated rows | 7 / 7 / 5 | 5.56 / 5.60 / 3.73 |
| Semi-coarsen | 11 / 13 / 7 | 7.72 / 9.55 / 5.80 |
| Both | 10 / 10 / 9 | 7.76 / 7.73 / 5.81 |
| Omit isolated rows, 8 sweeps each way | 12 / 12 / 4 | 3.80 / 3.84 / 1.94 |

These are three fixed linear systems extracted from the original run and
replayed on the RTX 5080. A lower iteration count can still run slowly.
Omitting isolated rows left more work active throughout the coarse sweeps,
while holding z fine added levels. The pressure corrections changed even
where their residuals met the same tolerance. A coupled temperature check
is needed before using any such variant.

## Screening 90 pressure preconditioners

I varied four choices on those same three vented systems. I included or
omitted isolated unit rows, switched to the last-grid solver at 512, 128
or 64 cells, varied its sweeps from 4 to 60 per direction, and ran 1 to 3
sweeps before and after each correction. I recalculated the true residual
on the fine grid each time. The three fastest candidates all stayed below
0.1 relative residual. The screening times are averages of three systems,
using the better of two warm timings for each.

| Isolated rows | Last grid cutoff | Sweeps each way | Pre/post sweeps | Mean PCG steps | Mean ms | Worst relative residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Include | 512 | 60 | 2 | 12.0 | 4.94 | 0.0992 |
| Omit | 128 | 8 | 1 | 7.7 | 2.10 | 0.0959 |
| Omit | 64 | 4 | 1 | 8.3 | 2.10 | 0.0944 |
| Omit | 128 | 15 | 2 | 6.0 | 2.14 | 0.0942 |
| Include | 512 | 4 | 1 | 18.3 | 3.84 | 0.0993 |

I replayed the first 25 air iterations starting from the same board and
boundaries. Omitting isolated rows with 128/8/1 reduced the average PCG
steps from 15.84 to 5.56, and the wall time from 9.82 to 4.64 ms per air
iteration. With 128/30/2 the average fell to 4.08 steps but the time rose
to 5.13 ms. **These experiments change the answer.** The respective
maximum air temperature differences were 0.0348 and 0.0508 K. This is
early in the solve, before the board has responded.

## Further tests that keep the same answer

Skipping red-black work when the device already holds a converged result
and launching one thread per active colour cell saved another 10–17%
on the five captured air cases. The timings for the vented case fell
from 9.2 to 8.1 ms. In contrast, replacing the temporary residual with an
eight-cell gather in the restriction kernel saved memory but slowed down
the smaller cases. I tested eight single-precision and three double-precision
cases against the original. All velocities, pressure, temperature and
convergence histories matched exactly for each of these variants.

## Full vented comparison for the optional Draft pressure solve

I ran the 128/8/1 pressure choice through the original board and air
exchange schedule. Both solves finished at exchange 80 with a last
temperature change of 0.0486 K. The candidate made 1,990 pressure solves
at an average of 6.58 PCG steps and a maximum of 11. The pressure
calls took 3.09 s in total.

| Quantity | Before | With accelerated air and the optional pressure choice |
| --- | ---: | ---: |
| Hottest reported temperature | 99.112217 °C | 99.112182 °C |
| Heat balance error | 5.39 × 10⁻¹² W | 5.47 × 10⁻¹² W |
| Time in analysis | 136.17 s | 71.25 s |

The largest absolute difference across 120 part temperatures plus the four
layer maxima and means was **0.0000353 K**, at R40's case. This is a
single board at the original exchange settings. It neither bounds the error
on another design nor measures a complete Draft solve. The timing combines
all the graphics-card changes and uses the original board solver. For this
diagnostic I loaded CuPy before timing and counted each pressure call.

In the [separate power sweep](solve-experiments.md#why-the-faster-pressure-method-is-limited-to-draft),
reducing the heat loads to 35% produced a much larger discrepancy. The
maximum change reached **0.061172 K** at R39's case, **0.062700 K** at
board nodes and **0.065014 K** in air. The exchange count changed from
108 to 111. That result rules out replacing the usual preconditioner in
Standard or Fine, even on this board.

The optional pressure choice applies only to grids larger than 512 cells
where **both** long axes have at least six times as many cells as the
shortest axis. This geometrical rule covers the vented module while leaving
the populated 15-PQFP board on its usual preconditioner. The unmodified
fine-grid equation still has to pass its relative residual test.
Standard and Fine retain the original preconditioner. Tests exercise the
opt-in, the grid and equation guards, preservation of the fine matrix, and
the final true residual in both precisions.

For the QFN Altium example I also counted the first 100 air iterations on
the GPU. The 300 momentum solves took 0 steps five times, 1 step 285 times
and 2 steps ten times. The pressure maximum was 6 steps, and every energy
solve took 1. I could not reproduce the reported 100-step momentum tail
on this GPU. This deliberately truncated run tests the linear solves only.

## CUDA startup and first use on Windows

Each row used a fresh Python process and the same saved QFN air state.
A cold row had new, empty CuPy and CUDA cache directories. I then used
those directories again for a second process. The first and second calls
each did the same five QFN single-precision iterations with a fresh plan.
CuPy and CUDA context initialisation, measured separately, took 0.215–0.243 s.
Normal Python imports and loading the input took another 0.51–0.59 s.
These are single measurements on one Windows machine.

| Cache | Implementation | First call | Second call | First double-precision call |
| --- | --- | ---: | ---: | ---: |
| Cold | Original | 9.819 s | 74.7 ms | 985 ms |
| Cold | New kernels, graphs disabled | 4.720 s | 42.9 ms | 841 ms |
| Cold | New kernels, graphs enabled | 4.666 s | 32.4 ms | 819 ms |
| Warm | Original | 0.440 s | 66.9 ms | 129 ms |
| Warm | New kernels, graphs disabled | 0.220 s | 49.6 ms | 73 ms |
| Warm | New kernels, graphs enabled | 0.203 s | 30.2 ms | 48 ms |

The cold overhead comes mainly from compiling and loading kernels. The
graph-enabled QFN run recorded 15 graphs without a fallback. It held
24.56 MB of device arrays and 4.49 MB of private scratch storage. I
switched to Internal KiCad and then back to QFN in double precision in the
same process. After five independent calls there were no live replay
objects and no in-use bytes in CuPy's default memory pool. That pool
retained 36.95 MB of free blocks to use again, which is different from
live fields or graphs.

## How much work pays for recording a graph?

I compared ordinary launches of the new kernels with a fresh set of
graphs and a graphics-card session kept for another exchange. Each pass
started from the same five-iteration state. I rotated the order of the
three paths, timed three runs of each and compared all returned fields
and the convergence history. In these tests I used the integrated
fixed-grid session with warm CUDA caches.

| Case | One iteration, ordinary / fresh graphs | Three iterations, ordinary / fresh graphs | 25 iterations, ordinary / fresh graphs / kept session |
| --- | --- | --- | --- |
| Internal KiCad | 11.5 / 10.5 ms | 17.0 / 12.2 ms | 124.9 / 41.5 / 36.2 ms |
| QFN Altium | 15.7 / 15.4 ms | 27.5 / 20.1 ms | 190.3 / 81.3 / 70.2 ms |
| Vented module | 28.5 / 28.1 ms | 49.1 / 38.0 ms | 387.1 / 213.8 / 195.3 ms |
| Populated 15-PQFP | 55.2 / 57.3 ms | 89.7 / 75.0 ms | 356.7 / 289.0 / 255.5 ms |

Graph recording paid off by the third iteration on every design tested.
One iteration was close enough to a tie that the largest board was slower.
For the 25-iteration calls, the time in the host's first graph submissions
was 3.4–7.3 ms. Preparing the device fields and plans took another 2.3–30.4
ms depending on the board. Keeping the session helps on repeated exchanges
because both costs can be avoided. The same fields and stopping decisions
were obtained at 1, 3, 5, 10, 25 and 50 iterations.

On the heated-box study I repeated the original 40 warm-up and 60 timed
iterations, then ran a separate copy with the work counters enabled.

| Fine cell size | Before | New kernels and graphs | Speedup | Linear status reads per iteration |
| --- | ---: | ---: | ---: | ---: |
| 2 mm | 9.58 ms | 2.56 ms | 3.74× | 5.2 |
| 1 mm | 13.11 ms | 4.57 ms | 2.87× | 5.0 |
| 0.5 mm | 16.33 ms | 7.77 ms | 2.10× | 6.4 |

The outer loop also retrieves one set of five convergence values. There is
no dot-product transfer. The work counters report queued V-cycles separately
because a step after convergence can skip the smoothing work.

## Lifetime, cancellation and parallel runs

A captured graph refers to device addresses. CuPy may count temporary
arrays as free once recording finishes. In a controlled test a private
pool with a 1 KiB budget evicted a free 512-byte block to make a later
allocation. A new allocation during recording can therefore invalidate
an earlier graph's addresses if lifetime depends only on the pool. The
replay owner now retains the backing allocations until the graph is gone.
The private pool can still reuse its blocks. During normal execution
the retained bytes equalled the pool size. I deliberately trimmed the
private pools between exchanges on Internal KiCad, QFN and populated
15-PQFP and checked each result against a fresh solve.

On the integrated fixed-grid session I changed heat loads, temperatures
and reference scales, alternated CUDA streams, changed precision and
pressure tolerance, restarted from rest and raised a cancellation exception
inside a callback. Retrying from the last good state agreed exactly with a
fresh solve. Twenty more independent sessions left no live replay objects
or in-use default-pool bytes. Two simultaneous, independent solves also
agreed with serial results in three trials on the default CUDA stream and
three more on separate streams. The shared session itself belongs to just
one coupled run.

I also disabled the CuPy import in a fresh process. A GPU request ran two
air iterations on the processor and returned the same fields and history
as a direct CPU call. Separate tests cover a missing driver, no visible
device and graph capture failing on a working GPU.

## A direct last-grid solve

I tried a banded LDLᵀ factorisation on the GPU. Reordering the grid with
its longest direction first reduced the 504-cell system's half bandwidth
from 42 to 24. A single CUDA block factored the 7-point matrix into a
sliding shared-memory window. The triangular sweeps reused the factor for
every pressure iteration in the same air iteration.

On the three vented systems a precomputed dense inverse appeared to cut
the time to 0.99 ms per pressure solve for 504 cells and one pre/post sweep.
This omitted rebuilding the inverse on every new pressure matrix. I timed
the actual factorisation and triangular sweeps to include that cost.

| Method, isolated rows omitted | PCG steps on the three systems | Factor ms | Apply ms | Total ms per pressure solve |
| --- | --- | ---: | ---: | ---: |
| Draft sweeps, 66 cells | 8 / 7 / 8 | — | — | 1.74 |
| Banded, 504 cells | 6 / 6 / 6 | 0.673 | 0.167 | 2.64 |
| Banded, 66 cells | 7 / 7 / 7 | 0.066 | 0.019 | 1.63 |

The 504-cell direct solve needed fewer steps but was slower. On 66 cells it
saved only about 0.11 ms per pressure solve on these samples. I kept the
sweeps. The small timing difference did not justify a second factorisation
implementation and extra handling of singular coarse blocks.

I also tested a single launch for all six field transposes, reading the
fields directly in the original layout, combining the velocity updates
with their change calculations, and adapting the queue length to the
previous solve. All matched the original fields. Gains were small or
inconsistent across designs on the first 25 iterations. Later I
[retested the pressure queue](#sharing-face-calculations-and-predicting-when-to-read-pressure)
once the exchanges could keep the same plan.

## Why QFN reported two 100-step momentum solves

I reproduced both reports with the Altium QFN board, CPU, nested grids and
single-precision matrices. I limited the run to 100 fine air iterations and
recorded every linear solve. The two reports came from horizontal momentum
on the **second iteration of the 25 × 25 × 19 outer grid**, as the initially
still air started to move. The largest starting horizontal velocity was
7.28 × 10⁻¹⁷ m/s. No residual was on a fixed face. Every active row had a
diagonal at least 30% larger than the sum of its off-diagonal magnitudes
when measured as a fraction of that diagonal.

I saved both matrices and starting states and replayed each with a trace of
every scalar product. The original CPU code summed in double but multiplied
in single. Only 12 of the 12,350 nonzero residual components had squares
large enough to survive that multiplication.

| Quantity, x momentum | Products in single | Products in double |
| --- | ---: | ---: |
| Initial squared residual | 1.682 × 10⁻⁴⁴ | 9.244 × 10⁻⁴⁴ |
| First BiCGStab denominator, r₀·v | 0 | 7.451 × 10⁻⁴⁴ |
| Executed iterations | 1 | 1 |
| Reported iterations | 100 | 1 |

The solver broke out when the denominator vanished. Its failure return
at the baseline revision used the iteration limit for any breakdown.
It therefore ran one attempted iteration per component. No long pause
was hiding in those counts. In the diagnostic with double products,
the relative residual reached 0.276 in one step against a target of 0.4.
The velocity changed by at most 5.83 × 10⁻¹⁷ m/s. The y momentum trace
had the same outcome. I did not reproduce the breakdown with nested
double precision or with the 54 × 54 × 27 unnested grid, on either the CPU
or GPU, in either precision. Replaying the two saved systems after the
diagnostic correction reported one unsuccessful iteration each and left
the velocity arrays unchanged.

## Preparing the GPU while the board is built

A trace of the first five QFN iterations attributed 4.54 s to run-time
CUDA compilation. CuPy's two passes for the mixed-precision sum took 2.84 s
of that. The custom stencil and vector modules together took 0.61 s.
Preparing only those modules and the sum still left 0.87 s to run the first
five iterations.

I tested a worker that exercises one iteration on a uniform 16 × 16 × 16
grid without gravity or heat. It uses the same assembly, transposes,
summation and update kernels as a real run. A private stream and pool keep
its temporary buffers separate. Repeated requests in the same process
share the completed preparation for that card and precision.

| Matrix precision | Initial cache | Worker after CuPy import | First five real QFN iterations | Second five |
| --- | --- | ---: | ---: | ---: |
| Single | Empty | 4.682 s | 29.3 ms | 25.7 ms |
| Single | Populated | 0.248 s | 32.3 ms | 28.0 ms |
| Double | Empty | 1.577 s | 28.3 ms | 26.4 ms |
| Double | Populated | 0.162 s | 33.3 ms | 26.2 ms |

These separate fresh-process trials measured where the time went. The
worker still pays for compilation plus roughly 0.15 s to import CuPy.
Only the portion overlapping other useful work can reduce elapsed time.
The first real solve required no further run-time compilation in these
trials, and a second request to prepare the same precision took about
10 µs. The preparation left the default pool empty.

Two concurrent preparation requests for the same precision ran one warm-up.
An injected failure could be retried, and preparing the other precision
worked independently. The main-thread solve still matched its reference.

## Paired timings for all ten captured boards

I compared the original air solver with the exact GPU changes through
the packed sweeps and assembly graphs. I held the board at the same first
exchange in both versions, ran five warm-up air iterations in each, then
alternated the order for three pairs of 25 fresh iterations. Each pair
used one process and one card. The medians below include the new workspace
and graph recording on every call. They exclude board preparation, later
coupled exchanges, background preload and cross-exchange reuse.

For each example I ran the design and power overrides in
[the profiling plan](solve-profile.md) with solved air on the GPU.
I took the case and arguments at the first call to `fv3d.solve`, before
any air iteration, omitting only the progress and cancellation callbacks.
The wind-tunnel case uses `SEMI_PQFP_wind_tunnel.fyta`. For each timed
call I synchronised the device immediately before and after the solve
and checked that it had actually run on the card. The later fixed-step
studies set the outer tolerance to zero so every block had the same
length.

| Board, single-precision matrices | Original ms per air iteration | With graphs | Speedup |
| --- | ---: | ---: | ---: |
| Internal Altium | 12.49 | 4.83 | 2.59× |
| Internal KiCad | 8.99 | 1.68 | 5.34× |
| JEDEC | 10.98 | 3.02 | 3.63× |
| Populated 15-PQFP | 21.64 | 11.52 | 1.88× |
| QFN Altium | 11.66 | 3.35 | 3.48× |
| QFN KiCad | 13.25 | 3.38 | 3.92× |
| Sandbox | 19.40 | 6.45 | 3.01× |
| SEMI | 15.26 | 4.94 | 3.09× |
| SEMI wind tunnel | 26.21 | 10.49 | 2.50× |
| Vented module | 37.19 | 7.96 | 4.67× |

The maximum absolute difference across the velocity components, pressure,
air temperature, history and available property fields was zero. Every
call returned finite values and left zero bytes in use in CuPy's default
memory pool. These speedups concern the air iteration alone. They do not
predict the speedup of a complete project.

I repeated the same experiment with double matrices on five boards. These
also returned identical finite values and released all default-pool data.

| Board, double-precision matrices | Original ms per air iteration | With graphs | Speedup |
| --- | ---: | ---: | ---: |
| Internal KiCad | 7.95 | 1.70 | 4.69× |
| Populated 15-PQFP | 18.76 | 10.21 | 1.84× |
| QFN Altium | 10.20 | 3.02 | 3.38× |
| SEMI wind tunnel | 21.87 | 8.52 | 2.57× |
| Vented module | 27.14 | 7.99 | 3.40× |

On this card and these starting states a switch from double to single
precision alone did not reliably save time. The fields stay double in
either case. The matrices, solver trajectories and reduction kernels can
differ between precisions.

## Pressure convergence with larger grids

I ran 100 air iterations on each of five grids. The last two used the
heated board in a box from the GPU study. The medium and fine box meshes
had 118 × 118 × 59 and 145 × 145 × 75 cells. All five used single-precision
matrices. The first two columns of pressure counts are means over 25 air
iterations each.

| Grid | Cells | Pressure, first 25 | Pressure, last 25 | Maximum pressure | Maximum momentum | Maximum energy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vented | 146,850 | 15.84 | 16.52 | 37 | 1 | 1 |
| SEMI wind tunnel | 282,880 | 10.96 | 5.12 | 23 | 5 | 1 |
| Populated 15-PQFP | 616,500 | 6.00 | 7.00 | 8 | 3 | 2 |
| 0.25 mm box | 821,516 | 5.76 | 4.00 | 9 | 1 | 4 |
| 0.125 mm box | 1,576,875 | 6.20 | 4.00 | 10 | 1 | 7 |

No inner solve reached its limit. The vented grid took the most pressure
steps despite having the fewest cells. The finer heated boxes needed more
energy work. This test checks inner convergence over the first 100 steps.
The air and board were still changing.

## Reusing the LVEL cap on a fixed grid

All ten profile captures selected laminar flow. For this separate experiment
I explicitly enabled LVEL and used the newer fixed wall-distance cache and
four-step Newton kernel as the reference. I changed board and side
temperatures between exchanges and retained the GPU session. For each
design I traced three exchanges of eight air iterations, recording the cap
at iterations 1, 2, 4, 6 and 8. I then timed three alternating pairs of
two exchanges of 16 steps with tracing off. I set the outer tolerance to
zero to hold those iteration counts fixed. The linear solves kept all
their usual stopping tests.

The set of air cells, their volume, the largest wall distance and the
region where the cap applies stay fixed in a session. I packed the same
air cells in the same C order, kept the original double reduction on that
sequence and left the final scalar on the GPU. With the cap alone, the
median of the ten timings went from 454 to 61 µs per update. This measures
a batch of 24 updates with synchronisation at the end. The complete air
timings below include all normal stopping checks.

| Board | Original second exchange, ms per step | With cached cap | Time saved | Largest field difference |
| --- | ---: | ---: | ---: | ---: |
| Internal Altium, diagnostic only | 5.075 | 4.906 | 3.3% | 0 |
| Internal KiCad | 2.185 | 1.946 | 11.0% | 0 |
| JEDEC | 3.439 | 3.388 | 1.5% | 0 |
| Populated 15-PQFP | 14.147 | 14.042 | 0.7% | 0 |
| QFN Altium | 3.674 | 3.356 | 8.7% | 0 |
| QFN KiCad | 3.458 | 3.306 | 4.4% | 0 |
| Sandbox | 6.938 | 6.591 | 5.0% | 0 |
| SEMI | 4.842 | 4.624 | 4.5% | 0 |
| SEMI wind tunnel | 9.567 | 9.345 | 2.3% | 0 |
| Vented module | 7.659 | 7.230 | 5.6% | 0 |

The 150 traced values of the cap matched bit for bit. I also checked all
three velocities, temperature, pressure, turbulent viscosity, effective
conductivity and the convergence history. The first exchange had setup
costs and two small slowdowns, 0.019 ms on JEDEC and 0.015 ms on SEMI.

**Grid warning for Internal Altium.** The captured 75 × 61 × 53 mesh had
242,475 fluid cells and no solid cells. All six sides were openings, the
heat-input array was zero, and the grid had no held temperatures. The
two z faces spanning the board were at −0.6237 and +1.5372 mm. Their
cell centre, +0.4568 mm, was above the board. This left the wall-distance
Poisson equation without an anchor. Its largest computed distance exceeded
five million metres. The fluid formed one connected region, every row
of the matrix summed to zero, and the right-hand side summed to 0.06405. The
solver reached the 300-step limit with a relative residual of 3.292.
I kept the case to check software consistency only. Its timings and
exact agreement provide no evidence for physical accuracy.

### Capturing the rest of LVEL

A second trial recorded the speed, cap, Newton updates and final viscosity
calculation in the same GPU workspace as the air solve. The whole grid
still has to pass the same convergence test every four Newton steps.
I reused the existing pointwise Newton kernel and the shared expressions
for the initial estimate and final viscosity ratio. No early exit for an
individual cell was introduced.

I repeated the ten paired runs. The reference was again the fixed wall
cache plus the four-step kernel. These savings **include** the cap change
above. The recorded path took less time in all ten first exchanges and all
ten retained exchanges. The retained median saving was 12.6%. All 150
cap values matched bit for bit and every compared field and history had
zero maximum difference. The timings use the earlier smoother in both
halves of each pair.

| Board | Reference, ms per retained step | With recorded LVEL | Time saved |
| --- | ---: | ---: | ---: |
| Internal Altium, diagnostic only | 5.263 | 4.499 | 14.5% |
| Internal KiCad | 2.160 | 1.618 | 25.1% |
| JEDEC | 3.183 | 2.666 | 16.2% |
| Populated 15-PQFP | 14.241 | 13.627 | 4.3% |
| QFN Altium | 3.441 | 2.955 | 14.1% |
| QFN KiCad | 3.471 | 2.938 | 15.4% |
| Sandbox | 6.975 | 6.201 | 11.1% |
| SEMI | 4.790 | 4.301 | 10.2% |
| SEMI wind tunnel | 9.833 | 8.896 | 9.5% |
| Vented module | 7.385 | 6.823 | 7.6% |

The same trace with double matrices on all ten boards gave a median
retained saving of 12.0% in two timed pairs per board. I also checked
three custom caps, two uncapped cases and the vented grid with Draft
pressure and graph capture disabled. The fields and histories matched
throughout. Across these and the original single-precision checks, all
360 traced cap values matched exactly. The deliberately disabled run
took 8.69 ms per retained iteration against 7.62 ms for its reference in
one trial. The LVEL speedups above depend on graph replay.

## Faster division without changing the rounded smoothing update

The smoother forms each seven-point stencil sum in double. On a
single-precision matrix it rounds the quotient back to a float before
any neighbour sees it. I tested retaining those rounded values in double
shared memory on the last grid. This costs another 2 KiB in its one
thread block and removes up to six conversions per row and colour update.

I also tested replacing most double divisions in **single-precision
smoothing**. The last grid can reuse a double reciprocal for many sweeps.
Finer grids start with a hardware float reciprocal, form the product and
correct it once using a double fused multiply-add for the residual and
another for the correction. I kept direct division for double solves and
for uncertain rounding. An unconditional reciprocal multiply can round on
the wrong side of a float midpoint.

### Rounding check

For a finite, nonzero float diagonal, the relative error of its finite,
nonzero round-to-nearest float reciprocal is at most 2⁻²². Even if that
reciprocal is subnormal, its absolute error is at most 2⁻¹⁵⁰ and its exact
magnitude exceeds 2⁻¹²⁸. If the reciprocal overflows or flushes to zero,
the corrected candidate is nonfinite or zero and a nonzero numerator
goes through division. A zero numerator retains the product's sign.

Write the reciprocal as `(1+e)/a`, where `a` is the promoted diagonal.
Let `d1` be the relative rounding error of the first double product and
`d2` that of the fused residual. Before the last rounding, the corrected
quotient's relative error is

```
-((1+e)(1+d1)-1) ((1+e)(1+d2)-1).
```

Both double errors are at most 2⁻⁵³. The product of the two small terms
is bounded by `(2⁻²² + 2 × 2⁻⁵³)²`. Allowing for the final rounding and
the reference division, 1,024 double units in the last place cover this
difference. The coarse-grid product needs just four such units, since
the reciprocal, product and reference division each round once in double.
Products of float operands and nonzero stencil sums have ample exponent
range in double.

A normal float drops the last 29 fraction bits of the double. If those
bits are within the corresponding guard distance of 2²⁸, a float
midpoint, the kernel does the original division. Tiny nonzero quotients
and nonfinite candidates also go through division.

### Testing the guard

I compared the output bits directly with CUDA double division followed by
the same cast. Each path matched all **30,769,440** quotients. The sample
included random float products, exact float midpoints and perturbations
on either side, both signs of zero, exponent boundaries and denormals.
The regression test exercises entire stencil updates around ties on
both the ordinary and last-grid kernels. A host reference initially
disagreed on the very smallest subnormal. The original GPU smoother and
the accelerated version both saw that input as zero on this card. The
test therefore uses an independent direct CUDA division with the same
input conversion. The raw float still had its one low bit set.

### Board checks for the rounded updates

I restarted each captured board from the same air input for three
25-step runs per version. The columns are median milliseconds per
iteration and include plan preparation. The reference already has
recorded assembly and linear solves. This measures the extra change in
the smoother. Across the ten cases the median saving was 3.9% with
only the shared-memory change, and **9.6%** with both changes.

| Board | Single reference | Double storage on last grid | Both changes | Time saved with both |
| --- | ---: | ---: | ---: | ---: |
| Internal Altium, diagnostic only | 4.876 | 4.809 | 4.690 | 3.8% |
| Internal KiCad | 1.758 | 1.690 | 1.593 | 9.3% |
| JEDEC | 2.959 | 2.839 | 2.724 | 7.9% |
| Populated 15-PQFP | 11.661 | 11.691 | 10.906 | 6.5% |
| QFN Altium | 3.405 | 3.289 | 3.229 | 5.2% |
| QFN KiCad | 3.387 | 3.206 | 3.051 | 9.9% |
| Sandbox | 6.553 | 6.211 | 5.677 | 13.4% |
| SEMI | 4.891 | 4.624 | 4.351 | 11.0% |
| SEMI wind tunnel | 10.479 | 10.065 | 9.162 | 12.6% |
| Vented module | 8.154 | 7.839 | 6.953 | 14.7% |

I repeated the reference and both changes with double matrices for two
pairs per board. That code still divides in double. The median difference
was 0.1% and individual timings varied from 1.9% faster to 3.6% slower.
Both precisions retained every output bit in the velocity, pressure,
temperature, effective conductivity and convergence history. Extending
the check to 100 iterations on the vented board and the 1,576,875-cell
box also gave identical fields and histories. That box went from
29.17 to 26.28 ms per iteration.

## Repeating the GPU study

The study warms up for 40 air iterations and times 60 more. It repeats
the timed inputs with a fresh GPU plan and checks all result arrays and
history while counting the linear solves separately. The graphics card
must be available. Use these commands from the repository root.

```shell
python -m studies.gpu_overhead.measure 2 1 0.5
python -m studies.gpu_overhead.measure --retained 2 1 0.5
python -m studies.gpu_overhead.measure --retained --lvel 2
python -m studies.gpu_overhead.measure --retained --lvel --double 2
```

On cards with conditional graph nodes, zero linear status reads means the
card itself tested convergence. The counting pass measures the pressure
iterations from the equation state and records each entry to a multigrid
V-cycle on the device. Timing excludes this instrumentation. In a
28,175-cell, 4 mm check with 40 warm-up steps and 12 more to measure,
the separate equation graphs and the device loop matched all fields
and histories. Both needed 2.083 pressure iterations per air step in
single-precision laminar flow and 2.750 in double-precision LVEL. With a
retained plan the device loop lowered V-cycles per step from 4.333 to
3.083 and from 5.250 to 3.750 respectively. The difference comes from
avoiding work queued just before a successful stopping test.

Here is one earlier run on the RTX 5080 after the shared-memory and guarded
division changes. The middle two timing columns use the same starting
temperature and velocity fields. A retained run also keeps the GPU
workspace and recorded kernels from the warm-up.

| Fine cell size | Original ms per iteration | Fresh plan | Retained plan | Linear status reads per step | Pressure steps per air step |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 mm | 9.58 | 2.31 | 2.18 | 5.20 | 3.13 |
| 1 mm | 13.11 | 3.88 | 3.67 | 5.00 | 3.00 |
| 0.5 mm | 16.33 | 7.05 | 6.68 | 6.40 | 5.00 |

With LVEL enabled on the 2 mm grid, the retained run took 2.30 ms in
single and 2.44 ms in double. Each measured result agreed with its
separate fresh-plan run. The study counts linear status checks only.
The outer air iteration and LVEL have their own checks.

## Where the retained GPU run still spends time

I measured one more block of 25 air iterations after 25 or 75 warm-up
steps. Each run resumed from the same velocity and temperature fields,
increased the heat input by 2%, raised held temperatures by 0.25 K and
raised side temperatures by 0.125 K. This isolates a changed exchange.
The PCB stayed out of the timing. Each uninstrumented entry is the
median of three runs with the new smoother. Separate traces used CUDA
events around graph calls and reproduced every field and the history.

| Job, ms per 25 iterations | Wind after 25 | Wind after 75 | Populated after 25 | Populated after 75 |
| --- | ---: | ---: | ---: | ---: |
| Wall time, uninstrumented | 181.5 | 147.0 | 252.2 | 252.6 |
| Wall time, traced | 190.7 | 157.4 | 262.5 | 261.6 |
| Before first graph | 1.6 | 1.5 | 3.2 | 2.4 |
| Momentum assembly and properties | 31.5 | 31.4 | 64.3 | 64.2 |
| Momentum linear solves | 21.8 | 18.2 | 19.8 | 18.1 |
| Pressure assembly | 2.6 | 2.5 | 4.6 | 4.5 |
| Pressure linear solves through convergence | 78.9 | 52.2 | 93.0 | 93.5 |
| Queued pressure launches after convergence | 5.2 | 5.9 | 8.9 | 10.1 |
| Velocity correction and energy assembly | 11.5 | 11.5 | 22.2 | 22.5 |
| Energy linear solves | 13.0 | 12.7 | 19.9 | 19.9 |
| Temperature update | 1.4 | 1.3 | 1.6 | 1.8 |
| Field downloads | 3.9 | 4.4 | 8.2 | 8.2 |

The columns omit time between graphs, including most status reads and
some host work. Each retained grid reused the existing graph recordings.
The one exception was a new second momentum step on the populated board
during iterations 26–50. The 76–100 block on that board took exactly
seven pressure steps per iteration, 175 in total. Queuing three at a
time submitted 225. The spare 50 skipped smoothing and left the result
untouched, but they still ran other kernels.

The full fields take 13.68 MB in the wind tunnel and 29.83 MB on the
populated board. Each exchange downloads all three velocities, pressure,
temperature and effective conductivity. Keeping these snapshots lets the
caller inspect the result or restart from the last good exchange even if
the device fails.

### Which work repeats

I replayed one pressure matrix per board outside the coupled loop. Each
timing is in microseconds. I used CUDA events around 18 launches of a
graph containing four calls each, then took the median of three samples.
The status row instead times an idle, pinned scalar read on the host.

| Operation | Wind | Populated |
| --- | ---: | ---: |
| Pressure V-cycle | 318 | 412 |
| Last grid alone | 109 | 84 |
| V-cycle after a converged device status | 81 | 115 |
| Refresh the hierarchy | 50 | 69 |
| Finest grid, two smoothing sweeps | 50 | 92 |
| Finest grid, residual | 20 | 41 |
| Dot product | 8 | 12 |
| Idle status read | 15.5 | 15.6 |

Packing the coefficients into two contiguous groups by colour saved
0.9% on wind and 3.4% on populated in two fresh-plan runs. The vented
module took 0.7% longer. That option needs another seven values per
fine cell, 17.3 MB on the populated grid in single precision. I kept the
current matrix layout. Changing the number of threads per block had
different effects on each shape. In a replay of the three momentum
kernels alone, a 192-thread budget shortened wind from 1,006 to 961 µs.
On the populated grid it raised 2,097 to 2,113 µs.

### The cost of returning the fields

I timed eight downloads in each of five trials, then took the median time
per download. A single block of page-locked memory accepted all the
copies on the current CUDA stream, with one synchronisation at the end.
The last column copies the data into independent, ordinary NumPy arrays
before returning it.

| Board | Usual transfers, ms | Leave results in locked pages, ms | Copy to ordinary memory, ms |
| --- | ---: | ---: | ---: |
| Wind | 4.22 | 0.43 | 4.48 |
| Populated | 8.58 | 1.00 | 9.48 |
| QFN Altium | 1.00 | 0.17 | 1.04 |
| Internal KiCad | 0.19 | 0.07 | 0.10 |
| Vented | 2.42 | 0.30 | 2.42 |

With the direct page-locked result, the median wall saving over three
25-step exchanges was only 1.1% on wind and 2.1% on populated. Keeping
such result arrays would also keep the pages locked for as long as the
caller held a view. A copy to separate host memory removed the benefit on
the two large boards.

I also tried keeping two blocks of ordinary memory per air grid and
reusing one only after the result and its NumPy views had been released.
The warm downloads on wind and populated took 2.52 and 4.30 ms, against
3.86 and 5.81 ms in that comparison. The savings were small for the
extra work of tracking array lifetimes. These transfer trials stayed
out of the solver.

## Sharing face calculations and predicting when to read pressure

The two energy rows at an interior face use the same thermal conductance.
The distance from each centre to the face is divided by its own
conductivity before adding the two results. Reversing that sum gives
the same rounded value. Momentum has a similar opportunity. A tangential
term uses the harmonic mean of two viscosities. Doubling a physical
viscosity is an exact binary shift, so multiplying the doubled value by
the other viscosity gives the same bits from either side. The distance
between the cell centres enters as an absolute value.

I calculated those terms once per face in double. The matrix rows still
apply their own wall, opening, fixed-temperature and material-zone rules.
Six rows of the existing Krylov work array can hold three double fields
during assembly even for a single-precision matrix. No additional large
device allocation is needed.

For pressure I kept the first batch of three, then scheduled the next
solve's first status read at the previous stopping count, limited to one
through eight steps. If pressure needs longer the host checks every two.
The device still checks every residual and preserves the first iterate
to pass. The prediction affects the number of launches and host reads.
It cannot relax a tolerance.

I compared the two changes together against the retained plan with the
guarded smoother. The inputs and the 25-step warm-up match the retained
trace above. Each time below covers the next 25 steps in milliseconds.
I used four pairs for single and two for double, alternating the order.
Every velocity, pressure, temperature, effective conductivity and
convergence history matched byte for byte. The table reports medians.
The shorter double series had considerable run-to-run variation.

| Board | Single before | Single after | Saved | Double before | Double after | Saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Internal Altium, diagnostic only | 96.2 | 95.1 | 1.2% | 110.9 | 90.3 | 18.6% |
| Internal KiCad | 36.8 | 34.4 | 6.6% | 49.9 | 39.0 | 21.8% |
| JEDEC | 59.5 | 61.9 | −4.1% | 71.1 | 80.1 | −12.6% |
| Populated 15-PQFP | 263.4 | 240.2 | 8.8% | 263.7 | 248.9 | 5.6% |
| QFN Altium | 65.5 | 62.5 | 4.6% | 95.4 | 84.6 | 11.3% |
| QFN KiCad | 65.1 | 59.0 | 9.3% | 96.9 | 88.6 | 8.6% |
| Sandbox | 103.8 | 95.9 | 7.6% | 107.4 | 85.9 | 20.0% |
| SEMI | 83.0 | 80.2 | 3.4% | 97.8 | 102.2 | −4.5% |
| SEMI wind tunnel | 196.4 | 178.2 | 9.2% | 204.3 | 213.2 | −4.4% |
| Vented module | 189.2 | 176.8 | 6.6% | 239.7 | 245.9 | −2.6% |

Wind, populated and vented each improved in all four single pairs.
JEDEC was slower in three of the four. Across the ten boards the median
saving was 6.6% single and 7.1% double.

### Longer runs with changing boundaries

The short JEDEC and double timings merited another check. I kept two
plans alive side by side, each following its own result into the next
exchange. I alternated their order and the direction of small changes
to heat input, held temperatures and side temperatures. Both plans ran
225 air iterations per board. I compared the outputs and pressure counts
after every 25 iterations. All fields, convergence histories and counts
agreed. The table gives median milliseconds for the eight blocks after
the first. The new version finished first in **all 64 timed pairs**.

| Board | Single before | Single after | Saved | Double before | Double after | Saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SEMI wind tunnel | 133.2 | 120.1 | 9.9% | 118.9 | 108.7 | 8.6% |
| Populated 15-PQFP | 227.7 | 207.2 | 9.0% | 216.2 | 196.5 | 9.1% |
| Vented module | 159.9 | 150.0 | 6.2% | 183.0 | 175.7 | 4.0% |
| JEDEC | 56.1 | 52.9 | 5.7% | 57.6 | 54.7 | 4.9% |

For the populated board in single, 1,412 pressure steps originally queued
1,548 launches with 516 status reads. Replaying the recorded step counts
with the predictor gives 1,444 launches and 242 reads. Vented still
needed 3,518 pressure steps in both precisions. Here the schedule went
from 3,780 to 3,582 launches and 1,260 to 1,122 reads. These counts
include the first block.

The public heated-box study now repeats the warm-up when counting work
on a retained plan. That restores the same first pressure prediction
after verifying against a fresh solve. The measured ms per iteration were
2.19, 3.67 and 6.27 on fresh plans for 2, 1 and 0.5 mm. Reusing the plan
gave 2.00, 3.39 and 5.95 ms, respectively. At 0.5 mm the retained plan
read linear status 5.4 times per step, down from 6.4. With LVEL enabled
the retained 2 mm case took 2.19 ms single and 2.33 ms double.

All 41 GPU plan, face, session and LVEL checks passed. The stress run
again reclaimed all 456 graph owners. I also compared the new assembly
to its predecessor with LVEL and the Draft pressure switch enabled on
five boards per precision. The two versions agreed exactly on the same
Draft settings. This does not measure Draft's accuracy against Standard.

### Direct face checks and the cost of a cold compile

I repeated assembly on the wind, populated, QFN Altium, vented and
Internal KiCad velocity fields. Each case used the original properties
and two sets of spatially varying, independently sampled positive values.
I compared the matrix, right-hand side and valid momentum correction
entries before running the linear solver. All 120 comparisons of the
four equations agreed byte for byte across the two precisions. Timing
only the original properties on those fields, the three momentum
assemblies together took 24–33% less time, and energy took 9–16% less.

There is an up-front cost to the extra assembly kernels. With NVRTC
already loaded, I forced three uncached module builds per version and
precision, alternating their order. Median compilation rose from 404
to 510 ms in single and from 405 to 463 ms in double. These costs matter
on the first solve after a source change. CuPy can reuse compiled
kernels on later solves. On wind the single-precision saving above of
13.1 ms per 25 air iterations would repay the additional compile time
in approximately 200 iterations. A small preview may end much earlier.


The 0.125 mm heated box exercised 1,576,875 cells. After 25 iterations
I nudged the thermal loads and boundaries and compared 75 more. Single
took 1.825 and 1.634 s, double 2.296 and 2.110 s. These are one pair
each, with matching fields and histories.

## Keeping the original pressure equation on the vented module

Changing the treatment of fixed cells in the coarse pressure matrix
changes the iteration sequence. The following experiments kept every
matrix entry, residual test, colour order and reduction order. I saved
the pressure systems as the flow developed, then compared both the
pressure solution and the intermediate correction byte for byte.

The 89 × 165 × 10 fine grid has 43,540 isolated rows. On the next grid
3,474 of 18,675 rows are isolated. The final two levels have none.
Nevertheless the final 12 × 21 × 2 grid reached a bitwise fixed point
in 73, 77 and 76 colour updates for the first V-cycle at air steps 8,
14 and 23. On average 32–33% of the rows of the colour being processed
actually changed. The 5 × 5 × 4 wind grid, by comparison, used all 239
updates and 99.5% of the selected rows changed.

### Scheduling and storage experiments

I gave each colour a whole number of 32-thread warps and verified all
512 possible final grid sizes in both precisions. The median time for
that level alone fell from 70.0 to 62.8 µs on vented, 108.8 to 102.8 µs
on wind and 84.5 to 80.2 µs on populated. QFN Altium rose from 103.6 to
104.7 µs. Packing each colour separately, adding dummy boundary values
in shared memory and assigning each thread both colours of a pair
gave no consistent further saving.

I also recorded two or four complete pressure iterations per graph.
The device still tested every residual. On the vented module those
graphs took 169.5 and 169.6 ms for 25 retained air iterations against
164.9 ms for ordinary replays. I kept one pressure iteration per graph.


### Fusing products while preserving their order

A pressure iteration first multiplies the search direction by its
matrix product, element by element. Later it squares the updated
residual. Initialisation also squares the starting residual. I wrote
those products from the kernels that produced the operands, rounding
each value to matrix precision first. CuPy still sums the same values
in the same order in double. A separate test compares the product bits,
including on an extra queued step after convergence.

For thin grids I tried smaller blocks when smoothing one colour. For
example, 89 × 165 × 10 cells leave five consecutive lanes per row on
each colour pass. With 96 threads per block, the two forward sweeps
including the initial fill took 28.0 µs instead of 30.3 µs in single.
The populated board's deeper 150 × 137 × 30 grid went the other way
at 94.5 rather than 91.6 µs. I kept 256 threads as the limit above
ten cells in the contiguous direction.

I compared that combination with a further change that handles the first
red sweep while initialising the grid. In two independent sets of eight
timed vented pairs after a warm-up, the smaller change saved 7.3% in
single and 7.5% in double. The version also fusing the first red sweep
saved 7.0% and 10.0% respectively. Each comparison ran nine blocks of
25 air iterations. All 3,518 pressure steps and all output fields and
convergence histories agreed exactly in each comparison.

The first 41 air steps on vented needed zero to 37 pressure iterations
apiece. The two precisions stopped at exactly the same counts. At steps
14 and 26 they took 15 and 35 iterations respectively. This gave two
non-zero systems to test in both precisions. Computing several colour
sweeps in a single launch with overlapping shared-memory tiles required
too much extra work on the tile borders. On step 14 in single the
ordinary V-cycle took 202 µs, against 204 to 304 µs for the tiled
versions. Packing four single coefficients into one vector load also
gave little benefit by itself.


### Can the last grid skip individual rows?

I marked every row whose last update changed a bit. From its second
visit onwards, a row with six unchanged neighbours can safely keep the
same answer. The tag checks cost almost as much as the saved arithmetic.
With whole-warp scheduling already enabled, the first vented V-cycle at
step 14 took 195.9 µs without tags and 195.3 µs with them. Wind went the
other way at 317.2 and 326.7 µs. I kept the existing check for an entire
unchanged colour.

On a final grid only two cells deep, one of the two neighbours through
the thickness is always absent. Choosing the other neighbour in advance
took the first vented V-cycle at step 14 down to 192.1 µs. However,
the extra branch increased wind to 320.7 µs and QFN Altium to 206.3 µs
from 202.3 µs. I left the general stencil in place.


### Validation of the smaller pressure change

For the product and block-size changes I kept the squared residual
available even after a queued step sees convergence. I repeated the
changed-boundary comparison with this version. Each row reports the
median of eight paired blocks of 25 air iterations in milliseconds.

| Board | Single before | Single after | Saved | Double before | Double after | Saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vented module | 148.0 | 141.4 | 4.5% | 179.0 | 167.2 | 6.6% |
| SEMI wind tunnel | 122.1 | 121.4 | 0.6% | 109.7 | 109.6 | 0.1% |
| Populated 15-PQFP | 207.3 | 205.5 | 0.9% | 197.9 | 195.7 | 1.1% |
| JEDEC | 53.7 | 52.0 | 3.1% | 56.0 | 54.8 | 2.1% |

The change won all 16 vented pairs and 56 of the 64 pairs overall.
All returned fields, histories and pressure counts agreed exactly.
The wind and populated differences on their own are small enough to
be sensitive to background load. Five additional cases per precision
using LVEL and the Draft pressure setting also agreed with the
corresponding earlier version at those settings.

All 43 GPU checks passed. The stress run again released all 456 graph
owners. On the heated box, the fresh-plan study measured 2.15, 3.66
and 6.20 ms per step at 2, 1 and 0.5 mm. The retained-plan results were
2.01, 3.36 and 5.94 ms. The retained 2 mm LVEL runs took 2.19 ms in
single and 2.30 ms in double.


### Double-precision division experiments

I tried refining a stored reciprocal with two fused multiply-add
operations, then checking that enlarging the final correction a little
still rounded back to the same result. Cases near a rounding boundary
and inputs outside a conservative exponent range went to direct
division. All 32,441,784 random and extreme quotients matched direct
CUDA division bit for bit. I also constructed 3,395,788 quotients as
close as possible to the midpoint between two representable numbers
at their respective scales. All took the fallback, and all matched
both direct division and the result from exact integer arithmetic.

The check itself costs time. On the step 26 double pressure system from
vented, using the check on the last grid increased a V-cycle from 255.5
to 281.7 µs. Restricting it to the fine grid gave mixed results, including
a slowdown on the larger populated system. I kept ordinary division for
double matrices.

Using a single warp to update several pairs of rows per lane was also
slower. For example, the wind pressure V-cycle increased from 312.6 to
407.6 µs with two pairs per lane. The experiment kept the two-colour
order and used a fresh correction on every measured cycle.

As an extra check on the smaller pressure change and four alternative
kernels, I ran 569 V-cycles and 78 captured solves in each precision.
They covered all 512 terminal sizes, short and manually truncated grids,
zero diagonals, signed zeros, and changed matrices at the same address.
All five versions matched the previous result byte for byte.


### Starting the first colour during restriction

Each multigrid cycle starts its correction at zero. Its first red update
uses those zeros for the black neighbours. On the fine grid I combined
the update with initialising both colours. On each intermediate grid
the kernel that sums a block of fine residuals now also does that first
red update. It rounds the sum to matrix precision first, then visits the
neighbours in the original order, including products by zero. Keeping
those products matters for signed zeros. The last grid still starts with
zero on both colours. A run with no initial smoothing also starts at zero.

For single-precision pressure, I kept the fine diagonal reciprocals in
two work arrays that only the other equations use. Each pressure solve
refreshes them with the rest of the hierarchy. These are double
reciprocals with the same [rounding check](#rounding-check) as the last
grid. The memory allocation stays the same. Double solves still divide.

I tested both changes together against the previous pressure kernels,
again using eight timed pairs of 25 air iterations after one warm-up
block. The entries are medians in milliseconds.

| Board | Single before | Single after | Saved | Double before | Double after | Saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vented module | 143.9 | 136.5 | 5.1% | 164.9 | 162.4 | 1.5% |
| SEMI wind tunnel | 120.5 | 117.3 | 2.7% | 107.9 | 107.5 | 0.4% |
| Populated 15-PQFP | 206.9 | 199.2 | 3.7% | 195.5 | 191.3 | 2.1% |
| JEDEC | 51.8 | 51.2 | 1.1% | 54.8 | 53.5 | 2.5% |

The combination was faster in 60 of 64 pairs and in all 16 vented pairs.
The 3,518 vented pressure steps across the nine blocks were unchanged in
both precisions. All eight board and precision combinations matched every
field, convergence history and pressure count exactly.

All 49 GPU checks passed. These include separate zero-fill and smoothing
comparisons at one cell thick and on ragged edges, and a check for
reciprocal alignment with odd work-array lengths. The stress run released
all 456 graph owners. Five Draft and LVEL cases per precision agreed with
their previous results at the same settings. One-off kernel compilation
with a fresh cache and an already loaded NVRTC compiler rose from 280 to
356 ms in single and from 252 to 323 ms in double.

I then compared another 4,897,782 red updates on the pressure-only
reciprocal path with direct CUDA division. The sample included both
signs of the smallest subnormal float, the largest float and zero,
plus sums next to rounding boundaries. All matched. Both precisions
also repeated the 569 V-cycle and 78 changing-matrix replay checks
without a difference. On the 1,576,875-cell box, after a 25-step
warm-up, 75 air iterations took 1,597 and 1,579 ms in single and 2,048
and 2,053 ms in double respectively. This one large-grid pair showed
little change.


### Products and field updates in the other equations

I ran seven ways to combine the intermediate BiCGStab products with the
kernels that supply their operands. Another seven versions combined
copying the initial guesses, unpacking each staggered velocity with its
pressure correction, or updating a temperature with its local change.
I kept separate rounded multiplies in the temperature update. Letting
the compiler combine one of these with the addition can change a bit.

For this screen I went back to the version before combining restriction
with the first red update. Each trial used a 12-step warm-up then three
blocks of 12 steps with changed boundary temperatures. I shuffled the
order between blocks. All 14 versions matched the returned fields, full
histories and all five linear iteration counts per step across the wind,
populated and vented cases in both precisions.

Merging just the two squared residual products saved 3.0% on wind in
single and cost 0.7% in double. Adding products for two more dot products
cost 4.3% on wind in double. I left these separate. Gathering the velocity
and its correction together and combining both velocity and temperature
updates with their respective local changes looked more promising.
The median savings in this small screen were 2.7%, 1.8% and 0.8% in
single and 1.3%, 1.3% and 1.7% in double on wind, populated and vented
respectively. The full reductions still ran on the same fields in the
same order. These are exploratory timings.


### Sharing tangential terms across components

A direction that is transverse to one velocity component is also
transverse to a second. I computed those three sets of face values
together, then tried several ways to make them available after the
axis changes. In one version the kernel that computed the new normal
terms also copied viscosity into the component's layout.

For three versions I imposed a different viscosity in every cell and
checked the active faces, momentum coefficients, source and pressure
correction weights. All 247,374,594 inspected entries matched bit for
bit across five boards and both precisions. The version that copied
viscosity saved 2.1% on the populated board in single, 1.4% there in
double, and 4.2% on Altium QFN in single. It cost 0.5% on wind in
single. Other layouts gave similarly mixed results.

### Packing a colour across short rows

Two adjacent rows have opposite checkerboard patterns. I tried giving
a block both rows together to avoid wasting a lane at the end of every
odd width. Filling that last lane did little for speed. On the vented
module at air iteration 26 the existing single V-cycle took 170.0 µs.
Pairing the odd widths took 171.8 µs, and pairing every row 171.2 µs.

I also packed all fine-grid red points together and all black points
together, including the matrix, right-hand side and correction. This
makes reads of neighbouring values contiguous. I used the original
order again before each residual and scalar reduction. The same V-cycle
took 170.8 µs before and 167.2 µs after in a separate comparison. The
whole pressure solve took 8.602 and 8.446 ms. Wind hardly changed and
the extra matrix copy costs seven entries per cell. I kept the original
fine-grid layout.


### Separating interior and boundary momentum rows

For an interior face, I marked whether it and its six neighbours all
had free velocities. The regular case then needs no wall, prescribed
value or opening tests. I compared one kernel with a branch, two
separate traversals, and a sparse second pass over just the exceptional
rows. Each of eight versions matched every momentum coefficient, source
and pressure correction weight on a synthetic nonuniform flow on four
boards in both precisions.

A warp containing both kinds of face has to execute both branches. The
three wind kernels then took 836 µs together in single, up from
535 µs. Sorting the exceptional rows by wall and visiting only those
faces in a second pass cut the same work to 465 µs, and from 499 to
420 µs in double. It also increased the QFN time from 154 to 167 µs in
single. Around 11% of the wind faces went to the second pass compared
with 17% for QFN and 22–25% for the vented module. Tests of three
unsorted layouts and a separate change to write every coefficient just
once showed no consistent saving across complete air steps. I left
the original traversal in place.


### Transposing all six fields together

The z momentum equation exchanges the first and last axes. With a
16 × 16 tile I could read and write contiguous doubles, including at
the extra staggered faces. I also copied the starting velocity to the
linear system in that pass. The y equation only exchanges the two
slower axes, so it can copy the six arrays directly.

For z on the populated board, the median of seven runs of 20 copies
in a graph was 26.9 µs for a single-precision matrix, down from 74.0 µs.
On the vented module it fell from 21.9 to 7.4 µs. I labelled the input
cells individually, including negative zeros, and checked both axes
and both matrix precisions on nine awkward shapes, including one-cell
dimensions and partial tiles.

The savings were much smaller over 12 complete air iterations. Reusing
scratch for three of the six fields cut the median of three changed-load
runs by 1.2% on wind, 1.2% on populated, 0.1% on vented and 2.8% on
Altium QFN in single. In double the same change cost 0.9% on populated.
All returned fields, histories and solver counts agreed.

### When a two-plane grid can stop updating individual rows

I revisited the coarse grid after seeing how few of its cells changed
late in a sweep. With two planes each column contains one point of
each colour. I put one colour in each half of a block and recorded a
bit for every value that changed. A warp reads its 32 bits and those
of the two adjacent warps. Shifting these words by one column and by
one row includes all possible changed neighbours. The facing cell in
the other plane has the same bit position. Crossing an edge can cause
a redundant update. It cannot exclude a necessary one.

Both colours run before any row can be skipped. The bit test catches
a sign change on zero. A row with no changed neighbours would repeat
the same arithmetic on the same inputs. Every row that does run keeps
its original order, precision and division rule.

I compared nine variants against the original block on 1,466 possible
two-plane shapes up to 512 cells. For each precision there were 2,932
systems with two different sweep counts per shape, including uneven
edges, zero diagonals, signed zeros and padded arrays. The shapes that
each variant supported gave 22,820 specialised launches per precision.
Every result matched bit for bit and the padding stayed untouched.
Three versions also passed 569 V-cycles and 78 replayed solves in each
precision, covering all 512 terminal sizes.

On the vented module's 12 × 21 × 2 final grid, the fixed orientation
reduced the median time for that grid alone from 61.6 to 44.1 µs in
single and 142.0 to 100.9 µs in double. Eight paired blocks of 25 air
iterations with the device loop and changing loads took 125.0 and
119.1 ms in single, 152.6 and 137.4 ms in double. That saved 4.7%
and 10.0% respectively. All 16 pairs were faster. The histories and
fields agreed exactly. Choosing the shorter axis inside the kernel
saved 4.1% and 7.7% in the same test.


### Selecting a short row before launching the kernel

The final version chooses one of two fixed orientations before the
launch. A two-plane grid with at most 512 cells has a short axis of
at most 16 cells. Each warp can always see its neighbours using at most
one word on each side. The special case applies only above 256 cells.
In the synthetic fully coupled 10 × 9 × 2 test, using the mask below
this cutoff cost time, 120.0 against 107.2 µs in single.

I repeated the test with 25 warm-up iterations, then eight timed blocks
of 25, changing the heat input and boundary temperatures between blocks.
The times include all five equations with the device loop. I checked
every returned field, the full history and all five stopping counts on
every warm-up iteration and the last iteration of each timed block.

| Vented module | Original ms | Fixed orientation ms | Selected orientation ms | Saved by selected orientation |
| --- | ---: | ---: | ---: | ---: |
| Single | 124.9 | 120.2 | 117.6 | 5.8% |
| Double | 152.2 | 137.0 | 135.5 | 11.0% |

Both versions beat the original on every timed pair. The 1,466 shape
checks, 569 V-cycles and 78 changing-matrix solves all passed again
in both precisions. This change alone keeps the full Standard pressure
hierarchy, sweep count and tolerance. The
[lower-accuracy Draft alternative](solve-experiments.md#why-the-faster-pressure-method-is-limited-to-draft)
on the vented module stops at a smaller grid where this kernel does
not apply.

### Other pressure and assembly checks

- Recording each fine-grid row's six neighbour flags and checkerboard
  colour in one byte reduced the step 26 vented pressure solve in
  single from 8.575 to 8.386 ms with 128-thread blocks. It also raised
  double from 10.970 to 11.099 ms. The last remaining pressure dot
  product gained little from folding it into the last colour update.
- Computing the initial residual and its square while assembling each
  equation matched 22,912,444 rows in 100 systems in each of two tests.
  Neither gave a consistent saving on complete changed-load air blocks.
- Directing the compiler to keep three or four blocks of 256 threads
  resident on a processor changed bytes in the double momentum
  right-hand side on three of four boards. I ruled these versions out.
- Storing all three normal and three tangential viscosity terms once
  per cell improved 16 of 18 short pairs on wind, populated and vented.
  The six medians improved by 1.4–3.1%. Five variants matched all
  412,290,990 inspected values with independently varied viscosities.
  The first version required three more double fields per grid.
- In the energy limiter a finite, non-positive slope ratio gives a
  zero correction. Skipping the final division in that case reduced
  correction and assembly on wind from 343.1 to 291.2 µs in single
  and 324.8 to 273.9 µs in double on synthetic nonuniform flow.
  Caching each cell's three half-resistances saved less on its own,
  taking the same single test to 324.0 µs. Each of eight versions
  matched the assembled matrix, right-hand side and corrected
  velocities on four boards in both precisions. Savings were smaller
  and less consistent across complete 12-step air blocks.


### Cost and coverage of the selected orientation

Each orientation has its own short kernel entry point. With the CUDA
compiler already loaded and a fresh cache for each trial, compiling the
pressure module rose from 355.7 to 424.8 ms in single and 369.2 to
447.9 ms in double. That one-off difference is about 69 and 79 ms.
At the measured vented rates, roughly 240 single or 120 double air
iterations would recover that cost if none of it overlapped other work.
The cached runs avoid this compilation.

All 69 selected GPU tests passed, including separate two-plane checks
at the size cutoff and near a warp boundary. I compared the retained
device loop with the earlier per-equation path for LVEL on vented,
populated and Altium QFN, each with three blocks of eight air steps
in both precisions. Every field, convergence history and per-equation
iteration count agreed bit for bit.


### Combining the final two pressure grids

The last grid of the vented module uses 504 rows. One CUDA block
can process all of them. I tried giving it the adjacent restriction
and prolongation as well, then the residual and part or all of the
penultimate grid's smoothing. I timed the 35-iteration pressure
system from air step 26. The table shows medians of five passes,
each with 21 V-cycles. The two groups used separate reference runs
with the shorter axis first, as in the selected kernel on this shape.

| Work inside one terminal block | Single V-cycle µs | Double V-cycle µs |
| --- | ---: | ---: |
| Terminal only, first group | 153.2 | 199.7 |
| Add restriction | 152.3 | 200.8 |
| Add prolongation | 153.9 | 200.8 |
| Add both | 152.6 | 198.7 |
| Add both and residual | 170.9 | 210.8 |
| Terminal only, second group | 152.6 | 200.1 |
| Include both transfers, residual and one return sweep of black rows | 182.1 | 220.1 |
| Include all remaining sweeps, both transfers and residual | 239.3 | 257.7 |

All 14 variants matched the final correction, pressure, residual and
iteration count at steps 14 and 26 in both precisions. The few
microseconds available from fewer launches did not cover the cost of
doing the larger grid on one multiprocessor. On populated, wind and
Altium QFN, retaining separate transfers also cost little. I kept
the separate launches.

Extending the single-precision reciprocal cache to intermediate
grids saved about 1–2% per V-cycle. At step 26 the full vented
pressure solve took 8.420 ms with the separate reciprocal calculation
and 8.493 ms without it, measured before the two-plane change.
The extra fields and preparation gave little benefit on Altium QFN.


### Reusing a pressure face from its neighbour

I compared 37,543,754 pairs of neighbouring coefficients across 60
pressure hierarchies on the ten public boards. The two copies of each
shared face were byte-identical. I tried nine ways of loading one
copy, varying the side, grid and launch size. The correction, pressure,
residual and stopping count stayed identical on the captured systems.
On the ventilated board's step 26, single V-cycles took 169.1–171.5 µs
against 170.8 µs. Double took 239.0–250.8 µs against 239.9 µs.
These tests used the original terminal solver. The small potential
saving would also rely on symmetry, which general matrix callers
cannot assume. I kept both copies.

I also tried reconstructing the coordinates of each red and black
pair by integer multiplication with a precomputed reciprocal. The
high part of the product can underestimate by one, so the kernel
corrects the quotient before indexing. This cost more than ordinary
three-dimensional indexing on the same vented systems. A byte of
precomputed boundary flags for the intermediate grids looked more
promising. On wind the single pressure solve fell from 6.520 to
6.385 ms with flags on the intermediate grids, or 6.321 ms with
flags on the fine grid too. Double showed no comparable gain.


### How much work can a better mask still avoid?

I traced the terminal masks in every pressure iteration of two captured
vented systems. The table counts warps, the groups of 32 lanes that
run together on this card. It excludes the empty update that detects
a fixed point. Each colour occupies eight warps. The lower bound lets
the card repack exactly the rows needed at every update for free.

| Air step | Precision | Updates | Rows changed | Rows run | Necessary rows | Warps run | Opposite layout | Lower bound |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 14 | Single | 1,110 | 28.57% | 35.11% | 34.92% | 3.58 | 7.64 | 3.20 |
| 26 | Single | 2,663 | 27.23% | 33.61% | 33.41% | 3.45 | 7.61 | 3.09 |
| 14 | Double | 2,374 | 39.48% | 44.75% | 44.61% | 4.27 | 7.75 | 3.98 |
| 26 | Double | 5,658 | 37.50% | 42.65% | 42.52% | 4.10 | 7.76 | 3.80 |

A necessary row here means one with a changed neighbour, plus every
row on the first visit to each colour. The neighbour test ignores
coefficient values. The production mask never missed such a row. Its
extra activations at row boundaries occupied no additional warps in
these traces. Trying all 32 starting offsets for the current layout
gave the best result at offset zero each time.

### Starting the return pass during prolongation

The first black sweep on the way back up the hierarchy can use the
new red corrections as it transfers them to the finer grid. I tried
ten variants. To avoid racing uncorrected reads, the combined kernel
writes into the residual buffer and exchanges the roles of the two
buffers at the next level. On the step 26 vented pressure system the
single V-cycle fell from 152.7 to 151.5 µs and the double V-cycle from
199.9 to 199.8 µs with the all-level version. Single PCG time fell
from 7.940 to 7.796 ms and double rose from 9.369 to 9.465 ms.
The same single kernel took 3.092 ms instead of 3.179 ms on the
populated board, and 6.480 ms instead of 6.578 ms on wind.
Four versions passed 569 V-cycles and 78 changing solves per precision.
The extra indexing and buffer handling yielded little overall.


## Further reductions in air time and device memory

### Reusing directional terms, fixed values and workspace

The second pass over the momentum assembly computes one normal
viscous rate and one transverse rate per direction in the original
layout. Both perpendicular components reuse that transverse rate.
Halving the transverse area and the wall distance cancels exactly at
the normal floating-point scales of the physical widths and viscosities
tested here. The rates are read in each component's original order.
The velocity and temperature updates write straight to their destinations,
with a separate rounded multiply where the old update had one. The
limiter can return zero directly for a finite non-positive ratio.
The velocity correction also computes the three half-cell thermal
resistances while the thermal conductivity is still available.

For each of these four public cases I ran 25 warm-up air steps and
eight timed blocks of 25 more. After each block I changed the input
power, prescribed temperatures and side temperatures. Each block
started from the fields of its predecessor. I shuffled the order of
the versions in each block. These are median milliseconds per block
on the RTX 5080. The reference already had the two-plane terminal
kernel. The last column also shares multigrid work between pressure
and energy. The matrix and settings still belong to each equation,
and the coarse matrices are refreshed at the start of each solve.

| Case | Precision | Reference | Reuse and direct updates | Also share multigrid work |
| --- | --- | ---: | ---: | ---: |
| Vented | Single | 121.3 | 115.6 | 115.8 |
| Wind | Single | 106.4 | 101.7 | 100.9 |
| Populated | Single | 190.8 | 180.3 | 180.6 |
| Altium QFN | Single | 47.0 | 44.9 | 44.8 |
| Vented | Double | 133.4 | 129.5 | 132.2 |
| Wind | Double | 93.3 | 87.2 | 87.9 |
| Populated | Double | 182.1 | 172.6 | 172.5 |
| Altium QFN | Double | 50.3 | 48.3 | 48.5 |

The direct updates won 64 of 64 pairs. With shared multigrid work
they won 63. Each block's field arrays and entire convergence history
matched byte for byte. I also checked all five linear iteration counts
at every warm-up step and at the end of each timed block.

A further change reuses fixed velocities in the field itself. The
correction leaves those values intact across exchanges. If a foreign
warm start has a narrower dtype than the prescribed velocities, the
original double values are retained separately. The identity permutation
can reuse the original geometry and masks. The other permutations use
five double rows within the space reserved for the equation solution and
Krylov vectors. The last input read from this space has a separate row
from the first output. Graph capture can therefore address these arrays
without a new set of scratch allocations.

I measured device memory held by the live session after warm-up. This
adds the increase in live CuPy allocations to the sizes of private graph
allocations and excludes spare pool blocks and driver metadata. MB here
means one million bytes.

| Case | Precision | Reference MB | Reuse fixed values MB | Also reuse rates and multigrid work MB | Also pack permutations MB |
| --- | --- | ---: | ---: | ---: | ---: |
| Vented | Single | 58.06 | 50.29 | 48.71 | 42.70 |
| Vented | Double | 75.11 | 67.34 | 63.12 | 57.11 |
| Populated | Single | 224.25 | 192.33 | 186.09 | 161.19 |
| Populated | Double | 292.29 | 260.37 | 243.14 | 218.25 |
| Altium QFN | Single | 29.04 | 24.93 | 24.14 | 20.94 |
| Altium QFN | Double | 37.79 | 33.68 | 31.47 | 28.28 |

In the largest single-precision run, private graph allocations fell
from 34,966,016 to 30,208 bytes. Using fixed values alone had a mixed
effect on speed. On five changed-load blocks of 20 steps per case
and precision, the combined changes including packed permutations
won all 40 pairs. Median reductions ranged from 1.8% to 6.3% in
single and from 2.9% to 5.4% in double. A separate 216-system assembly
check compared 61,995,576 entries exactly. Alternating pressure and
energy, non-representable fixed velocities, negative zero, restarts
and mixed initial dtypes were included in the focused GPU tests.
The packed and unpacked variants each passed 87 tests. In a separate
stress run the unpacked version released all 510 replay owners and
52 conditional device loops after resets, cancellation and concurrent
sessions. A further check with LVEL and Draft pressure compared all
five equation counts at every step with the per-equation path.


### Checking a proposed single-precision update before accepting it

I tested a way of accelerating the six-neighbour smoother on cards where
double arithmetic is expensive. It proposes a float update, then checks
whether the original double sum, double division and final cast must
round to that float. If the check is inconclusive the original code
runs. The reduction order, residual tests, number of sweeps and
double-precision solver are unchanged. The following bound is for the
variant that orders the two operands by magnitude before recovering
the low part of their difference.

Write `u = 2⁻²⁴` for float unit roundoff and `η = 2⁻¹²⁶` for the
smallest positive normal float. Each operation marked `RN` rounds
once to nearest. An FMA rounds its product and sum together.
The local CuPy compiler appends `-ftz=true`, so both promotion to
double and arithmetic on floats can treat subnormal inputs as signed
zero. The analysis uses the resulting operands throughout. It allows
an additional absolute error of η per operation for results flushed
to zero. It also applies when subnormals are retained.

For one row, start with `S` equal to the right-hand side and `C = 0`.
For each of up to six products `a b`, in the original order, form

```text
T = RN(S + a b)
d = RN(S − T)
h, l = S, −T in decreasing order of magnitude
c = RN(RN(h − d) + l)
t = RN(a b + d)
C = RN(C + RN(t + c))
S = T
```

Let `M` be the largest magnitude of any leading sum, including the
initial right-hand side. Accept ordinary candidates only when
`2⁻⁴⁸ ≤ M < 2⁸⁰`. In that range `η ≤ 2⁻³⁰ u² M`. This restriction also
leaves room for the correction arithmetic without overflow.

1. The leading FMA loses at most `1.001 u M` in absolute value.
   FastTwoSum recovers the low part of `S − T`, so `d + c = S − T`
   with gradual underflow. If the sum `d` itself flushes, the repeated
   sum for `c` flushes too. If `h − d` flushes, the correction becomes
   `l`. A flushed final correction is smaller than η in magnitude.
   In each case the extra error is at most η.
2. The low part has magnitude at most `2.001 u M`. Thus `a b + d` is
   smaller than `3.003 u M` in magnitude. The FMA computing `t` and
   the addition of `c` recover the lost part of the leading FMA to
   within `4.1 u² M`, including the possible flush above.
3. At correction number `j`, the running correction has magnitude at
   most `1.002 j u M`. Rounding that addition costs at most
   `1.01 j u² M`. Summing over six terms gives a bound below
   `48 u² M` on the error of `S + C` against the exact row numerator.
4. Every product of two finite floats is exactly representable in
   double. The exact partial sums are bounded by `1.001 M` from
   point 1. The six double updates and final double division together
   add less than `u² M` in numerator units, since double unit roundoff
   is `u² / 32`.

For a proposed float `q` and diagonal `D`, compute
`r = RN(RN(S − q D) + C)` with an FMA in the inner expression.
The two rounding errors give

```text
|S + C − q D| ≤ (1 + 4 u) |r| + 10 u² M.
```

For example the outer addition loses at most
`(u |r| + η) / (1 − u)`. The magnitude of its first operand is at
most `(|r| + η)/(1 − u) + |C|`. Applying the same error bound to
that operand and using `|C| ≤ 6.012 u M` gives the displayed inequality.
This bound uses the proposed bits directly, so the reciprocal used to
suggest them need not itself be exact.

Let `H` be half the distance to the nearer adjacent float at `q`.
At a power of two the smaller spacing matters. The check requires
a finite ordinary candidate with a normal `H`, a finite diagonal and

```text
round_up((1 + 4 u) |r|) < round_down(round_down(H |D|) − 256 u² M).
```

The margin exceeds the sum of the bounds above, including a possible
flushed comparison operand. A non-positive right side fails. Therefore
the original double quotient must be strictly inside the interval
rounding to `q`. Exact ties, severe cancellation and non-finite cases
use the original row. A separate shortcut handles a zero starting
value with every product exactly signed zero. Float and double FMAs
then have identical zero signs and multiplying by the finite non-zero
diagonal gives the same zero sign as division.


### Which pressure updates benefit

A smaller change checks the high 32 bits of a non-negative double
against the encodings of `2⁻¹²⁶` and positive infinity. This is the
same magnitude and finiteness test as before. An unsigned subtraction
does both range checks. Both words are still inspected to recognise
exact zero. Combining this with the compensated update on ordinary
smoothing passes gave the following results. The final grid keeps
its double accumulation and benefits from the cheaper range check.

The first three timing columns are microseconds per pressure V-cycle.
I measured five cycles per replay, eleven replays per kernel, and
shuffled the order between repetitions. The two air columns are
milliseconds per block of twelve retained iterations with varying air
properties and boundary conditions, after twelve warm-up steps. They
are medians of three paired measurements. All rows here use single
precision on the RTX 5080.

| Pressure input | Prior µs | Range check µs | Also check proposed rows µs | Prior air ms | New air ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vented step 26 | 163.30 | 151.33 | 128.40 | 57.8 | 50.8 |
| Populated step 13 | 376.82 | 355.56 | 267.01 | 95.0 | 82.9 |
| Wind step 32 | 289.31 | 271.86 | 226.21 | 70.0 | 61.1 |
| Altium QFN step 13 | 188.89 | 176.37 | 158.95 | 22.6 | 20.4 |

The combined change cut these air times by 9.8% to 12.8% and won
eleven of twelve pairs. Repeating in double, where the arithmetic
is unchanged, gave differences from 1.6% faster to 1.9% slower.
Each block's fields, convergence history and final five iteration
counts matched. I also compared every equation count during warm-up.

A direct on-card comparison generated 536,870,912 rows with random
exponents, exact midpoint ties, high cancellation, signed zeros,
subnormals and non-finite inputs. It accepted 105,985,950 candidates.
Every accepted candidate matched a separate double sum and division,
including the sign of zero. The updated range checks with and without
a cached reciprocal also agreed throughout. The 569 V-cycle and
78 changing-matrix comparisons passed in both precisions, including
every terminal cell count from one to 512. The focused 88-test suite
includes a direct double reference on 8,192 rows, exercising both
regular and reciprocal-cached smoothers.

The generated rows deliberately stress the fallback. In five recorded
public pressure solves, from 99.966% to 99.996% of actual updates
passed. Vented step 26 accounted for 20,631,800 visits, including
5,759,215 exact zeros. Only 7,102 visits needed the original double
path. The counter pass ran separately from all timings.

Extending compensation to the last grid helped the two-plane vented
case a little more, but cost time on wind and populated. A separate
residual experiment initially changed zero signs on 43,540 of the
146,850 vented cells. Preserving the first product's zero sign and
using the original subtraction for a zero residual fixed that error.
This took 12.0 rather than 11.1 µs on vented, and 42.2 rather than
41.1 µs on populated. I kept the residual calculation in double.


### The first colour has a simpler quotient

At the start of the V-cycle all the neighbouring corrections are zero.
I retained those products in their original order to preserve negative
zero and the handling of non-finite coefficients. The finite numerator
is already a float. A single correctly rounded float division can
therefore replace the double calculation on ordinary results.

To see why this gives the same bits, normalise the magnitudes of the
numerator and denominator separately as 24-bit integers multiplied by
powers of two. Call the integers `a` and `b`. Scaling the exact non-zero
quotient into `[1, 2)` gives either `a/b` or `2a/b`. A midpoint in this
interval has the form `m/2²⁴` for odd `m`. Equality would require `b`
to be divisible by 2²⁴, impossible for a 24-bit integer. The distance
to a midpoint is thus at least `1/(b × 2²⁴) > 2⁻⁴⁸`. Rounding first
to double can move a value in this interval by at most 2⁻⁵³. An exact
zero numerator keeps the quotient's sign. The smallest normal float,
subnormal results, overflow and non-finite cases stay on the prior path.

The first-colour comparison covered 5,828,428 rows, including random
bit patterns, signed zeros, extremely small values and non-finite
coefficients. All returned bits matched. Four additional test ratios
place the exact integer numerator one unit on either side of a scaled
midpoint. These include quotients below one and above one and both
quotient signs.

With the compensated row check already enabled, this reduced the
median V-cycle time on vented from 121.67 to 116.31 µs, on wind
from 225.48 to 217.84 µs, on populated from 265.58 to 251.78 µs
and on Altium QFN from 158.53 to 153.81 µs. The corresponding retained
air timings used the nested device loop, variable properties, a
25-step warm-up and eight alternating pairs of 25 steps. The new
first colour won 28 of 32 pairs with identical fields, histories
and checked linear counts.

| Case | Prior ms | New ms | Reduction |
| --- | ---: | ---: | ---: |
| Vented | 96.2 | 93.6 | 2.7% |
| Wind | 85.5 | 84.4 | 1.2% |
| Populated | 152.9 | 149.7 | 2.1% |
| Altium QFN | 38.6 | 38.5 | 0.2% |

A three-way repeat compared the original, compensated and first-colour
paths in the same process. It used eight more pairs of 25 steps with
the same nested loop. Combining the two new updates reduced the
original median times from 109.4 to 94.1 ms on vented, 93.9 to 84.0 ms
on wind, 174.4 to 150.1 ms on populated and 42.3 to 38.4 ms on Altium
QFN. All 32 pairs improved, by 9.3% to 14.0% on the medians. In double,
changes ranged from 1.8% faster to 0.4% slower. Separate traces checked
every equation count with and without LVEL and Draft. The session
stress tests also exercised cancellation, pool trimming, repeated
release and concurrent solves on private and default streams.


### Overlap the three momentum solves on smaller grids

The three equations for velocity all use the previous velocities,
temperature and pressure. Once the common face viscosities are
available, a CUDA graph can let these equations run concurrently.
An empty graph node waits for all three before the solver writes
uncorrected velocities and pressure slopes back into the space used
for the face coefficients. The pressure and energy equations then run
in their usual order. This works inside a window of air iterations
and with LVEL's individual iterations.

Each branch has its own matrix, slopes, transposes, Krylov vectors,
temporary memory pool and stopping test. Reusing one pool while
recording the branches consecutively would allow simultaneous
reductions to use the same memory at replay. Tests also release free
pool blocks before replay and check that clearing a session releases
the graph.

Two private workspaces cost 38 matrix-precision values per point on
the largest staggered grid. They are enabled only for a retained air
solve when this takes at most 96 MiB and one quarter of free device
memory. Unsupported drivers, low memory, rejected allocations and
failed branch captures retry the serial graph. The threshold is an
empirical choice. Forcing overlap on the populated double case took
2.2% longer and used another 193 MB in the prototype.

I compared eight alternating pairs of 25 retained air iterations after
25 warm-up steps with variable properties and changing loads, fixed
temperatures and side temperatures. These single-precision runs used
the nested device loop. Each pair matched byte for byte on fields and
history, and the final linear iteration counts matched. I also checked
the counts after each warm-up iteration. The serial and concurrent
times are medians in milliseconds for 25 steps. Memory is the live
CuPy pool plus retained private graph backing in decimal MB, excluding
driver overhead, the board solve and unused cached blocks.

| Case | Serial ms | Overlapped ms | Reduction | Serial MB | Overlapped MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Altium QFN | 38.0 | 35.3 | 7.3% | 20.94 | 33.36 |
| Wind | 84.0 | 79.3 | 5.5% | 73.22 | 117.05 |
| Vented | 93.8 | 91.1 | 2.8% | 42.70 | 67.26 |
| Populated | 151.0 | 147.4 | 2.3% | 161.20 | 258.05 |

The new schedule won all 32 pairs. On populated double the memory
guard kept the serial graph at 218.25 MB. On vented and Altium QFN
I also compared every linear iteration count in three five-step blocks
with two load changes, LVEL and the Draft pressure method, in both precisions.
The serial reference used the per-equation GPU path. The counters
and fields matched. This comparison does not establish Draft's
accuracy against Standard.

A later eight-pair run on all ten public cases exercised 80 single
blocks per implementation. Overlap won every pair and reduced the sum
from 5,173 to 4,935 ms, or 4.6%. In double, nine cases met the memory
budget. The concurrent graph won 69 of their 72 pairs and reduced the
sum from 4,546 to 4,348 ms, or 4.4%. The populated double grid again
used the serial graph. Separate stress runs covered LVEL, nested
windows and concurrent sessions. In each run all 510 replay owners,
52 conditional graphs and their scratch allocations were released.

The overhead study reports `overlap` for the timed solve. Its separate
counter pass and `studies/solve_times/device.py` time one equation at
a time with overlap disabled. The duration of one branch can overlap
another, so adding independent timings cannot predict the elapsed
time of a concurrent graph.


### Check the final grid once per red and black pair

A sweep visits all red rows and then all black rows. Only a neighbour
of the other colour can affect the next value. After a red update, if
every black value keeps its old bits, the next red update would read
exactly the same inputs as the last. The grid is already a fixed point.
This permits an ordinary block barrier after red and one combined
barrier and vote after black. If red became stable first, running black
once more gives the same result. The first red visit alone cannot stop
the solve. A forward and backward cycle of 60 sweeps each still ends
with its 239th colour visit, red, unless it reached a fixed point first.

On the previous retained solver with the three independent velocities,
eight more alternating pairs of 25 steps gave the following medians in
milliseconds. All histories, fields and checked counts matched. Single
won 30 pairs of 32 and double won 26 of 32.

| Case | Prior single | Paired single | Prior double | Paired double |
| --- | ---: | ---: | ---: | ---: |
| Altium QFN | 35.3 | 34.3 | 42.8 | 41.2 |
| Wind | 79.4 | 78.3 | 82.3 | 85.7 |
| Vented | 90.9 | 89.7 | 123.5 | 121.2 |
| Populated | 148.1 | 146.2 | 166.8 | 163.6 |

The wind double medians looked worse even though five of the eight
pairs improved. Individual blocks took from 79 to 123 ms as the
solution converged and needed fewer pressure steps. I repeated these
eight pairs from four fresh starts. All 32 repeats improved, with a
1.77% median reduction within pairs and a 1.75% reduction in total
elapsed time. A separate check compared all solution bits on 569
V-cycles and 78 changing matrices per precision, including every
terminal grid size from one to 512 cells. The tests compare the
paired code to separate sweeps at zero, one, two and eight sweeps
as well as the ordinary 60.

I also tried sharing rows across lanes of a warp and splitting the
work across clusters of CUDA blocks. Assigning a column to each lane
increased the final-grid time from 93.5 to 249.5 µs on wind.
Distributing planes across warps took 136.0 µs. On vented, sharing
neighbouring cells across multiple blocks took at least 156.5 µs
per cycle against 154.7 µs at this earlier stage. Packing the matrix
by colour required further memory and improved the populated cycle
by less than 4%. None of these changes is enabled.


### Reuse a correctly rounded reciprocal in double precision

A double pressure smoother divides by the same row diagonal on every
visit until the matrix is rebuilt. The last grid can hold a reciprocal
in a register. In PCG, the unused BiCGStab vectors already have room
for the reciprocals of the fine and intermediate grids. Coarsening
refreshes the intermediate reciprocals after each new matrix. No new
device array is needed. Energy still has its own work and stopping rules.

For numerator `a` and diagonal `b`, the following operations run in
binary64 with round to nearest, ties to even. `fma` forms the exact
product and sum before rounding once. The first line runs once per
matrix row and the other three run on each visit.

```text
y  = RN(1 / b)
q0 = RN(a × y)
r  = fma(−b, q0, a)
q1 = fma(r, y, q0)
```

The shortcut requires both non-zero magnitudes to be in
`[2⁻⁴⁰⁰, 2⁴⁰⁰)`. A zero numerator with an in-range denominator returns
the first multiplication, which preserves the quotient's zero sign.
Other magnitudes, subnormal inputs, infinities, NaNs and missing
reciprocals use the original division. The guard leaves room even
for the smallest non-zero residual after cancellation. The low bit of
a product in the residual can be no smaller than 2⁻⁵⁰⁶. The final
quotient is well inside the normal range.

#### Why one correction gives the original quotient

Let `N = 2⁵³`, `u = 1/N` and use positive magnitudes by sign symmetry.
Write the input significands as integers `A` and `B` in `[N/2, N)`.
Write the exact quotient as `Q = X × H` where `H` is its local spacing
and `X = C/B` is in `[N/2, N)`. Here `C` is `A × N/2` or `A × N`,
according to the order of the two significands. The reciprocal is
the rounded integer `N²/(2B)` times a power of two. Its relative error
has magnitude at most `B/N² < u`.

Before rounding the first product its error in spacing units is at
most `XB/N² < 1`. Thus `|q0 − Q| < 1.5 H`. If the first product
slightly exceeds `N × H`, it still rounds to that boundary. The
relative errors in the reciprocal and rounded residual give an
absolute error before the last rounding of at most
`(2u + u²) × |q0 − Q| < 4u H`. This suffices unless the quotient is
within `4u H` of a rounding midpoint.

Near such a midpoint the first product must round to one of the two
values bracketing `Q`. At the lowest midpoint, `X ≥ N/2 + 1/2 − 4u`
implies the unrounded product in spacing units is at least
`X × (1 − u) > N/2 − 1/4`. It therefore cannot round below the lower
boundary, where the preceding spacing is smaller. For a non-adjacent
value inside the range, the product error would have to be at least
`1 − 4u` in spacing units. The bound `XB/N²` then requires both `B`
and `X` to exceed `N − 4`. This implies `A < B` and, with
`k = B − A` in `{1, 2, 3}`,

```text
X = A × N/B = N − k − k × (N − B)/B .
```

That value is within `9/B` of an integer, contradicting its proximity
to a midpoint.

For a bracketing `q0 = m × H` the exact residual is `C − m × B`
times a power of two. Its integer magnitude is less than `B`, so the
FMA returns it exactly. A midpoint cannot be hit exactly because
`2C` is a multiple of `N`, while an odd multiple of `B < N` cannot
be. Put `D = |C − m × B|`. If `D` is non-zero, the distance to the
midpoint divided by the distance to `q0` is
`|2D − B|/(2D) ≥ 1/(B+1) ≥ u`. The remaining reciprocal error is
strictly smaller than this. The corrected value rounds to the same
binary64 result as direct division on either side of the midpoint.


#### Double checks and timings

The additional check on integer significands enumerated every pair
at each reduced precision from 5 through 15 bits. It found no rounding
differences. A separate on-card comparison used 67,108,864 binary64
ratios, with random exponents, guard boundaries and exceptional inputs.
Of these, 35,476,117 non-zero pairs were inside the guard. All agreed
with direct division. Another 37,204 ratios were chosen by modular
arithmetic to fall just one integer unit from a scaled midpoint.

Both one and two residual corrections matched the original stencil
bits over 5,472,256 fine and intermediate row visits and 30 final
grids. These included cancellation, actual subnormal ties, signed
zeros, infinities and NaNs. The 569 V-cycles and 78 changed matrices
also matched in both precisions. The 106 focused tests include checks
of the actual cached and uncached kernels.

For double precision the first comparison ran six blocks per board
in shuffled order, changing temperatures and heat each time. Each
block ran 25 air iterations after a 25-step warm-up. One correction
beat two on the medians below. A separate alternating run compared
the selected code to the previous solver over eight blocks per board.
All 32 pairs improved and matched the same fields and histories.
Timings are milliseconds per block. The final column uses unrounded
times.

| Case | Prior | Two corrections | One correction | Repeat prior | Repeat selected | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Altium QFN | 40.7 | 37.4 | 35.8 | 40.5 | 35.7 | 11.8% |
| Wind | 88.4 | 84.4 | 83.0 | 81.6 | 77.8 | 4.7% |
| Vented | 121.1 | 112.3 | 106.9 | 120.3 | 106.7 | 11.3% |
| Populated | 167.8 | 158.9 | 156.8 | 165.0 | 155.9 | 5.5% |

With single-precision matrices the same alternating comparison ranged
from 0.6% faster to 0.5% slower. The new correction only runs on the
double smoother.


### Compute the coarse right-hand side during the fine residual

The pressure V-cycle used to materialise every fine residual in a
separate array. The following kernel keeps 32 coarse cells in a block.
The first warp evaluates the first fine corner of all 32 cells, the
second warp evaluates the second corner, and so on. All lanes reach
one barrier. One warp then sums the eight rounded residuals in the
original `i, j, k` order and starts the next grid's first red sweep
when applicable. The grouped single-precision path saves a launch and
one fine-sized array at each restriction. It also applies to the
energy preconditioner. Double precision retains the separate launches.

The reason to put like corners in a warp comes from the previous
black sweep. It leaves many black residuals very close to zero, so
checking a float proposal there usually entails repeating the row in
double. Red residuals generally pass the check. A diagnostic build
ran it on both colours, using the public pressure systems below.
A passing warp means that every valid lane passed. Counts include
exact signed zeros and every level above the last grid.

| Pressure input | Red rows checked | Red passed | Red warps passed | Black passed |
| --- | ---: | ---: | ---: | ---: |
| Vented step 26 | 2,947,420 | 99.754% | 97.070% | 27.914% |
| Populated step 13 | 2,471,469 | 99.982% | 99.531% | 18.981% |
| Wind step 32 | 2,747,965 | 99.949% | 99.484% | 7.313% |
| Altium QFN step 13 | 135,465 | 99.991% | 99.728% | 1.280% |

#### Extending the float check from the smoother to the residual

Use the same notation and guard as in
[Checking a proposed single-precision update before accepting it](#checking-a-proposed-single-precision-update-before-accepting-it).
The diagonal product starts the sum for `A x`. A float multiply gives
its leading part. An FMA subtracts that leading part from the exact
product to recover the correction. This first product costs at most
`1.01 u² M` in recovery error including possible flushes, where `M`
is the largest leading sum. Then accumulate up to six signed neighbour
products in order, followed by `−1 × b`. Use the same check with
diagonal 1 and reverse the sign of the accepted result.

There are at most eight products. Allowing even the first the full
per-term bound gives `(8 × 4.1 + 36 × 1.01) u² M < 70 u² M` for the
error in `S + C`. The original double calculation starts with an exact
product. The remaining updates including the subtraction cost less
than `u² M`. With `|C| ≤ 8.016 u M`, the two rounding errors in the
candidate check fit within `(1 + 4u) |r| + 16 u² M`. The existing
`256 u² M` guard therefore still covers all three contributions.

Round-to-nearest commutes with reversing a nonzero result's sign.
For an all-zero row, use `b − S` in the original order with the saved
leading sum from just before the last term. Any other proposed zero
uses the original double calculation. The check on 268,435,456
generated eight-term rows accepted 72,241,167 proposals and found no
incorrect rounded values. It included halfway cases, cancellation,
subnormals, signed zero and exceptional operands.

The final comparison exercised the actual paired kernels on 15 shapes,
including singletons, odd edges and a dimension of 262,151. It tested
random fields, arbitrary float encodings, signed zeros, cancellation,
subnormals and non-finite operands with the next sweep enabled,
disabled, stopped or partway through an energy step. All 450 comparisons
matched both coarse arrays byte for byte, representing 65,737,260 fine
row visits. A flat loop over the eight corners had given matching
numerical results but different NaN encodings on some deliberately
invalid inputs. Keeping the nested loops and leaving the innermost
loop to the compiler also preserved the encodings on this card. The
focused suite now includes four direct comparisons against the old
separate kernels. All 110 tests passed.

### Check pressure convergence before entering the CUDA loop

The earlier conditional graph recorded one complete pressure iteration
and then a loop over any further iterations. Instead, record the initial
residual and stopping test, followed by one loop for all the iterations.
An initially solved pressure equation now performs no V-cycle. On each
loop entry the stopping test guarantees an active solve. There is no
reason for every row of every multigrid pass to load the same status
again. The update to the solution and residual still checks for
breakdown. Per-equation graphs that queue ahead retain all the original
checks.

The table shows median microseconds for an entire pressure solve,
including rebuilding the hierarchy, during 23 shuffled replays on
single-precision systems. Initial pressure was zero. The comparison
checked the full correction and residual arrays and the CG step count.
The first change groups the restriction, the second also moves the
initial test and removes repeated status reads in the loop.

| Pressure input | CG steps | Prior µs | Grouped µs | Both µs | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vented step 26 | 35 | 5,396 | 5,128 | 4,868 | 9.8% |
| Wind step 32 | 17 | 4,429 | 4,247 | 4,065 | 8.2% |
| Populated step 13 | 6 | 2,173 | 2,049 | 1,983 | 8.8% |
| Altium QFN step 13 | 3 | 610 | 587 | 560 | 8.3% |

Separating the two graph changes showed that most of the nonzero
pressure saving came from avoiding the per-row status reads. Checking
before the first step is particularly useful for a zero residual. On
the vented matrix with a zero right-hand side the median fell from
193 to 97 µs. I also tried combining the end-of-step update and graph
condition in another kernel. On the four recorded nonzero systems this
saved under 1% more, so the graph reuses the existing condition.

The 112 focused tests include a captured matrix that changes between
an already solved system, single-step convergence, breakdown, the
iteration cap and an already solved system again. This also checks
that a zero residual leaves the pressure correction workspace untouched.
The overhead study counts the actual pressure steps, including zero.

Using the same event recorder as `--device-timings`, I checked 24 steps
on each of the four boards in both precisions. The 1,152 intervals
covered every step. All fields and histories matched the normal
retained solve, and no pressure solve reached the cap. In single
precision these first 24 steps took 386, 267, 144 and 95 CG iterations
respectively. The event recorder runs the velocities in sequence, so
these measurements do not include their overlap. On the generated
28,175-cell case the overhead study also reproduced the host and
per-equation graph counts in single with laminar air and in double
with LVEL.

In eight shuffled blocks per board of 25 retained single-precision
air steps with changing loads and temperatures, both changes together
won 31 of the 32 comparisons against the earlier solver. I compared
each field, the history and the last set of five linear step counts
after each block, and every count during warm-up. All matched.

| Case | Prior ms | Grouped ms | Both ms | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Altium QFN | 34.0 | 33.1 | 32.5 | 4.4% |
| Wind | 78.5 | 77.2 | 76.2 | 2.9% |
| Vented | 90.4 | 86.6 | 83.6 | 7.6% |
| Populated | 146.0 | 143.0 | 141.6 | 3.0% |

### Put the uncertain matrix rows together

A pressure product needs `A p` and the vector of rounded products
`p × (A p)`. Trying a checked float row on every thread had an
unexpected cost. One inconclusive row in a warp can still require the
whole group to wait for a double stencil. Collecting the uncertain
row indices in shared memory and reassigning them to consecutive lanes
gave the following measurements in microseconds. I used the first,
middle and last directions from each pressure solve, timed five sets
of the three products per replay and shuffled the order over eleven
replays. These measurements cover the stencil and product vector,
excluding the subsequent reduction.

| Pressure input | Original double rows | Retry in place | Group retries |
| --- | ---: | ---: | ---: |
| Vented step 26 | 11.29 | 8.45 | 6.44 |
| Wind step 32 | 20.08 | 17.94 | 12.68 |
| Populated step 13 | 40.81 | 17.89 | 14.35 |
| Altium QFN step 13 | 6.58 | 3.96 | 3.62 |

The block keeps one signed 32-bit index per thread, including space
for every row to fail. An atomic counter assigns the slots. A barrier
before reading the list makes all writes visible. The retry order can
vary, but each row writes its own result. Neither the order of terms
in a row nor the order of the reduction changes. Single-precision
pressure, momentum and energy products all benefit. Double precision
and grids too large for the indices use the original kernel.

For a matrix product, omit the final signed right-hand side from the
eight-term bound above. The sign of an all-zero product follows the
original multiply and additions. In a separate test of 268,435,456
generated seven-term rows, 114,167,921 proposals passed and all agreed
with direct evaluation. Comparisons of the real kernels covered
39,456,162 matrix values and 26,304,108 associated products. Every bit
matched across 17 shapes with random, halfway, tiny, cancelling and
non-finite inputs. The repeated test with 569 V-cycles and 78 changing
matrices per precision also passed, as did 288 non-symmetric systems
and all 115 focused tests.

I also tried representing each finite float product as a signed
48-bit significand with a separate exponent, shifting products to a
common scale, and adding them in an integer register. Near rounding
boundaries a direct double calculation remained available. At best
this reduced the wind product from 12.75 to 12.06 µs on a repeat, but
on populated the fastest integer trial took 17.18 µs against 14.48.
In the final grid the quickest integer versions cost 48.54 µs on
vented and 169.62 µs on wind against 41.06 and 84.12 µs. The float
check and the original final-grid arithmetic were preferable.

The selected kernel's first paired measurements used 23 shuffled
replays per recorded pressure system and eight alternating pairs
of 25 retained air iterations. As in the earlier test, the air
comparison varied heat and temperatures between blocks, checked
the fields and history after each block, checked each equation in
the warm-up and checked the final set of counts after each block.
All matched and the changed kernel won 31 of the 32 air comparisons.

| Case | Prior pressure µs | Grouped retries µs | Prior air ms | Grouped retries ms | Air reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Altium QFN | 568 | 550 | 32.4 | 31.5 | 2.7% |
| Wind | 4,048 | 3,898 | 76.3 | 69.6 | 8.8% |
| Vented | 4,830 | 4,710 | 83.9 | 81.3 | 3.2% |
| Populated | 1,982 | 1,766 | 141.3 | 130.8 | 7.4% |

On the earlier active pressure graph I also revisited prolongation.
Combining it with the first return sweep saved 0.8% on the vented
pressure solve, 0.3% on wind and 0.4% on populated. Writing the dot
product during the last colour sweep saved less than 0.2% on vented
and increased the other two times. Specialising separate kernels for
the active status did not improve on the null state pointer. I left
these three changes out.

In a separate repeat on all ten public cases, eight paired blocks
of 25 single-precision air steps per case took 5,303 ms in total
before grouping retries and 4,974 ms afterwards. The new kernel won
70 of 80 pairs. The pooled saving was 6.2%, with a 5.0% median saving
per pair. Totals fell on nine boards. The exception was KiCad QFN,
where the total rose by 1.0%. Every compared field, history and
equation count agreed. These are repeated air steps with changed
inputs, excluding board assembly and the other coupled stages.

### Testing a custom dot product with CuPy 14.2.0

The dot products round each multiplication to single precision before
summing in double. Changing the order of the additions can move the
stopping test. I compared a custom pair of reduction kernels with
the default CuPy sum on this card. I also tried combining the last
addition with the coefficient update, combining both omega products,
processing four adjacent floats in a vector and combining the residual
update with the start of its norm calculation. The quickest simple
trial used two launches. It reduced the partial results with one warp
when they fitted.

For values between 2,048 and 4,194,304 elements I used the addition order
observed with CuPy 14.2.0 and the default CUDA backend here. The trial
kept the library sum outside that range. In 528 comparisons over 44
lengths, with 204,012,180 products in each path, there was no difference
in numerical values. In 13 tests containing non-finite values the NaNs
had different bit patterns. Without the lower length limit I also found
finite differences for small inputs, including a cancellation at length
seven.

| Public input | Library sum µs | Combined sum µs | Original air ms | Trial air ms |
| --- | ---: | ---: | ---: | ---: |
| Vented step 26 | 4,711 | 4,514 | 80.4 | 78.1 |
| Wind step 32 | 3,903 | 3,849 | 69.4 | 67.7 |
| Populated step 13 | 1,772 | 1,746 | 129.5 | 131.5 |
| Altium QFN step 13 | 542 | 521 | 31.4 | 30.4 |

The first two columns are medians of 23 replays of a **complete
pressure solve**, including its hierarchy rebuild. The air columns
are medians of eight paired blocks of 25 retained air iterations with
changing loads. All fields and histories matched. Total air time in the
32 comparisons fell 1.7%. The required summation order depends on the
library, backend and dimensions. I kept the library reduction.

I also tried skipping the second BiCGStab half when its midpoint
already met tolerance, including the extra norm and the momentum
branches. I evaluated the first step alone and all iterations inside
the graph. On the same four boards none of nine combinations gave a
consistent improvement, so the existing branch selection remains.

### Using the same rounding check on the final grid

The final grid is small enough to keep every stencil in registers.
It makes up to 239 colour visits in one block. Trying the float check
directly was often slower here. On the wind pressure system, the
original last grid took 83 µs, while a separate branch for each
neighbour in the float check took 101 µs. Saving the reciprocal of
the diagonal for all the visits brought that trial to 85 µs.

The other change was to choose the six neighbours once, outside
the loop. Each missing neighbour points to one extra shared value
holding positive zero. Give that face a weight of −1, so the product
is negative zero. Adding negative zero preserves the running sum
even when it is positive or negative zero. The bound for
[the ordinary smoother](#checking-a-proposed-single-precision-update-before-accepting-it)
still includes at most six products. On a two-plane grid there are
only five. A zero, a candidate too close to a rounding boundary,
or an unusual exponent goes through the original double sum and
division. This path still skips absent terms. The double solver
keeps its original arithmetic and shared array size.

In an early trial, loading every coefficient as a float and promoting
it only on a retry gave different NaN bit patterns on deliberately
overflowing systems. I kept the original double coefficient for the
retry and a padded float weight for normal visits. The narrow grid
already records which rows can change after each sweep. That test
continues to compare the final rounded bits, including the sign
of zero. Neither the sweep cap nor the convergence test changed.

I measured each final grid separately on the first coarse right-hand
side. The next pair of columns covers the full pressure graph on
the same matrix including the hierarchy rebuild. Each entry is the
median of 11 shuffled groups of nine terminal solves or of 23 shuffled
graph replays. All times in this table are microseconds.

| Pressure input | Original last grid | Padded check | Original pressure | New pressure | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vented step 26 | 38.0 | 28.0 | 4,709 | 4,361 | 7.4% |
| Wind step 32 | 84.3 | 40.3 | 3,907 | 3,133 | 19.8% |
| Populated step 13 | 65.0 | 30.0 | 1,771 | 1,570 | 11.4% |
| Altium QFN step 13 | 80.2 | 37.8 | 545 | 426 | 21.9% |

The selected kernels reproduced every bit on 25,514,496 single
and 4,252,416 double output cells over 17 shapes. Tests included
nonzero starts, half-way cases, subnormals, signed zeros, overflow
and missing neighbours marked with NaNs. In each precision I also
checked 1,466 shapes with two planes, 569 V-cycles and 78 replayed
solves with changed matrices. A further 288 BiCGStab systems matched.
The focused suite passed all 120 tests.

The first retained-air check used eight pairs of 25 single-precision
iterations on each of the four boards. The new graph won 28 of 32
pairs, saving 4.3% of total air time. The median per-pair saving was
6.0%. Timing varied between blocks. The populated board won six
pairs but its median time rose from 143.9 to 147.9 ms. Over all
eight blocks its total fell 1.5%. Fields, histories and checked
equation counts were identical.

A separate run used six pairs of 20 retained air steps on each of
all ten public boards. The new kernels won 59 of 60 pairs, taking
2,527 ms in total against 2,728 ms with the previous kernels.
The pooled saving was 7.4%, and the median saving per pair was
10.9%. The total across all six pairs fell on every board.

| Board | Reduction in total retained air time |
| --- | ---: |
| Vented | 2.6% |
| Wind | 4.9% |
| Populated | 3.8% |
| Altium QFN | 10.5% |
| SEMI | 15.8% |
| Sandbox | 15.1% |
| JEDEC | 11.3% |
| KiCad QFN | 11.8% |
| Internal KiCad | 13.2% |
| Internal Altium | 3.9% |

A separate check on the first four boards compared every equation's
iteration count after every step. The graph and the original
host-checked loop agreed in both precisions, as did the two versions
of the single-precision graph with LVEL and Draft pressure.

### What remains in a pressure iteration

Recording events around every kernel changed the cost too much.
On the vented pressure case, placing those events in an unrolled
graph raised the observed time from about 133 to 439 µs per CG step
in the earlier version. For the current graph I repeated just one
operation at a time, inside the normal pressure loop. Repeating a
single colour leaves its input neighbours unchanged. Repeating the
matrix product and restriction overwrites the same outputs. For the
final grid I reset the correction to zero each time. I sent extra
prolongations to scratch space. Every pressure solution, residual and
solver state still matched the original to the bit.

The table gives microseconds per CG step from 12 extra copies of each
operation and eight shuffled timings. The first row is the unmodified
full pressure graph divided by the number of iterations, including its
fixed costs. Other rows estimate the cost of each operation from the
extra copies. They are a guide to where further work might help.
Repeated reads benefit from the cache, and the estimates exclude some
updates and control operations.

| Operation | Vented | Wind | Populated | Altium QFN |
| --- | ---: | ---: | ---: | ---: |
| Whole graph per CG step | 125.0 | 183.9 | 262.1 | 136.5 |
| First colour and initialisation | 2.4 | 3.4 | 5.5 | 2.0 |
| Other fine smoothing | 20.7 | 32.6 | 57.6 | 16.4 |
| Intermediate smoothing | 24.4 | 31.9 | 34.9 | 21.0 |
| Fine residual and restriction | 9.3 | 13.8 | 27.5 | 5.2 |
| Other residuals and restrictions | 6.7 | 9.8 | 10.2 | 6.0 |
| Last grid including reset | 23.5 | 34.1 | 25.4 | 34.1 |
| Prolongation | 2.7 | 3.9 | 5.2 | 2.8 |
| Matrix times direction and element products | 6.3 | 13.2 | 13.9 | 3.5 |
| Three reductions including the remaining product | 14.8 | 19.5 | 29.6 | 15.2 |
### Releasing memory after recording CUDA graphs

The normal CuPy allocator reuses its free blocks. Those blocks are
available to the next solve. A separate pool used to record a CUDA
graph has a different lifetime. On this Windows installation, dropping
a private pool without explicitly returning its blocks could leave
memory unavailable even after closing its worker thread. A simple
64 MiB allocation on alternating workers lost a further 64 MiB each
time. Forcing Python garbage collection and emptying the *default*
pool recovered none of it. Emptying the private pool before releasing
it recovered the full amount.

I checked the actual air sessions with two workers taking turns. Each
session ran two short two-step exchanges on the Altium QFN grid.
After each session I synchronised the device, read the driver's free
memory and added back the default pool's reserved bytes. There were
no live air graphs at that point. The default pool kept 33,127,936
reusable bytes, with zero in use. Seven graph owners had held a much
smaller 25,088 bytes in private blocks during each run. Driver readings
changed in chunks of 2 MiB, so I ran 220 sessions and separately added
2 MiB of unused scratch to each of nine private pools. The latter is
a diagnostic stress test, not the solver's normal memory footprint.

| Test | Additional memory lost after the third run | After explicit release |
| --- | ---: | ---: |
| 220 QFN sessions | 4 MiB | 0 |
| 20 QFN sessions with amplified scratch | 306 MiB | 0 |
| 80 alternating single and double warm-ups | 102 MiB | 0 |

The graph owner now arranges for the private pool to return its blocks
on the original device when the owner goes away. This includes a failed
capture partway through recording concurrent momentum equations. The
separate backing references still protect the recorded pointers when
the allocator trims unused blocks during capture. Nothing trims the
application's default pool. The tiny warm-up grid allocates its fields
directly. A desktop session normally prepares each requested precision
only once. Repeating that preparation was a diagnostic, and 24 injected
failures also left no additional memory behind.

The focused card and warm-up tests passed, 125 in all. Forced
per-equation replay and a rejected parallel capture followed by
cancellation and release on a different worker also showed no growth
over 16 sessions each with the amplified scratch.

A second series gave the same result on 36 vented sessions, 24
double-precision populated sessions with LVEL, 30 cancelled populated
sessions released on another worker and 24 standalone wind solves with
per-equation graphs. In each case the sum of free and reusable memory
stayed constant after the third run.

### Pressure accuracy in a faster Draft experiment

The current thin-grid Draft pressure method changes the preconditioner.
I separately tried accumulating its stencil and restriction in float
on every single-precision Draft grid, including the ordinary hierarchy
on non-thin grids. The matrix product in the fine Krylov equation,
its stopping test and the double-precision dot reductions stayed the
same. **This trial loses accuracy.** It is separate from the exact
kernel timings above.

On six vented systems, wind, populated and Altium QFN, nine shuffled
replays per pressure system gave 1.17× the speed with float division
and 1.21× with a reused float reciprocal. All nine systems together
still took 77 CG steps. The largest difference in the correction,
divided by the largest absolute reference correction on that grid,
was 6.63 × 10⁻⁷ and 8.62 × 10⁻⁷ respectively.

These isolated differences were a poor guide to the air result. I
replayed 120 SIMPLE steps with the same fixed wall temperatures, no
board updates and a separate reference repeat. Before each energy
assembly a diagnostic calculated the pressure residual again from
the actual correction and right-hand side. The two unmodified repeats
agreed exactly. Even with all pressure stopping tests satisfied, the
small numerical differences could grow rapidly as the air developed.
For instance, with float division the largest air temperature difference
after 120 steps was 18.52 K on wind and 4.82 K on populated. Neither
grid had converged by then. This is a transient comparison, not a
difference in settled board temperatures.

Limiting the trial to the existing thin-grid pressure branch left the
wind case unchanged. On the fixed vented case the original, the float
division version and the reciprocal version all stopped after 133 air
steps with identical pressure counts. The largest fluid temperature
difference was 0.0000191 K, and the largest speed-component difference
was 8.61 × 10⁻⁸ m/s. The two variants reduced measured air time by
3.3% and 4.9% in this short run. Double precision and Standard controls
were unchanged.

### Independent face products in the final single-precision grid

The rounding check permits a different order for proposing the result.
The comparison is still against evaluating the original row in double
in the original order and then rounding to single. In particular, a more
accurate real-arithmetic sum is not always the right reference. For
example, adding 1 to 2⁶⁰ and then subtracting 2⁶⁰ gives zero in double.
Adding the last two terms first gives one.

On the ordinary final grid, form one leading sum of the right-hand
side and west term. Compute the five other products independently,
each as a rounded float and the low bits recovered by an FMA. Combine
the east term with the leading sum, south with north and bottom with
top. On the two-plane grid use the facing term with the right-hand
side and the two other opposing face pairs. Each merge uses FastTwoSum
for the leading addition, keeps its error in the correction and retains
the largest leading magnitude from both parts. The double retry has
the same order as before. Explicitly forming the five products before
merging them was important to the timings.

#### Bound for the merged proposal

Use the notation and normal range from
[the original proposal check](#checking-a-proposed-single-precision-update-before-accepting-it).
There are at most six initial operations and five merges. Each leading
operation loses at most 1.001 u M. The errors of the initial products
or FMA are recovered to within 4.1 u² M each, using the earlier bound.
At a merge, FastTwoSum recovers the error of the leading addition.
Summing the two corrections and this error costs two rounded additions.
The sum of eleven local errors is at most 11.011 u M. Even allowing
all ten correction additions, each exact sum has magnitude below
11.1 u M and their total rounding error is below 112 u² M.
Consequently the discrepancy of the accumulated pair from the exact
row is below 137 u² M, including possible underflows in the corrections.

The first west product need not have been stored alone. It is at most
2.001 M in magnitude, from the right-hand side and the leading FMA.
All other products are at most 1.001 M. Every original-order exact
partial sum is therefore below 8.01 M in magnitude. Six double updates
and the final division add less than 2 u² M in numerator units. With
the final correction below 12 u M, the error in the candidate check
fits within (1 + 4u) |r| + 16 u² M by the earlier residual argument.
The combined allowance is below 155 u² M, inside the existing 256 u² M
guard. Zeros, overflow, non-finite and otherwise uncertain proposals
still use the original double row.

The ordinary single-precision smoother now tests its diagonal in the
matrix precision, converting to double only if required. In the matrix
product's float proposal, a missing neighbour adds negative zero.
That preserves even a negative zero in the running sum and lets the
compiler issue the same instructions for all lanes. Splitting the
ordinary matrix rows into partial sums as well brought little extra.
The simpler original order was retained for those rows.

The generated check used 268,435,456 rows for each of the two layouts,
including deliberately difficult midpoints, cancellation and invalid
operands. The general layout accepted 19,595,481 candidates and the
two-plane layout accepted 31,100,950. Every accepted result matched
the original evaluation. The separate, actual kernel tests compared
26,304,108 smoothed values, 39,456,162 matrix results, 26,304,108
associated product values and 65,737,260 fine cells feeding restriction.
There were no differing bits. The last grid agreed over 8,504,832
single-precision and 4,252,416 double-precision outputs. The tests with
569 V-cycles and 78 changing matrices per precision passed, as did all
128 focused tests. Three of these test ties and severe cancellation
directly against the original order.

The pressure columns show median microseconds over 39 shuffled graph
replays. Air columns show median milliseconds over ten alternating
25-step blocks after one warm-up, changing heat and temperatures
between blocks. All fields and convergence histories agreed. A separate
trace also checked every equation's stopping count in both precisions
and with single-precision LVEL and Draft enabled.

| Case | Previous pressure µs | Paired products µs | Previous air ms | Paired products ms |
| --- | ---: | ---: | ---: | ---: |
| Vented | 4,357 | 4,121 | 77.1 | 73.7 |
| Wind | 3,137 | 3,077 | 65.1 | 64.1 |
| Populated | 1,580 | 1,551 | 126.0 | 124.5 |
| Altium QFN | 425 | 420 | 27.6 | 27.5 |

Across the four boards the 40 timed air blocks took 2,993 ms before
and 2,941 ms after, a 1.75% saving with 35 faster pairs. In the wider
test of all ten boards with six 20-step pairs apiece, the total went
from 2,471 to 2,446 ms, a 0.98% saving. The vented module saved 3.56%
in that test. Three boards were slightly slower, by up to 0.59%.

Computing the pressure coefficients in each thread block saved two
kernel launches, but repeating the division in each warp cost more
than the launches. A shared coefficient per block gave about 1%
on pressure and 0.5% overall in a shorter four-board air comparison.
The original separate coefficient launches remain.

