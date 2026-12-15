# FYTA solve experiments

For the current recommendations and whole-solve comparisons, see
[Solve performance](solve-performance.md). This log also keeps the earlier
trials, including slower experiments and settings which failed a check.

The engineering notes cover the [GPU kernels](perf-gpu.md),
[repeated board solves](perf-fem.md) and [board setup](perf-build.md).
The trials below isolate individual changes. Their speedups overlap and
cannot be multiplied together.

## 15 December 2026 · starting point

The reference is `8265ec8` on the Core Ultra 7 265K and GeForce RTX 5080.
The [original profile](solve-profile.md) identifies where to look. Its
samples include profiler overhead, so these timings use separate processes
with sampling off. Each process loads the saved design, then times
`run_analysis`, including model construction and result collection. Runs
share the machine one at a time. An explicit check rejects a GPU run that
fell back to the processor.

All 30 unprofiled reference runs reproduce the original part and layer
temperatures and **every saved board node** exactly. Elapsed times varied.
For example, the CPU vented case took 295.07 s here and 241.99 s in the
original profile. The profiled times are excluded from the speed comparisons.
The GPU run on the vented module took 136.17 s and needed 80 exchanges.
The two SEMI runs took 47.84 s and 45.67 s. These are priorities alongside
the smaller QFN boards, which took about 17.5 s each.

| Design | Correlations (s) | Solved CPU (s) | Solved GPU (s) | GPU exchanges |
|---|---:|---:|---:|---:|
| QFN Altium | 2.33 | 37.22 | 17.35 | 23 |
| QFN KiCad | 2.79 | 35.57 | 17.57 | 23 |
| Sandbox | 1.79 | 71.12 | 23.21 | 36 |
| JEDEC | 1.26 | 26.72 | 11.74 | 21 |
| Populated 15-PQFP | 6.41 | 142.34 | 32.63 | 27 |
| SEMI | 6.02 | 68.82 | 47.84 | 26 |
| SEMI wind tunnel | 5.54 | 64.09 | 45.67 | 23 |
| Vented module | 3.18 | 295.07 | 136.17 | 80 |
| Internal Altium | 2.33 | 41.53 | 10.93 | 20 |
| Internal KiCad | 0.81 | 10.30 | 7.15 | 17 |

## Accuracy checks

Compare each design with its own air model and device. Check every reported
junction, case and board temperature, the hottest point on each layer and
the saved nodal temperatures. The target for a Standard optimisation is
at most 0.01 K of change. Check the exchange count and stopping reason too.
For any changed iteration method, separately track the solver tolerance
of 0.05 K or 0.1% of each rise, whichever is greater.

Standard remains the default for existing projects. Draft is an opt-in
approximation. Fine is a tighter check. A change relative to Standard
measures numerical sensitivity. It cannot establish accuracy against a
physical board.

## First experiments

* **Processor multigrid.** With identical initial values, the 120 sweeps
  at 72, 245 and 512 cells took 28, 69 and 131 microseconds respectively in
  a single compiled loop. The parallel calls took 2,476, 2,494 and 3,151
  microseconds. Both single and double precision matched exactly. At 7,182
  cells the serial loop still won for four sweeps. At 15,552 cells double
  precision favoured parallel sweeps. The cutoff is 8,192 cells.
* **Fixed geometry.** The two board faces and the next board of a stack now
  share the triangulation. It is constructed while the first board solve
  runs. Each radiation ray is traced once. Later exchanges read the current
  temperature at its destination in the original order. On SEMI the first
  GPU trial took 46.69 s against 47.84 s, with 26 exchanges and identical
  temperatures at all 497,908 layer nodes. The difference is small enough
  to need repeat timings.
* **Draft trial.** Holding the air grid fixed, 15 air iterations per
  exchange, full relaxation, one intermediate nonlinear board pass and
  shorter settling windows took the Altium QFN example from 23 exchanges
  (575 iterations) to 12 (180). It took 8.46 s against 17.35 s on the
  graphics card. The largest part or layer change was 0.0291 K, the
  largest fraction of a rise 0.0244%, and the largest nodal change 0.0352 K.
  This trial is a preview, with a full board solve before accepting a stop.
* **Whole-run checks.** On the populated board, sharing the fixed geometry
  took the GPU time from 32.63 to 29.90 s. On the Altium QFN, combining
  that change with the processor air changes took the CPU run from 37.22
  to 30.98 s. Both reproduced every saved node. The early Draft trial
  on the wind tunnel took 22.79 s against 45.67 s. Its largest reported
  temperature change was 0.449 K, or up to 2.49% of rise, and one board
  node moved by 1.31 K. This is why Draft needs its own accuracy label.
* **CUDA graphs.** On fixed first-exchange temperatures, the first 25
  iterations took 3.86 ms each on QFN and 9.22 ms each on the vented
  module, down from 11.85 and 34.88 ms. The velocity, pressure, temperature
  and residual histories matched bit for bit. These times exclude the
  board re-solves. The next experiment keeps the air fields on the GPU
  across exchanges and refreshes the heat sources and wall temperatures.
* **Turbulent flow.** The profile projects use laminar air. I also forced
  LVEL for four consecutive 25-iteration GPU exchanges with the same
  first-exchange wall temperatures. Reusing wall distances and combining
  four Newton steps in one CUDA kernel took QFN from 1.78 to 1.17 s and the
  wind tunnel from 3.23 to 2.13 s. Temperature, pressure, velocity and
  residual history matched exactly. The largest eddy-viscosity difference
  was 2.17 × 10⁻¹⁹ Pa s. A separate wall-law test on 400,000 values took
  about 1.2 ms instead of 4.1 ms.

## Experiments with several exchanges

One live solve now owns the CUDA arrays and graphs. Replacing boundary
arrays would leave a graph pointing to an obsolete address. Instead the
solver copies new heat sources and wall temperatures into the existing
device buffers, recomputes the residual scales, and reapplies prescribed
temperatures. It rebuilds the plan for a restart or a relaxation change.
A changing fan inlet still gets a fresh plan at each exchange.

The timings below compare the same GPU code with and without reuse. Each
entry is the median of five consecutive 25-iteration exchanges with changing
wall temperatures and sources, in milliseconds. A first exchange, a change
of momentum relaxation and a restart from rest were checked separately.
All velocity components, pressure, temperature, effective conductivity,
turbulent viscosity and residual histories matched exactly where applicable.

| Exchange | New plans (ms) | Reused plans (ms) |
|---|---:|---:|
| Internal KiCad | 46.91 | 41.80 |
| QFN Altium | 100.39 | 92.21 |
| SEMI wind tunnel | 204.77 | 187.42 |
| Populated 15-PQFP | 391.81 | 360.00 |
| Vented module | 232.55 | 218.31 |
| QFN Altium, double precision with LVEL | 94.46 | 86.02 |
| Vented module, double precision | 225.55 | 210.46 |

I also tested one speculative step for all three momentum equations
followed by a shared convergence check. The internal KiCad case sped up by
9% and QFN by 3.6%. On the larger boards the change was between a 1.1%
slowdown and a 1.3% speedup. The wind tunnel often needed two or more
steps per velocity, forcing repeats. This extra path is excluded.

### Interactions between optimisations

* The first combined QFN GPU trial took 9.31 s against 17.35 s. Worst
  part or layer change was 0.0000023 K, worst node 0.0000067 K.
* The populated board's processor run took 70.19 s against 142.34 s
  after the first multigrid, array and geometry changes. Every node matched.
* The vented GPU trial with the first Draft schedule took 65.54 s
  against 136.17 s. Worst part or layer change was 0.462 K, or up to
  0.668% of rise. A later experiment extrapolating the temperature passed
  to the air reached 18.31 s, with a larger difference of 0.820 K or
  up to 1.19% of rise. The two trials use different board optimisations.
* **Rejected for forced flow.** A numerical refactor of the board matrix
  at the first exchange cut the wind tunnel from 45.67 to 35.05 s. The
  small initial change grew in the wake, and the stopping point moved
  from 23 to 26 exchanges. The hottest point on the bottom layer moved
  by 0.13251 K. The Standard and Fine paths keep the original factor
  policy for forced flow, including an explicitly marked inlet.
* **Rejected for open multi-source boards.** Changing just the board
  preconditioner and its next starting guess moved a case temperature
  by 0.08460 K on the 15-PQFP example. Both runs took 27 exchanges.
  Matching the exchange count alone would have missed the difference.
* **Combined Standard trial.** On the vented module, the new GPU and
  board solvers together took 30.87 s, down from 136.17 s (4.41×).
  Both converged in 80 exchanges. The air took 1,989 iterations instead
  of 1,992. Worst reported change was 0.0000677 K and worst node
  0.0000682 K. On the wind tunnel the conservative path took 27.12 s
  against 45.67 s on the card and 33.12 s against 64.09 s on the CPU.
  Every board node matched on its respective device.
* **Correlations.** Filtering geometry before expensive operations,
  processing independent layers in parallel and handling small discs
  locally reduced preparation across all ten runs from 15.59 to
  10.67 s. Total time fell from 32.47 to 27.94 s in this isolated trial.
  Every recorded temperature and board coordinate matched.

### What leads after these changes

An early Altium QFN profile measured 7.60 s in the analysis. Board solves
took 4.70 s including 1.75 s in PARDISO back-substitution. Air iterations
took 1.93 s including 0.99 s in pressure and 0.60 s in energy. Model
construction took 0.70 s. GPU samples show where the host waited for
the device. They cannot resolve the duration of individual CUDA kernels.

The remaining board work matters especially on a rerun. In a four-exchange
test with the ambient raised by 3 K, reusing interpolation maps and
starting the board directly from its prior air took QFN from 3.03 to
2.33 s and SEMI from 7.31 to 5.45 s, with exact agreement at all nodes.
Those runs stopped at the test limit of 100 iterations and measure
startup and four exchanges only.

Two more profiles show why the next change depends on the geometry.
On the forced SEMI board, 21.0 s of 28.1 sampled seconds went to board
solves and 3.8 s to air iterations. On the vented module, 12.2 of 32.5 s
went to board solves, 12.4 s to pressure and 5.0 s to the other air work.
Those phase totals include imports and project loading in the denominator.

## Second round of experiments

* **Processor.** The Altium QFN fell from 37.22 to 10.38 s, with a
  maximum nodal change of 0.000087 K. The vented module fell from
  295.07 to 86.10 s with a maximum nodal change of 0.000039 K.
* **Two QFN momentum solves apparently taking 100 steps.** Each broke
  down at step one in the outer CPU grid. Velocities were around
  7 × 10⁻¹⁷ m/s. Multiplying two float32 values can underflow before
  accumulation in double precision. In this case the denominator became
  zero. Reporting the attempted iteration count on breakdown fixes the
  misleading profile. The numerical path is unchanged.
* **Thin pressure grids.** In 100 vented air iterations at a fixed
  boundary, skipping isolated unit rows on the coarse levels and changing
  the amount of smoothing reduced pressure CG iterations from 16.99 to
  6.02 on average, and the maximum from 37 to 8. CPU pressure time fell
  from 1.606 to 0.321 s. The largest relative residual was 0.09975 with
  the new preconditioner, within the unchanged limit of 0.1. The final
  air temperature field moved by up to 0.000317 K in that test.
* **Draft with reduced accuracy.** With the first combined schedule,
  the vented module on GPU took 16.83 s against 30.87 s at Standard.
  It settled after 51 exchanges. The largest change was 0.462 K or
  0.667% of rise. A second trial on the same grid predicted temperatures
  where a repeating stack has a neighbouring board. It finished with three
  ordinary exchanges and a full board solve. It took 7.32 s and 17
  exchanges. The largest part or layer change was 0.270 K and the largest
  share was 0.388%. The largest node change was 0.277 K. These figures
  describe that example only.
* **Reopening a saved result.** When both the mesh inputs and solver code
  still match, a rerun can reuse the saved mesh and a bounded set of
  geometric weights. Raising the ambient by 5 K after reopening the
  populated board took 1.79 s with restored geometry, compared with
  5.71 s starting cold. Loading the saved result took about 0.08 s on
  opening. Every nodal temperature matched after the change.

### Checks on the air grid

The original Internal Altium graphics-card run has a 0.624 mm board
in a grid with a nominal 2 mm cell near the board. The grid joins surfaces
within half a cell. **All 242,475 cells were fluid.** Neither a prescribed
wall temperature nor heat from the board reached the flow. Every other GPU
case had at least one solid cell. The original run remains useful for
checking time and reproducibility. Do not treat its unchanged air as
validation of heat transfer. The processor and card can use different grids.

The run now records how many cells represent the board. Zero produces a
warning in the results, report and command line. Standard and Draft keep
the selected grid. In a geometry check, even a 1.6 mm target missed the
board. Fine now puts extra grid lines through the thickness where the two
faces would merge. A test with the same board dimensions resolved the
two halves on both single and nested grids, with identical x and y cell
positions before and after adding these lines.

### New GPU trials

* **Vented pressure.** A full coupled comparison on the 89 × 165 × 10
  grid took 29.55 s with the ordinary pressure solver and 20.11 s with
  the thin-grid preconditioner. Both converged after 80 exchanges.
  The maximum differences were 0.000137 K at a reported temperature,
  0.000145 K at any board node, 0.000298 K in the air, and 0.00000541 m/s
  in any velocity component. This pair used the same board solver.
* **Vented Draft.** The combined preview reached 6.12 s, 22.3 times
  faster than the original 136.17 s on the same device. This is a
  lower-accuracy trial. The largest part or layer change was 0.0862 K,
  the largest share of a rise 0.125%, and the worst node 0.0886 K.
  The spread between the earlier Draft trials above and this one shows
  why each change needs a check on the full coupled problem.
* **Turbulence.** On ten forced LVEL runs, a different way to apply
  the viscosity cap took 61 instead of 454 microseconds per update. The
  median change in time per air iteration was a 4.5% saving. All fields,
  convergence histories and 150 individual caps matched bit for bit.

### Solving the board matrix on the card

This prototype uses a smoothed aggregation multigrid preconditioner for
double-precision conjugate gradients. CUDA C++ kernels handle long sparse
rows separately. A graph performs the multigrid cycle and the scalar
reductions, with a stop test on the device. Each row below is the first
board system after an exchange. The target relative residual was
10⁻⁸. Independent residual checks passed for each solution.

| System | Unknowns | Build hierarchy (s) | Upload and capture (ms) | CG steps | One solve (ms) | Max difference from direct (K) |
|---|---:|---:|---:|---:|---:|---:|
| Internal KiCad | 165,050 | 0.195 | 7.25 | 21 | 4.45 | 1.46 × 10⁻⁸ |
| Populated 15-PQFP | 390,470 | 0.622 | 17.40 | 14 | 13.42 | 4.52 × 10⁻⁶ |
| QFN Altium | 456,208 | 0.624 | 15.88 | 16 | 12.75 | 6.88 × 10⁻⁷ |
| Vented | 573,000 | 0.867 | 22.41 | 16 | 16.96 | 5.79 × 10⁻⁸ |
| SEMI wind tunnel | 1,244,772 | 2.019 | 40.93 | 23 | 46.58 | 8.49 × 10⁻⁶ |

One solve here is a repeat with an unchanged matrix. The cost of building
the hierarchy and the cost of transferring changing coefficients matter
in an actual run. Full exchange replays test whether enough of the setup
can be shared. These numbers are separate from the shipped solve times.

## Replaying the coupled problem

Replaying the same saved air boundaries lets us compare board solvers
without the extra variability of an evolving wake. The following times
exclude the initial correlation solve and the CFD. The maximum heat
imbalance across these checks was 6.58 × 10⁻¹² W.

| Repeated board work | Original (s) | Revised (s) | Speedup |
|---|---:|---:|---:|
| QFN Altium | 7.604 | 2.500 | 3.04× |
| SEMI still air | 28.969 | 6.156 | 4.71× |
| Vented | 56.636 | 8.269 | 6.85× |
| SEMI wind tunnel | 26.538 | 16.445 | 1.61× |

The revised CPU path uses the same symbolic factorisation when the
pattern is unchanged. It renews the numerical factor when the number of
expensive substitutions justifies the cost, on the less sensitive boards.
All 23 wind-tunnel exchanges retained the original nodal temperatures.
In separate live checks using the original air solver, the largest
board-node changes were 0.0000042 K on QFN Altium, 0.0000048 K on SEMI
and 0.0000197 K on the vented board.

Without MKL on JEDEC, keeping a SuperLU factor through three exchanges
saved two rebuilds. The three took 38.83 s against 111.31 s. The largest
change was 0.000000289 K. On this board one factor held 291 million entries,
so reuse depends on available memory.

The GPU sparse prototype then took 2.408 s through all 23 QFN exchanges.
Building the hierarchy took 0.683 s, refreshing the matrix 0.248 s,
the 50 linear solves 0.292 s and residual checks 0.179 s. All residual
checks passed. The worst nodal change was 0.00001294 K, the last one
0.00000442 K. The difference in total time from the improved CPU path
is too small to decide on a single replay.

**A live ambient edit.** Raising the ambient by 3 K in the open QFN
project took 15.11 s before and 4.14 s in the first combined GPU trial.
Both settled after 20 exchanges. Maximum nodal difference was 0.000008 K.
The interpolation weights occupied 55,488 bytes in memory. In a separate
trial, the new code loaded the saved result in 0.114 s and reran the edit
in 5.34 s.

**A reduced-accuracy wind tunnel.** The revised Draft preview took
9.18 s against the original 45.67 s. The maximum reported change was
0.468 K or up to 2.32% of the temperature rise. The worst node moved
0.866 K.

## Moving the board to the graphics card

A second prototype constructs the coarse matrices in parallel on the
processor. It sends the initial sparse matrix to the card, then replaces
only the values that can change. On QFN that means 457,200 of 3,964,010
entries. A CUDA graph runs double precision conjugate gradients with one
symmetric multigrid cycle per step. The host recomputes the actual
residual against the current matrix for every accepted answer.

| QFN Altium replay | Initial board (s) | 23 exchanges (s) | Total board (s) |
|---|---:|---:|---:|
| Improved processor solver in this replay | 1.431 | 2.917 | 4.349 |
| GPU, sparse updates, parallel setup | 0.701 | 1.239 | 1.940 |

The largest change at a board node in any exchange was 0.00001483 K.
All 55 linear solves passed without restarting. The maximum power
imbalance was 4.84 × 10⁻¹² W. A separate live run including model setup
and all the air iterations took **4.88 s** against **17.35 s** originally.
It settled with a maximum reading change of 0.00000203 K and maximum
nodal change of 0.00000351 K. These are single trials with warm caches.

Nine hierarchy variants were tested on five sparse matrices. Keeping the
coarse rows in assembly order and changing the grouping and interpolation
cutoffs took setup from 0.198 to 0.138 s on QFN, 0.602 to 0.388 s on SEMI
wind and 0.329 to 0.229 s on the vented module. Three variants made
unacceptably dense matrices on the populated design. The solver checks
the size of each coarse product before allocating it.

## Why the faster pressure method is limited to Draft

On the vented module, changing the multigrid coarsening on the thin
axis met the original pressure residual target in fewer steps. These GPU
trials hold the board solver and the stopping criteria fixed. Power is
relative to the project's original heat loads.

| Load and ambient | Speedup | Max reading change (K) | Max node change (K) | Max air change (K) | Exchanges |
|---|---:|---:|---:|---:|---:|
| 100% | 1.47× | 0.000137 | 0.000145 | 0.000298 | 80 → 80 |
| 135% | 1.49× | 0.000043 | 0.000048 | 0.000961 | 79 → 79 |
| 35% | 1.54× | 0.061172 | 0.062700 | 0.065014 | 108 → 111 |
| 100%, 52 °C | 1.21× | 0.474955 | 0.487919 | 0.506607 | 100 → 113 |

At 35% load R39's case changed by more than the tolerance for a changed
iteration method. At 52 °C ambient the largest change reached 0.62% of
the rise. That rules out this change for Standard and Fine even though
it worked at the original power and ambient.

## A grid that misses the board

On Internal Altium the 0.624 mm board disappeared when nearby solid faces
were merged on the original 2 mm grid. The GPU grid had 242,475 cells
and the CPU inner grid 153,384. Both had **zero board cells**. Such
results carry a warning even if they settle. They are useful for timing
comparisons only. Fine protects the thickness with extra local cells when
needed. In the first GPU check this produced 2,376 board cells in a
499,840-cell domain and moved the peak from 143.54 °C to 131.97 °C.
This 11.57 K shift shows why an apparently steady result needs a grid
check. It does not tell us the remaining discretisation error.

## Checking the complete board and air solve

With fixed air boundaries, the GPU board solver took 5.01 s on the vented
module for the initial solve and 80 exchanges. The improved processor path
took 12.20 s on the same sequence. All 133 GPU linear solves passed the
independent residual check. The largest difference from the saved board
temperatures was 0.0000025 K. The same replay on the wind tunnel took
7.19 s on the card against 19.51 s on the processor, with a 0.000020 K
maximum difference. A fixed replay cannot predict how that small change
will affect the next 25 steps of airflow in a live wake.

The first three live GPU trials with the new board solver gave these
times. They include assembly, CFD, board solves and collection. These
are development measurements with different import orders from the
original profiler, so the final comparisons need matched startup.

| Design | Original (s) | Trial (s) | Max reading change (K) | Max node change (K) | Stop |
|---|---:|---:|---:|---:|---|
| QFN Altium | 17.35 | 4.88 | 0.0000021 | 0.0000036 | Settled |
| SEMI | 47.84 | 12.16 | 0.0000007 | 0.0000103 | Settled |
| Vented module | 136.17 | 21.73 | 0.0000293 | 0.0000330 | Converged |

At 35% power the original vented case stopped after 107 exchanges.
Successive exchanges were still moving the hottest reading by about
0.023 K. Small changes to the board solver shifted the point where
the velocity change fell below 0.00001. Both board methods were within
the tolerance for a change of preconditioner. Both exceeded the 0.01 K
target for numerically exact changes. R39's case had the largest change.

| Vented GPU, 35% load | Time (s) | Exchanges | Max reading change (K) | Max node change (K) | Largest share of rise |
|---|---:|---:|---:|---:|---:|
| Original | 196.83 | 107 | — | — | — |
| Original board iteration with faster GPU air | 83.49 | 107 | 0 | 0 | 0% |
| Updated processor board solve | 32.86 | 108 | 0.02203 | 0.02258 | 0.0621% |
| GPU board solve | 27.90 | 106 | 0.02299 | 0.02357 | 0.0648% |
| Earlier thin pressure trial | 25.24 | 111 | 0.08322 | 0.08530 | 0.2345% |

### Match the desktop's startup order

The original profiler imported NumPy before FYTA set the default of one
OpenBLAS thread. The desktop application imports FYTA first. On the
original CPU wind tunnel this alone moved the largest reading by 0.1785 K
and a board node by 0.9108 K. Starting both versions like the desktop
produced identical temperatures at all 497,908 nodes, with 20 exchanges
in both runs. Elapsed time fell from 69.97 s to 31.61 s in this pair.
Use `--app-start` for both runs to reproduce desktop startup. The
comparison tool checks this flag when both records include it.

## Testing a compiled C++ library

I built a separate C++17 library for the sparse multigrid setup and its
matrix updates. The C interface took contiguous arrays and wrote to
caller-owned buffers. Clang via Zig 0.14.1 used `-O3 -ffp-contract=off`.
The comparison used the same input CSR matrices and coarse inversion in
both implementations. Every sparse index, weight, coefficient and entry of
the coarse inverse matched byte for byte at 1, 10, 16 and 20 threads.

| Board | Numba (ms) | C++ 1 thread (ms) | C++ 10 | C++ 16 | C++ 20 |
|---|---:|---:|---:|---:|---:|
| QFN Altium | 137 | 477 | 150 | 144 | 154 |
| Vented module | 251 | 697 | 366 | 293 | 317 |
| SEMI wind tunnel | 445 | 1586 | 450 | 412 | 389 |
| Populated 15-PQFP | 134 | 537 | 190 | 185 | 175 |
| Internal KiCad | 36 | 121 | 73 | 64 | 71 |

These are medians of three hierarchy builds with warm code. The C++
version split work across persistent worker threads. Numba already
compiles these loops to machine code and schedules parallel rows. The
library saved about 56 ms on the largest matrix and lost time on four
others. The application keeps the Numba implementation on the processor
and uses CUDA C++ on the card. There is no new DLL or build requirement.

## Letting the GPU finish an air iteration

The first graph implementation left a decision on the host after each
group of linear iterations. A trial using CUDA conditional graphs made
that decision on the GPU. It kept all five equations in one graph and
tested the residual and iteration limit on the card. The host still saw
the same three residuals after every air iteration and could stop or
cancel there.

Each row below compares two versions at the same stage of development.
The numbers are median milliseconds for 25 air iterations after the
first exchange, with new wall temperatures before each exchange.
All velocity components, pressure, temperature and residual histories
matched byte for byte. These figures exclude the board and graph setup.

| GPU air test | Separate graphs (ms) | One graph (ms) | Time saved |
|---|---:|---:|---:|
| Internal KiCad | 32.87 | 25.91 | 21.2% |
| QFN Altium | 57.81 | 50.50 | 12.6% |
| Vented module | 161.87 | 145.51 | 10.1% |
| SEMI wind tunnel | 124.03 | 108.61 | 12.4% |
| Populated 15-PQFP | 214.72 | 203.68 | 5.1% |
| QFN Altium, double with LVEL | 66.60 | 59.16 | 11.2% |
| Vented module, double | 193.21 | 176.37 | 8.7% |

On QFN the graph took about 5 ms to record and instantiate once the
kernels were warm. It needed 4.5 MB of private scratch space. The
largest scratch allocation among these examples was 35 MB on the
populated board.

### When to skip the rest of a BiCGStab step

The energy and momentum equations test convergence half way through
each linear step. A second set of runs compared four choices on a
later version of the air solver. The table gives median milliseconds
per group of 25 air iterations with changing boundaries. Each test ran
nine groups per choice, excluding the first group from the median.

| Design | Separate graphs | One graph | Skip on all four equations | Skip on energy only |
|---|---:|---:|---:|---:|
| QFN Altium | 57.44 | 50.23 | 49.25 | 49.04 |
| QFN KiCad | 55.96 | 49.09 | 48.68 | 47.83 |
| Sandbox | 82.86 | 76.44 | 76.62 | 74.82 |
| JEDEC | 51.44 | 44.73 | 43.60 | 43.13 |
| Populated 15-PQFP | 214.35 | 202.76 | 199.71 | 198.64 |
| SEMI | 76.98 | 70.44 | 70.55 | 68.37 |
| SEMI wind tunnel | 125.98 | 111.28 | 108.76 | 106.98 |
| Vented module | 154.36 | 137.40 | 136.05 | 135.24 |
| Internal Altium | 43.98 | 39.51 | 39.84 | 39.55 |
| Internal KiCad | 32.37 | 25.30 | 24.99 | 24.46 |

The extra decision pays off for the energy equation because it avoids
an entire multigrid cycle. Momentum uses a much cheaper diagonal
preconditioner. Energy alone won nine designs, saving 13.5% of air time
at the median against the separate graphs. All four paths produced
identical fields and histories. So did three additional comparisons
covering double precision, LVEL and the Draft pressure method.

FYTA uses the single graph when CUDA supports conditional nodes. If
the matching CUDA 12 runtime is unavailable or graph preparation fails,
the solver uses the separate graphs. Tests injected five different
setup failures. In ten more runs I trimmed the scratch pool before
each launch and stopped after three air iterations per exchange.
All 60 launches gave the expected callbacks and fields, and all ten
graph owners were released.

## What changed at machine-code level on the processor

On the last multigrid level I packed the two colours of the red-black
smoother separately. Each neighbour then has a fixed offset. The first
loop still generated indexed gather instructions on this processor.
The compiler was allowing negative Python indices to wrap around. Giving
each array a halo and making the valid indices unsigned removed the
gathers. The compiled loop then used adjacent vector loads, multiplies,
adds and division, with the same arithmetic order as the scalar loop.

| Grid | First packed loop (µs) | Unsigned indices (µs) | C++ in second trial (µs) |
|---|---:|---:|---:|
| 12 × 21 × 2 | 128.41 | 13.31 | 13.68 |
| 8 × 8 × 8 | 130.65 | 12.41 | 13.46 |
| 7 × 7 × 5 | 75.96 | 8.09 | 13.12 |
| 6 × 6 × 2 | 30.69 | 6.36 | 7.19 |
| 11 × 14 × 3 | 155.95 | 29.30 | 21.03 |
| 7 × 7 × 10 | 126.45 | 26.56 | 14.40 |

Each timing covers 60 forward and 60 reverse sweeps in single precision.
Inputs had already been packed. The C++ function handled the sweeps on
the packed buffers. The Numba call also packed the right-hand side and
returned the answer in the grid's original order. The two implementations
agreed byte for byte. These timings show why the whole-solve test needs
several grid shapes.

## Comparing the three presets in one build

On the vented module the grid changed by 43% in cell count at Fine.
Draft used the same grid as Standard but completed far fewer iterations.
The table includes board setup. The reference for both other levels is
Standard, measured in the same build with identical powers and device.

| Device and level | Time (s) | Exchanges | Max reading change (K) | Max node change (K) | Stop |
|---|---:|---:|---:|---:|---|
| GPU Standard | 20.28 | 80 | — | — | Converged |
| GPU Draft | 3.21 | 17 | 0.27132 | 0.27787 | Settled |
| GPU Fine | 27.62 | 107 | 1.20209 | 1.36922 | Converged |
| CPU Standard | 80.31 | 80 | — | — | Converged |
| CPU Draft | 10.81 | 21 | 0.08609 | 0.08846 | Settled |

On the GPU these runs used 1,994, 204 and 2,662 air iterations
respectively. The first two grids had 146,850 cells, the third 210,100.
The tighter solve also changed the grid, so its difference from Standard
is a measure of sensitivity to both choices. A smaller Draft difference
does not imply a more accurate result.

## Changing the ambient and reopening a saved solve

I raised the ambient by 3 K, starting from the existing GPU solution,
then repeated that change after saving and reopening the original result.
These are times for the rerun alone. Saving and loading are excluded.
This early comparison predates the GPU board solver.

| Design | Live, original → trial (s) | Reopened, original → trial (s) | Worst change at any node (K) |
|---|---:|---:|---:|
| QFN Altium | 15.11 → 4.14 | 16.21 → 5.34 | 0.0000080 |
| SEMI | 37.30 → 9.50 | 44.77 → 12.14 | 0.0000405 |
| Vented module | Failed → 15.09 | Failed → 15.24 | No original answer |

Both original vented reruns failed with a missing footprint variable
when restoring the neighbouring board of a stack. The fix supplies that
footprint on both a fresh solve and a restart. Both trial reruns stopped
after 40 exchanges. The missing original result precludes a speed ratio
or a temperature difference.

## When a small solver change grows

The SEMI wind tunnel is a useful check on the whole calculation. Replaying
the original air temperatures on the board tests the linear solver alone.
Passing the new board temperatures back into the air can change a wake,
even when the linear residual is small. Switching the board to a different
preconditioner at exchange 20 moved the first answer by only 0.00000264 K.
The largest board difference grew to 0.00193 K at exchange 22 and
0.06301 K at 23. Both runs stopped at 23. Switching at exchange 15
produced a difference of 0.778 K at exchange 23.

With the original board preconditioner throughout forced flow, the
GPU Standard trial took 23.29 s against 45.67 s and the CPU trial took
27.93 s against 64.09 s. Every board node matched on each device.
The first CPU Draft trial failed the intended 3% check. One part moved
by 5.21% of its rise, and a layer peak moved by 10.06%. The GPU trial
on a single grid gave 1.14% and 1.62% respectively. The turnaround
between nested CPU grids makes the exchange interval important.

| CPU wind Draft trial | Seconds | Maximum change (K) | Largest change as % of rise | Parts only (% of rise) |
|---|---:|---:|---:|---:|
| 12 steps, 3-exchange window, full update | 10.77 | 1.396 | 10.06 | 5.21 |
| 20 steps, 4-exchange window, full update | 11.18 | 0.829 | 5.96 | 3.39 |
| 10 steps, 6-exchange window, full update | 11.03 | 1.070 | 4.74 | 4.74 |
| 25 steps, 4-exchange window, 70% update | 11.78 | 0.077 | 0.40 | 0.22 |

The last trial kept the regular exchange interval and relaxation, and
used a shorter window with a single intermediate board pass. It ran
2.37 times as fast as the new Standard on the same processor.

A second check raised the vented module's ambient to 52 °C. The original
board change first passed 0.05 K at exchange 100. The air first met its
own tolerance at exchange 103. An early CPU preconditioner trial stopped
at 100 and missed the reference by 0.13338 K. The GPU board stopped at 104
and differed by 0.04088 K. Time fell from 178.02 s to 21.25 s. This test
checks sensitivity to the stopping point as well as the linear solve.

## Separating grid size from unfinished settling

The following GPU trials all used the vented module. Cell size is a
fraction of the entered spacing. The first three runs used the same
tolerances and a limit of 120 exchanges. The fourth reduced the change
test from 0.025 K to 0.00025 K, disabled the mean test and allowed more
iterations. The runs use the same board mesh and input power.

| Cell size | Cells | Exchanges | Peak (°C) | Seconds | Stop |
|---:|---:|---:|---:|---:|---|
| 0.8 | 210,100 | 107 | 100.292 | 27.62 | Converged |
| 0.64 | 330,512 | 120 | 100.195 | 34.17 | Limit |
| 0.512 | 467,670 | 120 | 100.089 | 38.65 | Limit |
| 0.8 | 210,100 | 201 | 100.708 | 33.13 | Converged |

The largest reported change over the longer run on the same grid was
0.4167 K, larger than the change from either finer grid at the short
limit. Each neighbouring board in the stack warms the next. A small
change per exchange can therefore leave a considerable drift. The two
limited runs do not establish grid convergence.

## Measuring the equations inside the graph

Run `python -m studies.solve_times.matrix --out runs/device --case vented
--device-timings` to add timed events around the five GPU equations and
the final temperature update. Each row of the resulting `.device.csv`
gives a stage duration in milliseconds and, for a linear solve, its step
count and whether it exhausted its budget. The final interval also copies
the counters. Event timing needs a card and driver that support the whole
iteration graph. The study rejects partial coverage. The plot excludes
these instrumented wall times.

| Instrumented GPU run | Air iterations | Velocity (s) | Pressure (s) | Energy (s) | Temperature and counters (s) | Pressure share | Mean pressure steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| QFN Altium | 575 | 0.295 | 0.495 | 0.213 | 0.013 | 48.7% | 3.97 |
| Vented module | 1,994 | 1.514 | 8.173 | 1.107 | 0.051 | 75.4% | 18.66 |

These are device intervals within the air calculation. Setup and board
time are outside them. No linear solve in either trace used up its
iteration budget. On the vented module the longest pressure solve needed
48 iterations. The other equations took one each.

### Pressure experiments

I timed ten pressure systems from different points in the processor
run on the vented module. Each system started with the original guess
and retained the original stopping criterion. The times are the median
of three complete sets of ten. The residual is recomputed against the
fine matrix and divided by the starting residual.

| Coarse treatment | Mean steps | Max steps | Total (ms) | Worst relative residual |
|---|---:|---:|---:|---:|
| Standard, packed sweeps | 14.1 | 31 | 181.6 | 0.0997 |
| Banded Cholesky | 14.1 | 31 | 135.7 | 0.0997 |
| Keep at least three cells through the depth | 13.5 | 31 | 99.2 | 0.1000 |
| Omit fixed rows when coarsening | 6.0 | 8 | 48.8 | 0.0958 |
| Omit fixed rows, banded Cholesky | 4.2 | 5 | 39.3 | 0.0947 |
| Draft thin-grid settings | 7.7 | 10 | 33.4 | 0.0986 |

The direct solve on its own was slower on QFN Altium (21.3 to
26.2 ms), internal KiCad (4.8 to 5.5 ms) and SEMI wind (178.2 to
183.8 ms). Omitting fixed rows helped the thin grid, but the different
sequence of pressure corrections affected some of the final coupled
temperatures. That change stays in Draft.

I also tried executing the last two GPU multigrid levels in one CUDA
thread block cluster. The eight blocks shared updated values and
residuals, then one block solved the last level while the others waited.
The preliminary runs included inactive pressure right-hand sides from
still air. I excluded them and repeated the comparison on seven active
systems. Full V-cycles matched byte for byte. The two single-precision
vented systems fell from 171.0 to 164.8 µs and 170.4 to 164.1 µs.
The other five were 0.7–6.5% slower, so FYTA keeps the separate levels.

### Replaying a board iteration on the card

The board now checks the status of its conjugate gradient iteration
inside a CUDA graph when the driver supports that. Earlier drivers can
still launch groups of three with the same stopping point. For selected
immutable sparse matrices, grouping 128 rows at a time by length lets a
warp read adjacent coefficients. Each row keeps its original summation
order. Rows with over 96 entries use the existing block reduction.

| Recorded boundary | Exchanges | Three at a time (s) | Device loop (s) | Loop and grouped rows (s) |
|---|---:|---:|---:|---:|
| QFN Altium | 23 | 0.880 | 0.847 | 0.845 |
| Vented module | 80 | 3.139 | 3.116 | 3.018 |
| SEMI | 26 | 3.184 | 3.106 | 2.990 |
| Populated 15 | 27 | 1.164 | 1.101 | 1.030 |
| Internal KiCad | 17 | 0.184 | 0.175 | 0.176 |

These are the board exchanges after the initial solve. The three methods
ran in rotating order on each successive boundary. Every unknown, PCG
step count, part temperature and final heat route matched. Grouped storage
cost about 37 ms to construct on the vented case in this run. Compiling
its packing functions from an empty cache can add around a second on
first use. The full-process measurements include the setup cost.

### Checking the last part of a stacked solve

For Fine, I repeated the same 210,100-cell run with a longer budget
and recorded each exchange. The table gives the first exchange where
the air met its own tolerance and every watched temperature changed
by less than the stated amount. The remaining change is measured to
the end of that run, stopped at 0.00025 K. Readings include the board
peak, layer peaks, junctions, part cases and the board under each part.

| Threshold (K) | Ordinary exchanges | Air steps | Remaining change (K) | With early prediction, exchanges | Air steps | Remaining change (K) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.025 | 107 | 2,662 | 0.4167 | 86 | 2,147 | 0.5144 |
| 0.010 | 123 | 2,955 | 0.1953 | 106 | 2,541 | 0.2001 |
| 0.005 | 137 | 3,167 | 0.0993 | 121 | 2,733 | 0.0968 |
| 0.002 | 157 | 3,343 | 0.0357 | 141 | 2,889 | 0.0346 |
| 0.001 | 172 | 3,433 | 0.0148 | 155 | 2,973 | 0.0153 |

The long runs took 32.83 and 29.87 s respectively. The last predicted
wall temperatures were at exchange 27. The two final answers differed by
0.000146 K at most in the reported temperatures and 0.000152 K at most
at any saved board node. This trial shows two separate effects. Prediction
can save iterations, and using it with a loose end test can stop the run
too early. The 3,000-step budget allows more than 120 exchanges when
the air converges in fewer than 25 steps.

### Further checks with an unmodified outer board iteration

With a 52 °C ambient the stack is sensitive to the final few air tests.
The original run took 178.02 s. Keeping the original board preconditioner
and improving the rest of the solver took 73.19 s within the coupled
calculation. Solving the preconditioner's fixed matrix on the card
inside the same CPU conjugate gradient iteration took 61.09 s on that
same measure. The two latter paths took 103 exchanges and 2,572 air
iterations. All five final air fields agreed bit for bit. Every board
unknown over all 104 board solves agreed within 1.36 × 10⁻¹² K.

The faster trial doing the entire board solve on the card took 21.24 s
within the coupled calculation, and stopped at 104 exchanges. Its largest
reported temperature difference from the original was 0.04089 K. The
largest difference at any node was 0.0420 K. This passes the changed
preconditioner test on this example. It exceeds the stricter 0.01 K
target. The [board measurements](perf-fem.md) describe the wake and
stack sensitivity in detail.

At 35% power, putting just that fixed matrix on the card saved 11.3 s
(83.5 to 72.2 s). The first difference over 10⁻¹² K in the watched
temperatures appeared at exchange 99. The air then required 111 exchanges
instead of 107. The largest change was 0.0832 K, or 0.234% of the
temperature rise. This fails the changed-preconditioner test. Reproducing
the outer iteration and solving the inner system to a very tight tolerance
alone cannot guarantee the same stopping point.

### Reading results back from the GPU

I replayed ten consecutive groups of air iterations per case (six in the
last three rows), rotating the order of four implementations. The table
gives the median time per
group in milliseconds after dropping the first group. All air fields
matched exactly. The second column of timings captures the status copy in
the CUDA graph. The next two also queue field transfers together, either
copying back into ordinary arrays or keeping the page-locked arrays.

| Case | Usual | Status | Batched | Page-locked |
|---|---:|---:|---:|---:|
| Internal KiCad | 23.86 | 23.70 | 23.75 | 23.89 |
| QFN Altium | 47.55 | 47.72 | 47.85 | 47.73 |
| Vented module | 122.38 | 122.48 | 123.03 | 122.07 |
| SEMI wind | 101.73 | 101.91 | 100.95 | 100.20 |
| Populated 15 | 182.99 | 184.30 | 183.93 | 183.00 |
| SEMI | 65.73 | 66.66 | 66.26 | 65.71 |
| QFN Altium, double with LVEL | 55.79 | 57.49 | 56.16 | 56.20 |
| Vented module, double | 139.69 | 138.99 | 139.71 | 140.21 |
| Vented module, Draft pressure | 31.84 | 31.64 | 31.31 | 31.09 |

Page-locked results save 1.5% on the wind tunnel, with little benefit on
the other Standard examples. They can keep tens of megabytes of host
memory locked for as long as a result is displayed. I kept the ordinary
result arrays.

### Moving the outer air loop to the card

There are two different waits. One is for a linear equation to finish.
The other is for the five measures at the end of an air iteration. I
tested a second CUDA loop around the five equations. The card checks
mass, velocity and temperature every iteration, keeping the original
divisions and strict comparisons. It returns the history of every step
that ran. No steps beyond convergence are executed.

| Laminar case | One iteration per launch (ms) | Up to 8 (ms) | Up to 25 (ms) |
|---|---:|---:|---:|
| Internal KiCad | 24.21 | 22.21 | 21.48 |
| QFN Altium | 48.06 | 45.99 | 45.27 |
| QFN KiCad | 46.91 | 44.97 | 44.14 |
| Vented module | 122.38 | 120.07 | 118.80 |
| SEMI wind | 100.53 | 98.99 | 98.85 |
| Populated 15 | 190.42 | 186.35 | 188.04 |
| SEMI | 66.18 | 64.30 | 63.52 |
| Sandbox | 72.58 | 69.90 | 68.68 |
| JEDEC | 41.43 | 39.35 | 38.87 |
| Internal Altium | 37.64 | 37.69 | 37.70 |

These are median times for the whole air stretch, ten repeats on
changing inputs after warm-up. The internal Altium grid still missed
the board in this comparison. All fields, histories and stopping
points matched for all four launch intervals (also tested four steps).
An explicit callback requiring a result on a particular step, and
LVEL's viscosity update, keep the single-step launch. Desktop Cancel
can wait for up to eight air iterations. On a device without nested
graphs the solver tries a single-step graph, then per-equation graphs.
The device timing study always records single steps so it can see
all five counters.

I also timed moving the column packing of the board preconditioner to
CUDA. This removes two first-use compilations on the processor. Stable
byte sorting on the host gives each group of 128 rows the same order
as before, including ties. The card transposes only the short rows.
The table gives warm medians of six passes over the hierarchy. All
stored coefficients, row offsets and indices matched exactly.

| Case | Processor packing and upload (ms) | Upload and GPU packing (ms) |
|---|---:|---:|
| QFN Altium | 6.81 | 5.05 |
| Internal KiCad | 4.51 | 1.68 |
| Vented module | 18.05 | 9.52 |
| SEMI wind | 36.48 | 21.54 |
| Populated 15 | 11.22 | 5.51 |

### Letting the processor finish the smaller pressure grids

Each pass through the multigrid solver visits successively smaller
grids. On the intermediate levels I put cells of each colour together
so that the smoother updates adjacent memory. It packs the coefficients
once per matrix and reuses them for the rest of the pressure solve.
At the bottom level one compiled routine can complete the sweeps
without dispatching individual kernels.

These are medians for ten pressure equations from different stages of a
35-step run on each design. Times are ms for all ten equations together.
The cut-off is the largest level packed, in cells. All temperature and
pressure equation replays matched bit for bit, including iteration counts.

| Case | Unpacked | 8,192 | 16,384 | 24,576 | 36,000 |
|---|---:|---:|---:|---:|---:|
| Internal KiCad | 7.04 | 2.41 | 2.50 | 2.75 | 2.77 |
| QFN Altium | 29.55 | 31.58 | 26.09 | 25.54 | 25.44 |
| Vented module | 126.42 | 109.24 | 111.49 | 96.51 | 100.40 |
| SEMI wind | 171.54 | 158.03 | 161.58 | 162.31 | 150.02 |
| Populated 15 | 233.05 | 226.21 | 225.07 | 242.92 | 237.88 |

The initial choice is 32,768 cells. I kept the largest grids parallel.
I also changed coefficients between passes on 14 grid shapes in both
precisions, with two sweep counts. All 224 comparisons with the ordinary
cycle matched. A zero diagonal keeps the ordinary implementation.

### Forming the coarse board matrices

Previously, making each coarse board matrix needed two passes through
the three sparse factors. The first counted columns. The second computed
their values. Now each worker has its own bounded space to compute rows
on the first pass. If a segment fills up, it still counts all the entries
and recomputes just the affected rows after checking the total size.
The work is split by number of entries in the restriction matrix.

| Case | Two passes (ms) | Segments (ms) |
|---|---:|---:|
| Internal KiCad | 81.9 | 70.7 |
| QFN Altium | 171.8 | 145.3 |
| Vented module | 261.2 | 162.6 |
| SEMI wind | 436.0 | 328.2 |
| Populated 15 | 136.4 | 94.8 |

Median of six warm builds of the whole hierarchy, alternating order.
Every stored matrix and the inverse at the bottom matched byte for byte.
This test excludes compilation, which is visible on the first run after
an install or a change to the compiled code.

### Checking a shorter calculation on the card

For the single precision smoother I tested accumulating the terms of
each row as a pair of floats. The second float keeps the low bits lost
from the first. A bound on the error checks whether the answer from
the original double calculation must round to the proposed float. If
the interval touches a rounding boundary the kernel does the original
calculation. [The derivation and tests](perf-gpu.md) cover cancellation,
very small values and rounding ties. Double precision keeps its own path.

The first paired test of the complete 25-step air loop went from
114.04 to 100.59 ms on the vented module and from 41.51 to 38.22 ms
on QFN Altium. All air fields and each step of the history were identical.
These are short runs with three and two timed pairs respectively.

### Checking the first temperature estimate

On eight boards the initial heat balance estimate reduced fresh
correlation runs from 18.56 to 17.85 s together. It also exposed a
case where the estimate could change whether the solver converged.
An upward-facing plate can switch equations at a Rayleigh number
of ten million. When the upper bound on the Rayleigh number reaches
that switch the solver keeps its original starting point, including
after a power edit. All 140 plate checks and 60 restart checks then
agreed on convergence. [The correlation study](perf-build.md) includes
the cases that stalled and differences from tighter solves.

### Accelerating a tighter check of the stack

A trial on the vented module extrapolated the change in wall
temperature only when successive changes pointed in almost the same
direction and were getting smaller. It limited each correction to 24 K,
left at least six exchanges between predictions and required twenty
ordinary exchanges after the last prediction. It also passed the full
air update to the board. Both comparison runs used the Fine grid,
a 0.00025 K change target and no early stop on the moving mean.

| Vented Fine trial | Exchanges | Air iterations | Seconds |
|---|---:|---:|---:|
| Ordinary exchange | 201 | 3,607 | 32.83 |
| Four predictions, at 6, 12, 20 and 26 | 53 | 831 | 9.79 |

The largest difference was 0.00205 K across the reported temperatures
and 0.00210 K across all board nodes. This test isolates the cost of
settling the same grid. It does not measure error from the grid itself.

### First complete paired air comparison

This is a single pass of all twenty solved-air controls for the setting
experiments. It predates the larger CUDA loop, shorter pressure calculation
and mixed preconditioner. The runs use the same projects, loads and default
cell sizes. Times are seconds without sampling. The last column checks
the worst board node across both device comparisons. The QFN Altium CPU
run paid for compilation of new kernels, so its time includes a one-off
cost. No timings from that row have been substituted.

| Design | GPU original | GPU trial | CPU original | CPU trial | Worst node change (K) |
|---|---:|---:|---:|---:|---:|
| Vented module | 136.17 | 16.30 | 295.07 | 78.85 | 0.0000516 |
| SEMI | 47.84 | 9.00 | 68.82 | 19.88 | 0.0000055 |
| SEMI wind | 45.67 | 22.72 | 64.09 | 28.36 | 0 |
| Populated 15 | 32.63 | 17.11 | 142.34 | 58.43 | 0 |
| Sandbox | 23.21 | 8.94 | 71.12 | 20.57 | 0 |
| QFN KiCad | 17.57 | 3.69 | 35.57 | 9.95 | 0.0000666 |
| QFN Altium | 17.35 | 3.81 | 37.22 | 32.05 | 0.0000866 |
| JEDEC | 11.74 | 2.46 | 26.72 | 6.64 | 0.0000035 |
| Internal Altium, grid missed board | 10.93 | 4.33 | 41.53 | 13.37 | 0 |
| Internal KiCad | 7.15 | 2.46 | 10.30 | 3.11 | 0 |
| **All ten** | **350.25** | **90.81** | **792.79** | **271.21** | **0.0000866** |

Excluding the unresolved air grid, the nine remaining GPU timings
totalled 339.32 s originally and 86.48 s in the trial, a factor of 3.92.
The largest change at any reported reading was 0.0000126 K on the GPU
and 0.0000482 K on the CPU. The wind case kept the original board
preconditioner. It and the populated board matched bit for bit on both
devices.

At 170% of the example load the vented comparison is less close. Both
board solves first changed by less than 0.05 K at exchange 78. The
original board iteration also met the air tests then. With the GPU
board these first passed together at exchange 80. The reported change
was 0.08674 K or at most 0.08854% of rise. The largest node change was
0.09017 K. This meets the relative test for a changed preconditioner,
but exceeds the 0.01 K target for an exact change.

### Interpolating directly on the board triangles

On SEMI the usual triangulation took 2.34 s. A trial using the existing
finite elements took 0.15 s to index them. Part of that work overlaps
the first board solve. The complete GPU Draft run took 3.84 s versus
4.68 s when rebuilding the triangulation. The largest reported change
was 0.00708 K and the largest nodal change 0.015 K. QFN Altium gave
the same board temperatures and 1.95 s versus 1.98 s. Different choices
of triangle diagonal or a sample near a cut-out can change the interpolated
temperature. This optimisation is a Draft experiment only. The transfer
map includes the element connectivity in its key and cannot be reused
for Standard or Fine.

## Checking the air loop separately

I replayed one changing air problem for each design with the same
boundary temperatures, forcing and previous flow on each implementation.
Each column shows the median of seven timed passes of 25 air iterations
following a warm-up. Times include the exchange of arrays with the host.
The first column launches a complete air iteration on the GPU. The last
also lets a device loop control successive iterations, subject to the
limits for progress and cancellation. It shares temporary arrays between
equations that run in sequence.

| Single precision, ms | One iteration per launch | Several per launch |
|---|---:|---:|
| QFN Altium | 47.06 | 42.67 |
| QFN KiCad | 46.54 | 42.54 |
| SEMI | 68.74 | 62.59 |
| SEMI wind | 100.54 | 91.73 |
| Vented module | 120.85 | 113.47 |
| Populated 15 | 198.25 | 184.81 |
| Sandbox | 93.12 | 85.65 |
| JEDEC | 42.43 | 38.71 |
| Internal KiCad | 24.59 | 21.68 |
| Internal Altium | 73.21 | 66.45 |

The new loop won 70 of 70 pairs. The temperature, velocity, pressure,
property fields and convergence history matched byte for byte, including
in separate double precision, Draft and turbulence tests. All 96 repeated
sessions on non-blocking streams and 14 simulated capture failures released
their resources. The [GPU notes](perf-gpu.md) give the fallback paths.

At the first colour of a pressure correction the neighbours are still
zero. The numerator is already representable in single precision. On
ordinary finite inputs one correctly rounded division then gives the
same result as going via double precision. A follow-up check over
5,828,428 rows included very small numbers, rounding boundaries and
non-finite values. Every result matched the original bits. On the
vented module this change alone took a complete pressure cycle from
121.67 to 116.31 microseconds.

### Radiation and the exchange test

The card can trace all the radiation rays in parallel. The destination
of a ray is fixed throughout a solve. I copy those indices back once
and calculate the mean radiant temperature at each exchange on the
processor. In all four trials this was faster than sending the current
temperatures to the GPU and collecting the means. The card uses the
same order of double precision arithmetic when a ray meets a cell edge.

| Case | Trace on CPU (ms) | Trace on GPU including copy (ms) | Mean on CPU (ms) | Mean on GPU (ms) |
|---|---:|---:|---:|---:|
| QFN Altium | 4.17 | 1.50 | 0.037 | 0.216 |
| Vented module | 9.68 | 5.59 | 0.171 | 0.365 |
| SEMI wind | 10.82 | 3.06 | 0.064 | 0.365 |
| Populated 15 | 30.08 | 10.30 | 0.168 | 0.673 |

These are warm medians of eight passes. The indices and means were
identical. Reusing the board solver's maximum-change calculation
also avoids creating two temperature arrays per exchange. The median
of 24 paired measurements on SEMI wind fell from 1.84 to 0.078 ms,
and on the vented module from 1.39 to 0.048 ms.

### Precision inside the board preconditioner

The preconditioner can use floats for a natural flow with one heat
source, single precision air and simple open boundaries. Fine retains
double precision throughout the board calculation. All levels use
double precision for the actual system, the outer conjugate gradient
iteration and the independent residual on the host.

| Standard | Board linear solves, double → mixed | GPU memory for board | Full run, double → mixed |
|---|---:|---:|---:|
| QFN Altium | 0.322 → 0.250 s | 190 → 142 MB | 3.53 → 3.48 s |
| SEMI | 1.216 → 0.964 s | 556 → 411 MB | 8.77 → 8.46 s |

The mixed trial also changed the preconditioner's relaxation from 1.35
to 1.70. Across the [individual and combined trials](perf-fem.md),
board nodes moved by at most 0.00000522 K. Air temperatures moved by
up to 0.00823 K. The outer stopping rules and number of exchanges were
unchanged. Differences in setup time can mask a small linear saving.

### Processor results over a full exchange

I repeated the small-grid experiment over a whole sequence of 25 air
iterations with changing coefficients. The two columns show medians
of four warm passes. Both versions already use one compiled call on
the smallest grid. Packing intermediate grids saved most on smaller
problems. It cost time on three larger ones.

| Single precision, ms | Pack up to 512 cells | Pack up to 32,768 cells |
|---|---:|---:|
| Internal KiCad | 48.72 | 32.71 |
| QFN Altium | 208.49 | 176.06 |
| Vented module | 638.09 | 584.59 |
| SEMI wind | 1,095.10 | 1,073.51 |
| Populated 15 | 2,265.21 | 2,398.00 |
| Sandbox | 441.07 | 456.40 |
| SEMI | 389.20 | 392.37 |
| JEDEC | 136.25 | 130.24 |

Every array and history matched. In double precision QFN Altium went
from 165.04 to 178.67 ms and the vented module from 1,073.76 to
1,111.85 ms. Internal KiCad went from 50.37 to 34.22 ms. The cost
of packing is paid on every changed matrix and the number of cycles
which can use that copy varies with the case.

### Whole-air checks of the pressure and velocity kernels

I repeated the shorter pressure calculation across the ten cases.
The compensated sum with a check of the rounding won all 70 timed
single precision comparisons. The vented air calculation took 97.51
instead of 111.20 ms per 25 steps. The populated board took 161.16
instead of 183.67 ms. The other eight pairs of medians were between
7% and 12% faster. Double precision varied by less than 1%. The
full fields and histories matched byte for byte.

After the first-colour division change I compared running the three
velocity equations one after another with letting the GPU run them
together. Each equation reads the old fields, has its own scratch
space and finishes before the pressure correction. This won all 32
single precision pairs. The median on the wind tunnel went from
84.0 to 79.3 ms. The [time and memory table](perf-gpu.md) includes
the cost of the extra buffers. The trial on the largest double
precision grid ran 2.2% slower with 193 MB of extra storage.
The memory limit keeps it on the serial graph. If allocating the
scratch space or creating a branch fails, the serial graph is retried.

### Sensitivity to power and ambient in the wind tunnel

Each pair uses the same device, input and process start-up order.
The Draft trial used 12 air steps on the GPU. On the processor it
used nested grids, 25 steps and a four-exchange window. These runs
precede the use of the board's triangles in Draft. Times include
building the models. The changes are relative to Standard on that
device. The percentage for all readings includes layer maxima.
The nodal column separately covers the rest of the board mesh.

| Device | Input change | Draft s | Speedup | Reported K | All readings, % rise | Parts, % rise | Worst node K |
|---|---|---:|---:|---:|---:|---:|---:|
| GPU | None | 6.28 | 3.84× | 0.396 | 1.62 | 1.14 | 0.743 |
| GPU | 80% load | 5.22 | 4.17× | 0.116 | 0.59 | 0.418 | 0.675 |
| GPU | 120% load | 5.31 | 5.13× | 0.244 | 0.588 | 0.588 | 0.938 |
| GPU | 42 °C ambient | 5.09 | 4.59× | 0.161 | 1.16 | 0.148 | 0.511 |
| CPU | None | 12.85 | 2.48× | 0.181 | 0.926 | 0.456 | 0.769 |
| CPU | 80% load | 11.67 | 2.27× | 0.252 | 2.02 | 0.892 | 0.692 |
| CPU | 120% load | 17.21 | 1.91× | 0.226 | 0.539 | 0.539 | 1.253 |
| CPU | 42 °C ambient | 14.15 | 2.09× | 0.438 | 2.30 | 0.166 | 0.698 |

Forcing the mixed board preconditioner on a GPU Draft wind run
changed one air temperature by 15.28 K. Forcing it on a Fine QFN
changed the board by less than 0.00005 K but the air by 0.314 K.
The eligibility test excludes forced flow, Fine, multiple independent
heat sources, distributed heating, solar heating and stacks.

### Sharing work by column of air

The 248,954 SEMI nodes pick up film coefficients from 1,911 columns
of air. On a new board the nodes in a column start with identical
coefficients, so the calculation can also relax them per column.
If a starting boundary is already present the solver instead relaxes
each node independently. The lookup also sums each column's fixed
area only once. The same column index works for radiation and for
the neighbouring board above a channel.

In a replay of 16 changing fields the two-face update and radiation
lookup on SEMI went from 14.20 to 2.91 ms, and on QFN Altium from
2.14 to 0.42 ms. All eight cases reproduced the original values.
Another trial updated previously allocated arrays in parallel.
On SEMI this reduced the median to 0.58 ms, at the expense of an
extra compiled kernel and overwriting arrays still visible to callers.
The NumPy version keeps the previous arrays independent.

### Which GPU equations still cost time

CUDA events around the five equations measured the same air steps
as the complete solve. The trace used the serial velocity graph before
the independent velocity streams. Every linear solve in these five
traces stopped inside its iteration limit. A linear solve is only one
part of the coupling test. In particular an apparently small pressure
residual is insufficient evidence that the temperatures have settled.

| Design | Air steps | GPU pressure s | Share of GPU air loop | Mean pressure iterations | Maximum |
|---|---:|---:|---:|---:|---:|
| QFN Altium | 575 | 0.495 | 48.8% | 3.97 | 6 |
| SEMI | 650 | 0.803 | 45.9% | 3.48 | 6 |
| SEMI wind tunnel | 575 | 0.925 | 39.6% | 4.17 | 23 |
| Populated 15-PQFP | 675 | 1.580 | 37.1% | 4.47 | 8 |
| Vented module | 1,994 | 8.173 | 75.4% | 18.66 | 48 |

For example the wind tunnel took 22.5 s in the instrumented run and
only 2.33 s in these GPU stages. Here the cost of solving the board
remains important. On the vented module, pressure alone took almost
half the 17.2 s run. These are measurements before the subsequent GPU
kernel changes. The event trace is available with
[`--device-timings`](../studies/solve_times/README.md).

Double precision can reuse a correctly rounded reciprocal of the
diagonal on repeated sweeps. One fused multiply-add calculates the
residual and a second corrects the quotient. The
[rounding argument and range guard](perf-gpu.md#why-one-correction-gives-the-original-quotient)
cover the smaller spacing below a power of two and the fallback to
division at extreme magnitudes. In 32 pairs of 25-step double precision
blocks this saved 4.7–11.8% of the air time. The fields and histories
matched byte for byte.

### Native code for the GPU board setup

A second Windows C++ experiment parallelised the construction of the
coarser matrices and kept the order of the additions within each row.
The first column uses the existing Numba kernels, already compiled.
Each time is a median of six complete hierarchy builds in milliseconds.
The order of the measurements changed between repeats. Every matrix,
set of weights and dense inverse matched byte for byte.

| Board | Numba | C++ 8 workers | 16 | 20 | 32 |
|---|---:|---:|---:|---:|---:|
| QFN Altium | 142.0 | 141.2 | 128.5 | 125.7 | 120.7 |
| Internal KiCad | 77.9 | 54.2 | 49.3 | 44.0 | 51.7 |
| Vented module | 152.9 | 142.4 | 116.9 | 118.1 | 118.5 |
| SEMI wind tunnel | 362.5 | 331.0 | 287.5 | 299.9 | 273.4 |
| Populated 15-PQFP | 99.2 | 100.5 | 85.1 | 83.0 | 82.5 |

The setup runs once per hierarchy. Even on the SEMI board an 89 ms
saving here has little effect on a 22 s run. Compiling these kernels
on first use can take several seconds. A separate test measures that
cost with clean caches and checks the overhead of validating arrays
at the Python extension boundary.

### Checking against the published examples

I also compared the original and the faster solver with the references
already used in the [validation report](validation-report.md). These
are the public projects at their own saved cell sizes. The validation
studies sometimes refine further. The two Standard rows for each device
give identical numbers at the precision shown. Neither agreement with
the original nor a tighter solve establishes the uncertainty of the
physical model.

| Run | JEDEC K/W | SEMI °C | Wind °C | Populated mean / worst absolute K | Vented rise K |
|---|---:|---:|---:|---:|---:|
| Reference | 40.50 | 80.6 | 58.8 | 15 junctions | 67.2 |
| Original GPU | 40.26 | 76.59 | 52.33 | 4.18 / 7.69 | 55.17 |
| Faster GPU Standard | 40.26 | 76.59 | 52.33 | 4.18 / 7.69 | 55.17 |
| Original CPU | 39.82 | 76.57 | 52.65 | 4.20 / 7.70 | 55.17 |
| Faster CPU Standard | 39.82 | 76.57 | 52.65 | 4.20 / 7.70 | 55.17 |
| Original correlations | 39.02 | 80.58 | 60.35 | 5.71 / 13.29 | 18.96 |

- [JEDEC](../ExampleDesigns/Validation_JEDEC_PowerPAD/README.md)
  compares junction rise divided by 0.988 W with the data sheet. The
  data sheet figure may itself come from simulation.
- [SEMI](../ExampleDesigns/Validation_SEMI_PQFP/README.md) gives the
  junction in still air and at 2 m/s. The still-air measurement was
  used to set the junction-to-board resistance with correlations.
  That point is a calibration check.
- The [populated board](../ExampleDesigns/Validation_Populated_15PQFP/README.md)
  uses all fifteen junctions with all parts powered. The two entries
  give the mean and maximum absolute differences from the experiment.
- The [vented module](../ExampleDesigns/Validation_Vented_Module/README.md)
  uses the mean top-face temperature rise at the nine thermocouple
  positions down the centre, at 0.33 W per resistor. The measurements
  average all eight boards. Solved air represents one interior board.
  The open-air correlations omit the warming by the next board.
  Their 18.96 K rise is a useful warning about substituting models.

The physical discrepancies are much larger than the solver differences.
In the GPU comparison the wind-tunnel junction is 6.47 K below the
measurement. The vented board's mean rise is 12.03 K low. A Fine trial
on the latter reported 56.44 K, still 10.76 K low. This is one reason to
state the model, convergence and grid separately from the solve time.

### Heating in a stack

With vertical boards, double precision and the normal example power,
a tighter stack check reached 100.7081 °C in 46 exchanges (9.07 s).
A longer unaccelerated run reached 100.7082 °C in 202 (31.76 s).
The largest change at a reported reading was 0.000373 K. The largest
change at any board node was 0.000382 K and in the air 0.000398 K.
At 52 °C ambient the two early predictors gave readings within
0.0065 K and 0.00022 K of the earlier extended calculation in
11.23 and 11.24 s respectively. The latter comparison uses a reference
which still showed some drift.

A more difficult trial puts the stack horizontal at half power. After
6,000 air iterations with no acceleration the peak was 122.81 °C and
the last exchange still changed by 0.0403 K. Predicting the walls
early gave 127.28 °C at 3,000 iterations. Both reached the limit.
The 4.48 K gap cannot be assigned to the predictor alone. For a
geometric tail with a ratio of 0.991, even a change of 0.0403 K
would imply about 4.4 K still to come. Both values are provisional.

### Ordering a laminate by one layer

I took the first sheet of the Internal KiCad matrix, obtained a nested
dissection order for it and expanded each node into its vertical column
of five unknowns. I passed this permutation to the whole 165,050-row
matrix. The [oneMKL parameter reference](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-2/pardiso-iparm-parameter.html)
notes that supplying an order disables parallel solution. The ordinary
two-level factorisation gave non-finite answers on this input with the
supplied order. Using the conventional factorisation gave a relative
residual below 10⁻⁷ and the temperatures agreed within 2.4 × 10⁻¹¹ K.

| One trial, ms | Order and analyse | Factor | Each solve | Total with four solves |
|---|---:|---:|---:|---:|
| Parallel ordering and two-level factorisation | 309 | 47 | 9.6 | 395 |
| Parallel ordering and conventional factorisation | 209 | 418 | 11.9 | 675 |
| Order one layer, conventional factorisation | 115 | 235 | 25.1 | 450 |
| Minimum degree on one layer, conventional factorisation | 97 | 380 | 26.0 | 582 |

The first result includes initialisation. The remaining solves in this
trial paid less to start the library. The faster ordering stage still
cost too much time in each subsequent solve. FYTA keeps the existing
oneMKL settings.

### Getting sparse indices ready in C++

The optional Windows library can also count and pack the upper triangle
of the assembled matrix for oneMKL. On SEMI it took 23.49 ms instead
of 67.78 ms. On QFN KiCad it took 8.38 instead of 25.02 ms. These are
medians of three alternating tests against the improved diagonal map.
The row pointers, column indices and positions in the full matrix were
identical. These savings apply once per new pattern. The numerical
factorisation is unchanged. This operation needs neither CUDA nor Numba.

### Combining the last two passes on a pressure grid

In the reverse red-black smoother the first colour is overwritten. The
trial combined interpolation of the coarse correction with that colour,
and used the second colour's corrected values directly in the stencil.
For the first forward colour, neighbours are initially zero. I retained
the multiplies by zero so that the signs of zero were preserved.
On ten changing pressure systems, medians of six warm repetitions were
126.2 to 110.1 ms on Vented, 183.9 to 167.1 ms in the wind tunnel and
52.6 to 45.8 ms on Sandbox. Results were bitwise identical. The gain on
the populated board was smaller (245.8 to 239.9 ms), and QFN Altium
slowed from 24.6 to 25.5 ms. These timings exclude compilation and
all other air equations.

### How many CPU levels to pack

For each entry I replayed 12 pressure and 12 energy systems from a
running air calculation. Each change of coefficients requires packing
again. A long pressure solve can amortise this cost. The energy solve
often does only one or two cycles. These are medians of six repetitions
in ms for both equations together. The last column uses a limit of 32,768
if the last solve needed three or more cycles, or 8,192 otherwise.

| Single precision | 512 cells | 16,384 | 32,768 | Vary with cycle count |
|---|---:|---:|---:|---:|
| Internal KiCad | 14.08 | 6.47 | 6.53 | 6.06 |
| QFN Altium | 47.17 | 33.07 | 34.92 | 35.20 |
| JEDEC | 31.71 | 24.75 | 28.20 | 28.24 |
| Vented module | 235.54 | 202.58 | 183.48 | 200.09 |
| SEMI | 64.69 | 61.17 | 56.54 | 56.29 |
| SEMI wind | 244.55 | 222.05 | 231.81 | 233.15 |
| Populated 15 | 387.03 | 369.58 | 408.17 | 369.59 |
| Sandbox | 80.94 | 73.70 | 68.65 | 70.31 |

All solution arrays and stopping counts matched. The best cut-off
varies even with the same number of cycles. The change from 512 to
32,768 has a clear benefit on small boards. The cost on larger grids is
the reason to time a complete range of air problems.

### Parallel GPU velocities

Compared with the preceding serial velocity loop, 69 of 70 pairs of
single precision runs on all ten designs were faster. Each measured
run covered 25 air steps with changing wall temperatures. Medians on
Internal KiCad were 19.46 to 16.30 ms, QFN Altium 38.73 to 35.54 ms
and Vented 94.78 to 91.46 ms. Flow fields, temperature, residual
histories and step counts matched bit for bit. In double precision
the larger Populated grid already exceeds the 96 MiB workspace cut-off.
Its timings were 176.92 and 176.67 ms. SEMI wind with double precision
and the LVEL turbulence model slowed from 121.84 to 124.98 ms.

I also interrupted CUDA graph construction at six different API calls
and compared the fallback results. Across 1,404 launches the checked
arrays and histories matched. Objects holding the old graphs were
released between sessions. Free device memory stabilised at 15,696 MB
from the 80th through the 144th repeated parallel test.

### What a repeat measurement tells us

I repeated all three original vented solves in new processes. The
correlation time changed from 3.18 to 3.98 s, the CPU air run from
295.07 to 340.04 s, and the GPU run from 136.17 to 166.07 s. Both
air calculations converged. Each calculation reproduced every part,
layer and board-node temperature bit for bit. The repeat timing
difference is large enough to outweigh several of the optimisations
above. Retained-loop comparisons therefore alternate the candidates
on identical inputs. They measure an operation, not an end-to-end gain.

### Retaining the right preconditioner after an edit

In the original SEMI wind-tunnel solve one numeric factorisation from
the initial correlations sufficed for the entire run. Raising room and
surroundings from 17 to 20 °C in the same session reused that matrix
as a preconditioner. The original live rerun took 40.83 s and peaked
at 55.604 °C after 20 exchanges. An early accelerated version took
19.40 s with the same peak and exchange count.

A precaution against reusing a factor from an unrelated solve made a
later trial refactorise the initial matrix. Its warm peak was 55.031 °C
after 26 exchanges, the same as a previous test after reopening. The
two starting board solutions differed by just 4.02 × 10⁻⁸ K at the
worst node. A live wind-tunnel edit is a different test from a fresh
solve or an edit after reopening.

The new check associates a factor with one finished Standard air
calculation. A repeat must use that air, flow type, precision and
device. An unrelated or reconstructed result cannot supply its
identity. No handle is stored with the air, and the identity is
discarded on saving. Separate tests exercise an intervening correlation
run, an older live result, a change of precision and a reopened one.

### Using the graphics card for correlations

The first controlled SEMI trial compared the ordinary processor solve
with a double precision GPU solve, with and without compiled host loops,
and a GPU solve using single precision only inside its preconditioner.
Each process first ran the original load, then changed ambient by 3 K,
increased power by 5% at the original ambient and lowered the ambient
by 2 K at that power. The last three solves used the preceding board
as a starting guess. Compiler caches were warm.

| SEMI, seconds | First analysis | Next three, total | Worst nodal change across four runs |
|---|---:|---:|---:|
| Processor | 4.940 | 2.767 | Reference |
| Card, double | 3.390 | 2.509 | 0.0000104 K |
| Card, double and compiled host loops | 2.949 | 2.054 | 0.0000104 K |
| Card, mixed preconditioner and compiled host loops | 3.081 | 2.173 | 0.0000094 K |

Every version required five board iterations and then three per edit.
The largest power imbalance in these trials was below 5.1 × 10⁻¹² W.
A first test on Internal KiCad took 2.4 s with GPU acceleration on
165,050 unknowns. Its original processor run took only 0.81 s. This is
a reason to retain the processor default and measure the break-even
point on complete solves.

### Native code between exchanges

I tested precompiled versions of the radiation, film, matrix update,
residual and temperature-change loops. A 50-air-step integration check
ran two exchanges each on QFN Altium, SEMI and Vented. These cover a
clear face, an obstructed face and a stack. The complete board, heat
routes, view factors, air fields and histories matched. No Numba
dispatcher needed to compile code in these native runs. These short
checks deliberately stop before convergence.

For a clear face with all visible sides fixed at one temperature, the
view calculation now repeats the original ordered sum once and reuses
it. Other cases still trace rays. On the graphics card the two QFN
views took 7.91 to 0.25 ms with warm caches. The optional C++ library
can also sum the ray temperatures. Its first obstructed SEMI view took
0.24 ms against 210 ms including activation of a cached Numba kernel.
This overhead occurs only on the first use of that kernel.

The integrated library passed 22 boundary and dispatch tests. They
cover both Windows 32-bit index type codes, strided storage, non-finite
temperatures, repeated indices, out-of-range entries and aliasing. Its
two-exchange QFN check matched the earlier prototype at every board
node, air temperature and velocity component. NumPy still evaluates
the cube. The coupled board now retains scratch for the temperature,
face coefficients and prediction, with checks that a caller's input
cannot be overwritten.

### Breaking down the accuracy presets

In a separate field-export run, the GPU wind tunnel took 26.33 s on
Standard, 4.53 s on Draft and 60.26 s on Fine. These runs took 23, 10
and 38 exchanges. Compared with Standard, Draft moved reported readings
by up to 0.302 K and a board node by 0.739 K. Fine moved readings by
0.365 K and a node by 0.843 K. On this forced flow the card solves the
air for all three. Draft also uses the card for the board.

On the QFN Altium design, refining the air grid from 78,732 to 119,072
cells changed one reported value by 3.812 K and the hottest temperature
by 2.651 K. The maximum board-node difference was 2.474 K. The two
grids have different cell positions, so raw air elements cannot be
paired by array index. A grid check is useful even when the answer at
the same resolution is repeatable.

### Marking solids in the air

Centres strictly inside each bounding box occupy consecutive intervals.
Writing to a view of those cells avoids a volume-sized copy and later
scatter. The ownership array matched on the five saved designs. The
vented case went from 7.43 to 4.21 ms. A larger heatsink test with
13.68 million cells went from 283 to 176 ms and from 33.4 to 8.0 MiB
of peak temporary allocation. The clipped polygon and triangle tests
also check that later solids still take precedence at overlaps.

### Pressure on the last grid

Each final pressure-grid row keeps its six stencil weights and a trial
reciprocal in registers. A missing face reads a shared zero. The check
retains the double coefficients and repeats the original ordered double
row for uncertain quotients. The first version changed some NaN payloads
when deliberately overloading a system. Keeping both coefficient types
removed those changes.

The final trial matched 25,514,496 single and 4,252,416 double precision
outputs bit for bit. The tests also exercised 1,466 two-plane shapes,
569 multigrid cycles and 78 changing solves per precision. Across ten
boards, six alternating comparisons per board, the time for retained
air iterations fell from 2,728 to 2,527 ms. It improved on 59 of the
60 pairs. This is a 7.4% saving in the air work. The complete solve
also has to build the board and exchange temperatures.

### First use and repeated runs

On a build with the C++ board library, deferring Numba until a CPU
kernel actually ran reduced fresh process times for 50 GPU air steps
on QFN Altium from 3.24 to 3.05 s, Vented from 2.93 to 2.58 s and SEMI
from 5.65 to 5.13 s. The captured quantities agreed and none of the
three loaded Numba. Tests also forced a device failure, then ran the
CPU kernels and checked concurrent callers. The portable installation
uses the ordinary dispatchers on import.

Dropping a graphics-card solver left free blocks in its private memory
pool. On the QFN board, seven fresh correlation solves in two alternating
threads reduced free memory from 15.505 to 14.274 GB. Synchronising the
stream, releasing the matrix and then trimming that pool returned
205,520,896 bytes each time. This included cancellation and a simulated
launch failure. Three solved-air checks returned 142,606,336 bytes per
board system. The air graphs and the general CuPy allocator have their
own lifetimes.

### A mean can settle while the temperature still varies

When the original mean test passes, FYTA now identifies the widest range
among the board peak, junctions and heatsinks in the final window. It
also reports the change of that reading's mean from the previous window.
This uses the same readings the solver already checked. Only two
windows need to be kept, even on a very long Fine run.

In one Standard GPU QFN Altium check the board peak ranged from 174.471
to 174.563 °C over the last ten exchanges. Its mean moved by 0.564 K
from the preceding ten. The hotter junction gave an overall maximum
of 181.933 °C. This 2.71 s run matched every node, fluid temperature
and velocity from the earlier field export. Against the 17.35 s
original, the largest node change was 0.00000325 K. These are single
timings with different compilation histories.

The horizontal vented module at half power is a harder test. A much
tighter unaccelerated calculation on the Fine grid was still at
122.808 °C at its 6,000-step limit. Allowing 24,000 steps reached the
0.000025 K change test in 11,365 air iterations and 1,187 exchanges.
Its peak of 127.360 °C is 4.55 K higher. A predicted-wall trial at
the usual 3,000-step limit reached 127.277 °C and correctly reported
that it had run out of iterations.

Repeating the long check with full wall updates in place of 70% updates
gave 127.361 °C in 8,851 steps. The largest difference in any reading
was 0.00087 K. The two long checks took 79.55 and 70.14 s respectively.
They provide a reference for the stopping and acceleration experiments
on this particular grid.

### Geometry on first and subsequent solves

The [placement trials](perf-build.md#parallel-placement) show why FYTA
chooses between working on several parts together and splitting one
large intersection across the threads. In the first set of paired
runs on the populated board, the interval from the mesh to matrix
preparation fell from 805 to 435 ms. The vented module took 336 ms
in place of 602 ms. The six pairs agreed down to every board node.
Only the geometry work is independent of the current temperatures.

Changing the air cell sizes can require transferring all five fields
to a different grid. Using small blocks and reusing the axis lookups
cut this from 743 to 85 ms on the populated board. It cut the traced
peak allocation from 118.1 to 29.4 MiB. On five cases the transferred
values matched byte for byte. Two short GPU restarts also matched
after changing the cell size by 6%. See the
[transfer tests](perf-build.md#warm-starts-after-a-change-to-the-air-grid).

### Device memory over many runs

A second issue affected the private memory pools backing the recorded
CUDA graphs. Checking the Python graph lifetimes alone missed the
problem. After allowing for reusable memory in the shared pool, the
driver reported a further 4 MiB lost in 220 short QFN air sessions and
102 MiB in 80 warm-ups alternating precision. Both figures fell to zero
when each owner released its own blocks. The 125 checks included a
failed capture, cancellation, fallback execution and release from a
different worker. The [allocation tests](perf-gpu.md#releasing-memory-after-recording-cuda-graphs)
also amplified the allocation size to distinguish a leak from the
driver's 2 MiB reporting increments.

### Renumbering the CPU board equations

I reordered rows and columns together before PARDISO's usual parallel
analysis. One trial grouped each node with the layers above and below
it. The other two used Morton order across the board, grouping by node
or by layer. Each entry below is the mean of two tests with opposite
trial order. The elapsed time in milliseconds includes renumbering,
analysis, factorisation, six solves and moving the answers back into
board order. Each relative residual was below 10⁻⁷.

| Board | Existing | By node | Morton by node | Morton by layer |
|---|---:|---:|---:|---:|
| Internal KiCad | 288 | 293 | 294 | 313 |
| QFN Altium | 911 | 945 | 984 | 1,005 |
| Vented module | 1,190 | 1,259 | 1,380 | 1,391 |
| Populated 15-PQFP | 690 | 760 | 818 | 852 |
| SEMI wind tunnel | 2,457 | 2,489 | 2,847 | 2,817 |

On SEMI grouping by node saved 244 ms in analysis and factorisation,
then cost 234 ms in preparation and another 7 ms per solve. Its effect
gets worse with the many back substitutions during a wind-tunnel run.
The populated board saved 1.27 ms per substitution, at the cost of
about 77 ms up front. Different orderings also change rounding.
FYTA keeps the existing numbering.

### A separate test of the Draft target

The reported peak, every layer maximum and every available junction,
case and board temperature remain in the comparison. A second maximum
now covers just the part readings. In one double precision CPU wind
trial the largest change was 3.41% of rise across all readings and
2.06% across parts. In the GPU double precision pair the largest part
change was 1.43%. These checks use the temperature rise from the
corresponding Standard solve on the same device. The 3% comparison is
a screening target. A user can now check it on their design, including
where a part with little temperature rise makes it difficult to meet.
