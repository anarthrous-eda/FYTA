# Faster CPU board solves during solved air

These are the CPU board experiments for work package 2 of the
[solve profile](solve-profile.md). CPU board timings include cases where
the air ran on the graphics card. The separate GPU sparse board prototype
is under review in [solve performance](solve-performance.md). The
[card compatibility check](#card-compatibility-check) uses that prototype
to measure the remaining host work. Compare times within each experiment,
as they isolate successive changes.

| Question | Measurements |
|---|---|
| How much faster is the CPU board solver? | [Repeated solves](#combined-cpu-board-result), [without MKL](#without-mkl) |
| How closely do the temperatures agree? | [Full air feedback](#feedback-checks), [sensitive flows](#keeping-sensitive-flows-on-their-reference-path) |
| How does Draft reduce the work? | [Preview and final board solve](#draft-preview) |
| Can the card replace a CPU factorisation? | [Using the card as a preconditioner](#a-card-solve-inside-cpu-conjugate-gradients), [low heat load](#a-low-heat-load-changes-the-conclusion) |
| What helps when solving the board directly on the card? | [Precision and relaxation](#separating-relaxation-from-precision), [varying heat load and flow](#varying-heat-load-and-flow), [sparse products](#combining-sparse-products-and-dot-products), [transfers](#returning-the-answer-to-the-host) |
| Does compiled C++ help the host? | [Vector instructions and repeated sheets](#an-optional-compiled-host-product) |
| Where else does the board copy data? | [Face coefficients, temperature history and sparse transfers](#reusing-arrays-between-exchanges) |

* Standard and Fine keep their original board stopping tests. Fine
  supplies its tighter tolerance to the same solve.
* The run can reuse the board’s invariant data in every mode. A fresh
  numerical factor and an extrapolated starting temperature are reserved
  for suitable boundaries. A small change of iterate can alter the
  evolution of a wake or a moving plume.
* Draft can use a cheaper intermediate board update. It can lose
  accuracy and always completes a full final board solve.

## Which changes are active?

| Board solve | Work shared across exchanges | Numerical policy |
|---|---|---|
| Standalone correlations | Single board solve | Existing coefficient and linear solves, faster sparse assembly |
| Standard and Fine on a simple natural flow | Air workspace and native loops on larger boards | Refresh stale factors and estimate a starting temperature, then solve to the requested tolerance |
| Standard and Fine on forced or complex flows | Same workspace and native loops | Original starting values and numerical factorisation schedule within the air loop |
| Draft, intermediate exchange | Same workspace, one coefficient update when feasible | Reduced accuracy, abbreviated outputs, unconverged status |
| Draft, final solve | Same workspace | Complete board calculation, still subject to Draft's air approximation |

The simple CPU cases are a single powered part or a stack of boards
with natural convection. Streams, fixed temperatures, extra equations,
contacts, heatsinks, sunlight and distributed node heating all exclude
a board from this group. The [mixed GPU preconditioner](#mixed-precision-on-the-direct-gpu-board-path)
has a narrower range. It excludes stacks, Fine and double precision
air. The full board equation and host verification use double precision
in every case.

## Combined CPU board result

The table times the board solves between air updates, excluding the
first correlation solve and the air itself. Each pair uses the same
air coefficients from the original GPU run. The largest changes cover
every board, body and hidden unknown at every exchange. Each solve
includes a full report, even on an intermediate exchange.

| Recorded GPU input | Original | Combined | Speedup | Largest temperature change |
|---|---:|---:|---:|---:|
| QFN Altium, 23 exchanges | 7.60 s | 2.12 s | 3.58× | 0.00002505 K |
| SEMI still air, 26 exchanges | 28.97 s | 5.36 s | 5.40× | 0.00001447 K |
| Vented module, 80 exchanges | 56.64 s | 7.19 s | 7.88× | 0.000001864 K |
| SEMI wind, 23 exchanges | 26.54 s | 14.91 s | 1.78× | 0 K |
| Populated board, 27 exchanges | 11.08 s | 6.90 s | 1.61× | 0 K |

All 179 board solves converged with heat imbalance below 7 × 10⁻¹² W.
The combined implementation reproduced every temperature of the
earlier CPU solver with the same refresh policy. The forced-flow and
populated controls also matched the original at every unknown.

The first three rows use the faster natural convection policy. A
recorded boundary test isolates the board's work. It cannot measure
the later response of a wake or plume to a changed temperature.
Separate [feedback checks](#feedback-checks) and
[late switches](#switching-the-board-solver-late) test that response.

## Repeating the checks

From the project root on Windows, the following commands run the board
regressions and time one complete GPU case with sampling disabled.

```powershell
.venv/Scripts/python.exe -m pytest -q tests/test_fem_exchange.py tests/test_solver_reuse.py tests/test_fem_pattern.py tests/test_fem_values.py tests/test_fem_gaps.py tests/test_sheet_width.py
.venv/Scripts/python.exe tools/profile_solve.py ExampleDesigns/QFN_10W/QFN_10W.PrjPcb --air solved --device gpu --set air_quality=standard --out .cache/board-profile --label qfn --no-profile
```

Check the device, number of exchanges and board convergence with the
temperatures. For timing comparisons use a fresh process per run with
the same caches and no other solve active. The JSON and NPZ capture
final results. To isolate the board, the experiments below also saved
the air inputs at each call to `ThermalModel.solve` and replayed those
with the same mesh, heat sources and stopping criteria.

## Initial measurements

On 15 December 2026 I captured the air coefficients supplied by the RTX
5080 to the unmodified board solver in `8265ec8`. Replaying the same air
inputs isolates the board solve. It also lets us compare every hidden
laminate, body and board node at every exchange. A second set of checks
with the air advancing normally is needed because feedback can magnify
small differences.

The board now has one workspace for the duration of the coupled solve.
It holds the mesh areas, heat input, body and sink references, boundary
nodes and the sparse conduction pattern merged with the other couplings.
The pattern is checked on reuse. The moving temperatures, conductances
and radiative surroundings still enter each solve. A separate solve
starts afresh, which also lets a power, boundary or model change between
runs. PARDISO keeps its existing ownership and memory limits. The
numeric update reuses the symbolic ordering. Without PARDISO the same
workspace works with SciPy.

For larger boards, a few loops written in Python compile to native code
through the Numba runtime already used by the air solver. Each thread
owns whole rows of the sparse product or individual unknowns in a vector
update. The rows sum in the same order as SciPy. Residual norms and dot
products still use the ordinary board path. The correlations keep their
existing NumPy and SciPy implementation, avoiding any compiler cost.

## Board replay

The Altium QFN run takes 23 exchanges. Its first board solve uses the
correlations. The following 23 board solves, timed together, took 7.60 s.
Rebuilding the same sparse pattern cost 0.79 s. The 134 PARDISO back
substitutions took 2.98 s. The retained factor was built from the
correlations, although the first exchange changes the surface coefficients
to the conductances of the adjacent air cells.

| QFN replay | Board seconds | Back substitutions | Largest change at any unknown |
|---|---:|---:|---:|
| Original | 7.60 | 134 | Reference |
| Cache invariant terms and update the faces in place | 5.89 | 134 | 0 K |
| Refactor at the first exchange | 6.19 | 80 | 0.000051 K |
| Both with NumPy writing the diagonal directly | 4.46 | 80 | 0.000051 K |
| Both with compiled loops on the processor | 4.00 | 80 | 0.000051 K |

The extra numeric factorisation cost 0.17 s, included above. Both paths
use the same stopping tests. These first figures cover only the repeated
board solves on this input, excluding the initial board solve and the air.

The original board solver also took 1,007 back substitutions in 80
exchanges on the vented module. Each linear solve stayed under the
existing threshold of eight, so the factor from the correlations was kept
throughout. The same happened with 272 back substitutions on SEMI.

| Replayed GPU inputs | Board seconds before | Reuse and refactor | Back substitutions before → after | Largest change at any unknown |
|---|---:|---:|---:|---:|
| QFN Altium | 7.60 | 4.48 | 134 → 80 | 0.000051 K |
| SEMI still air | 28.97 | 13.20 | 272 → 75 | 0.000017 K |
| Vented module | 56.64 | 22.22 | 1,007 → 334 | 0.0000036 K |

Delaying the extra factorisation until exchange two saved five more
back substitutions on QFN. Delaying until exchange three on the vented
module instead cost eighteen. Switching at the change in boundary
condition gives both a gain without tuning to any one case.

## Native loops and working memory

The next version keeps just the original diagonal and the other entries
that change. One mutable copy holds all the merged values. The workspace
also holds the heat vector including any sunlight and three reusable
vectors for assembly. Temperatures on hidden sheets come from slices of
the solution. The result still owns its arrays.

On SEMI still air, this and compiled matrix and PCG loops reduced the
repeated solves to 10.96 s. Combining the radiation terms for a surface
in one compiled pass reduced them again to 9.09 s. Both used 75 back
substitutions and had the same largest change from the original solve
(0.000017 K). Of the 9.09 s, 6.19 s went to the linear solves, including
3.79 s to PARDISO back substitution. Updating the sparse matrix was down
to 0.17 s from 1.64 s. The timings include a first compilation of the
surface loop but exclude the initial solve, where the other loops first
run.

## Predicting a starting temperature

The vented module changes by nearly the same amount, in nearly the same
direction, at successive exchanges. A trial uses the last two converged
changes across all unknowns to estimate how fast this trend decays.
It fits one change by a multiple of the preceding one, clips the multiple
to the range 0 to 1, and uses it only when the projection captures at
least 80% of the squared change. A reversal, an unfinished solve or a new
starting value breaks the prediction. The outer air iteration still sees
only the fully solved temperatures. Its settling test and both board
stopping tests stay the same.

In the first compiled replay this cut the 80 vented exchanges from
19.21 s to 10.73 s with 166 back substitutions in place of 334. The
following runs use the prediction inside the solver and check every
unknown at each exchange. All of the board solves converged. The largest
heat imbalance was below 6 × 10⁻¹² W.

| Replayed GPU inputs | Original | With prediction and native loops | Back substitutions | Largest temperature change |
|---|---:|---:|---:|---:|
| QFN Altium | 7.60 s | 3.21 s | 134 → 67 | 0.000026 K |
| SEMI still air | 28.97 s | 7.68 s | 272 → 55 | 0.000017 K |
| Vented module | 56.64 s | 10.79 s | 1,007 → 166 | 0.0000043 K |

I compared this to fitting more of the history, fitting each node and
predicting the acceleration. Fitting two previous changes improved the
stack’s initial guesses. It put 69 of 78 within 0.001 K of the next
solution, up from 51. On QFN the same method increased the median
maximum starting error from 0.0126 K to 0.0190 K and one error grew
by a factor of twelve. These are errors in the proposed starting point.
Keeping the simple fit avoids extra history and that regression.

I also used two previous board responses to estimate the next change
from the new heat transferred by the air. With a further exchange
needed to collect the inputs, this put 70 of 77 stack starts within
0.001 K. It more than doubled the starting error on 23 of those 77
exchanges. On QFN and SEMI only one and two more starts respectively
fell within 0.001 K. The simpler fit remains in use.

## Reusing working arrays

Three changes reduce memory traffic. The compiled matrix product can
now form the residual in the same pass. The maximum temperature change
no longer needs a second temperature vector. The first PCG search
direction uses PARDISO’s own fresh output. The stopping criteria, dot
products and residual norms are unchanged.

| Replayed air | Original | Updated | Back substitutions | Largest change at any unknown |
|---|---:|---:|---:|---:|
| QFN Altium | 7.60 s | 3.25 s | 134 → 67 | 0.000026 K |
| SEMI still air | 28.97 s | 6.53 s | 272 → 55 | 0.000017 K |
| Vented module | 56.64 s | 9.53 s | 1,007 → 166 | 0.0000043 K |
| SEMI wind | 26.54 s | 16.74 s | 234 → 234 | 0 K |

The changes preserve every PCG step of the preceding version above.
The QFN timing includes the first compilation of a surface loop. Wind
keeps its original starting temperatures and factorisation policy. Its
234 back substitutions alone still take 12.14 s.

## Draft preview

Draft can stop after one coefficient update during an intermediate
exchange. A trial still finishing the linear solve tightly and making
every output map at those intermediate exchanges is the control here.
The preview skips that last refinement, heat routes, balance and maps
unused by the air solver. It keeps temperatures and sink heat flow.
Models with a stream, extra equations or held nodes retain the full
output calculation. Every preview reports itself unconverged. A final
solve always performs the full calculation.

The following experiment replays the original air boundaries. **Draft
can lose accuracy.** Differences here do not include feedback or any
change in air grid, air tolerance or number of exchanges.

| Replayed air | One update, full outputs | Preview | Back substitutions | Largest change from the original among intermediate unknowns | Largest change after full final solve |
|---|---:|---:|---:|---:|---:|
| SEMI still air | 6.50 s | 4.72 s | 70 → 49 | 0.00892 K | 0.0000161 K |
| QFN Altium | 1.90 s | 1.65 s | 46 → 45 | 0.01756 K | 0.0000502 K |

Both final solves converged with a heat imbalance below 5 × 10⁻¹² W.

## Feedback checks

The following end-to-end runs use `run_analysis` with the unmodified
meshing and air solver in fresh processes without a profiler. The first
comparison isolates the board workspace and first-exchange refactor.

As a repeatability check, the eight original runs instrumented to save
their inputs took the same number of exchanges as the baseline. The
largest change between these two original runs was 0.000039 K on the
vented module and 0.00000043 K on SEMI still air.

| RTX 5080 case | Before | After | Exchanges | Largest part or layer change | Largest relative change in rise |
|---|---:|---:|---:|---:|---:|
| QFN Altium | 17.35 s | 14.64 s | 23 → 23 | 0.0000023 K | 0.0000017% |
| SEMI still air | 47.84 s | 33.08 s | 26 → 26 | 0.0000043 K | 0.0000123% |
| Vented module | 136.17 s | 107.79 s | 80 → 80 | 0.0000109 K | 0.0000253% |

The checks cover every available board, junction and case temperature
per part, plus the hottest node on each copper layer. The relative
changes use each original rise above the ambient. The largest absolute
and relative changes can occur at different locations.

**Forced air needs a different choice.** In an experiment with the
numeric refactor, SEMI wind took 35.05 s compared with 45.67 s, but
the air settled after 26 exchanges instead of 23. The bottom copper
peak moved by 0.13251 K, or 0.911% of its rise. This exceeds both
acceptance limits in `solve-profile.md`. Standard and Fine keep the
original factorisation policy on forced flows and turn off the
extrapolation.

The second comparison includes the native loops and the predictor
where applicable. The wind tunnel uses only the changes to assembly,
memory use and native computation.

| RTX 5080 case | Original | After | Exchanges | Largest part or layer change | Largest relative change in rise |
|---|---:|---:|---:|---:|---:|
| QFN Altium | 17.35 s | 13.96 s | 23 → 23 | 0.00000041 K | 0.00000035% |
| SEMI still air | 47.84 s | 28.02 s | 26 → 26 | 0.0000011 K | 0.0000026% |
| SEMI wind | 45.67 s | 40.52 s | 23 → 23 | 1.1 × 10⁻¹³ K | 6.4 × 10⁻¹³% |
| Vented module | 136.17 s | 99.25 s | 80 → 80 | 0.000068 K | 0.000162% |
| Populated 15, original factorisation | 32.63 s | 31.68 s | 27 → 27 | 1.8 × 10⁻¹³ K | 2.1 × 10⁻¹³% |

**Open natural convection with several sources can also be sensitive.**
In a trial on Populated 15, changing the factorisation and predicting
the next starting temperatures reduced 32.63 s to 26.82 s. The number
of exchanges remained 27. The case temperature of M moved by 0.08460 K
or 0.1243% of its rise. Even matching the number of exchanges does not
guarantee an acceptable result. With only the extra numeric factorisation,
the change was 0.05970 K at M and 0.18571 K at one node. The control
above retains the original factorisation and starting values. A similar
experimental run on Sandbox moved the board under U2 by 0.00474 K and
one node by 0.01310 K. Both cases warrant the conservative choice.

## Switching modes

A board matrix factored with air-grid coefficients can remain in memory
for the next solve. Reusing it as a preconditioner for a new run’s
correlation matrix changed the starting board temperatures by as much
as 0.000074 K. These changes precede any feedback from the new run.
If a fresh correlation solve follows a numeric factorisation from solved
air, the board now keeps the ordering and refreshes the numbers.

In a paired test after a Draft preview this restored the initial
temperatures exactly at every unknown of four cases. On SEMI the new
correlation solve took 1.39 s down from 1.99 s. The same check on SEMI
wind took 1.02 s down from 1.20 s. The normal reuse of a correlation
factor after editing the power remains available.

A second guard applies to the first correlation solve of a sensitive
air run, even if the preceding run used only correlations. Here a
different matrix can have the same sparse structure. In that case the
solver keeps the ordering and factors the current values. An identical
matrix still reuses the numbers. Stable natural flows and standalone
correlation edits keep their old reuse policy.

I checked this through `run_analysis` on the processor using the JEDEC
test fixture with a local target of 1,200 triangles, 11,615
board unknowns, a 1.5 mm air cell and 2,088 cells on the board. The
50-iteration limit deliberately made these short transition tests.
The air had **not settled**, so these checks measure repeatability
only. An earlier 4 mm trial
missed the board completely and was discarded.

On a warm forced run at an ambient 3 K higher, a difference of
0.000000045 K in the first board solve grew to 0.02014 K at one
unknown. The reference started from the same air field and a released
factor. With the guard, every first and last board temperature matched
its reference exactly across seven checks. They included cold and warm
forced runs, ambient edits, a return to correlations, Draft to Fine,
Draft to forced and warm natural flow following forced air.

| First board solve, single runs | Before guard | With guard | New numerical factors with guard |
|---|---:|---:|---:|
| Forced warm, +3 K ambient | 50.7 ms | 28.7 ms | 1 |
| Forced warm, same conditions | 21.2 ms | 19.0 ms | 0 |
| Natural warm, +3 K ambient | 23.1 ms | 23.4 ms | 1 |
| Standalone correlations, ambient edit | 37.1 ms | 31.9 ms | 0 |

The small timing differences include run-to-run variation. The forced
warm run at the new ambient took 42.0 ms for the first board solve with
the factor and ordering both released.

### Live restarts

There is one important exception for an immediate live repeat of a
sensitive Standard run. The original SEMI wind simulation at 17 °C did
24 board solves with just one numerical factorisation. A second run
from the same air solution at 20 °C continued to use that first matrix
as its preconditioner. Reopening a saved result had always started
without the live factor. Unconditionally refreshing the first matrix
made the live run follow the reopened sequence instead.

With the ambient and both radiative surroundings up 3 K, the two
preliminary correlation solves differed by only 4.02 × 10⁻⁸ K at
the worst unknown. The original live run settled at 55.604 °C in
20 exchanges. Refreshing that matrix led to 55.031 °C in 26 exchanges.
This is why the comparison needs the same history as well as the same
air field.

Each successful sensitive Standard run can now carry a marker
identifying its own last factor. This marker owns no solver memory.
Only the matching live result with the same flow, precision and device
can start from that factor. An intervening correlation solve clears the
link and a deserialised marker cannot match by identity. On the SEMI
wind inputs, a stale marker gave a first board solution identical in
every bit to a fresh process.

## Regression checks

The combined board changes passed 198 tests, including the GUI and
worker-process checks. These cover closed forms, the sparse assembly
and solver, exposed areas, sunlight, bodies and heatsinks.
The exchange tests include a gap under a part, a one-layer board sharing
nodes across both faces, changing solved-air coefficients, a held edge,
hidden sheets, a trend reversal, edited powers and both linear solvers.
Ruff and ty both passed on the changed Python files.

A separate comparison covered fourteen small systems, each with six
changes of the boundary inputs. They included tiny boards, a changing
mix of solved and correlation faces, a warmed stream, solar heating,
scalar surroundings, fixed regions, thermal contacts, cold surroundings,
disabled radiation, secant radiation and a fully covered face. With the
original starting values and factorisation, every temperature, route,
air temperature and face coefficient compared exactly to the old solver.

The next focused run, including the revised sheet and laminate
assembly, the mode-change guard and the retained factor, passed all 61
tests. Switching after a Draft exchange on the four real boards above
again reproduced every temperature of a fresh correlation solve.

## Further performance experiments

The original board solver already used Intel MKL with parallel METIS
ordering and a two-level factorisation. I tried other
[PARDISO controls](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-2/pardiso-iparm-parameter.html)
on the first four SEMI wind exchanges. The solver performed 45 back
substitutions in every variant. With eight threads these averaged
59.5 ms. With twelve
they averaged 55.5 ms. With sixteen they averaged 53.0 ms, essentially
the 53.1 ms measured with the default. The stock factorisation was
also faster than classic MKL on this input, at 0.37 s versus 0.52 s.
Increasing the reordering effort for the classic solver took the back
substitutions up to 63.1 ms. Serial METIS order took 5.06 s instead of
1.67 s. A separate variable-block storage trial failed inside MKL.
The production solver retains its original settings.

I also tried reducing only the workers for back substitution. I kept
the same SEMI wind matrix, right-hand side and 20-worker factor, then
changed the [local thread limit](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/mkl-set-num-threads-local.html)
and restored it after each measurement. The apparent improvement from
49.4 ms to 25.6 ms with four workers was invalid. The returned correction
differed by as much as 13.05 K, without a solver error. Eight, twelve
and sixteen workers also failed. With the original 20 workers every
value matched.

FYTA leaves oneMKL's thread setting alone. An application embedding it
can change the limit on the calling thread. A retained factor now checks
the [worker limit](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-2/mkl-get-max-threads.html)
when the runtime exposes it. The same check applies to advance analysis.
A change requires a new analysis and factorisation. A new calling thread
with the same limit can still reuse the factor.

In a separate 165,050-unknown board check, moving a 20-worker solve to a
different thread with the same limit preserved both the retained factor
and all temperatures. Changing that thread's limit to four exceeded the
test's 14-second timeout without the guard. With the guard the result
matched a fresh four-worker solve at every node. The largest change from
the original 20-worker result was 1.23 × 10⁻¹² K and the imbalance was
1.49 × 10⁻¹³ W.

Another trial checked the first linear correction at each solved-air
exchange. If two in a row took at least two back substitutions, and
the numerical factor was at least five exchanges old, the next exchange
renewed it. This was combined with two fewer copies in PCG and an
identity check on a workspace’s immutable matrix pattern. We disabled
the extra factorisations for the wind tunnel.

| Original GPU input replay | Before this trial | With this trial | Back substitutions | Largest change from original |
|---|---:|---:|---:|---:|
| QFN Altium | 3.25 s | 2.77 s | 67 → 50 | 0.000026 K |
| SEMI still air | 6.53 s | 6.02 s | 55 → 44 | 0.000015 K |
| Vented module | 9.53 s | 8.09 s | 166 → 125 | 0.0000019 K |
| SEMI wind | 16.74 s | 16.25 s | 234 → 234 | 0 K |

All 152 exchanges reached their unchanged board stopping tests. The
largest heat imbalance was below 7 × 10⁻¹² W. These timings include
numeric factorisation. They exclude the initial solve, air work and
interaction between board and air.

A paired comparison isolated the refresh decision. Both variants used
the latest memory and mapping changes in successive fresh processes.
The 23 QFN exchanges took 2.83 s with the initial refresh alone and
2.58 s with later refreshes allowed. The same comparison on SEMI took
6.77 s and 5.91 s. On the vented module it took 9.68 s and 8.09 s.
The three pairs reproduced the back substitution counts above.

For a second check I let the original air solver and the accelerated
board exchange their temperatures normally. The runs included the
initial solve and the air, and used the original mesh build.

| RTX 5080 case | Original | Adaptive refresh | Exchanges | Largest part or layer change | Largest relative change in rise |
|---|---:|---:|---:|---:|---:|
| QFN Altium | 17.35 s | 13.05 s | 23 → 23 | 0.00000076 K | 0.00000051% |
| SEMI still air | 47.84 s | 26.79 s | 26 → 26 | 0.0000011 K | 0.0000028% |
| Vented module | 136.17 s | 101.23 s | 80 → 80 | 0.000017 K | 0.000025% |

On every board, the mesh coordinates and requested point indices matched
the original exactly. At any one board node the maximum final changes
were 0.0000042 K on QFN, 0.0000048 K on SEMI and 0.000020 K on the
vented module. The vented run took two seconds longer overall than
the earlier run with a predictor and just the first refresh. The paired replay above
shows the smaller board cost more clearly. The largest final heat
imbalance across these three runs was below 6 × 10⁻¹² W.

## Preparing the first solve

When the model already knows each diagonal’s place in the first matrix,
it can find the upper triangle for PARDISO without expanding a row
number for each nonzero. Each row’s entries run from the diagonal to
the end of the row. Accumulating the jumps over the lower triangle gives
the positions to gather. Where couplings alter the initial pattern or
a new analysis is required, the existing general calculation still works.

| Matrix | Preparing the original map | Using the known diagonal | Map memory before → after |
|---|---:|---:|---:|
| SEMI | 135 ms | 54 ms | 47.9 → 24.0 MB |
| SEMI wind | 158 ms | 56 ms | 47.9 → 24.0 MB |
| Vented module | 84 ms | 19 ms | 22.4 → 11.2 MB |
| Internal KiCad | 22 ms | 9 ms | 6.3 → 3.2 MB |

The timing runs from entry to the analysis routine until the call to
MKL’s symbolic analysis. The initial surface terms of a coupled run
now use the compiled pass even when the surroundings are a single
temperature. The five initial board solves, including the QFN case
which uses the general map calculation, matched every unknown exactly.
All 89 focused tests and the fourteen small-system comparisons passed.

## Fine board tolerance

At 0.0005 K, half the usual board tolerance, the original and accelerated
solvers reached the tighter test with the following times. These controlled
replays use the original air inputs so they test only the board’s response.
Fine end-to-end also changes the air grid and settling tests.

| Air input sequence | Original | Accelerated | Back substitutions | Largest change at any unknown |
|---|---:|---:|---:|---:|
| All 23 QFN Altium exchanges | 7.95 s | 2.51 s | 140 → 52 | 0.0000147 K |
| First 12 SEMI exchanges | 15.89 s | 3.83 s | 147 → 29 | 0.0000099 K |

## Without MKL

SciPy’s SuperLU previously factorised the board again at the start of
every exchange. In the stable cases the new workspace can keep its solve
function as a preconditioner. This lasts only for one air run. A different
pattern, an expensive correction or a memory limit prevents reuse. The
check allows 32 bytes per stored factor entry and applies the same
free-memory bound as PARDISO. A solver without a count of stored entries
takes the original path.

An isolated two-sheet plate test used fourteen changes of the supplied
air temperature and film coefficient. In each case the number of
factorisations, including the initial correlations, fell from 15 to 2.
With 13,788 unknowns this cut the fourteen exchanges from 0.923 s to
0.197 s. With 4,198 unknowns the time fell from 0.210 s to 0.040 s. The
largest change at any unknown was below 0.0000002 K. The test included
a 58-unknown plate and separate checks with no memory budget for reuse.

The JEDEC PowerPAD board has 271,224 unknowns. Its first three exchanges
on the recorded GPU inputs took 111.31 s with three factorisations.
Reusing a single factor brought this down to 38.83 s, of which just
0.70 s and 0.48 s went to exchanges two and three. No board unknown at
any step moved by more than 0.00000029 K compared with the control.
The heat imbalance stayed below 3.2 × 10⁻¹³ W. Both variants used
the same initial correlation solution, which took a further 39.39 s.
The factor had 291 million entries and passed the retention check at
an estimated 8,886 MiB against 37,703 MiB free.
With less free memory the solver may have to recreate the factor at
each exchange.

In the short public JEDEC check above, disabling MKL and comparing
SuperLU with and without reuse took the factor count from three to two
on a natural flow. The final temperatures differed by at most
0.000000039 K. A warm natural rerun made just one factor. Forced air
made all three with either setting and returned identical temperatures.
Fine after Draft also matched a fresh Fine run at every unknown.

### Ordering the SuperLU factor

The ordering and SuperLU’s symmetric mode need to be chosen together.
Using `MMD_AT_PLUS_A` alone while leaving symmetric mode off caused a
large regression. A two-sheet plate with 5,798 unknowns needed 2.36
million entries, up from 0.77 million, and its short run grew from 0.055 s
to 0.275 s. A stack with 14,827 unknowns needed 36.91 million instead of
5.27 million. Its solve time grew from 0.45 s to 18.88 s.

With `MMD_AT_PLUS_A` and `SymmetricMode=True` together the same
stack needed 3.36 million entries. The default pivot threshold stayed
in force. These are single initial factorisations, with both variants
on the same small systems.

| Matrix | Unknowns | Default | Symmetric mode and ordering | Million factor entries before → after |
|---|---:|---:|---:|---:|
| Body over a gap | 528 | 1.0 ms | 0.7 ms | 0.019 → 0.013 |
| Two sheets | 5,798 | 21.1 ms | 14.8 ms | 0.77 → 0.46 |
| Stack | 6,142 | 46.7 ms | 44.7 ms | 1.49 → 1.19 |
| Six sheets | 6,216 | 47.3 ms | 33.0 ms | 1.78 → 1.18 |
| Reduced JEDEC fixture | 11,615 | 261.8 ms | 140.1 ms | 5.10 → 3.00 |
| Larger stack | 14,827 | 207.6 ms | 131.0 ms | 5.27 → 3.36 |

The largest change at any unknown after the first linear solve was
1.29 × 10⁻¹² K. Lowering the pivot threshold offered inconsistent gains
and was rejected. With the threshold at zero the six-sheet case took
48.1 ms. The default ordering remains in use for fewer than 4,096 rows,
standalone correlations and the sensitive Standard and Fine boundaries.
On an eligible run a factorisation failure retries the ordinary path.

I repeated the short JEDEC test through `run_analysis` with MKL
disabled. The board had 11,615 unknowns. The 1.5 mm grid placed
2,088 cells in the board in Standard and 2,788 in Fine. The air reached
its 50-iteration limit in every run. These figures check the cost and
repeatability of the three board solves before that limit.

| CPU board, including initial correlations | Default | New | Factorisations | Largest change across all unknowns and solves |
|---|---:|---:|---:|---:|
| Standard | 0.550 s | 0.273 s | 2 | 4.76 × 10⁻¹³ K |
| Fine | 0.479 s | 0.272 s | 2 | 4.76 × 10⁻¹³ K |
| Forced, same solver in both runs | 0.676 s | 0.650 s | 3 | 0 K |

The first timed Standard run includes cold setup. The unchanged forced
path illustrates timing variation. Two focused regressions also checked
the options, the ordinary retry path and the sensitive-flow exclusion.

## Keeping sensitive flows on their reference path

The strict SEMI wind replay spent 11.99 of 16.45 CPU board seconds
in PARDISO back substitution. The surrounding conjugate gradient work
took a further 2.18 s. A separate line profile on the first four
exchanges found a mean of 3.52 ms for the sparse matrix product and
2.85 ms for updating all diagonal entries. Each back substitution took
about 50 ms. A faster inner loop therefore has less scope for a gain
than reducing the number of back substitutions, which can move the
wake in this case.

One trial used the diagonal and radiation workspaces during each
linear solve, after their values entered the system. They held the
search direction, its matrix product and the next preconditioned
residual. Each correction ran twice against the same right-hand side,
initial temperature, coefficient matrix and numeric factor. The two
paths alternated which went first. Times cover PCG in the first six
exchanges, excluding setup and the initial correlation solve.

| Recorded air inputs | Corrections | Back substitutions per path | PCG before → after | Time outside PARDISO before → after |
|---|---:|---:|---:|---:|
| SEMI wind | 17 | 65 | 3.817 → 3.682 s | 0.556 → 0.447 s |
| Populated board | 18 | 81 | 1.758 → 1.686 s | 0.232 → 0.177 s |

Every linear correction matched exactly, including its iteration count.
Every temperature at these exchanges also matched the original solver.
Time in the native routine itself changed by about 1%. That small
difference prompted a separate check of reusing just the matrix product
array, leaving PARDISO in charge of its own output.

The simpler check shared only the diagonal workspace with the sparse
matrix product. On SEMI wind the paired corrections took 3.969 s and
3.874 s. On the populated board they took 1.769 s and 1.756 s. All
35 corrections and all delivered temperatures remained identical. The
median saving per step outside PARDISO was 0.92 ms on SEMI wind and
0.43 ms on the populated board.

### Limiting updates to rows that can change

Hidden laminate sheets conduct heat but carry no changing surface losses.
Their rows stay in the equation and in every residual check. For boards
without additional equations the solver can omit their diagonal entries
from updates. An add-on can heat any row, so it still gets all of them.
The same shorter index list can reduce transfers to the graphics card.

On SEMI wind, 497,910 of 1,244,772 rows can have film terms. On the
populated board the count is 156,206 of 390,470. Timing just the sparse
updates across the six exchanges above, the times fell from 51.3 to
19.1 ms and from 14.6 to 6.0 ms respectively. Reusing the surface
temperature and cubic work arrays and delaying the first Anderson
history until the second step contributed further savings. Time outside
the linear solves went from 462 to 320 ms on SEMI wind and from 114 to
82 ms on the populated board.

The paired trials deliberately repeat each correction and time the
native calls separately. The total across both paths actually grew from
8.08 to 8.29 s and 3.60 to 3.65 s as the cost of those calls varied.
These short checks isolate the work that changed.

The same shorter diagonal is available to standalone correlations.
I recorded the exact linear answers in each initial solve and then
replayed the nonlinear iteration with the conduction matrix already
built. Each replay checked the sparse values, right-hand side and
starting temperatures at every step. The table shows median time over
four alternating repeats **excluding** linear solver time.

| Correlations input | Linear answers replayed | Full diagonal | Exposed rows | Of which sparse updates before → after |
|---|---:|---:|---:|---:|
| Populated board | 6 | 119.7 ms | 101.1 ms | 22.1 → 13.1 ms |
| SEMI wind | 5 | 330.9 ms | 288.9 ms | 53.5 → 38.2 ms |
| QFN Altium | 6 | 142.1 ms | 131.2 ms | 37.4 → 31.8 ms |

Every value checked at each step and every final temperature and heat
route matched exactly. These times measure the cost of assembly and
reporting on the CPU. The factorisation and triangular solves dominate
the full run on the larger boards.

### Strict replay after the assembly changes

I replayed all 23 SEMI wind exchanges after shortening the diagonal,
reusing just the matrix product array and streamlining surface and
history updates. Every one of the 1,244,772 unknowns at every exchange
matched the original solver exactly. The largest heat imbalance was
2.47 × 10⁻¹² W. Each version took the same 234 back substitutions.

| CPU time over 23 exchanges | Previous combined solver | Shorter updates | Also reusing the residual array |
|---|---:|---:|---:|
| Total | 16.445 s | 15.530 s | 14.913 s |
| PARDISO back substitution | 11.990 s | 12.050 s | 11.657 s |
| All other work | 4.455 s | 3.480 s | 3.256 s |
| Sparse matrix updates alone | 0.210 s | 0.066 s | 0.066 s |

All three runs used identical recorded air inputs. The back substitutions
were slightly slower in the second run, yet the total fell by 5.6%.
By the third run the total had fallen by 9.3%, including variation in
the time spent inside PARDISO. Time outside PARDISO's back substitutions
fell by 26.9%. The board equation and tolerances stayed the same.

I repeated the comparison across all 27 exchanges of the open
populated board. The CPU solved all 390,470 temperatures with the
original air inputs and produced an exact match at each exchange.
The largest imbalance was 4.06 × 10⁻¹³ W. Each run made the same
305 back substitutions. These measurements include a full report
on each exchange. They exclude the initial correlation solve.

| CPU work over 27 exchanges | Original | Reusing the workspace | Also reusing buffers and shortening updates |
|---|---:|---:|---:|
| Total | 11.084 s | 7.391 s | 6.898 s |
| PARDISO back substitution | 6.125 s | 5.914 s | 5.701 s |
| All other work | 4.958 s | 1.477 s | 1.198 s |
| Sparse matrix updates alone | 0.570 s | 0.058 s | 0.025 s |

In a six-exchange sample on this board the body cooling routine took
under a millisecond once the air supplied its conductance. The face
areas, fixed power, edge and body locations were already retained.
Most time now goes to solving the linear systems.

### Smaller loops and rounding

A first measurement suggested that unrolling the sparse product four
entries at a time could save over a millisecond on SEMI. That depended
on the order of the benchmark. Alternating the order gave the following
medians on the existing board matrices, with each variant writing to
the same preallocated array. The cold checks read the entire matrix's
value array before each timing.

| SEMI wind, milliseconds per product | Plain loop | Four at a time |
|---|---:|---:|
| Matrix product, 20 repeats | 2.767 | 2.503 |
| Matrix product, 12 cold repeats | 2.969 | 2.654 |
| Residual, 20 repeats | 2.942 | 2.919 |
| Residual, 12 cold repeats | 2.766 | 2.782 |

The residual had no consistent gain, so the short row loop stays.
A second trial cleared all three work arrays in a single compiled
pass. On SEMI it took 1.905 ms where ordinary array fills took
0.507 ms. On the populated board it took 0.631 ms against 0.174 ms.
Clearing the arrays separately is still faster.

For the radiation tangent, a literal cube inside a compiled loop changed
75,466 values on one SEMI face and 14,705 on a populated board face.
The compiler can implement a literal cube by two multiplications, which
round differently from array power. I excluded that version. The same
loop with the exponent passed as a floating-point argument matched
NumPy on both measured faces and on temperatures drawn between
15 K and 1,300 K on this computer. The median on SEMI was 0.188 ms
against 1.610 ms for NumPy. Splitting NumPy's calculation over four
workers took 0.646 ms and also gave identical values in this test.
The sensitive-flow path retains the original NumPy calculation.

The compatible-power trial tested a further 2,880,102 floating-point
temperatures on this host with no differing result. Its runtime check
compares 8,191 values with NumPy before using the compiled power on
eligible boundaries. A discrepancy or an unavailable compiler path
selects ordinary NumPy power. The probe checks this installation and
sample range. It cannot establish identical rounding for every value
on every platform.

The initial residual also benefits from an existing array. Over 18
alternating repetitions on SEMI, writing a fresh residual took a
median 3.29 ms. Writing to the already allocated tangent workspace
took 2.58 ms. The same comparison on the populated board gave 1.19
and 0.80 ms. The matrix product and residual need distinct arrays
because conjugate gradients uses both in the same iteration. A check
against the original solver covered fourteen small systems with six
boundary updates apiece. Temperatures, heat routes and convection
coefficients all matched exactly, including changing and scalar inputs,
unexposed faces, warming streams, fixed temperatures and tiny meshes.

### Sharing laminate coefficients in a CPU matrix product

Several hidden laminate sheets can have identical conductances. In a
trial I checked their row lengths, column positions, vertical connections
and every numerical value. Where all of these matched, one loop read the
in-plane conductances once and accumulated the result for two or three
sheets. Every sheet retained its own unknowns and order of summation.
This experiment also covered two separated sheets with the same material
and through-thickness resistance.

I ran both products at each call to the CPU solver, alternating which
went first. I also repeated the final residual to investigate ways to
sum the conductance. The table counts the resulting pairs and excludes
the initial correlations solve. These are times inside the products,
including repeated checks. They overstate the potential saving in a
normal run.

| Air inputs | Exchanges checked | Paired products | Ordinary | Shared coefficients |
|---|---:|---:|---:|---:|
| SEMI wind | 23 | 370 | 1.399 s | 1.056 s |
| Populated board | 27 | 461 | 0.429 s | 0.315 s |
| Vented module at 35% heat load | 10 selected | 193 | 0.325 s | 0.277 s |

Every product matched bitwise. Every board temperature matched the
reference at each exchange tested, including exchanges 98, 99 and 107
on the vented board. The [low heat load](#a-low-heat-load-changes-the-conclusion)
made those three exchanges particularly sensitive.

I also tried summing just the changing prefix of the sparse matrix and
retaining separate partial sums for its fixed suffix. It agreed in 4,032
random checks across eight buffer settings and in these board replays.
The order in which NumPy combines blocks is an implementation detail.
Relying on it would make the result sensitive to a future NumPy change,
so this version stays experimental.

## Card compatibility check

The air solver needs the temperatures of the board, bodies and
heatsinks, the heat into conducting heatsinks and the watched junction
temperatures. It does not need a new heat route report, gap heat flow,
face maps or hidden sheet arrays after every board solve. The coupled
driver can ask for those diagnostics once, after the final exchange.
It retains that solve's exact coefficients and temperatures until
the report is complete. There is no extra solve. A later exchange
discards the previous report before reusing its work arrays. The guard
also rejects a Draft preview as a final result.

The card solver checks the residual of the full double precision
equation on the CPU. Once that check passes the requested tight
tolerance, the heat balance can use the sum of that same residual.
This only applies to the same matrix, right-hand side and returned
temperature vector. Only the scalar survives the check. The matrix
sum and uniform correction remain unchanged. A new solve, an early
return on a copied starting temperature or an unsuccessful card step
keeps the ordinary balance calculation.

I replayed the original air boundaries on three independent GPU board
solvers, rotating which ran first. Each used the same card and solver
settings. The first column computes the report every exchange. The
second only computes the full report for the final result. The third
also uses the residual buffer, the checked scalar and the compatible
power routine. The totals cover the repeated board solves, including
the final report. They exclude GPU setup, the initial correlation
solve and advancing the air.

| Board on RTX 5080 | Every report | Last report | Combined | Saving |
|---|---:|---:|---:|---:|
| QFN Altium, 23 exchanges | 1.072 s | 0.993 s | 0.880 s | 17.9% |
| SEMI still air, 26 exchanges | 3.641 s | 3.372 s | 3.003 s | 17.5% |

Time in the reporting routine itself fell from 68.7 to 2.7 ms on
QFN and from 298.4 to 12.5 ms on SEMI. The combined path avoided
22 and 19 repeated residual calculations respectively. All 49 exchanges
agreed at every unknown and every temperature monitored by the air
solver. The final heat routes and balance, part and heatsink values,
face coefficient maps and hidden sheets were identical across all
three variants. The larger final heat imbalance was 4.60 × 10⁻¹² W.
Tests also deliberately overwrote the scratch array after verification
and changed the matrix, right-hand side and starting temperatures
between solves. No old residual entered the later equation.

The combined exchange and coupling run passed 131 tests. These included
the card board solver on actual hardware, quality modes, previews,
warm starts, factor retention, mesh patterns and closed-form checks.

### Summing the matrix while the card is busy

Closing the heat balance requires the sum of all the current matrix
entries. The host can read those entries while the graphics card is
solving the same system. For a likely final correction on at least
200,000 unknowns, I moved this one NumPy sum to the existing pool of
CPU workers. The main thread waits for it before the matrix can be
reused, including when the card rejects a result. If the worker and
caller have different NumPy buffer sizes, the caller makes the sum
itself to preserve the reduction order.

I alternated the order of two independent board solvers during a
replay with the newer GPU loop. The baseline in this table therefore
differs from the earlier combined timings. Both versions already
defer reports and reuse the checked residual. Times cover only the
repeated board solves.

| Board | Sum after card | Overlap | Saving | Sums reused |
|---|---:|---:|---:|---:|
| QFN Altium | 0.853 s | 0.782 s | 8.3% | 22 of 23 |
| SEMI still air | 2.883 s | 2.750 s | 4.6% | 19 of 26 |

Closing the balance took 102 → 27 ms on QFN and 356 → 151 ms on
SEMI. Concurrent reads also made the linear steps slightly slower,
by 13 ms and 53 ms respectively. All unknowns, convergence decisions
and final heat routes matched exactly across the 49 exchanges.

## Switching the board solver late

I checked whether a faster board solver could safely take over after
the air had already developed. I saved the original temperatures and
air fields at each exchange. The unchanged prefix supplies the same
boundary values and the same history for the stopping tests. From the
switch onwards the original solver and the trial each evolve their own
temperatures. All air iterations in the trial after the switch run on
the graphics card with normal feedback. These are accuracy checks.
Saving and recovering the intermediate states makes them unsuitable
for timing.

On SEMI wind, replaying the original board temperatures reproduced every
input to the board exactly, including when restarting the air at 15.
The comparison below changes only the board solver, from the retained
CPU factor to GPU conjugate gradients at the indicated exchange. Each
cell is the largest difference at any board unknown in kelvin.

| Card from exchange | At the switch | Two exchanges later | Three exchanges later | At the original stop, exchange 23 |
|---|---:|---:|---:|---:|
| 15 | 0.00000520 | 0.000137 | 0.01456 | 0.77765 |
| 20 | 0.00000264 | 0.001932 | 0.06301 | 0.06301 |

The first trial still had not settled at 28. The second settled at
23, as in the original. Its watched temperatures moved by as much as
0.0344 K. Starting a faster solver late in this wake is still a risk
to Standard accuracy.

Next I returned to the **original CPU factor after just one changed
exchange**. The initial CPU board was identical in both checks. A
single ordinary GPU board solve at 20 still produced a 0.06309 K
board difference at 23. The largest change in the final temperature
field of the air calculation was 1.568 K. Changing only exchange 15
gave a 0.56845 K board difference at 23. By 28 the trial still had
not settled. Once this wake had moved, changing the board solver back
did little to recover it.

### A board with many heat sources

On the populated board with 15 packages, replaying the original
temperatures and restarting the air at 17 reproduced every subsequent
board input and final air field exactly. From that same state I
allowed the ordinary card board solver to take over. Both trials
settled at 27, the same exchange as the original.

| Card from exchange | Maximum final board change | Maximum final air temperature change |
|---:|---:|---:|
| 17 | 0.00000979 K | 0.26468 K |
| 23 | 0.00000631 K | 0.000258 K |

Watching only the board temperatures would have hidden a much larger
difference in the air in the first trial.

### A warmer stack

On the vented module at 52 °C ambient, the strict run took 103
exchanges. The first board solve matched at all 573,000 unknowns.
Restarting at exchange 97 with the original board temperatures
reproduced every final velocity, pressure and air temperature exactly.
The board first moved less than 0.05 K at exchange 100. The velocity
test still prevented the coupled solve from stopping.

| Exchange | Maximum board and body change | Normalised velocity change | Air converged |
|---:|---:|---:|---|
| 100 | 0.04961 K | 1.854 × 10⁻⁵ | No |
| 101 | 0.04758 K | 1.047 × 10⁻⁵ | No |
| 102 | 0.04565 K | 1.980 × 10⁻⁵ | No |
| 103 | 0.04379 K | 8.402 × 10⁻⁶ | Yes |

The mass and temperature changes met the 10⁻⁵ air tolerance each
time. Switching to the card at 99 or 101 also stopped at 103, with
maximum board changes of 0.0000459 K and 0.0000457 K respectively.
The last air solve took 25 iterations in both trials and 22 in the
strict run. One air test near its threshold can change the number of
iterations even when the temperatures agree closely.

Three other trials stopped at 101. One switched to the card at 75.
One made a new CPU factor at 97. One switched to the card only from
92 to 97 and restored the original CPU factor at 98. Each board was
within 0.000082 K of the strict board at 101. The strict board then
moved a further 0.08944 K at one unknown by 103. That puts the final
disagreement above 0.08935 K in all three trials. The maximum final
air temperature difference was about 0.0932 K. Returning to the
original factor did not restore the original air trajectory.

### A card solve inside CPU conjugate gradients

Another experiment keeps the CPU correlation solve and the outer CPU
conjugate gradient iteration unchanged. The matrix factored on the
first solve stays fixed. In the control, MKL applies that factor to
each residual. In the trial, the graphics card solves that same
fixed equation afresh for each residual. This costs several dozen
inner iterations. Their cost and accuracy determine whether it is
worth pursuing.

I timed the first residual of the first correction at two exchanges
on each board. The card columns show the median of two applications
with a relative target of 10⁻¹³. The CPU column uses six applications.
The card timings include the input and output transfers. They exclude
building the hierarchy, calculating the target from the input norm
and checking the true residual afterwards.

| First residual, milliseconds | MKL | GPU, groups of three | GPU, conditional loop and sliced coarse matrices | Also slicing the fixed fine matrix | Inner iterations |
|---|---:|---:|---:|---:|---:|
| SEMI wind, exchange 1 | 54.84 | 86.79 | 74.84 | 74.78 | 46 |
| SEMI wind, exchange 20 | 54.38 | 91.08 | 82.96 | 82.83 | 51 |
| Vented module at 52 °C, exchange 1 | 41.10 | 36.67 | 25.19 | 24.83 | 33 |
| Vented module at 52 °C, exchange 102 | 40.09 | 28.25 | 25.48 | 25.03 | 33 |

The last version also clears its initial guess on the card. Building
its hierarchy took 0.68 s on SEMI and 0.34 s on the module. Checking
the resulting vectors against the held CPU matrix gave relative
residuals up to 8.4 × 10⁻¹². Rounding can leave a larger true residual
than the recursively updated one even at a target of 2 × 10⁻¹⁵.

I then timed the entire first correction, including the outer CPU
iteration. The original and trial used the same number of outer steps.
These short comparisons come from one run per correction.

| Case | Outer steps | CPU | Nested solve | Largest temperature change |
|---|---:|---:|---:|---:|
| SEMI wind, exchange 1 | 3 | 211 ms | 268 ms | 2.50 × 10⁻¹² K |
| SEMI wind, exchange 20 | 5 | 358 ms | 477 ms | 4.36 × 10⁻¹³ K |
| Warm module, exchange 1 | 5 | 210 ms | 142 ms | 2.85 × 10⁻¹⁴ K |
| Warm module, exchange 102 | 3 | 129 ms | 90 ms | 2.85 × 10⁻¹⁴ K |

The wind case is slower even with the inner target loosened to
10⁻¹⁰ on the first right-hand side, at 59.2 ms for one application.
On the warm module the last two exchanges used 20 inner solves.
With live feedback every final velocity, pressure and temperature
in the air matched exactly. All board temperatures were within
5.55 × 10⁻¹³ K.

The full 52 °C trial used a private copy of the original matrix values
and the existing double precision card solver. It verifies each
preconditioning vector against that original matrix on the host,
requiring a true relative residual of at most 10⁻⁹. The usual CPU
factor remains available if a vector fails, the factor changes, or
the card runs short of memory.

| Vented module at 52 °C | Original CPU preconditioner | Card preconditioner |
|---|---:|---:|
| Analysis time | 73.19 s | 61.09 s |
| Board exchanges | 103 | 103 |
| Air iterations | 2,572 | 2,572 |
| Final heat imbalance | 5.93 × 10⁻¹² W | 5.87 × 10⁻¹² W |

All 1,308 card applications succeeded, taking 43,205 inner steps.
The repeated board solves took 43.76 s. The initial CPU board matched
exactly. Across all 103 later board fields the largest change at any
unknown was 1.36 × 10⁻¹² K, and the final field was within
8.11 × 10⁻¹³ K. Each final air velocity component, pressure and
temperature matched exactly. Both runs used live air on the card.
The table uses the analysis timer inside FYTA and excludes saving
the fields. These are separate single trials with warm caches. The
observed reduction was 16.5%. The previous direct card solve could
change this case's stopping point, so this experiment keeps the
original outer conjugate gradients and their stopping criteria.

### Avoiding the original factorisation

In a second prototype the card also solves the very first system
to a relative target of 10⁻¹³. This allows the CPU to skip both the
symbolic analysis and the numerical factorisation. It also allows
the whole workspace to be discarded at the end of this particular
coupled run. The first board and preconditioning vectors still have
to pass the original matrix check. Each later CPU correction is also
checked against the current matrix with the ordinary outer tolerance.
If a check fails or the initial matrix becomes a poor preconditioner,
the host takes over.

On the warm module the first three boards, including the seed, used
39 card applications and no CPU factorisation. The largest difference
was 3.98 × 10⁻¹³ K. This was a short check. The separate 103-exchange
trial above retained the original CPU seed.

### Reducing the cost of the inner iterations

The inner conjugate gradients use double precision for the original
matrix, solution, residual and all dot products. I tried single
precision for the multigrid cycle that produces a search direction.
The interpolation, restriction and coarse matrices are still built in
double precision. The single precision arrays are private to that
cycle. This can change rounding and the iteration count. The outer
board and air tolerances stay the same.

One separate idea was to solve all the layers at each planar node
together. I extracted small principal blocks of the full matrix,
with one row per layer, including the hidden laminate sheets. I used
Cholesky factors in double precision to invert each block once. A
diagonal shift of half any deficit in row dominance bounds the
eigenvalues of the damped block Jacobi iteration. The local inverses
matched direct inverses at the three sampled nodes to within 10⁻⁶
relative error after conversion to single precision.

I also tried removing the hidden sheets from just the preconditioner.
A matrix P copies the copper and component unknowns and linearly
interpolates hidden temperatures between neighbouring copper sheets.
The reduced matrix Pᵀ A P retains the in-plane spreading. A local
inverse acts on the hidden residual left out of that reduced space.
The original fine matrix A is still used in every inner CG step.
Applying the reduced matrix to a test vector agreed with applying
the three factors separately to within 2.5 × 10⁻¹⁶ in relative norm.

These checks counted inner iterations for the first board and the
first air correction. The point smoother used 1.70 in the numerator
of its row scaling, keeping the original 1.35 in the interpolation.
Both columns in each cell use the same relative target of 10⁻¹³.

| Case | Point Jacobi | Best tested layer block | Best tested reduction |
|---|---:|---:|---:|
| Vented module at 52 °C | 27 / 29 | 27 / 29 | 60 / 63 |
| SEMI wind | 42 / 42 | 43 / 42 | First solve exceeded 180 steps |

The reduction took the module from 573,000 to 286,540 rows, but
the nonzero count only fell from 5.025 to 5.014 million. On SEMI
the row count fell from 1,244,772 to 497,910. All three tested
weights on the hidden correction failed the iteration limit there.
Neither the extra block operations nor the reduction looks worthwhile.

### Time for one preconditioner application

These measurements use the first residual of the specified exchange.
They rotate the order of the implementations and report the median of
three applications on the module and five on each of the other boards.
The CPU already has its factor. The card already has its multigrid
hierarchy. The card times include the transfers, norm calculation and
verification against the original double precision matrix on the CPU.
The mixed version uses single precision only in the multigrid cycle.

| Board | Exchange | CPU factor | Card, double | Card, mixed |
|---|---:|---:|---:|---:|
| Vented module at 52 °C | 1 | 33.75 ms | 26.81 ms | 21.66 ms |
| Vented module at 52 °C | 102 | 33.68 ms | 26.71 ms | 21.54 ms |
| Populated | 1 | 19.33 ms | 17.91 ms | 14.38 ms |
| Populated | 26 | 18.81 ms | 18.02 ms | 14.59 ms |
| SEMI wind | 1 | 48.07 ms | 79.69 ms | 62.89 ms |
| SEMI wind | 20 | 46.56 ms | 86.68 ms | 68.15 ms |

On these six corrections the mixed and double versions took the same
number of inner and outer iterations. The largest difference in the
mixed board solution from the ordinary CPU correction was 1.84 × 10⁻¹² K.
Card allocations fell from 264 to 201 MB on the module, 180 to 137 MB
on Populated and 550 to 420 MB on SEMI wind. Even with this saving
SEMI wind was faster on the CPU.

Another trial checked for identical sparse rows on successive hidden
laminate sheets and used one set of coefficients for all three. It
retained the original order of operations and matched all tested output
bits. On the CPU the median matrix product over 18 trials fell from
0.560 to 0.337 ms on Populated and from 3.191 to 2.248 ms on SEMI wind.
The initial checks cost 2.27 and 8.07 ms respectively. The benefit
varied on the card. The first mixed application on SEMI wind went from
62.89 to 60.24 ms, but the complete correction at exchange 20 went
from 382.61 to 392.62 ms. This specialisation remains experimental.

### A low heat load changes the conclusion

At 35% of the vented module's heat load, keeping the CPU seed and using
the double precision card preconditioner shortened a live analysis from
83.49 to 72.20 s. The final temperatures failed the accuracy check.

| Vented module, 35% heat load | CPU factor | Card preconditioner |
|---|---:|---:|
| Board exchanges | 107 | 111 |
| Air iterations | 2,674 | 2,768 |
| Hottest reported temperature | 61.526 °C | 61.609 °C |
| Final heat imbalance | 2.81 × 10⁻¹² W | 2.68 × 10⁻¹² W |

Both runs reached convergence. The largest part temperature difference
was 0.08320 K. The largest differences across the full board and air
fields were 0.08528 and 0.08843 K respectively. A small heat imbalance
and a successful check of each linear solve are insufficient to assert
the same coupled result. This preconditioner is experimental.

### One rounding change, four extra exchanges

To diagnose the low-load result I recorded the complete input and output
of every air exchange and the board temperatures from both runs. Each
capture exactly reproduced its original final air velocities, pressure,
temperature, board change history and iteration counts.

The air entering exchange 99 was identical. The stack above the board
supplies the temperature of the next board's underside. At one patch
that temperature was 51.41261078297742 °C in the CPU calculation. The
card preconditioner made it 7.10543 × 10⁻¹⁴ K lower, ten representable
double precision steps. On air iteration 11 the source in that cell
was **exactly halfway between adjacent single precision numbers** before
the conversion used by the air solver. The original calculation rounded
up and the new one down.

I replayed the original air solve and changed just that one source on
that one iteration. The resulting velocities, pressure and temperatures
were identical at every cell to the card preconditioner run. Lowering
only that patch temperature by one double precision step also reproduced
it. Raising the temperature by one step retained all the original values.
Replaying the earlier card boards and repeating board 98 with the original
CPU factor recovered the entire reference air field at exchange 99.

| Matched exchange | Largest board difference | Largest air temperature difference |
|---|---:|---:|
| 98 | 2.78 × 10⁻¹³ K | 0 K |
| 99 | 1.08 × 10⁻⁶ K | 2.29 × 10⁻⁵ K |
| 107 | 6.83 × 10⁻⁶ K | 9.54 × 10⁻⁵ K |

At exchange 107, the reference air velocity change fell to 0.875 times
its tolerance after 24 iterations. In the other run it reached a minimum
of 1.438 times its tolerance in that exchange. The board kept warming
for four more exchanges before the air met its stopping test. That extra
time spent iterating explains almost all of the final 0.08528 K shift.

I then restored the CPU factor at board 98 and let the coupled run
finish normally. The first 97 boards used the recorded preconditioned
solution. At every subsequent exchange the entire air field matched the
CPU run, including the velocities and pressure. It converged at 107.
The final difference at any board unknown was 2.49 × 10⁻¹³ K.

Could a test for near rounding changes trigger a repeat only where
necessary? I recorded every direct energy source influenced by a
prescribed temperature. I also checked the prescribed temperature
itself and the first iteration's advection limiter. For each source
I measured its distance to the nearest single precision midpoint,
expressed as a change in its driving temperature. The instrumented
solver reproduced every captured air field.

The largest actual boundary change through the start of exchange 99
was 3.34 × 10⁻¹³ K. Allowing a margin of 4 × 10⁻¹³ K flagged 14 of the
first 99 exchanges. Increasing it to 10⁻¹² K flagged 42. At the observed
mean of 0.48 s per CPU repeat that would cost roughly 7 or 20 seconds,
plus the cost of detecting the event and repeating part of the air solve.
The measured saving before corrections was 11.3 s. The observed maximum
in this case provides no safe bound on a different board. The trial
therefore does not justify using this preconditioner on sensitive flows.

## Mixed precision on the direct GPU board path

The direct card solver is useful for simpler natural flows. I tested
the same mixed multigrid cycle there on boards with one heat source
and no stack. The system matrix, conjugate gradient vectors, dot
products and final host check still use double precision. The trial
also increased the damping numerator from 1.35 to 1.70 for the
multigrid sweeps. The interpolation was unchanged.

Each cell of the timing table gives double precision then the mixed
trial. These are single, fresh-process Standard runs with warm compiler
caches. I ran the double version first for QFN and second for SEMI. Both
ran the board and air on the graphics card, with column packing on the
card for both. The board solve time below counts the calls to the card
linear solver inside FYTA. It excludes the initial setup, assembly and
host verification, which the analysis time includes.

| Measurement | QFN Altium | SEMI natural |
|---|---:|---:|
| Full analysis | 3.706 → 3.601 s | 8.806 → 8.374 s |
| Card linear solves | 0.312 → 0.247 s | 1.200 → 0.935 s |
| Inner iterations | 362 → 327 | 622 → 592 |
| Card allocation for the board | 190 → 148 MB | 556 → 426 MB |
| Exchanges in each run | 23 | 26 |
| Air iterations in each run | 575 | 650 |

| Largest difference from the double run | QFN Altium | SEMI natural |
|---|---:|---:|
| Part temperatures and layer maxima | 9.45 × 10⁻⁸ K | 4.02 × 10⁻⁷ K |
| All board nodes | 5.22 × 10⁻⁶ K | 2.22 × 10⁻⁶ K |
| All air temperatures | 0.00799 K | 0.000090 K |

The small differences on the board do not imply identical flow.
For the QFN, the largest air velocity component change was
7.64 × 10⁻⁵ m/s. Both runs on each board reached the same stopping
condition. The largest heat imbalance was below 5.3 × 10⁻¹² W.

A follow-up version shares the conjugate gradient product array with
the mixed cycle's input and returned direction. Those values are used
in sequence. This lowered the allocation to 142 MB on QFN and 411 MB
on SEMI. I repeated both full comparisons with this change. Every
saved nodal temperature, velocity, pressure, air temperature and
exchange history value was bitwise identical to its counterpart in
the runs with separate buffers.

### Separating relaxation from precision

I also ran each change on its own. These are fresh processes, again in
opposite order on the two boards. Each time pair gives the QFN first
and SEMI second. The full times include the work inside
`run_analysis`, as measured by the profiler.

| Multigrid cycle | PCG steps | Card linear solves | Full analysis |
|---|---:|---:|---:|
| Double, 1.35 | 362 / 622 | 0.322 / 1.216 s | 3.530 / 8.773 s |
| Double, 1.70 | 327 / 594 | 0.301 / 1.187 s | 3.559 / 8.844 s |
| Mixed, 1.35 | 362 / 638 | 0.266 / 1.016 s | 3.545 / 8.568 s |
| Mixed, 1.70 | 327 / 592 | 0.250 / 0.964 s | 3.480 / 8.461 s |

The stronger relaxation saved steps. On its own it made both complete
analyses slightly slower in this trial. Single precision reduced the
time per step, even where SEMI needed extra steps. Combining the two
changes gave the shortest linear solve and full analysis on each
board. The setup cost varied by 67 ms on QFN and 169 ms on SEMI,
so small differences between complete runs need repeated timings.

The air settled after the same number of iterations in every run.
Compared with the double 1.35 calculation, the largest changes across
these six variants were 0.00000206 K in reported temperatures,
0.00000522 K in board nodes and 0.00823 K in air temperatures.
The largest heat imbalance was below 6.1 × 10⁻¹² W.

### Varying heat load and flow

I compared the original double 1.35 cycle with mixed 1.70, changing
one condition per pair. Each row is one full comparison. The first
two use Standard with natural convection. The last two deliberately
force the mixed cycle where the automatic selection excludes it.
Both runs in each pair used the same air settings.

| Case | Full analysis | Exchanges / air iterations | Largest reported change | Largest board node change | Largest air temperature change |
|---|---:|---:|---:|---:|---:|
| QFN at 35% heat load | 3.510 → 3.259 s | 23 / 575 | 3.38 × 10⁻⁷ K | 7.91 × 10⁻⁷ K | 0.000214 K |
| SEMI at 135% heat load | 8.860 → 8.381 s | 26 / 650 | 4.50 × 10⁻⁷ K | 5.22 × 10⁻⁶ K | 0.000329 K |
| QFN, Fine | 4.339 → 4.285 s | 28 / 700 | 0.000050 K | 0.000049 K | 0.314 K |
| SEMI wind, Draft, reduced accuracy | 5.058 → 4.948 s | 10 / 120 | 0.2884 K | 0.3069 K | 15.28 K |

All eight runs settled. The wind calculation changed substantially
for a saving of 0.11 s. On Fine, the relatively small board changes
hid a larger movement in the air. These tests support retaining the
double precision multigrid cycle in both cases. The Draft row measures
the effect of changing only the linear solver within Draft. It does
not measure Draft's overall difference from Standard.

### Cost of the repeated board updates

I timed the mixed 1.70 solver before combining its dot products or
changing its host transfers. This run starts the clock after the first
board solution, with the hierarchy already on the card. The timers
overlap. In particular the transfer back is part of the card time.

| Part of the calculation | QFN, 23 exchanges | SEMI natural, 26 exchanges |
|---|---:|---:|
| All repeated board work | 799 ms | 2,442 ms |
| Linear solutions and checks | 451 ms | 1,531 ms |
| Card graph and vector transfers | 229 ms | 885 ms |
| Of which returning the answer | 49 ms | 134 ms |
| Host sparse residuals | 136 ms | 421 ms |
| Refreshing the card matrix | 31 ms | 48 ms |
| Assembling the sparse matrix values | 49 ms | 60 ms |

On one QFN correction and five SEMI corrections the initial temperature
already passed the tight residual test. The solver returned an independent
copy. The host check still referred to the input, so the heat balance
repeated the entire sparse product. The check can follow that exact
copy. It still requires the same matrix, right-hand side and unmodified
residual. Only the summed heat imbalance survives the next assembly.

### Combining sparse products and dot products

Three PCG reductions can read their inputs while the solver is already
forming the vectors. The last multigrid sweep forms the dot product of
the residual and its correction. Multiplication by the current matrix
forms the product with the search direction. Updating the residual
forms its squared norm. Each long row is ready before the block that
uses its value. Every row contributes in the same lane and the sums
retain their original order, even in a partly occupied block.

I compared the original graph, two combined reductions and all three,
rotating the order of the three implementations. The medians below
cover 12 solves per target and version, including transfers. The
targets are fractions of the initial residual, for benchmarking a
single correction on a recorded matrix. They do not change the board
solver's tolerances.

| Board and multigrid cycle | Target | Original | Two reductions | Three reductions |
|---|---:|---:|---:|---:|
| QFN, double | 10⁻⁴ | 8.495 ms | 8.286 ms | 8.180 ms |
| QFN, double | 10⁻¹¹ | 20.017 ms | 19.597 ms | 19.350 ms |
| QFN, mixed | 10⁻⁴ | 6.330 ms | 6.185 ms | 6.132 ms |
| QFN, mixed | 10⁻¹¹ | 13.861 ms | 13.777 ms | 13.351 ms |
| SEMI, double | 10⁻⁴ | 23.114 ms | 22.345 ms | 22.145 ms |
| SEMI, double | 10⁻¹¹ | 64.010 ms | 62.002 ms | 61.040 ms |
| SEMI, mixed | 10⁻⁴ | 18.623 ms | 17.895 ms | 17.799 ms |
| SEMI, mixed | 10⁻¹¹ | 46.377 ms | 44.140 ms | 43.931 ms |

Including three additional solves per case to check a changed
diagonal and another right-hand side, all 108 checks reproduced
every solution value, iteration count and all seven PCG state values
bit for bit. A separate check used the fixed batches of iterations on
QFN for cards without conditional graphs.

I tried replacing both finest-grid sweeps by adding a diagonal
correction directly to the coarse result. The first SEMI correction
needed 35 steps instead of 21. Seven weights spanning 0.45 to 4.8 all
needed at least 35 steps. Adding a second local sweep reduced the best
count to 30, still above the original 21. On QFN the initial trial
needed 27 steps in place of 16. I kept the symmetric sweeps.

### Returning the answer to the host

The host checks each candidate against the original sparse matrix.
That requires transferring a complete double precision vector back
to the CPU. I compared independent NumPy allocations, a reusable
buffer and independent arrays backed by page-locked host memory.
The card can write directly to the latter. The measurements below
are medians over 32 transfers, rotating the order. Each includes the
wait for completion.

| Return path | QFN, 456,208 values | SEMI, 1,244,772 values |
|---|---:|---:|
| New NumPy array | 0.986 ms | 2.689 ms |
| Reuse an ordinary array | 0.512 ms | 1.333 ms |
| Reuse a page-locked array | 0.136 ms | 0.334 ms |
| Reuse page-locked storage, then copy the answer | 1.071 ms | 2.917 ms |
| Separate page-locked array per answer | 0.156 ms | 0.394 ms |

Reusing the same storage would let a later solve overwrite an earlier
answer. Making a copy cost more than the original transfer. The trial
therefore asks for separate page-locked storage for each answer,
limited to two outstanding arrays of at most 32 MiB each per solver.
If two answers are still in use, the result is larger, or the
allocation fails, an ordinary transfer remains available. A QFN check
retained three answers past further solves and the release of cached
memory. All three kept their original bits in both precision modes.

With the three combined reductions in both versions, the median times
for a complete card correction were as follows. Each pair compares an
ordinary transfer with the bounded page-locked transfer. The order
rotated over 12 corrections per target, board and precision.

| Board and cycle | Target 10⁻⁴ | Target 10⁻¹¹ |
|---|---:|---:|
| QFN, double | 8.325 → 7.624 ms | 19.273 → 18.574 ms |
| QFN, mixed | 6.089 → 5.413 ms | 13.385 → 12.689 ms |
| SEMI, double | 22.025 → 19.988 ms | 60.851 → 58.806 ms |
| SEMI, mixed | 17.665 → 15.654 ms | 43.776 → 41.793 ms |

All 108 checks, including three other corrections per board and
precision, matched bit for bit. Both complete Standard feedback runs
reproduced the reference board temperatures, air fields, exchange
histories and stopping decisions. QFN used the faster transfer on 49
of 55 answers and SEMI on 53 of 59. A third variant also pinned a
separate copy of the input residual.

| Board and measurement | Ordinary | Answers pinned | Both directions |
|---|---:|---:|---:|
| QFN, card solver | 236 ms | 197 ms | 187 ms |
| QFN, repeated board work | 741 ms | 714 ms | 720 ms |
| QFN, full analysis | 3.563 s | 3.419 s | 3.724 s |
| SEMI, card solver | 946 ms | 801 ms | 754 ms |
| SEMI, repeated board work | 2.724 s | 2.572 s | 2.388 s |
| SEMI, full analysis | 9.637 s | 9.192 s | 8.410 s |

The first board's time varied by as much as 0.52 s between runs, so
the whole-run differences in this single comparison include substantial
variation outside the transfers. Pinning the return only improved both
boards' repeated work. Pinning the input as well cost another 10 MB on
SEMI and did not improve QFN's repeated board time. The return alone
is the better supported change.

## How far can Draft loosen its intermediate solves?

**Draft has reduced accuracy.** Its intermediate pass normally reduces
the linear residual to 1% of its starting value, or to the absolute
target if that is reached first. I tried 2%, 3%, 5% and 10%, plus two
delayed schedules. These keep the first pass at 1%, use 2% on the second
and allow either 5% or 10% thereafter. I left the initial board and the
full final solve unchanged.

The first comparison gave all seven variants identical air conditions
from the 1% run. Each trajectory kept its own previous temperatures.
I rotated the trial order on intermediate passes. The times include all
those passes and the final full board solve, excluding the initial
correlations solve and air time. Each row compares the existing 1%
rule with the delayed 10% schedule. The largest intermediate change
covers every unknown, including the hidden laminate temperatures.

| Board | Preview passes | Preview CG steps | Final CG steps | Board time | Largest intermediate change | Largest final change |
|---|---:|---:|---:|---:|---:|---:|
| QFN Altium | 8 | 58 → 43 | 10 → 10 | 141.0 → 136.4 ms | 0.00755 K | 0.00000188 K |
| SEMI natural | 8 | 70 → 38 | 23 → 29 | 412.3 → 391.8 ms | 0.308 K | 0.00000531 K |
| SEMI wind | 10 | 77 → 37 | 26 → 31 | 574.1 → 545.4 ms | 1.313 K | 0.00000740 K |

Even a fixed 2% target moved a watched temperature in the wind tunnel
by 0.354 K. A fixed 10% target moved one by 0.819 K. A full solve with
the original air conditions recovers nearly all the difference, but a
live coupled solve uses the intermediate temperatures to update the
next air field. The small time savings and larger intermediate changes
favour retaining 1%.

The second comparison used live air feedback. All trials kept their
original number of exchanges and air iterations. The differences below
compare each proposed schedule to ordinary Draft. The CG count includes
the initial and final solves. Card time measures CG itself.

| Board | Delayed target | Total CG steps | Card time | Largest reported change | Largest board node change | Largest air change |
|---|---:|---:|---:|---:|---:|---:|
| QFN Altium | 10% | 94 → 79 | 68.5 → 64.0 ms | 0.000017 K | 0.000108 K | 0.00147 K |
| SEMI natural | 10% | 124 → 99 | 210.4 → 179.0 ms | 0.01197 K | 0.06584 K | 0.09204 K |
| SEMI wind | 10% | 132 → 99 | 264.5 → 225.2 ms | 0.02914 K | 0.08729 K | 5.571 K |
| SEMI wind | 2% after four passes | 132 → 124 | 264.5 → 255.6 ms | 0.00311 K | 0.00384 K | 0.01367 K |

The fastest wind trial was ordinary Draft at 5.03 s. The two looser
targets took 5.27 and 5.45 s respectively. Separate process startup,
kernel caches and hierarchy preparation vary more than the small CG
saving. Keep the existing **1%** rule for every Draft preview.

## An optional compiled host product

Every accepted GPU board answer must still pass a check against the
current double precision equations on the CPU. The same sparse matrix
product is also needed on each step of conjugate gradients when using
the CPU board solver. These measurements cover the host operation
alone. They exclude construction of the multigrid hierarchy.

I tried explicit AVX2 instructions on blocks of four rows. Padding and
gathering across rows preserved the order of additions within each row.
On SEMI wind, at 16 workers, the plain C++ loop took 2.617 ms for a
product and 2.874 ms for a residual. The AVX2 gather version took
2.887 ms and 3.035 ms. Packing its arrays cost another 57.4 ms once.
Scattering the current coefficients into the packed order using NumPy
took a further 6.72 ms per update. QFN gained 0.054 ms per product and
lost 0.035 ms per residual before charging either extra cost. These
instructions did not earn a place in the candidate.

The more useful opportunity is in the identical equations through the
thickness of the laminate. Two or three inner sheets can share the
in-plane coefficients and relative column indices. Each still has its
own temperature and answers. The first, intermediate and last rows
apply the through-thickness links in their original sparse order.
The outer copper and other unknowns continue to use their own rows
and current values. All arithmetic is double precision with contraction
disabled.

A first experiment on the 1,244,772-row SEMI wind system timed a
residual at 3.612 ms with the ordinary Numba loop, 2.408 ms with the
shared terms in Numba and 1.810 ms in C++. A product took 3.138,
2.020 and 1.533 ms respectively. That experiment trusted the caller
to keep the input arrays alive and unmodified.

The extension candidate makes its own bounded copy of the row offsets,
column indices and one fixed inner sheet. It validates the complete
pattern and all repeated values once, before retaining them. Changing
couplings can invalidate this check. A new pattern gets its own check.
The private storage limit is 64 MiB. Unsupported patterns and missing
compiled operations keep the ordinary Numba path. A source identifier
guards against loading a binary from an earlier revision. If a matching
build provides only one part of the hierarchy, the other part still
works in Numba.

These are medians of 24 alternating measurements per operation with
the checked extension. Each measurement compares the exact bytes of
the results. Both the trial vectors and the live surface coefficients
changed. A second set of 24 residuals also matched.

| Board | Numba → C++ residual | Numba → C++ product | Prepare once | Private storage |
|---|---:|---:|---:|---:|
| QFN Altium | 1.095 → 0.810 ms | 1.091 → 0.731 ms | 12.3 ms | 20.11 MB |
| SEMI wind | 3.774 → 2.181 ms | 3.309 → 1.815 ms | 27.8 ms | 45.95 MB |
| Populated, 15 parts | 0.769 → 0.474 ms | 0.749 → 0.425 ms | 7.2 ms | 14.52 MB |
| Internal KiCad board | 0.243 → 0.173 ms | 0.155 → 0.124 ms | 3.3 ms | 6.05 MB |
| Sandbox | 0.929 → 0.782 ms | 0.889 → 0.608 ms | 7.7 ms | 17.73 MB |

The last two checks used a build that also packs the upper triangle
for PARDISO. The timing still covers only the host product. The JEDEC
board has three separate single inner sheets and used its existing
Numba path.

Five native product tests covered independent ownership, invalid
storage, missing operations, changing couplings and both sheet counts.
Six hierarchy tests passed, including each compiled operation in
isolation with the other supplied by Numba.

## Overlapping the heat balance on CPU boards

Closing the balance uses the sum of all entries of the current matrix.
The host can compute this sum while the CPU reads the unchanged matrix
for conjugate gradients. The PARDISO preconditioner reads its own
factorisation. The worker must finish before either a fallback or the
next assembly, even when the correction fails.

I first tried overlapping only the final residual and the matrix sum.
These are medians of 32 trials with changing vectors and surface
coefficients. All temperatures matched exactly.

| Board | Sequential | Simultaneous |
|---|---:|---:|
| QFN Altium | 5.51 ms | 4.83 ms |
| SEMI wind | 18.08 ms | 14.65 ms |
| Populated, 15 parts | 4.81 ms | 3.91 ms |

An earlier start during the final PCG correction hides more of the
reduction. In repeated corrections on Populated it saved a median
2.33 ms per pair in one trial and 2.63 ms in another. The corresponding
SEMI wind trials saved 9.61 and 4.49 ms. These are local timings with
PARDISO already set up. The range reflects considerable noise in
the triangular solves.

Starting this work on the second coefficient update was too early.
On the Populated control the extra, unused sum cost a median 1.58 ms.
Restricting the overlap to the third or later update, or an explicit
refinement, covered 21 of 27 Populated exchanges and 21 of 23 SEMI wind
exchanges in the original traces. No sums in those repeated exchanges
would have been discarded. The same rule covered only 5 of 80 vented
exchanges. The simpler approach remains appropriate where a board
already converges in one or two updates.

The first four vented board solves matched the stored temperatures
byte for byte. I could not establish a time saving there. Over 12
pairs the median paired difference favoured overlap by 1.28 ms, while
the separate means moved from 223.25 to 225.66 ms and the medians from
211.54 to 219.84 ms. The candidate passed 64 exchange and GPU board
tests. They include discarding an old sum when the next iteration
changes the matrix and waiting for a pending read after a solver error.

## Reusing arrays between exchanges

The fitted temperature trend needs two previous changes. Once the fit
is complete, the older vector can hold the next starting temperatures.
After the coefficient iteration, that same storage can record the new
change. The solver keeps the caller's starting array and all earlier
answers intact.

I timed four replays of each original board history, alternating the
order of the two implementations. These medians cover fitting the trend
and forming any predicted starts. The fitted scales, every saved change
and every accepted or rejected start matched bit for bit.

| Board history | Changes | Predictions | Original fit and prediction | Reused vectors |
|---|---:|---:|---:|---:|
| QFN Altium | 23 | 18 | 72.2 ms | 24.6 ms |
| SEMI | 26 | 25 | 258.5 ms | 101.7 ms |
| Vented module, 35% heat load | 107 | 106 | 492.2 ms | 161.8 ms |

The larger opportunity in assembly is to keep the temporary arrays
for each face. The area-weighted sum of the air coefficient needs the
same multiplication as the nodal conductance. Reusing that product
avoids computing it again. I supplied the same linear answers to both
implementations and changed the boundary conditions between calls.
This isolates the work around the sparse solver. These times exclude
the sparse solve and completion of the final report.

| Board | One Draft preview | Two coefficient updates | Reusable face storage |
|---|---:|---:|---:|
| QFN Altium | 6.61 → 5.47 ms | 10.35 → 9.01 ms | 6.08 MB |
| SEMI | 19.42 → 13.84 ms | 26.94 → 20.38 ms | 19.92 MB |
| SEMI wind | 20.72 → 13.07 ms | 28.39 → 21.54 ms | 19.92 MB |
| Populated, 15 parts | 4.92 → 4.10 ms | 7.42 → 6.51 ms | 6.25 MB |

Each entry is the median of 12 samples. On SEMI the two-update total
rose from 372 to 396 ms, including one 150 ms call with reuse. I kept
that sample. Reports and temperatures matched exactly. Draft previews
are still reduced-accuracy intermediate results.

### Sending the sparse matrix once

The card needs the true double precision matrix and a separate copy
for the fixed smoother. It can cast the first copy on the card. The
smoother then keeps its own original values when the true equations
change. Boards without added couplings can use the film positions
directly because there is one per exposed row in sparse order.

| Card setup with an existing hierarchy | Original upload | Single upload |
|---|---:|---:|
| QFN, mixed | 33.79 ms | 25.48 ms |
| QFN, double | 13.94 ms | 14.05 ms |
| SEMI, mixed | 97.37 ms | 77.62 ms |
| SEMI, double | 45.23 ms | 46.64 ms |

The medians cover six timed setups per variant. The separate lookup of
changing entries on SEMI went from 5.36 to 0.84 ms. QFN has additional
couplings and keeps the original lookup. In both precision modes and
on both boards, refreshing the true matrix left the smoother unchanged
and produced identical iterates and convergence state.

Two more ideas had smaller or inconsistent returns. Grouping nearby
rows into buckets by length saved about 4.5 ms in the host preparation
on SEMI, but required another compiled loop. Working on the card from
a helper thread while constructing the hierarchy changed QFN setup
from 175 to 168 ms and SEMI from 511 to 516 ms. The combined trial
keeps the simpler setup.

The combined changes passed 68 board and exchange tests with the
optional compiled face calculations installed. These exercised
changing air and radiation temperatures, report lifetimes, resets of
the trend, matrix updates and the original CPU fallback.

## Re-editing a board with GPU correlations

With the optional GPU board solver, each correlations edit originally
rebuilt its preconditioner. The first experiment retained the previous
preconditioner only when the live model passed the existing starting
temperature checks. The next calculation compared the CSR row pointers,
column indices and changing slots, then replaced **every** coefficient
of the current equation. It kept the original CPU residual check. This
changes the sequence of PCG iterates, even when the result passes the
same tolerance.

Two alternating worker threads exercised the same project. The first
three edits raised the ambient by 3 K, restored it while increasing all
heat loads by 5%, then lowered it by 2 K. SEMI then went to 56%, 110%
and 200% of the initial heat load, with ambient offsets of −15, +20 and
+20 K. The table compares the worst absolute differences with independent
GPU rebuilds over each sequence. The unknowns include hidden sheets.

| Board | Edits | Parts and layers | Any unknown | Heat routes | Card pool | Host allowance |
|---|---:|---:|---:|---:|---:|---:|
| QFN | 3 | 0.00000271 K | 0.00000303 K | 0.000000237 W | 190 MB | 11 MB |
| SEMI | 6 | 0.0000266 K | 0.0000286 K | 0.000000966 W | 561 MB | 26 MB |

The nonlinear iteration counts matched. The largest heat imbalance
was below 0.000000000008 W. The host allowance counts two outstanding
answers even if only one is in use.

I replayed the first linear correction after increasing the ambient
by 3 K, with four alternating pairs on each board. Each correction
took five CG steps. Both methods passed the original CPU residual
check. Times are medians for that first equation alone and include
the hierarchy build or the index check and replacement of all values.

| Board | Build and solve | Reuse and solve | Change in first correction |
|---|---:|---:|---:|
| QFN | 133.5 ms | 24.5 ms | 0.00793 K |
| SEMI | 424.1 ms | 56.1 ms | 0.00460 K |

The first solve has a deliberately loose relative residual target.
The full result only follows the subsequent corrections and the
ordinary tight solve. Full workflow timing is measured separately.

The first desktop replacement check exposed an issue worth following.
The old Python solver and its matrix hierarchy disappeared correctly,
and saving a lean result kept all CUDA objects out of the pickle. Yet
the card reported roughly 205 MB less free on each QFN rebuild, even
after switching to the CPU.

## Releasing the private GPU board pool

Seven ordinary QFN correlation solves, with reuse switched off, also
reproduced the problem. Free device memory fell from 15.505 GB after
the first solve to 14.274 GB after the seventh. Removing the hierarchy
left its private allocator with zero bytes in use and 190.1 MB still
reserved. A Python garbage collection made no difference.

The fix waits for the board's stream on its own device, drops all
matrix and graph references and explicitly frees the private pool's
unused blocks. It leaves the application's shared allocator alone.
A failed card solve leaves the exception handler before freeing the
blocks, since the traceback can keep the failed kernel's arrays alive.
Both the coupled solver and the analysis routine close their resources
when cancelled.

Seven new runs alternated between two persistent worker threads. They
included cancellation, a forced card error with CPU fallback and two
successive fresh starts. Each returned 205,520,896 bytes to the device.
All seven ended with exactly 15,710,814,208 bytes free. Three short
Draft solved-air runs on alternating workers, including a cancellation,
also returned every byte of the private board pool. They each returned
142,606,336 device bytes. Other air and runtime allocations varied by
44 MB, tracked separately. These checks use Draft for its shorter run
time and make no claim about its accuracy.

With reuse enabled, QFN reported 15,505,293,312 bytes free after
**each** of six GPU calculations. Two workers alternated. One edit
reused its predecessor. Simulated low host memory and low device
memory at checkout forced replacements. Reopening the saved result
and changing the radiation model also forced replacements. Switching
to a CPU solve then returned all 205,520,896 bytes. The retained
entry is tied to the live model and the conduction matrix by weak
references. Only one entry is kept and taking it removes it from the
cache before any work starts.


