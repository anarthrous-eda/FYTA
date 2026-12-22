# FYTA solve performance: plan for a second round

**19 December 2026.** Proposals 1 to 5 and the first part of 7 are
implemented on the branch `perf/solve-rnd2`.
[Results so far](#results-so-far) and
[Shorter start-up](#shorter-start-up-proposal-3) give what was measured.
The rest is still a plan.

The first round is described in [solve-performance.md](solve-performance.md)
and reviewed in [the study review](../studies/solve_times/review.md). This
plan starts from fresh timings of `main` at `e18c38e`, taken with the
[study commands](../studies/solve_times/README.md) on a Core Ultra 7 265K
and a GeForce RTX 5080: one new process per run, no profiler, Standard
quality, saved settings. Each figure is a single run, so treat differences
under about 10 % as noise. The profiles and the long reference runs
shared the machine with other work. They are used here for shares of
time and for answers, not for seconds.

## Summary

The first round made each air iteration cheap. On the graphics card the air
iterations are now a small part of a solved-air run. Three things take the
time instead:

1. **The board solve between exchanges.** Half of the example designs still
   use the original processor path, which was kept so that their answers
   would not move. On the wind tunnel that path is 60 % of the whole run.
2. **Start-up before the first exchange.** It takes 0.8 to 4.2 s per design
   and is a quarter of all solved-air time on the card.
3. **The number of exchanges.** Eight of the ten runs take 20 to 36
   exchanges, and 20 is the fewest the settling test allows. The vented
   module takes 80 and still stops 0.85 K short of its settled answer.

Further tuning of the air kernels will not help much. The proposals below
are about doing fewer board solves and fewer exchanges, and they are
ordered by seconds saved per unit of effort:

| | Proposal | Expected effect on the card (estimate) |
|---|---|---|
| 1 | Judge changes against the settled answer, with a stated error budget | Makes 2, 4, 5 and 7 possible |
| 2 | Use the fast board solvers for every kind of flow | About 20 s of the 76 s total; wind tunnel 22 s to about 9 s |
| 3 | Shorten start-up | 6 to 9 s of the 19 s |
| 4 | Speed up the exchange iteration and stop on the error that remains | Vented 80 exchanges to 20 – 30, and 0.85 K closer; others 21 – 36 to 10 – 15 |
| 5 | Average an unsteady wake instead of reporting a snapshot | Wind tunnel answers repeatable; several board solves fewer |
| 6 – 11 | Exchange kept on the card, thin-grid pressure, coarse-to-fine air grids, processor board solver, mesh limit, smaller trials | 1 to 4 s each, more on the processor |

**Target to test:** the ten Standard solved-air runs on the card in 30 to
35 s instead of 76 s, with the vented and wind tunnel answers better settled
than today. These are estimates from the measurements below, not results.

## Results so far

Measured on the same machine with the commands in the
[study README](../studies/solve_times/README.md). Times are the median of
four runs of each design on the graphics card. "Off settled" is the worst
part or layer reading against a settled reference run of the same design.
The budget is 0.2 K or 0.25 % of the reading's rise, whichever is larger.

| Design | Before, s | After, s | Exchanges | Off settled before, K | Off settled after, K |
|---|---:|---:|---|---:|---:|
| SEMI wind tunnel | 20.2 | 12.9 | 23 to 34 | +0.15 | −0.10 |
| Populated 15 | 13.7 | 8.0 | 27 to 26 | −0.10 | +0.08 |
| Vented module | 10.4 | 4.9 | 80 to 47 | **−0.85** | −0.01 |
| Sandbox | 7.3 | 3.6 | 36 to 31 | +0.03 | +0.08 |
| SEMI | 6.4 | 5.4 | 26 to 12 | +0.02 | +0.03 |
| Internal Altium | 3.4 | 2.5 | 20 to 8 | 0.00 | 0.00 |
| QFN Altium | 2.8 | 2.2 | 23 to 11 | +0.03 | +0.03 |
| QFN KiCad | 2.7 | 2.3 | 23 to 12 | +0.02 | −0.10 |
| JEDEC | 1.8 | 1.5 | 21 to 9 | 0.00 | −0.01 |
| Internal KiCad | 1.8 | 1.0 | 14 to 7 | −0.01 | −0.01 |
| **All ten** | **70.4** | **44.2** | | | |

Every design is inside the budget in every repeat. Before, the vented
module was four times over it.

By phase, the ten runs went from 8.1 s of build, 15.8 s of start-up and
46.6 s of exchanges to 8.4, 14.0 and 21.7 s. Start-up and build are now
half of the total, which makes proposal 3 the next thing to do.

**The cases that were sensitive in the first round**

| Case | Before, s | After, s | Off settled before, K | Off settled after, K |
|---|---:|---:|---:|---:|
| Vented module at 35 % load | 13.3 | 6.4 | −0.56 | +0.03 |
| Vented module at 52 °C | 12.9 | 7.0 | −0.94 | +0.02 |
| Vented module, horizontal, half power | 10.2 | 10.4 | **−26.0** | +0.03 |
| Wind tunnel at 1 m/s | 20.7 | 5.9 | −0.02 | −0.11 |
| Wind tunnel at 4 m/s | 19.0 | 8.4 | −0.07 | +0.12 |

The horizontal stack used to reach its iteration limit 26 K short and say
so. It now settles. Its reference needed 683 plain exchanges.

**Edits, solved again in the same process from the first run's air**

| Edit | Before, s | After, s | Off settled before, K | Off settled after, K |
|---|---:|---:|---:|---:|
| SEMI, power up 20 % | 3.6 | 2.5 | −0.02 | +0.01 |
| SEMI, ambient up 10 K | 2.7 | 1.5 | +0.02 | +0.01 |
| Sandbox, power up 20 % | 5.8 | 2.4 | −0.15 | +0.32 |
| Sandbox, ambient up 10 K | 4.8 | 2.3 | +0.09 | +0.02 |
| Vented module, power up 20 % | 6.0 | 2.6 | −0.80 | +0.08 |
| Vented module, ambient up 10 K | 5.5 | 2.3 | −0.95 | −0.03 |

The Sandbox power edit is the nearest to its limit: 0.32 K at the
heatsink, where 0.25 % of the rise allows 0.38 K. Its reference wanders
over a range of 0.5 K and is itself known only to 0.1 K.

### What changed in Standard

- **Every flow uses the fast board solvers** (proposal 2). On its own
  this took the ten runs from 70.4 s to 48.1 s with the same number of
  exchanges. The steady designs moved by 0.002 K or less. Populated 15
  and the wind tunnel moved by up to 0.19 K, from one side of their
  settled answer to the other, and stayed inside the budget.
- **A run stops on the change still to come** (proposal 4). Each watched
  temperature's last steps give the ratio it is falling by, and so what
  is left. The stop needs that inside 0.1 K or 0.125 % of the rise, half
  the budget. A change per exchange under 0.05 K no longer ends a run.
- **A steady trend is followed ahead** (proposal 4). Where the air beside
  the board moves as one slow mode, as between stacked boards, it is
  extrapolated. Nothing is extrapolated unless two successive moves point
  the same way, so a plume or wake is left alone.
- **A wake is averaged** (proposal 5). Where the temperatures turn back
  repeatedly and scatter by more than the allowance, three times the air
  iterations pass between exchanges, and the run stops once the mean over
  16 to 48 exchanges can be trusted. The board is solved once more
  against the mean air of those exchanges, and the results say so.
- **Thin grids use the shorter pressure calculation** (proposal 7, first
  part). Against settled runs it moved the vented module by 0.01 K and
  saved about 1 s a run.
- Draft and Fine are unchanged.

### What did not go as planned

- **The trend helps less widely than hoped.** It fires on the vented
  module, JEDEC, SEMI, QFN Altium and Internal KiCad. On Sandbox and
  Populated 15 the air beside the board jitters cell by cell and there is
  no single mode to follow, so they keep 31 and 26 exchanges.
- **The wind tunnel takes more exchanges, not fewer.** A wake holds a
  level for a dozen exchanges and then leaves it, so no short mean can be
  trusted. The run is faster only because each exchange is cheaper.
- **The wind tunnel is not repeatable to 0.05 K.** Two runs that differ
  by 10⁻¹² K in ambient report board peaks 0.18 K apart. Each is within
  0.10 K of the long mean, where single exchanges after the fall range
  up to 0.38 K from it. On the reference run, means over 48 exchanges
  stay within 0.05 K. That would take the run to about 15 s.
- **Line relaxation for thin grids was not tried** (proposal 7, second
  part). After the changes above the vented module spends about 3 s in
  its exchanges, so the gain left is small.
- **The total is 44 s, not the 30 to 35 s aimed at.** Proposal 3 was not
  part of this work, and the wind tunnel's mean costs more than the
  snapshot it replaces.

### What else moved

- The vented module's validation figures rise by 0.5 to 0.9 K, because
  the runs no longer stop while the stack is still warming. The
  [validation report](validation-report.md) has the new table.
- The other validation figures were not run again. Their example
  designs are within 0.15 K of settled runs before and after.
- Processor-only runs use the same exchange logic. Four designs were
  spot-checked there with other work running, so they give no timing. On
  the vented module, which uses the same grid on both, the processor
  matched the card to 0.001 K in 43 exchanges and took 33 s, where the
  review measured 70 s.
- The first three decisions at the end of this document are built into
  the branch as proposed. The fourth, the C++ library, is untouched.

## Shorter start-up (proposal 3)

Start-up runs from the end of the model build to the end of the first
exchange. The code before and after this proposal was timed alternately
in fresh processes, three times each, then twice each in the
application's conditions: FYTA imported before NumPy, and the air
warm-up finished before Run, as it is while a solved-air project is open
(`--app-start --warm-start` in the study).

| Ten designs on the card | Before, s | After, s |
|---|---:|---:|
| Start-up, fresh process | 14.6 | 10.8 |
| Start-up, application's conditions | 13.4 | 9.0 |
| Whole runs, fresh process | 45.3 | 39.0 |
| Whole runs, application's conditions | 42.9 | 35.5 |

| Start-up per design, application's conditions | Before, s | After, s |
|---|---:|---:|
| SEMI | 2.96 | 1.68 |
| SEMI wind tunnel | 2.89 | 1.75 |
| Internal Altium | 1.21 | 0.87 |
| Populated 15 | 1.06 | 0.84 |
| Vented module | 1.10 | 0.87 |
| QFN Altium | 1.05 | 0.74 |
| QFN KiCad | 0.95 | 0.71 |
| Sandbox | 0.96 | 0.71 |
| JEDEC | 0.71 | 0.51 |
| Internal KiCad | 0.56 | 0.34 |

SEMI is under 2 s and the small designs are under 1 s, as the plan asked.
Every reading of every run, sensitivity case and edit is inside the
budget against new settled references (below).

About 3.8 s of the drop in whole runs is the wind tunnel settling in 25
exchanges instead of 34. Its wake took a different path with the new
interpolation. That is not a start-up saving and should not be counted
on.

**What was done**

- **No triangulation of the board's nodes.** Standard now reads the
  board's temperatures into the air on the board model's own elements,
  as Draft did. A Delaunay triangulation of SEMI's 249,000 nodes and its
  barycentric transforms took over 2 s and was the longest path in
  start-up. Locating the 1,862 sample points in the elements takes
  0.15 s. The settled answers moved by 0.064 K at most (Populated 15),
  inside that reference's own doubt, and by 0.05 K or less elsewhere.
- **SciPy's inverse for the coarsest multigrid level.** NumPy's spread
  a 512 by 512 inverse over every core when NumPy was loaded before FYTA
  and took 0.15 to 0.3 s. SciPy's takes 9 ms either way.
- **Board kernels loaded during the warm-up.** The first Numba kernel
  loaded in a process costs about 0.35 s. The warm-up thread now loads
  the board's exchange kernels while the project opens. It does nothing
  where the compiled board library is in use.
- **The card's multigrid levels kept for a rerun.** After an edit to a
  power or a condition the conduction matrix is the same object, and the
  last run's levels precondition the new one. A SEMI edit's first board
  solve went from 0.56 s to 0.22 s. If the matrix pattern has changed
  after all, the card builds new levels instead of handing the board to
  the processor, as it did before.

**What was not done**

- **A looser first board solve** (item 1). On the card, the iterations
  after the first now cost about 20 ms each. The first solve's time is
  building the matrix and the multigrid levels, which the exchanges
  need anyway.
- **Starting the air alongside the first board solve** (item 3). It
  would save at most the first 25 air iterations, 0.07 to 0.3 s, and
  needs the board and the air to share the card at the same time.
- **The wait for the card** (item 5) is 0.45 s in a fresh process and
  hidden in the application, where the warm-up runs while the project
  is open.

**The stop was made stricter.** In one repeat of Populated 15 a plume
left its level by 0.35 K for about ten exchanges and came back. The
stop took eight quiet exchanges of that excursion as settled, and once
took a mean across it. A wandering reading is now judged on twelve
exchanges, with the drift between their halves counted, and a run may
stop on a mean only once it has been judged a wake. This costs
Populated 15 about 6 exchanges (0.6 s) and Internal Altium 4 (0.25 s).
Edits pay too: the three power edits went from 7.4 s to 8.2 s together,
although their start-up fell from 1.5 s to 1.0 s.

**New references.** Because the interpolation changed, every reference
in the study was run again. The new references are the ones the budget
was checked against.

## Where the time goes now

### Solved air on the graphics card

"Start-up" runs from the end of the model build to the end of the first
exchange. It holds the first board solve, loading the card's kernels, the
interpolation set-up and the first 25 air iterations. "Exchanges" is the
rest of the run.

| Design | Run, s | Build, s | Start-up, s | Exchanges, s | Exchanges | ms per exchange | Board solved on | Stopped |
|---|---:|---:|---:|---:|---:|---:|---|---|
| SEMI wind tunnel | 21.7 | 1.2 | 4.2 | 16.2 | 23 | 736 | processor | settled |
| Populated 15 | 14.6 | 3.3 | 1.5 | 9.8 | 27 | 375 | processor | settled |
| Vented module | 10.7 | 0.7 | 1.2 | 8.8 | 80 | 111 | card | converged |
| Sandbox | 7.5 | 0.2 | 1.8 | 5.4 | 36 | 154 | processor | settled |
| SEMI | 7.2 | 1.2 | 3.1 | 3.0 | 26 | 117 | card | settled |
| QFN Altium | 3.9 | 0.8 | 1.9 | 1.2 | 23 | 55 | card | settled |
| Internal Altium | 3.7 | 0.6 | 1.8 | 1.3 | 20 | 68 | processor | settled |
| QFN KiCad | 3.0 | 0.7 | 1.1 | 1.2 | 23 | 53 | card | settled |
| JEDEC | 2.2 | 0.2 | 1.3 | 0.8 | 21 | 38 | card | settled |
| Internal KiCad | 2.1 | 0.2 | 0.8 | 1.1 | 14 | 82 | processor | converged |
| **All ten** | **76.5** | **9.1** | **18.7** | **48.7** | | | | |

What the sampled profiles show inside those figures:

- **SEMI wind tunnel:** PARDISO back-substitutions are 60 % of the run. The
  air iterations are 6 %. The factor comes from the first solve and is
  never renewed, so each board solve needs about ten corrections.
- **SEMI in still air**, with the board on the card: the board solves take
  4.6 s and the air iterations 1.3 s. Inside the board time, 0.8 s is
  copying answers back to the processor, 0.7 s is checking residuals there
  and 0.6 s is building the multigrid levels.
- **Populated 15:** 2.4 s of the build is meshing. About 1.7 s of that goes
  on a conforming mesh of 766,131 triangles that is discarded for the
  coverage mesh of 155,629.

### How the exchanges converge

The largest board change per exchange falls by a nearly constant ratio on
most designs. Two designs do not behave that way.

| Design | Ratio per exchange | Behaviour |
|---|---:|---|
| Internal KiCad, QFN (both) | 0.65 – 0.69 | Falls to about 0.01 K, then a plume keeps it at 0.01 – 0.03 K |
| JEDEC, SEMI, Populated 15 | 0.77 – 0.79 | Falls steadily. Populated levels off at about 0.1 K |
| Sandbox | 0.84 | Falls to about 0.03 K and stays there |
| Vented module | 0.95 – 0.97 | One slow mode. Change is still 0.049 K per exchange at the stop |
| SEMI wind tunnel | none | Falls for six exchanges, then stays at 0.5 – 0.8 K per exchange |

### How close Standard is to the settled answer

Each design was run again with the settling stop switched off for 3,000 air
iterations (the study's `long-run` trial). The vented module was also run
until the board moved less than 0.001 K per exchange.

| Design | Standard minus reference, worst reading | Share of rise | Largest node difference |
|---|---:|---:|---:|
| JEDEC | −0.004 K | 0.01 % | 0.004 K |
| QFN Altium | +0.001 K | 0.00 % | 0.004 K |
| QFN KiCad | +0.015 K | 0.01 % | 0.018 K |
| SEMI | +0.016 K | 0.05 % | 0.023 K |
| Populated 15 | +0.115 K | 0.18 % | 0.199 K |
| Sandbox | +0.142 K | 0.11 % | 0.113 K |
| SEMI wind tunnel | +0.268 K | 0.78 % | 1.076 K |
| Vented module (0.001 K test, 153 exchanges) | −0.846 K | 1.18 % | 0.876 K |

Three points follow from this table.

- On six designs Standard is within 0.15 K and 0.2 % of rise. Several
  get there early. By the estimate in the third point, JEDEC is within
  about 0.06 K at exchange 10. It runs to 21, because the settling test
  needs two windows of ten exchanges.
- **The wind tunnel reference is not a settled answer.** After 120
  exchanges the board still moves 0.4 to 0.9 K per exchange. Standard
  reports whichever snapshot it stops on. Two snapshots differ by 0.27 K
  at a reading and 1.08 K at a node.
- **The vented module stops early.** For a change falling by ratio *r*,
  the change still to come is about *change × r / (1 − r)*. At the stop
  *r* is 0.948, which gives 0.049 × 0.948 / 0.052 = 0.89 K. The measured
  figure is 0.85 K. The estimate works, and the present test does not
  use it.

Two designs are left out of the table. Internal KiCad's reference run
stops on the same exchange as Standard, so it is not an independent
check. Internal Altium's air grid misses the thin board, as the run
warns, so the board does not change after the first exchange. It still
runs the minimum 20 exchanges.

### Correlations and the processor

- **Correlations:** 23.5 s for the ten designs. The board solve is 15.0 s
  of that and the model build 8.1 s. SEMI's two runs take 3.2 and 3.4 s to
  solve, and Populated 15 takes 3.2 s to build. The first round measured
  the wait for PARDISO's reordering as the largest single item: 7.2 s of
  25.0 s over the ten runs.
- **Solved air on the processor:** see [the processor
  figures](#solved-air-on-the-processor-today) at the end. The air
  iterations dominate there, so proposals 4, 5 and 8 matter most.

## What the first round settled

These need no further work:

- Kernel-level tuning of the card's pressure cycle. Dozens of trials were
  made, and the later ones saved under 2 % each.
- PARDISO settings, ordering by one layer, and renumbering the board
  equations. None was faster overall.
- Lower-precision pressure arithmetic on a moving wake. It caused large
  transient changes.
- Nested air grids on the card, a banded direct solve on the coarsest
  pressure grid, and a CUDA radiation kernel. All were slower.
- Half-board symmetry in the build. At most 28 % of the nodes matched.

One item from the review is still open. The compiled C++ board library
showed no measurable saving, and the review recommended removing it. It is
still in the tree. On the test machine every run logs that it cannot be
loaded ("Access is denied") and uses the portable path. Remove it, or
rebuild it, before timing anything in this plan.

## The rule to change first

The first round held Standard to the original run's answer to within
0.0001 K. In forced flow and on boards with several heat loads it went
further and kept the original sequence of board solves exactly. The reason
was sound: a change of 10⁻¹³ K can move the exchange on which an unsteady
run stops, and the reported answer then moves by about 0.1 K.

That rule now blocks the largest savings. Round one rejected each of
these because the answer moved. It did not test whether the new answer
was any worse:

| Change rejected for Standard | Saving seen | Answer moved by |
|---|---|---|
| Renewing the board factor in forced flow | Wind tunnel 45.7 s to 35.1 s | 0.13 K, stopping three exchanges later |
| A different board preconditioner on Populated 15 | Not recorded | 0.085 K at the same exchange |
| The shorter pressure calculation on thin grids | 1.47× on the vented module | 0.061 K at 35 % load, 0.475 K at 52 °C |

The measurements above show that the original stopping point is not a
precise target. On the same three designs it is 0.27 K from another
snapshot (wind tunnel), 0.12 K from the long run (Populated 15) and
0.85 K from the settled answer (vented module). Each rejected change is
smaller than the uncertainty of the answer it was compared with.

**Proposal 1 replaces the rule with an error budget against a settled
reference.** Proposals 2, 4, 5 and 7 depend on it.

## Proposals

Effort is marked S (a day or two), M (about a week) or L (several weeks).

### 1. Settled references, an error budget and a replay tool (M)

**What to build**

- **A reference for each design and setting.** Run with the settling stop
  off and a 0.001 K exchange test until the remaining change, estimated
  from the ratio, is under 0.02 K. Where the board never stops moving,
  the reference is the mean of the readings over at least 60 exchanges
  after the fall has ended, with its spread recorded.
- **The noise floor of each design.** Repeat Standard with harmless
  perturbations: the two import orders, and a start changed by 10⁻¹² K.
  The spread of the answers is the smallest difference that means
  anything on that design.
- **A recorder.** Save each exchange's watched readings, largest change
  and air residuals in the run's JSON. `tools/profile_solve.py` already
  saves the change. With the readings saved, a stopping rule or an
  extrapolation can be tried on stored runs in seconds, with no solve.
- **Timing by phase.** Record build, start-up and exchange time
  separately, as in the first table, and use the median of three
  alternating repeats.
- **Edits as well as first runs.** Add a power edit and an ambient edit
  to the matrix, each re-run in the same process. That is how the tool is
  mostly used, and it was not timed for this plan.

**Proposed budget for Standard.** Every part and layer reading within
0.2 K or 0.25 % of its rise, whichever is larger, of the reference. No
design may be further from its reference than it is today. Results must
repeat exactly when the same run is made twice in the same way.

Today's Standard meets this budget on six of the eight designs in the
reference table. The wind tunnel and the vented module do not, and proposals
4 and 5 are what bring them in.

**Also keep** the sensitivity cases from round one, since they are where
small changes showed: the vented module at 35 % load and at 52 °C, the
horizontal half-power stack, and the wind tunnel across its speeds.

### 2. Fast board solvers for every kind of flow (S to M, after 1)

**Why.** Five of the ten designs take the original processor path: forced
flow, more than one heat load, or a heatsink (`_stable_boundary` in
`fyta/cfd/coupling.py`). Their exchanges cost 68 to 736 ms. The designs on
the card cost 38 to 117 ms. SEMI in still air and SEMI in the wind tunnel
have the same board: 117 ms against 736 ms.

**What to try.** The code exists and is switched off for these flows:

1. the card's board solver;
2. where there is no card, renewing the factor and predicting the start.

**Pass when** every design and sensitivity case meets the budget in
proposal 1 and the run-to-run spread is no larger than today's noise
floor.

**Expected.** Wind tunnel about 13 s less, Populated 15 about 5 s, Sandbox
about 3 s. Processor-only machines gain from item 2: round one measured
1.3× on the wind tunnel from the factor alone.

**Risk.** Low for speed. The risk is in the accuracy judgement, which is
why proposal 1 comes first. Boards with fixed regions, streams or extra
equations stay on the processor, as now.

### 3. Shorter start-up (M)

**Why.** 18.7 s of 76.5 s. On SEMI, QFN Altium, Internal Altium and JEDEC
start-up is longer than all the exchanges together.

**What to try, in order of expected saving**

1. **Do not solve the first board to 0.001 K.** The first solve only
   gives the air a starting temperature, and the correlations it uses are
   replaced at the first exchange. One linear pass from the heat-balance
   guess may be enough. On the processor path the first solve is a whole
   correlations solve: about 3 s on SEMI's board.
2. **Solve the first board on the card** when the card will do the rest,
   so PARDISO's reordering and factorisation are never run. Round one
   tried this on three boards and left it open.
3. **Start the air before the first board solve finishes.** The air's
   first 25 iterations mostly set up the flow. They can run from a uniform
   board temperature taken from the heat-balance guess, alongside the
   board solve.
4. **Keep the card's board multigrid levels between runs** of one session.
   Round one did this for edits (424 ms to 56 ms on SEMI). Check that it
   also covers a plain re-run and a switch of air model.
5. **Measure what is left of the wait for the card.** The SEMI profile
   shows 1.0 s waiting on worker threads at the start.

**Pass when** the budget holds and start-up is under 1 s on the small
designs and under 2 s on SEMI.

**Expected.** 6 to 9 s over the ten designs.

### 4. Faster exchanges and a stop based on the error that remains (M, after 1)

**Why.** The exchange iteration converges by a steady ratio, which is the
case extrapolation handles best. The vented module spends 80 exchanges
removing one slow mode and stops 0.85 K short. The other designs run to
the settling test's minimum of 20 whether they need to or not.

**What to try**

1. **Stop on the estimated remaining change.** Stop when
   *change × r / (1 − r)* is inside the budget for every watched reading,
   and do not stop while it is outside, even if the change per exchange is
   under 0.05 K. The study already has a one-sided version
   (`estimated-drift` in `studies/solve_times/trial.py`) with no recorded
   result. With the recorder from proposal 1 this can be tuned on stored
   runs. It changes no temperatures on the way, only where the run stops.
2. **Extrapolate the exchanged quantities.** Apply Anderson mixing of
   depth two or three to the film coefficients and air temperatures passed
   to the board. `fyta/thermal/fem.py` already has `_Anderson` for the
   board's own iteration. Restart from a plain damped step whenever the
   change grows, and switch it off once the change stops falling.
   Round one's wall-temperature prediction for stacks cut a Fine run from
   201 to 53 exchanges with 0.002 K difference. It is used in Draft and
   Fine only. This generalises it.
3. **Exchange interval and early board tolerance.** The study has trials
   for both (`growing-interval`, `early-tolerance`) with no recorded
   result. Rerun them against the budget. With the card doing 25 air
   iterations in 30 to 125 ms and a board solve costing as much or more,
   the best interval is longer where the board is expensive.

**Pass when** the budget holds on every design and sensitivity case, and
the horizontal half-power stack reaches its settled answer. In round one
that stack stopped 4.55 K short at 6,000 air iterations.

**Expected.** Vented module 80 exchanges to 20 – 30. The others 21 – 36 to
10 – 15. About 8 to 12 s on the card after proposal 2, and a larger share
on the processor, where every exchange saved is 25 air iterations saved.

**Risk.** Medium. Extrapolation can overshoot on a plume that is starting
to move. The safeguards above and the sensitivity cases are the test.

### 5. Average an unsteady wake (M, needs a decision)

**Why.** On the wind tunnel the fall ends at exchange 6. The next 17
exchanges each solve the board again against air that jitters by 0.5 to
0.8 K, and the reported answer is one snapshot.

**What to try.** When the change stops falling:

1. pass the board the running mean of the exchanged air quantities, not
   70 % of the newest values;
2. solve the board every few exchanges, since the mean moves slowly;
3. stop when the standard error of the mean of each watched reading is
   inside the budget;
4. report the board solved against the mean air.

**Pass when** two runs with different perturbations agree within 0.05 K
on the wind tunnel at every speed, and the answer agrees with the long
mean reference within the budget. (Only the second half was met. See
[Results so far](#results-so-far).)

**Expected.** Repeatable wind tunnel answers. Perhaps 4 board solves in
place of 17 after the fall, which is about 2 s more off the wind tunnel
after proposal 2, and about 9 s if proposal 2 fails there.

**Decision needed.** This changes what Standard reports on an unsteady
run: a mean in place of a snapshot. The results already show the settling
range, so the change can be explained there.

### 6. Keep the exchange on the card (L)

**Why.** With the board on the card, each exchange still copies six air
fields to the processor (14 to 30 MB), interpolates there, copies the
board answer back and checks its residual on the processor. On SEMI that
is about half of the board time.

**What to try.** Hold the interpolation weights, the face coefficients and
the residual check on the card, in double precision. Return only the
watched readings and the largest change each exchange. Bodies, heatsinks
and radiation need their own treatment, so start with single boards in
natural flow.

**Expected.** 30 to 50 % off each exchange on the card path. Do this after
proposals 2, 4 and 5, since fewer exchanges make it worth less.

### 7. Pressure on thin grids (S, then M)

**Why.** On the vented module the pressure solve is 75 % of the air loop
and needs 19 conjugate-gradient steps on average. The other designs need
about 4. Thin enclosures and stacked boards are the common product case.

**What to try**

1. **Allow Draft's shorter pressure calculation in Standard** once
   proposal 1 is in place. It cut the steps from 15.8 to 6.6.
2. **Line relaxation through the thin direction.** Solve each column of
   cells exactly as a small tridiagonal system, in two colours of columns,
   and coarsen only along the board. This is the usual remedy for
   stretched grids. Round one tried coarsening in one direction with the
   point smoother, which was slower. It did not try a line smoother.

**Expected.** 2 to 3 s on the vented module before proposal 4, less after.

### 8. Coarse-to-fine air grids (M)

**Why.** Most air iterations go on establishing the plume or wake. That
can be done on a grid with twice the cell size and an eighth of the cells.
`start_from` in `fyta/cfd/coupling.py` already carries a previous air
solution onto a different grid.

**What to try.** Run the first exchanges on the coarse grid until the
remaining change is under about 1 K. Then move to the entered grid.

**Expected.** Most on the processor, where the air dominates, and on large
grids such as Populated 15 (616,500 cells). Little on small grids on the
card.

**A second use.** The two grids give a measure of grid sensitivity at no
extra cost. Round one found 3.8 K between two grid sizes on the QFN board,
which is far larger than any solver tolerance discussed here. Reporting
that figure would tell the user more about accuracy than a tighter
tolerance would.

### 9. The board solver on the processor (S, then M)

1. **Save the reordering with the cached mesh (S).** PARDISO accepts a
   stored ordering. The ordering is not saved today, so every new process
   repeats the analysis: 1.4 s of waiting on SEMI in round one's figures.
   Check first that a supplied ordering works with the two-level
   factorisation in use.
2. **Multigrid-preconditioned conjugate gradients on the processor (M).**
   The levels built for the card (`fyta/thermal/_aggregation.py`) can
   precondition a processor solve with no factorisation at all. Try it on
   SEMI's 1,244,772 unknowns and above, and on machines without MKL, where
   the SuperLU fallback took 38.8 s for three exchanges on JEDEC after
   round one.
3. **Choose the device for correlations automatically (S).** Round one
   left the break-even between card and processor to be measured on whole
   solves.

**Expected.** 3 to 5 s of the 23.5 s correlations total. More on large
boards and on machines without MKL.

### 10. Decide the mesh limit before triangulating (S)

**Why.** Populated 15 spends about 1.7 s on a conforming mesh that is over
the 600,000-triangle limit and is thrown away: 0.8 s noding its edges and
0.9 s triangulating. Round one left this open because a wrong prediction
would change the mesh.

**What to try.** Estimate the triangle count from the copper outline
lengths and the refinement seeds before noding, or from the noded
segments before triangulating. Skip the conforming mesh only when the
estimate is well over the limit, for example 1.5 times. Otherwise build
it as now, so a poor estimate cannot change which mesh a design gets.

**Expected.** 0.9 to 1.7 s on such boards, in both air models.

### 11. Smaller trials

- **Momentum relaxation (S).** It is fixed at 0.7. Try 0.8 and 0.85 with
  the existing fall-back on divergence, counting air iterations to the
  reference.
- **Frozen mean flow in forced convection (M).** Once the flow statistics
  settle, hold the mean velocity and solve only the air energy and the
  board. That problem is nearly linear and needs few exchanges. Try it
  only if proposal 5 leaves the wind tunnel slow.
- **Scenario batches (S to M).** Correlations scenarios could run in
  separate processes side by side.
- **Other makes of graphics card.** Not recommended now. Every kernel is
  CUDA, the fields are double precision, and many integrated graphics
  processors have no double precision.

## Order of work

1. Remove or rebuild the C++ library, then proposal 1.
2. Proposals 2 and 3. They are independent of each other and together
   are the largest and safest saving.
3. Proposal 4, then 5.
4. Proposals 7, 9 and 10, in any order. Each is small and separate.
5. Proposals 6 and 8, once the exchange count is settled.

Update the validation figures after proposals 4 and 5. The vented
module's answers will rise by up to about 0.85 K and the wind tunnel's
will move by a few tenths of a kelvin.

## Decisions needed

1. Whether Standard may be judged against a settled reference with the
   budget in proposal 1, in place of matching the original run.
2. Whether Standard may report a mean on an unsteady wake (proposal 5).
3. Whether the stop may be made stricter where the estimate shows drift
   remaining (proposal 4). On the vented module that means more exchanges
   than today unless the extrapolation works.
4. Whether to remove the C++ board library.

## Solved air on the processor today

The review measured 224.9 s for the ten designs on the processor, against
71.7 s on the card at the time. The largest were the vented module
(70.4 s), Populated 15 (53.3 s) and the wind tunnel (26.5 s).

The processor runs were not timed again for this plan, because the test
machine was busy with other work. Time them by phase under proposal 1
before choosing between proposals 4, 5 and 8 for machines with no card.
