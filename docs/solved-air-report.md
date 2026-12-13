# Solved air (CFD) in FYTA: report on phases 0 - 5

*12 Dec 2026, branch `feature/cfd` (worktree `C:\CTD\Anarthrous\FYTA-CFD`).*

## Summary

FYTA now has a second air model beside the correlations: **Solved air
(CFD)** (Conditions tab, *Air model*). It solves the air round the board on
a 3D Cartesian grid, laminar or with LVEL turbulence, and exchanges it with
FYTA's board model, which keeps its copper and vias. The air region round
the board is one object with the enclosure, drawn in 2D and 3D and edited
in editor mode. Forced air, fans, resolved and conducting heatsinks,
radiation by view factor and a 3D slice of the air are in.

**It can be trusted as far as it has been checked:**

* the method, in 2D, matches the published benchmark solutions (heated
  cavity to 0.003 % at Ra 10⁶; laminar plates within 1 %) and OpenFOAM
  (0.5 % on a conjugate part-on-board case);
* the 3D solver matches the accurate heated-cube solution (Tric et al.
  2000) to 0.002 % at Ra 10⁶ on a 64³ grid, and a laminar channel's exact
  Nusselt number to 0.7 %;
* the coupled solve closes its heat balance to 10⁻⁹ W on a real board;
* **against a measured case** (Meinders' heated cube in a turbulent
  channel, `docs/meinders-cube-check.md`), the default laminar solve gets
  the whole cube's heat transfer within 3 %, each face within 12 % except
  the top (+20 %).

**Where it is not yet trustworthy, or not yet done:**

* it has not been validated against a measured board (one measured
  component in forced air is checked; still air and a populated board are
  not);
* LVEL turbulence now has the electronics tools' published cap (Dhinsa's
  AUTO_CAP, the automatic form of FloTHERM's LVEL_CAP): a turbulent
  channel's heat transfer +16 % (was +55 %), friction +13 % (was +38 %).
  Flow over components it still overpredicts: Meinders' cube +24 - 28 %,
  and no setting of the cap moves that (*Tuning LVEL*, below). It stays off
  by default; laminar is the right model for air over parts;
* the grid study first showed a 15 K jump at the finest grid. **That was
  a coupling error, now fixed** (*The grid question*, below). On the
  single grid the hottest part then read 120.7 °C at 2 mm, 119.0 °C at
  1 mm and 116.3 °C at 0.5 mm: converging, with 2 mm about 4 % of the
  rise above the finest;
* a plume near transition (a hot board in still air) does not fully settle
  in a steady solve. The board's temperatures wander by about 0.1 K per
  exchange and creep slowly. A run now stops once their averages have
  settled, which is within about 0.8 K of where 3,000 iterations got to;
* speed: with the whole iteration on the graphics card (*Speed plan*,
  below) the test board takes **53 s at the default 2 mm** in still air,
  38 s in forced air, 85 s at 1 mm and 3 minutes at 0.5 mm. That's down
  from 13, 31 and 102 minutes at the start of 12 Dec. Without a card
  (processor only) it is 84 s at 2 mm and 5.4 minutes at 1 mm;
* **the nested and single grids part at fine cells.** At 2 mm they give
  the same answer (U1 120.8 °C); at 1 mm 120.7 against 119.2; at 0.5 mm
  120.1 against about 116.5. I can't tell from runs alone which is nearer
  the truth (*Local refinement*, below). It is one more reason to check
  against a measured board;
* not done: a STEP chassis model with solved air, the hover readout of a
  sink's field.

Sixteen commits of mine, each with its tests (the last six include this
report), plus your roadmap commit. The whole suite passes (712 passed, on
the final code).

## What you can do now

1. **Conditions tab, Air model**: *Correlations (fast)* or *Solved air
   (CFD)*, the grid's smallest and largest cell, and turbulence (laminar or
   LVEL). Run (F5) as before; the Messages tab shows the air grid's size and
   each exchange.
2. **Surroundings panel** (sidebar, under Board Features): *Air region*
   (wire or faint faces in 3D), *Gravity* (an arrow), *Air slice* (after a
   solved run, 3D: the air's temperature on a level plane at a height you
   type, on the board's colour scale).
3. **Editor mode** (E): click a wall of the air region (2D) to select it;
   its panel has the six clearances, X/Y/Z size, each face (wall, open, air
   in) and the snap step. Drag walls in 2D (snap to the grid; Alt drags
   freely), or a face's square handle in 3D. Out of editor mode a click on
   a wall (or a 3D edge) still selects it, its values shown read only with
   an Edit button; the selection carries into and out of editor mode.
4. **Board view**: with solved air, the Air temperature and Convection
   coefficient modes show the air beside each node and the coefficient to
   the room's air; a generated or STEP heatsink is coloured by its own
   temperature field in 3D.
5. **Help tab**: Surroundings, Editor mode and Air model are written up.

## The work, phase by phase

| Phase | What was built | Where |
|---|---|---|
| 0 Engine study | 2D prototype (SIMPLEC, staggered, Boussinesq, conjugate); OpenFOAM and FDS installed outside the repo and driven; the study | `fyta/cfd/fv2d.py`, `studies/cfd_engine/`, `docs/cfd-engine-study.md` |
| 1 Air region | The region (clearances, faces, one object with the enclosure); Surroundings panel; drawing in 2D/3D; editor (select, 2D drag with snap, 3D handles, form); Cartesian mesher | `fyta/cfd/region.py`, `mesh.py`, `fyta/viewer/region_editor.py`, `surroundings_panel.py`, `air_region_view.py` |
| 2 3D solve, coupled | 3D solver (one momentum kernel for all axes, multithreaded); multigrid solvers; coupling with the board model; board-model hooks; Air model setting | `fyta/cfd/fv3d.py`, `linsolve.py`, `coupling.py`, `fyta/thermal/fem.py` |
| 3 Forced air, turbulence | Inlet from the flow direction; volume flow; fan operating point from the solved pressure; LVEL with Poisson wall distance | `coupling.py`, `fyta/cfd/turbulence.py` |
| 4 Radiation, heatsinks | View factors from the board's faces by rays through the grid; heatsinks' fins resolved, generated/STEP sinks conducting with their own field (your roadmap plan) | `fyta/cfd/radiation.py`, `geometry.py`, `coupling.py`, `board_view.py` |
| 5 Speed, packaging, display | Inner-solve tuning (2x); Numba cache and sources for a frozen build; the air slice | `fv3d.py`, `fyta/cfd/__init__.py`, `packaging/FYTA.spec`, `board_view.py` |

### The checks

| Check | Result |
|---|---|
| 2D heated cavity, Ra 10³ - 10⁶ (de Vahl Davis; Hortmann; Le Quéré) | Nu 8.8252 at 10⁶ against 8.825; all within 0.7 % of de Vahl Davis |
| 2D laminar flat plate, forced (Pohlhausen) | 0.994 - 1.008 along the plate |
| 2D vertical plate, natural (Ostrach) | within 0.2 % mid-plate, 1.9 % on the average |
| 2D part on a board in a box, against OpenFOAM | part rise within 0.5 %, board and air means within 0.05 K |
| 3D heated cube (Tric et al. 2000) | +0.17 % (10⁴, 32³), +0.08 % (10⁵, 48³), +0.002 % (10⁶, 64³) |
| 3D gravity along each axis | identical to round-off (the axis permutation is right) |
| 3D laminar channel, developed Nu 7.541 | 7.485 (-0.7 %) |
| 3D turbulent channel, LVEL vs Gnielinski | bare LVEL +45 - 55 % (Nu), friction +32 - 38 %; with the cap (FYTA's LVEL now) +16 % and +13 % |
| View factor to a parallel square (closed form) | within 2 % |
| Coupled solve on the fixture board | heat balance 10⁻⁹ W; converging with the grid (grid study below) |

### The grid study (the fixture board)

The test fixture's carrier board, run with the correlations and then with
solved air at three grids. Temperatures are in °C. *h* is the coefficient
to the room's air (q / (T - T_room)), in W/m²K, averaged over each face.

**Now** (the gap fixed, runs stopping once the board settles):

| Air model | Grid (cells) | Time | Air iterations | U1 | Q1 | U2 | U3 | Board max | h top / bottom |
|---|---|---|---|---|---|---|---|---|---|
| Still air, correlations | - | 5 s | - | 108.9 | 76.4 | 73.0 | 63.2 | 96.5 | 7.19 / 3.63 |
| Still air, solved | 2 mm (322k) | 3.6 min | 1,300 | 120.7 | 83.6 | 78.8 | 71.2 | 107.3 | 3.38 / 4.04 |
| Still air, solved | 1 mm (909k) | 12.6 min | 1,900 | 119.0 | 82.7 | 78.4 | 70.1 | 105.8 | 3.70 / 4.32 |
| Still air, solved | 0.5 mm (2.46M) | 30 min | 1,250 | 116.3 | 80.5 | 76.0 | 67.3 | 103.0 | 4.75 / 5.78 |
| Forced 1 m/s, correlations | - | 4 s | - | 89.2 | 62.7 | 63.8 | 49.6 | 78.8 | 9.74 / 9.74 |
| Forced 1 m/s, solved | 2 mm (322k) | 3.1 min | 1,100 | 102.2 | 74.1 | 71.8 | 55.8 | 89.6 | 10.5 / 10.1 |
| U1 at 9 W, solved, from rest | 2 mm | 4.0 min | 1,350 | 130.9 | 84.8 | 79.7 | 73.7 | 115.8 | 3.43 / 4.06 |
| U1 at 9 W, solved, from the 8 W run's air | 2 mm | 2.6 min | 850 | 130.8 | 84.8 | 79.7 | 73.7 | 115.7 | 3.44 / 4.07 |

**Before** (every run went to the 3,000-iteration cap): 2 mm 13 min, U1
120.3; 1 mm 31 min, U1 118.3; 0.5 mm 102 min, U1 103.4; forced 1 mm
21 min, U1 98.8.

What this shows:

* **The grid now converges.** U1 falls 1.7 K from 2 mm to 1 mm and
  2.7 K from 1 mm to 0.5 mm. The 0.5 mm run stopped a little early on
  its settling test, by 0.5 - 0.9 K against a 3,000-iteration run.
  The default grid reads about 4 % of the rise above the finest one.
* **A warm rerun matches a run from rest** to 0.1 K, in 63 % of the
  iterations. It can't stop before 10 exchanges (500 iterations), so a
  small change still costs a couple of minutes.
* **Solved air reads hotter than the correlations**: by about 10 K for U1
  in still air, and 13 K in forced air at 2 mm. In still air the solved
  top-face coefficient is about half the correlation's (3.4 - 4.8
  against 7.3), because the correlations treat the top as a free plate.
  In this region the top face sits under the parts' own plumes. Which
  one is closer to a real board needs a measured case.

### The grid question: what the jump was

Under U1 there is a 0.35 mm gap between the board and the body. The 2 and
1 mm grids merged it away, so the body sat on the board. The 0.5 mm grid
kept it as one layer of air cells. In the board model that gap belongs
to the board model itself. U1 is a two-resistor part, so the board under
it is shaded (no air there) and its θJB already carries the heat that
crosses the gap. Once the air grid resolved the gap, U1's case
underside gained a large conductance (0.229 W/K against 0.124) to air
held near the board's temperature. The board model counted that as case
convection: 2.37 W against 1.28 W at the same exchange. It also never
took that heat back into the board under U1. About 1.1 W of the board's
11.5 W left through a path that does not exist, and U1 read 15 K low.

The 0.5 mm run with the gap filled in the air grid (and nothing else
changed) gave U1 116.8 °C after 3,000 iterations, in line with the
coarser grids. The fix (*Decisions*, 19) makes the air grid follow the
board model's own rule at every grid size.

### Speed

The heated cube on this machine (20 threads), 40 iterations each, with
nothing else running. Times are seconds per iteration.

| Cells | Per iteration | Momentum (assemble + solve) | Pressure (assemble + solve) | Temperature (assemble + solve) | Axis permutation | Correction |
|---|---|---|---|---|---|---|
| 262k (64³) | 0.13 | 0.030 | 0.038 | 0.033 | 0.017 | 0.009 |
| 1.0M (100³) | 0.47 | 0.096 | 0.159 | 0.113 | 0.055 | 0.034 |
| 2.1M (128³) | 1.18 | 0.215 | 0.360 | 0.360 | 0.142 | 0.073 |

The coupled board costs a little more per iteration than the cube: 0.17 s
at 322k cells, 0.40 s at 909k and 1.45 s at 2.46M, because of the
exchanges, the solids and the radiation rays. Time grows slightly faster
than the cell count (memory bandwidth). A run now takes 1,100 - 1,900
iterations instead of 3,000, which is most of the gain. The rest of the
way to Icepak-like times is fewer cells: local refinement (*What to do
next*).

### Local refinement: nested grids (step 4)

**What it is.** A fine grid covers only a box round the board and its
parts: 20 mm past them at the sides and below, 30 mm above. A coarse grid
at the largest cell size covers the whole region. Inside the box, the coarse
grid's lines are a subset of the fine grid's, so each coarse cell there is a
block of fine cells. The two grids take turns, 10 iterations each:

* the coarse cells inside the box (less a one-cell overlap) take the fine
  grid's answer, averaged over their blocks;
* the fine grid's sides take the coarse grid's air. Where the coarse air
  comes in, its velocity is given; where it goes out, the side is open to
  the coarse grid's pressure. Both take the incoming air's temperature and
  the velocity along the side;
* the values passed move halfway each turn.

Two simpler versions blew up on the test board. Giving every side's
velocity made the fine grid's plume fight the coarse grid's lagged one.
Making every side open let air coming in through a side run away (the
region's own openings already guard against this, by treating inflow
against total pressure; the nested sides now do too).

**Cells.** About half: 2 mm 322k → 138k; 1 mm 909k → 455k; 0.5 mm
2.46M → 1.36M. The full refinement estimate was 4-5.5 times fewer. The
fine box is still a Cartesian grid inside, so its own lines still run
across it.

**Time and answer on the test board**, U1 in °C. Both columns use the new
exchange settings (decision 24):

| Case | Single grid | Nested grids |
|---|---|---|
| Still air, 2 mm | 197 s, 120.85 | 144 s, 120.84 |
| Still air, 1 mm | 466 s, 119.21 | 396 s, 120.71 |
| Still air, 0.5 mm | (1,815 s, 116.3, older settings) | 1,630 s, 120.08 |
| Forced 1 m/s, 2 mm | (188 s, 102.2, older settings) | 133 s, 98.92 |
| Forced 1 m/s, 1 mm | (1,269 s, 98.8, older code) | 305 s, 95.24 |
| U1 at 9 W, 2 mm, from the 8 W run's air | - | 112 s, 131.00 (144 s, 130.99 from rest) |

**What this shows:**

* **Speed:** nesting gains 1.2 - 1.4 times at 2 and 1 mm. Most of the
  day's gain came from the exchange settings (decision 24). The fine grid's
  own iterations are 3.8 times faster than the single grid's. But the
  coarse grid's turns cost a fixed share. So does the board model's own
  solve: 2 s per exchange, about 45 % of a default run now (see *What to
  do next*).
* **Answer:** identical at 2 mm. At 1 mm the nested grids read 1.5 K
  hotter. Twice the box (120.08) or 4 mm coarse cells (120.23) close about
  0.6 K of that. At 0.5 mm the gap is about 3.5 K: the single grid keeps
  falling (116.3 - 116.8), the nested grids hardly move (120.1). Either the
  nested grids miss something outside the box that matters at fine cells,
  or the single grid's 0.5 mm slivers far from the board (cells 0.5 by 8 mm)
  bias it. A measured board would settle it.
* **Forced air** moves 3.7 K from 2 mm to 1 mm on the nested grids, more
  than in still air: the boundary layers along the flow want finer cells.

### Meinders' heated cube: the first measured check

A 15 mm cube with a copper core held at 75 °C under 1.5 mm of epoxy, in a
51 mm channel of turbulent air at Re_H 2750 - 4970. The measured values
come from Meinders' 1998 TU Delft thesis (read off its Fig. 5.41; the
thesis is open in the TU Delft repository). The full write-up is in
`docs/meinders-cube-check.md`. Each face's convection coefficient at
Re 4440, averaged over the last 1,500 iterations (the wake sheds):

| | Front | Back | Top | Side | Cube |
|---|---|---|---|---|---|
| Measured (W/m²K) | 84.1 | 60.0 | 55.2 | 66.8 | 65.8 |
| Laminar, 0.5 mm | −8 % | −12 % | +20 % | −6 % | **−3 %** |
| LVEL, 0.5 mm | +25 % | −7 % | +70 % | +22 % | +25 % |
| LVEL, 0.3 mm | +21 % | −10 % | +62 % | +19 % | +21 % |

At Re 2750 and 4970, LVEL's cube is +25 % and +29 %. The finer grid moves
LVEL by 3 points: the error is the model, not the grid. The laminar solve
resolves the separated flow itself and lands within the measurement's
own 10 %.

### Tuning LVEL on the cube

LVEL now runs on the graphics card too (its viscosity worked out there by
the same code), so each cube run takes 100 s instead of 11 minutes. That
made a sweep practical. Study: `studies/lvel_tuning/` (`run.py`,
`profiles.py`, `results.json`); write-up in `docs/meinders-cube-check.md`.

**What the electronics tools do.** FloTHERM's capped LVEL ("Revised
Algebraic") limits the eddy viscosity to `0.01 ρ L V`, with a length and a
speed the user gives (for a channel, a sixth of its width and the inlet's
mean speed; the 0.01 was set on a channel's pressure drop). Dhinsa's
AUTO_CAP (University of Greenwich PhD thesis, 2006, section 4.4) takes both
from the solve: L the largest wall distance over 3, V the air's
volume-averaged speed. It applies the cap only away from walls (wall
distance over an eighth of the local half-gap), so the wall layers keep
the law of the wall. Dhinsa's own Meinders comparison is by surface
temperature only; it notes the capped LVEL is closer on the top face.

**Each variant on both cases** (cube at Re 4440 unless stated, the
channel at Re_Dh 10 000 against Gnielinski's Nu and Petukhov's friction):

| LVEL variant | Channel Nu | Channel friction | Cube | Cube top |
|---|---|---|---|---|
| Laminar (no LVEL) | −75 % | −68 % | −4 % | +20 % |
| Bare LVEL | +55 % | +38 % | +24 % | +70 % |
| **Cap, published constants (now FYTA's LVEL)** | **+16 %** | **+13 %** | **+24 %** | +72 % |
| ... at Re 2750 / 4970 | | | +25 % / +28 % | +85 % / +67 % |
| Cap 0.002 (a fifth) | −46 % | −37 % | +25 % | +69 % |
| Cap 0.002, at the walls too | −47 % | −38 % | +25 % | +75 % |
| Cap 0.005, at the walls too | −16 % | −11 % | +22 % | +68 % |

**Why the cube does not tune.** Above the cube's top face, bare LVEL's
viscosity is 5 times the air's 1.3 mm up and 11 times 2.4 mm up. Upstream
of the front face it is 4 times at 2.4 mm. That is inside the faces' own
boundary layers, which on a 15 mm face at these speeds are laminar. The
published cap is about 25 times the air's there and applies only farther
out, so it changes nothing. Lowering the cap, or applying it at the walls
too, cuts the channel's wall layers by the same law (they are really
turbulent) long before it reaches the cube's: the channel falls to −47 %
while the cube stays at +25 %. LVEL works from the local speed and wall
distance alone, so it cannot tell a short laminar face from a developed
turbulent wall. Fixing that needs a model that carries turbulence along
with the flow (one or two transport equations, or a transition model).

**Result.** FYTA's LVEL is now the capped one with the published
constants: it improves channels and ducts and leaves the cube as it was.
Laminar stays the default and is the right choice for air over parts
(decisions 33 - 34).

### A measured board: Eveloy's single-part board

A 3 W, 28 mm PQFP-160 on the SEMI G42-88 test board, vertical, in still
air and a wind tunnel, junction temperatures measured (Eveloy's DCU thesis,
2003; full write-up `docs/eveloy-board-check.md`). FYTA reads 15 - 18 K low
in still air with both air models (-28 % correlations, -25 % solved air at
2 mm, -23 % at 1 mm), less in moving air. The board's own spreading checks
out; the part sheds too much from its own surface (36 - 40 % of the power
from its top and sides, the thesis's model 24 %). Two causes are found and
then fixed (decision 41): a part with no 3D model got a body as big as its
pads' outline (32.2 mm, not 28 mm), and a body's convection was worked out
as if it stood alone in still air. After the fixes the heat into the board
matches the thesis's within a few per cent at every speed, and the
correlations read -10 to -1 K with the junction-to-board resistance derived
from the part's cross-section (6 K/W), -4 to +4 K with 10.5 K/W, which the
measured board temperature beside the part supports. Solved air reads
4 - 5 K cooler than the correlations in still air (its part convection
comes from the air grid), and forced air there is not grid-independent at
2 mm.

Then the populated board from the same thesis: fifteen parts at 3 W on a
233 x 178 mm board, all powered and each alone, predicted with each package
design's junction-to-board resistance set from its single-part measurement.
With all fifteen on, solved air follows the measured pattern (the bottom
row about 15 K cooler than the rows above) and reads about 5 K high on
average with its grid converged (mean 5.4 K at 0.5 mm, 2.7 K at 2 mm); the
correlations average 5.7 K but read the bottom row 10 - 13 K high, as one
coefficient for a whole vertical face cannot know the bottom parts get the
fresh air. Each part alone: solved air 2.2 K, correlations 6.4 K on average.

### Why Icepak is faster, and what closes the gap

Icepak solves a tutorial board in minutes because:

1. its mesher grids in several levels, so cells are fine only near
   objects (FYTA's nested box is one level of this);
2. Fluent's solver can couple pressure and velocity and solve them with
   algebraic multigrid, converging in hundreds of iterations, not
   thousands;
3. the board's conduction is in the same system as the air: no exchange
   with a separate board model;
4. its default tolerances are loose and its default turbulence model is
   cheap;
5. demo models are small; detailed boards take tens of minutes to hours
   there too.

You asked me to work through the five ways to close the gap without
stopping (*Speed plan*, below).

### Speed plan (S1 - S5)

| Step | What | Result |
|---|---|---|
| S1 | Main's board-model speed-ups merged in; the board model starts each exchange from its last answer | its solve per exchange 2 s → 0.35 s; test board at 2 mm 144 → 84 s |
| S2 | Multi-level nesting | not built (decision 30) |
| S3 | Coupled pressure-velocity solver | 2D prototype; not built in 3D (decision 29) |
| S4 | Single precision for the matrices and solves | 1.6 times the speed per iteration on the processor at 1M cells; the same answer to 5 digits; now the default |
| S5 | The whole iteration on the graphics card (CuPy, the RTX 5080): assembly and solves | 8 times the speed per iteration at 1M cells, 16 at 2.1M; test board at 1 mm 326 → 85 s, 0.5 mm 30 min → 3 min |

Seconds per iteration on the heated cube:

| Cells | Processor, double | Processor, single | Card, solves only | Card, whole iteration |
|---|---|---|---|---|
| 0.26M (64³) | 0.139 | 0.102 | 0.080 | 0.039 |
| 1.0M (100³) | 0.507 | 0.325 | 0.234 | **0.062** |
| 2.1M (128³) | 1.255 | 0.827 | 0.470 | **0.080** |
| 4.1M (160³) | - | - | - | 0.12 |

(The card's columns are single precision; on the card, double is as fast.)
With only the solves on the card, the processor's share (the assembly, the
axis permutation, the corrections: 0.15 s at 1M) is what is left. With the
whole iteration on the card, the fields stay there from the first
iteration to the last, and what is left is the fixed cost of each step
(Python and synchronising at each dot product). That is why 0.26M cells
cost two-thirds of what 1M do.

On the test board (U1 in °C):

| | Before S1 (nested) | Processor, nested | Card, solves only, nested | Card, whole iteration, nested | **Card, whole iteration, one grid** |
|---|---|---|---|---|---|
| Still air, 2 mm | 144 s | 84 s (120.84) | 75 s | 77 s | **53 s (120.89)** |
| Still air, 1 mm | 396 s | 326 s (120.71) | 204 s | 123 s | **85 s (119.20)** |
| Still air, 0.5 mm | 1,630 s | - | - | 266 s (120.00) | **182 s (118.77)** |
| Forced 1 m/s, 2 mm | 133 s | - | - | - | **38 s (102.00)** |
| Forced 1 m/s, 1 mm | 305 s | - | - | - | **69 s (99.80)** |

The board model's solves are now 9 - 25 s of each run (0.33 - 0.47 s
each). On the card, the nested grids are slower than one grid (decision
32). With the same stopping settings, the single grid now reads 118.8 °C
at 0.5 mm, not 116.3. So the nested and single grids differ by 1.2 K at
0.5 mm, not 3.5 K: much of the earlier gap was where each run stopped.

## Decisions for you to review

Each was made on the way, by me, on the evidence noted. The numbers are
the order I would look at them in.

1. **Default grid: 2 mm smallest cell, 8 mm largest.** Chosen for run
   time: 3.6 minutes on the fixture board. It reads 1.7 K above 1 mm and
   4.4 K above 0.5 mm (about 4 % of the rise, on the hot side). The
   alternatives are a finer default (1 mm, 13 minutes), or local
   refinement (not built), which would give 1 mm accuracy near the parts
   at nearer 2 mm cost. *Settings: `air_fine_mm`, `air_max_mm`.*
2. **Turbulence off (laminar) by default; LVEL optional.** LVEL as defined
   (Agonafer et al. 1996, κ 0.417, E 8.6, Prt 0.85 - constants from memory,
   to check against the paper) overpredicts a smooth channel by 45 %. Most
   forced air over boards is laminar (Re 6 000 - 12 000 over 100 mm at
   1 - 2 m/s). An outer-layer limit on LVEL's viscosity would likely fix
   the channel; it is not in, as there is no measured case to tune it
   against yet (Meinders' cubes are the planned one). *Since: the cap is in
   (decision 33) and fixes most of the channel; the cube does not tune
   (decision 34).*
3. **The coupling: Dirichlet-Robin, every 50 air iterations, halfway
   damping.** The board model hands the air its surfaces' temperatures; the
   air hands back each patch's conductance to the air cell beside it and
   that cell's temperature. Exchanging before the air converges (rather than
   solving the air fully each time) cut a run from 37 to 12 minutes and
   stopped the oscillation. A run stops when the board has settled
   (decision 20), when the board moves less than 0.05 K and the air has
   converged, or at 3000 air iterations (`air_max_iterations`) with a
   warning in the log.
4. **What the views and report call the coefficient.** Internally each
   node's coefficient is to the air cell beside it (it depends on the
   grid); what is shown and reported is q / (T - T_room), comparable with
   the correlations'.
5. **A steady solve for flows that may not be steady.** A hot board's plume
   in still air is near transition, and the steady solve then wanders. The
   board's temperatures wander by about 0.1 K per exchange; the air's
   residual does not fall. The run stops on the board's averages
   (decision 20) and reports the last exchange. A transient solve would
   be the next step if this matters.
6. **Box walls held at the correlations' inner-wall temperature.** The box's
   walls are not solved (no conduction through them, no outside
   convection): their temperature comes from the plain-box correlation.
7. **Forced air: the whole upstream side of the region is the inlet**, at a
   uniform speed: the Conditions tab's speed, or its volume over that
   side's area (the correlations use the duct's area instead). The opposite
   side is open; the other sides keep their own setting. A side marked *Air
   in* in the region's panel wins.
8. **A fan's operating point** comes from the inlet's mean static pressure
   over the outlet's, with a square-law system curve through the present
   point, moved halfway each exchange.
9. **Heatsinks** (your roadmap plan): a generated or STEP sink conducts in
   the grid (its material's k), the heat from the board model's link
   entering the base cells on the part, no conduction between it and the
   part in the grid (the board model's interface link carries that), the
   base's spreading resistance dropped from the link (the grid carries it).
   A rated sink stays a node at its rating, but still blocks and warms the
   air. A sink's grid lines have their own fineness (half its smallest
   feature), so fins resolve whatever the grid's general setting; they run
   across the whole region (a Cartesian grid's cost).
10. **Radiation by view factor**: 96 cosine-weighted rays from each board
    patch; what is seen is taken as black (no reflections, no emissivity of
    its own); bodies and sinks keep the face's one surroundings; the board's
    edges keep their correlations.
11. **No solved air with an imported STEP chassis model**: the chassis's own
    solve runs instead. Combining them needs a choice of who owns the
    enclosure's walls (the chassis's conducting solids, or the air region's
    walls).
12. **The air region is placed against the board alone** (outline and
    thickness, not the parts), so it is the same in 2D, 3D and a run. Open
    air's default reach: half the board's larger side beside it, one side
    above, half below (assumed).
13. **One object with the enclosure**: once the region is set, the
    Conditions tab's box size and standoff follow it; typing a box size
    resizes the region keeping its two clearances' ratio; a thicker wall
    keeps the outside size (the inside shrinks). *Reset* in the region's
    panel forgets it.
14. **Snapping**: side walls snap to multiples of the step from the board's
    origin (the grid editor mode draws); the top and floor snap by their
    clearance. Alt drags freely. 3D handle drags are read along the axis's
    straight on-screen image (under 1 % perspective error).
15. **The copied FYPA viewer (`fyta/viewer/fypa_copies/gl_mesh_viewer.py`)
    has three FYTA additions**: a snap-step grid, 3D handle drag signals,
    and a "veil" (see-through fills drawn without depth). Each is marked in
    its header. They should go back to FYPA, or stay FYTA's own.
16. **Numerics**: SIMPLEC with continuity subtracted from the equations
    (bounded before mass balances); bounded (van Leer) convection for
    temperature, central for momentum; an opening's own face damped by a
    lagged term and SIMPLE's coefficient (it blew up on a 1 mm grid
    without); inner solves loose (0.4 of their starting residual; pressure
    0.1); constant air properties at the ambient (Boussinesq).
17. **Dependencies and packaging**: Numba 0.68.1 added; `fyta.cfd` ships its
    `.py` sources in a frozen build and Numba caches in
    `%LOCALAPPDATA%\FYTA\numba-cache`. Not yet tried in a frozen build.
18. **Outside the repo**: OpenFOAM v2606, FDS 6.11.2 and MS-MPI (from
    conda-forge, for OpenFOAM's DLLs) in `C:\CTD\Anarthrous\FYTA-CFD-engines`.
    OpenFOAM's installer may have added an uninstall entry or shortcuts.

19. **Air under a part: the board model's when it shades the board.** A
    part whose body sits 1 mm or less above the board, or whose standoff is
    assumed, is placed on the board in the air grid at every grid size.
    The board model already carries that gap (its own link across it, or a
    two-resistor part's θJB), and shades the board under it. Left in the
    grid, a fine grid resolved it, and heat left the model through it (the
    grid question, above). A part standing more than 1 mm clear keeps its
    air underneath where the grid resolves it, as the board model also
    treats it as open. This is the same 1 mm rule as the board model's
    (`OPEN_GAP_MM`).
20. **When a run stops: the board settled.** Every 5 exchanges (250 air
    iterations), the means of the last 5 exchanges are compared with the 5
    before, for the board's hottest node, every part's junction and every
    heatsink. The run stops when each moved less than 0.5 % of its rise,
    or 0.2 K if more. I picked the values on the 0.5 mm run's 60-exchange
    trace: half the iterations, within 0.8 K of where 3,000 got. Tighter
    (0.2 %) stops later (about 2,100 iterations, within 0.5 K). The
    Messages tab and the report say which way a run stopped (settled,
    converged, or at the limit).
21. **A rerun starts from the last run's air**, when the flow is the same
    kind (gravity's direction, the inlet side, the turbulence model). On
    the same grid it is taken as it is; on another grid it is interpolated
    onto the new one. The board model also starts from it (not from the
    correlations), and a conducting heatsink from its last conductance.
    The window passes the analysis it is showing, including one reopened
    from the saved solve. Scenarios and the command line start from rest,
    so that their answers don't depend on what ran before. The answer
    matched a run from rest to 0.1 K on the fixture board.
22. **The board's edges are in both models.** The board model gives its
    edges the correlations (to the room's air). In the air grid the board's
    edge cells are held at the board's temperature and warm the air beside
    them, but that heat is not exchanged back. So about 0.5 W on the
    fixture board warms the air without leaving the board model by that
    route, which errs on the warm side. Exchanging the edges as the faces
    are exchanged would close it; it is not done yet.

23. **Nested grids on by default** (Conditions: *Fine grid only round the
    board*). The fine box reaches 20 mm past the solids at the sides and
    below and 30 mm above. I picked these on a heated plate, where 15 - 20 mm
    at the sides kept the heat within 1 - 3 % of the single grid and 10 mm
    did not. The grids overlap by one coarse cell, take 10 iterations a turn,
    and the values passed move halfway each turn. No nesting when the box
    would be over 60 % of the region (a tight enclosure), or a box side
    within two coarse cells of the region's side (that side is the
    region's own). Off gives the single grid. The open question at 0.5 mm
    (above) is why I'd look at this one first.
24. **Exchange every 25 air iterations, moving 70 % of the way** (was
    50 and 50 %). How many exchanges a run needs is set by the coupling's
    damping, hardly by the air's iterations between them: every 100 took
    the same 27 exchanges as every 50, for twice the time. On the test
    board 25 and 70 % gave the same answer to 0.07 K in about two-thirds
    of the time. The settling test's windows are now at least 250 air
    iterations each, so shorter exchanges don't loosen it. This applies to
    the single grid too (3.6 → 3.3 minutes at 2 mm).

25. **Main merged into `feature/cfd`** (at your instruction, S1). The
    conflicts and how I settled them:
    * main's tangent (Newton) radiation now takes each node's own
      surroundings when solved air gives them (it took the face's one);
    * the Air model became its own page in Conditions (main split
      Conditions into pages), with a status word (correlations, or solved
      and its cell size);
    * Surroundings became a collapsible sidebar section like main's others;
    * main's editor snap grid (placed parts) and the air region's snap step
      both stay. They should become one grid; not done yet;
    * main's pin heatsinks stand on the base without a cap under each pin,
      which the air grid's inside test reads as open. The air grid now caps
      each open ring of edges (the sink's volume in the grid is within 3 %
      of its own).
26. **The board model starts each exchange from its last answer**
    (`ThermalModel.solve(start=...)`, `last_rise`). Fewer iterations, the
    same answer (a test checks both).
27. **Single precision by default** (`air_precision`): the matrices and
    linear solves in single, the fields in double. The cube gives the same
    Nusselt number to 5 digits; the test board the same temperatures to
    0.01 K. It is 1.6 times the speed per iteration at 1M cells.
28. **The graphics card when there is one** (`air_device`: auto, gpu or
    cpu; auto by default). Through CuPy, an optional extra (`uv sync
    --extra gpu`, CUDA 12 libraries included):
    * laminar air: the whole iteration runs on the card
      (`fyta/cfd/gpu_fv3d.py`). Its momentum, energy and pressure kernels
      are the processor's translated line for line into CUDA, and they give
      the processor's fields to 10⁻⁶ after 40 iterations (tests on a
      channel with every kind of side and solid, and on nested sides);
    * LVEL (since decision 35): the whole iteration too, its viscosity
      worked out on the card by the processor's own code;
    * without CuPy or a card, the processor runs everything, as before.

    CuPy is installed in the `FYTA-CFD` worktree's environment only, not
    main's.
29. **No 3D coupled solver (S3).** The 2D prototype
    (`studies/coupled2d/`) solves momentum and continuity together by a
    direct solve each iteration. It converged in 3.4 - 4.8 times fewer
    iterations than SIMPLEC (cavity Ra 10⁵: 49 - 71 against 235; Ra 10⁶:
    119 against 410), to the same Nusselt number. At Ra 10⁶ it needed the
    temperature damped (0.5), otherwise it oscillated. But its time was
    SIMPLEC's (16.8 against 15.6 s at Ra 10⁶), because each iteration is a
    bigger solve. In 3D there is no direct solve: the coupled system needs a
    block-preconditioned iterative solver, typically 2 - 4 times SIMPLEC's
    cost per iteration. The net gain I'd expect is 1 - 2 times, for a large
    rewrite that would also need its own benchmark checks. The card (S5)
    gives more for less, so I stopped S3 at the prototype.
30. **No multi-level nesting (S2).** The timings changed the order. On
    the card cells are cheap, and even one level of nesting is slower than
    one grid (decision 32); more levels would add more turns. On the
    processor, at the default 2 mm, the run is dominated by fixed costs per
    exchange, not cells. A tree of grids would also need each child grid
    exchanged with its parent, and the board model's coefficients gathered
    from whichever grid is finest at each node. It only pays on a computer
    without a card, at 1 mm or finer, so I stopped it there.
31. **Laminar stays the default; LVEL is not to be relied on.** Meinders'
    cube confirms decision 2: laminar −3 %, LVEL +21 - 29 % on the whole
    cube. *Since: decisions 33 - 34.*

32. **On the card, one grid; nested grids on the processor only.** The
    nested grids take turns with a coarse grid that runs on the processor,
    copying values each 10 iterations. On the card those turns cost more
    than the cells they save: 85 s for one grid against 123 s nested at
    1 mm, 182 s against 266 s at 0.5 mm. The *Fine grid only round the
    board* switch now applies on the processor only; its tooltip and the
    Help say so.

33. **FYTA's LVEL is now capped, with the published constants.** The cap
    is Dhinsa's AUTO_CAP: `mu_t <= 0.01 ρ (max L / 3) V`, V the air's
    volume-averaged speed, applied where the wall distance is over 0.125 of
    the local half-gap (`fyta.cfd.turbulence.Lvel`). The constants are the
    thesis's (FloTHERM's 0.01, its 1/3 and 0.125), not fitted by me. It
    takes a turbulent channel from +55 % to +16 % on Nu and +38 % to +13 %
    on friction, and changes nothing on the cube. In still air the cap is
    tiny (V is small), so LVEL there stays near laminar as before. The bare
    model is kept only for comparison (`turbulence.UNCAPPED`); there is no
    setting for it. *Alternative: keep bare LVEL (simpler, but 55 % high on
    the case it is meant for).*
34. **No further tuning on the cube.** I tried a fifth of the cap, and the
    cap applied at the walls as well (at two strengths). The cube stayed at
    +22 - 25 % in every one while the channel went to −16 to −47 %
    (*Tuning LVEL on the cube*). The excess on the cube sits in the first
    1 - 2 mm of each face, in laminar boundary layers that LVEL, a local
    model, takes for turbulent ones. Fitting it would mean a knob that
    breaks the channel. So: laminar for air over parts (the default, −4 %
    on the cube); LVEL for long ducts and channels at Re_Dh over about
    5 000, where the boundary layers are really turbulent. The Turbulence
    field's tooltip and the Help say so. *Alternative: a transport-equation
    model (k-ω SST, or a transition model); a larger piece of work, and
    only needed if forced air over parts must beat laminar's accuracy.*
35. **LVEL runs on the card too.** Its viscosity each other iteration is
    worked out on the card by `fyta.cfd.turbulence`'s own functions (they
    take numpy or CuPy arrays); the wall distance once, on the processor.
    The card gives the processor's fields and viscosity to 10⁻⁶ after 40
    iterations, capped and bare (tests). A cube run: 100 s against 11
    minutes. With it the card's "solves only" path in `fv3d.solve` could
    never run, so it is gone.
36. **Air velocity arrows (your request).** A Surroundings row, *Air
    velocity*: after a run with solved air, arrows on a plane through the
    region over whatever the board view shows, each the air's direction
    there, its length and colour its speed. The plane is level at a height
    over the top face (the plan view shows that one, each arrow the air's
    level part), or upright along x or along y at an offset from the
    board's middle (3D). They have their own *Air speed* scale (scheme
    Viridis, its ends draggable) under the colour scale, shown with them.
    None where the air is under 2 % of the scale. The plane and its place
    are kept in the project file. *Later, at your request:* a fourth
    choice, *3D*, fills the whole region, and a Spacing line sets the
    arrows' spacing along x, y and z (5 mm each by default, the boxes of
    the plane's own axes showing; before, it was 36 arrows along the
    longer side, 5.6 mm on a 200 mm region). Past 150 000 arrows the
    spacing widens evenly, and the Air speed scale's title gives the
    spacing drawn ("arrows every 5.0 × 5.0 mm"). *Choices to review: one
    plane at a time, Z defaulting to 5 mm like X and Y, the 150 000 limit,
    arrows only after a solved-air run (the correlations have no air
    movement).*

37. **Layer spacing is for the eye only (your instruction).** It never
    changed the stored region, the settings or a solve, but the 3D view drew
    the region's bottom face (and the air slice, the velocity arrows and the
    3D models) moved down with the pulled-apart stack, so the box looked
    taller as the spacing grew; dragging the slider also stretched the
    whole view. Now the surroundings are drawn at their true heights, the
    layers (with the parts' bodies and heatsinks on them) alone move apart,
    and the drag redraws the stack (at most every 60 ms) instead of
    stretching everything. At a large spacing the lower layers can reach
    below the box's bottom face: that is the exaggeration, not the box.
    *Later:* 1x was not the stackup's thickness either (each gap was 0.8 %
    of the board's larger side, a 2.23 mm board drawn about 10.6 mm
    thick). Now 1x draws the stack as thick as the stackup, each step adds
    that thickness again, and the copper layers are evenly spaced through
    it (not at their own depths: a thick core looks like a thin one).

38. **Dragging the region's walls (your requests).** While a wall is
    dragged (a 3D face handle, or a wall in the plan view), the readout
    beside the cursor (the editor's, as when placing a part) gives that
    wall's clearance from the board and the region's size along its axis,
    e.g. "Above the top face: 35.0 mm / Region in z: 120.0 mm"; it goes when
    the drag ends. The 3D handles' outlines are thicker (2.4 px, was 0.8)
    and in their axis's colour, the view cube's red, green and blue; the one
    being dragged still fills yellow. *Alternative, if you prefer: the
    number on the face itself, or a dimension line from the board to the
    wall (mock-ups first).*

39. **Solved air twice as fast (your request: "measure it and make the
    change if worthwhile").** Measured on the QFN example (79k cells, the
    card) and on a board-in-a-box case at three grids
    (`studies/gpu_overhead/`):
    * the air on the card was mostly waiting, not computing: about 22 ms
      an iteration at 67k cells and only 35 ms at 398k. The largest part
      was the coarsest multigrid grid, smoothed with 240 separate kernel
      launches per cycle. It is now one launch (one block of threads doing
      all 120 sweeps, the same updates bit for bit): 22.5 to 9.7 ms an
      iteration at 2 mm, 24.9 to 13.2 at 1 mm, 34.6 to 16.6 at 0.5 mm;
    * the biggest cost of a whole run was not the card at all: every
      exchange triangulated the board model's nodes afresh (twice) to read
      its face temperatures into the air grid, 0.3 s each, 37 % of the run.
      The nodes and the cells are the same all run, so the triangles and
      weights are found once and each exchange is a weighted sum (the same
      values as before, to 10⁻⁹; test against scipy's interpolation).

    QFN example, solved air: first run 42.0 to **21.2 s**, rerun 33.8 to
    **13.9 s**, the same exchanges, iterations and temperatures. What is
    left: the board model's solve each exchange (about half the run now,
    0.36 s each) and about 8 ms an iteration of fixed cost on the card
    (kernel launches and 35 read-backs). *Not done: fusing the solvers'
    vector updates and read-backs on the card (perhaps 1.5 - 3 s on this
    run); a looser board-model tolerance on the early exchanges (about
    half of what is left, but it is main's solver and the run's
    accuracy: for you to decide).*
40. **The progress bar during a solved-air run.** It read 100 % as soon as
    the air solve started. Two causes: solved air announced one stage more
    than it declared (the convection stage, which the air's replaces, as
    well as its own), and the bar counted a stage done when it started
    (FYPA's dialog; main has the same, unnoticed as its last stages are
    short). Now solved air announces the stages it declares, and the bar
    shows the stages finished: the air's stage sits at 4 of 5 (80 %) while
    it runs. *Possible later: the air's stage filling the bar by exchange,
    though when it settles is not known ahead.*

41. **A part's body size, and a body's convection in its board face's
    boundary layer (your go-ahead, after the measured board).**
    * *Body size* (length and width) in the part editor, for a part with
      no 3D model: over its package's size and over its pads' outline (on
      a QFP that outline is 32 mm round a 28 mm body).
    * Natural air: a body's top and sides take the board face's own
      coefficient at the body's temperature (it stands in the air the face
      has warmed and set moving). Before: the top a lone plate of the
      body's size, the sides a plate as tall as the body (a 3.4 mm side got
      about twice the face's coefficient).
    * Forced air: the board's local flat-plate coefficient averaged over
      the body's run from the leading edge (lower for a body farther back).
      Before: a plate of the body's own size.

    This changes every correlations result with part bodies, not only
    solved air: on the measured board the heat into the board now matches
    the published model's (73 % against 76 % in still air), and the JEDEC
    θJA comparison moves closer for leaded packages (4 - 17 % below the
    data sheets, was 7 - 19 %) and a little warmer for exposed-pad ones
    (up to +31 %, was +26 %). It is in main's board model: it reaches main
    when the branch is merged. *Choices to review: the side faces at the
    face's coefficient (they are partly sheltered; the published model has
    them lower still), and forced air's averaging over the body's run.*

42. **Solved air's part convection left as it is; the Checklist asks for a
    finer grid in moving air.** On the measured single-part board, solved
    air's part convection is 1.26 times the published model's (not the
    1.5 first estimated), and it gives the board's measured vertical
    profile (warmer above the part than below), which the correlations
    cannot: no evidence to change it. In moving air its answer depends on
    the grid until the cells follow the boundary layers (4 m/s: 49.0, 42.0,
    39.6 C at 2, 1, 0.5 mm). Rather than a wall model (a larger change),
    the Checklist now says, in solved forced air, when the smallest cell is
    over a third of the laminar layer over the largest hot part, and gives
    the size (0.5 mm at 4 m/s for a 28 mm part). *Alternative: a laminar
    wall model, so a 2 mm grid gives a fine grid's answer.*

43. **3D arrows (your request).** Settings > Appearance > *Air velocity
    arrows*: *3D* (the default) or *Flat* (lines, as before). 3D: each arrow solid, a
    cylinder for its shaft (6 sides, 4.5 % of the arrow in radius, closed
    at its tail) and a shaded cone for its head (8 sides, 35 % of the arrow
    long, 13 % wide), drawn with the bodies so it reads from any angle; the
    plan view draws them flat. Kept for the app, not the project.

44. **Two new air region faces (the vented module).** *Insulated wall*: no
    heat through it (an insulated cover; the solver's adiabatic wall,
    radiating as the board). *Next board (a stack)*, over the parts only:
    an identical board one pitch away (a card cage). Each exchange it takes
    this board's back-face temperatures over the board's footprint (an
    insulated wall beyond), the heat it gives the air is handed to this
    board's back face as its convection, and each face radiates to the
    other's mean (the back face, node by node, to this board's top). One
    grid (no nesting) when it is used. *Alternative: real periodic
    boundaries in the solver (exact, a larger change).*
45. **The air's properties follow its temperature** (setting
    `air_variable_properties`, on by default). Viscosity and conductivity
    by Sutherland's laws per cell, and the buoyancy as the ideal gas's
    exact (rho_ref - rho(T)) g in place of the linear term, each
    iteration, on the card and the processor; the coupling's wall
    conductances use the same conductivity. Small where the air warms a
    few degrees (the Eveloy boards moved under 1 K), up to about 7 % of
    the rise in a hot chimney. Benchmarks called directly (the cavity, the
    cube, Meinders) keep fixed properties, as their references define.
46. **A part body radiates to what it sees.** Solved air casts from each
    body's top (or underside) through the grid each exchange and the board
    model takes that as the body's radiation surroundings (before: its
    face's, the room). In the vented module this was 2.2 W of 13.2 W
    radiated to the room from parts shut in a 6 mm slot. *Alternative:
    casting from several points per body (one is used).*
47. **Validation examples and the validation report (your request).**
    `tools/make_validation_examples.py` writes the measured boards as KiCad
    projects with their conditions and a README of the measured values
    (SEMI board in still air and a wind tunnel, the fifteen-part board, the
    vented module, the JEDEC board); File > Open Example lists them; each
    loads to within 0.02 K of the study's board built in code (tested).
    `docs/validation-report.md` brings every check together with a summary,
    the differences, their reasons and whether they are acceptable.

## What to do next (my recommendation)

1. Validate in still air: a natural-convection board with thermocouples
   (Meinders' cube covered forced air on one component).
2. Turbulence over parts: a transport-equation model (k-ω SST or a
   transition model) if forced air over components matters beyond what
   laminar gives; LVEL cannot do it (decisions 33, 34).
3. Speed: the board model's solve per exchange (about half a run now,
   decision 39); then fusing the card's vector updates and read-backs.
4. Exchange the board's edges (decision 22).
5. STEP chassis with solved air (decision 11).
6. Try a frozen build.

## Commits

All on `feature/cfd`, oldest first. None of them is merged into `main`.

| Commit | What |
|---|---|
| e19acbf | 2D prototype checked against benchmarks; air region; Cartesian mesher |
| 0e57998 | Air region shown (Surroundings panel) and edited in editor mode |
| 7f18a94 | *Yours*: heatsinks as conducting solids planned in the roadmap |
| fa96609 | Phase 0 engine study written up |
| 851d5fb | 3D solver (multithreaded, multigrid) coupled to the board model; forced air, fans, LVEL (phases 2 - 3) |
| cf762de | Heatsink fins resolved in the air; their conductance exchanged (phase 4) |
| 7952158 | Radiation by view factors through the air grid (phase 4) |
| a00af44 | Air slice in 3D; Numba cache and sources for a frozen build (phase 5) |
| cdfd931 | Help: solved air and the air slice |
| 1c4941d | Generated and STEP heatsinks as conducting solids with their own field (your plan) |
| 44d9860 | Roadmap, Help and assumptions brought up to date |
| 3c17fe6 | This report |
| 23339e9 | Grid question fixed (air under shading parts left to the board model); runs stop once the board settles; reruns start from the last air; report updated |
| 328448e | Nested grids (local refinement, step 4); exchanges every 25 iterations at 70 %; report, Help and developer guide updated |
| e20be07 | Main merged in (S1); pin sinks capped for the air grid |
| f5b581d | Meinders' cube checked; the board model starts each exchange from its last answer; single precision; the linear solves on the card; 2D coupled prototype |
| 497253e | The whole iteration on the card for laminar air; one grid there |
| dc6a840 | LVEL capped (Dhinsa's AUTO_CAP) and tried on the cube; LVEL on the card; air velocity arrows |
| 654c359 | Layer spacing for the eye only: the surroundings drawn at their true heights |
| 9d8456b | Main merged in again (first run's speed-ups: 44.2 s to 42.0 s on the QFN example's solved air, reruns unchanged) |
| (latest) | The whole iteration on the card (laminar); one grid on the card; report, Help and developer guide updated |
