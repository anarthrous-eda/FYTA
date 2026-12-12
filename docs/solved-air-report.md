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
* the coupled solve closes its heat balance to 10⁻⁹ W on a real board.

**Where it is not yet trustworthy, or not yet done:**

* it has not been validated against a measured board;
* LVEL turbulence overpredicts a smooth channel's heat transfer by 45 %
  (it is off by default);
* the grid study first showed a 15 K jump at the finest grid. **That was
  a coupling error, now fixed** (*The grid question*, below). On the
  single grid the hottest part then read 120.7 °C at 2 mm, 119.0 °C at
  1 mm and 116.3 °C at 0.5 mm: converging, with 2 mm about 4 % of the
  rise above the finest;
* a plume near transition (a hot board in still air) does not fully settle
  in a steady solve. The board's temperatures wander by about 0.1 K per
  exchange and creep slowly. A run now stops once their averages have
  settled, which is within about 0.8 K of where 3,000 iterations got to;
* speed: the 10-minute target is **met at the default and at 1 mm**. With
  the nested grids (*Local refinement*, below) the test board takes
  2.4 minutes at 2 mm in still air, 2.2 minutes in forced air, 1.9 minutes
  for a rerun after a change, 6.6 minutes at 1 mm and 27 at 0.5 mm, all on
  this 20-thread machine. That's down from 13, 31 and 102 minutes this
  morning;
* **the nested and single grids part at fine cells.** At 2 mm they give
  the same answer (U1 120.8 °C); at 1 mm 120.7 against 119.2; at 0.5 mm
  120.1 against about 116.5. I can't tell from runs alone which is nearer
  the truth (*Local refinement*, below). It is one more reason to check
  against a measured board;
* not done: a STEP chassis model with solved air, a graphics-card path,
  the hover readout of a sink's field.

Thirteen commits of mine, each with its tests (the last three include
this report), plus your roadmap commit. The whole suite passes
(593 passed, on the final code).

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
   freely), or a face's square handle in 3D.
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
| 3D turbulent channel, LVEL vs Gnielinski | +45 % (Nu), friction +32 % (LVEL's own limit in a channel core) |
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
   against yet (Meinders' cubes are the planned one).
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

## What to do next (my recommendation)

1. Validate against something measured: Meinders' heated cubes (forced,
   turbulent) and a natural-convection board with thermocouples.
2. Decide 1 and 2 above with those results (the default grid; LVEL's
   limit).
3. Speed:
   * the board model's solve is now about 45 % of a default run (2 s per
     exchange). Main has solver speed-ups this branch doesn't have yet
     (factorising once, starting from an estimated rise). Merging main
     into `feature/cfd` would bring them in. That's your call: it touches
     `fem.py` on both sides;
   * more levels of nesting (a finer box round each hot part), toward
     Icepak's multi-level grids;
   * keeping the axis permutation out of the iteration (about 12 % of
     each).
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
| (latest) | Nested grids (local refinement, step 4); exchanges every 25 iterations at 70 %; report, Help and developer guide updated |
