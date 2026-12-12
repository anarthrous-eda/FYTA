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
* **the coupled result is not yet grid-independent**, and this is the
  first thing to look at. On the fixture board in still air, the hottest
  part reads 120.3 °C at the default 2 mm grid and 118.3 °C at 1 mm, but
  103.4 °C at 0.5 mm. A step of 2 K followed by one of 15 K is not normal
  grid convergence, and I have not found the cause yet (see the grid
  study below). Until it is found, treat solved-air temperatures on a
  real board as provisional;
* a plume near transition (a hot board in still air) does not fully settle
  in a steady solve; the board's temperatures settle to about 0.1 K, the air
  does not;
* speed: the target of under 10 minutes for a board in a box is **not met**.
  The default 2 mm grid took 13 minutes on the fixture board, 1 mm took
  31 minutes and 0.5 mm took 102 minutes, all on this 20-thread machine
  and all stopping at the 3,000-iteration cap. The solver itself does
  about 2 million cell-iterations a second (0.47 s per iteration at a
  million cells);
* not done: a STEP chassis model with solved air, local grid refinement,
  a graphics-card path, the hover readout of a sink's field.

Ten commits of mine, each with its tests, plus your roadmap commit and
this report. The whole suite passes (583 passed, run on the final code).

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
| Coupled solve on the fixture board | heat balance 10⁻⁹ W; not grid-independent (grid study below) |

### The grid study (the fixture board)

The test fixture's carrier board, run with the correlations and then with
solved air at three grids. Temperatures are in °C. *h* is the coefficient
to the room's air (q / (T - T_room)), in W/m²K, averaged over each face.
"Last change" is how far the board moved in the final exchange.

| Air model | Grid (cells) | Time | U1 | Q1 | U2 | U3 | Board max | h top / bottom | Last change |
|---|---|---|---|---|---|---|---|---|---|
| Still air, correlations | - | 5 s | 108.9 | 76.4 | 73.0 | 63.2 | 96.5 | 7.19 / 3.63 | - |
| Still air, solved | 2 mm (322k) | 13 min | 120.3 | 83.4 | 78.7 | 70.9 | 106.8 | 3.25 / 3.95 | 0.08 K |
| Still air, solved | 1 mm (909k) | 31 min | 118.3 | 82.8 | 78.2 | 69.8 | 105.0 | 3.69 / 4.15 | 0.15 K |
| Still air, solved | 0.5 mm (2.46M) | 102 min | 103.4 | 79.4 | 75.4 | 64.6 | 92.2 | 2.58 / 5.01 | 0.12 K |
| Forced 1 m/s, correlations | - | 4 s | 89.2 | 62.7 | 63.8 | 49.6 | 78.8 | 9.74 / 9.74 | - |
| Forced 1 m/s, solved | 1 mm (909k) | 21 min | 98.8 | 73.4 | 73.0 | 55.2 | 87.1 | 9.13 / 9.13 | 0.34 K |

What this shows:

* **2 mm to 1 mm is close; 1 mm to 0.5 mm is not.** U1 drops 15 K and
  the board's maximum drops 13 K. The top face's coefficient *falls*
  while the bottom's rises. A refined boundary layer alone would not do
  that.
* **Every solved run stopped at the 3,000-iteration cap.** None of them
  met the air's own convergence test. The board's temperatures were still
  moving by 0.1 - 0.3 K per exchange, so part of the difference may be
  where each run happened to stop in a plume that does not settle.
* **Candidate causes, in the order I would check them:**
  1. the plume wandering (rerun 0.5 mm with more iterations, or average
     the last exchanges);
  2. the heat split between the board's faces, the part bodies and the
     sinks changing with the grid, as small bodies only start to resolve
     at 0.5 mm. I did not log that split, and logging it is the cheapest
     next check;
  3. the opening's boundary treatment on a finer grid. This is the area
     that once blew up at 1 mm.
* **Solved air reads hotter than the correlations** at 2 and 1 mm: by
  about 10 K in still air and in forced air. In still air the solved
  top-face coefficient is about half the correlation's (3.3 - 3.7
  against 7.2), because the correlations treat the top as a free plate.
  In this region the top face sits under the parts' own plumes. At 0.5 mm
  the gap closes to about 5 K for U1. Which one is closer to a real board
  needs a measured case.

### Speed

The heated cube on this machine (20 threads), 40 iterations each, with
nothing else running. Times are seconds per iteration.

| Cells | Per iteration | Momentum (assemble + solve) | Pressure (assemble + solve) | Temperature (assemble + solve) | Axis permutation | Correction |
|---|---|---|---|---|---|---|
| 262k (64³) | 0.13 | 0.030 | 0.038 | 0.033 | 0.017 | 0.009 |
| 1.0M (100³) | 0.47 | 0.096 | 0.159 | 0.113 | 0.055 | 0.034 |
| 2.1M (128³) | 1.18 | 0.215 | 0.360 | 0.360 | 0.142 | 0.073 |

The coupled board costs a little more per iteration than the cube: 0.25 s
at 322k cells, 0.62 s at 909k and 2.0 s at 2.46M, because of the
exchanges, the solids and the radiation rays. Time grows slightly faster
than the cell count (memory bandwidth). A 10-minute run therefore allows
about 1,000 iterations on a million cells, so the 3,000-iteration cap
alone puts a million-cell board at about 30 minutes. The ways to cut that
are listed under *What to do next*.

## Decisions for you to review

Each was made on the way, by me, on the evidence noted. The numbers are
the order I would look at them in.

1. **Default grid: 2 mm smallest cell, 8 mm largest.** Chosen for run
   time. On the fixture board, 2 mm is within 2 K of 1 mm but 17 K off
   0.5 mm, and the cause of that gap is still open. So this default
   cannot be confirmed until the grid question is settled. The
   alternatives are a finer default (1 mm), with runs of half an hour, or
   local refinement (not built). *Settings: `air_fine_mm`, `air_max_mm`.*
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
   stopped the oscillation. A run stops when the board moves less than
   0.05 K and the air has converged, or at 3000 air iterations
   (`air_max_iterations`) with a warning in the log.
4. **What the views and report call the coefficient.** Internally each
   node's coefficient is to the air cell beside it (it depends on the
   grid); what is shown and reported is q / (T - T_room), comparable with
   the correlations'.
5. **A steady solve for flows that may not be steady.** A hot board's plume
   in still air is near transition; the steady solve then wanders. The
   board's temperatures settle to about 0.1 K and are reported; the air's
   residual does not fall. A transient solve, or averaging over the last
   exchanges, would be the next step if this matters.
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

## What to do next (my recommendation)

1. **Settle the grid question first.** Log the heat split (board faces,
   part bodies, sinks, radiation) at each grid. Rerun 0.5 mm past the
   cap, or average the last exchanges, to see whether the 15 K comes
   from the grid or from the plume wandering.
2. Validate against something measured: Meinders' heated cubes (forced,
   turbulent) and a natural-convection board with thermocouples.
3. Decide 1 and 2 above with those results (the default grid; LVEL's
   limit).
4. Speed, to reach the 10-minute target:
   * local refinement, so a fine grid near the parts does not run across
     the whole region (the biggest win);
   * a smarter stop, so that a run whose board has settled ends without
     waiting for the air's residual;
   * keeping the axis permutation out of the iteration (about 12 % of
     each iteration).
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
| (this report) | This report |
