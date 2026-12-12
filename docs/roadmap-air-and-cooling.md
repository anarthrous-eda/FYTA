# Air and cooling: what FYTA does, and what it could do next

*Written 4 Dec 2026, after heatsinks, airflow settings, warming air and chassis
contacts were added; updated the same day after sections 1 - 5 below were built.
For the numbers behind what exists, see [validation.md](validation.md).*

## Where FYTA stands

| Area | Now | Main limit |
|---|---|---|
| Ambient and surroundings | Air temperature; radiation surroundings at their own temperature; altitude (ISA); a closed or vented box around the board | The box's air is one temperature |
| Airflow | Direction, speed, volume through a duct or a fan's curve against the system's resistance; the bottom face's own speed; a local coefficient along the flow; wakes behind tall parts | Flat-plate correlations; wake factors assumed; no blockage |
| Warming air | Strips along the flow carry the heat of the board, bodies and sinks under them, mixing sideways if asked | Mixing length assumed; channel walls take no heat |
| Heatsinks | Rated, plate fin, pin fin; a library of rated sinks; interface library; exact base spreading; shared by several parts; heat-pipe bases; read from STEP; drawn in 3D | Pin fins and orientation not validated |
| Chassis contacts | Rectangle or footprint, fixed temperature or area resistance; drawn out in editor mode and shown on the board | |
| 3D models (chassis) | STEP assemblies read part by part; the board found in them and replaced by the design; solids of one temperature or conducting (voxels); contacts from the geometry; the model as the enclosure (inside air and mean radiant nodes) | One inside air temperature; no view factors; joint resistance assumed until set; voxels staircase sloped walls; not validated against a measured box |
| Seeing it | Air temperature and convection coefficient views; flow arrows, air paths, duct walls, animated particles | |

## Done (sections 1 - 5 of the first version)

1. **Seeing the air**: the air temperature and convection coefficient views,
   flow arrows, the air's paths, duct walls, animated particles (View >
   Animate Air Flow), chassis contacts drawn and placed in editor mode.
2. **The air around parts**: sideways mixing between strips; wakes behind
   tall parts (weaker in the recirculation, stronger at reattachment).
3. **Enclosures and fans**: the board in a box (one air temperature from the
   power, the walls and any vents); a fan's curve against the system's
   resistance. A fan heatsink is a rated sink whose rating is at its own
   fan's flow (enter that rating; no separate feature was needed).
4. **Heatsinks, further**: a library of manufacturers' rated sinks; one sink
   on several parts; a still-air factor for orientation (no published
   penalty is consistent enough to build in, so it is the user's to set, and
   the Checklist flags sinks lying flat); an interface library; heat-pipe and
   vapour-chamber bases as an effective conductivity; a sink's shape read
   from its STEP model.
5. **Fan curve operating point** (as 3).

## Still open

* **Validation.** Pin-fin sinks against anything; the plate-fin model
  against a measured (not calculated) rating; the enclosure against a
  measured box; the wake factors and the mixing length against a measured
  board or CFD. Until then those are assumptions the user can see and set.
* **Blockage.** Air going round and over a tall part (faster beside it, a
  shadow behind): needs a flow model across the strips, not just along them.
* **A stratified box.** The box's air warmer at the top and near hot parts;
  heat through mounts and cables.
* **More library data**: more heatsink series with their fin geometry, more
  interface materials, each from its data sheet.

## Solved air (in progress, `feature/cfd`)

A second air model beside the correlations: the air round the board solved
by FYTA's own Cartesian finite-volume conjugate solver. Chosen and first
checked in [cfd-engine-study.md](cfd-engine-study.md). Phases:

0. Engine study (done): own solver; OpenFOAM as the reference.
1. The air region (done): one object with the enclosure, placed by
   clearances, drawn in 2D and 3D, edited in editor mode; the Cartesian
   grid round the board, bodies and heatsinks.
2. Laminar natural convection in 3D, coupled to the board model (done:
   `fyta/cfd/fv3d.py`, `coupling.py`; the 3D cube matches Tric et al.).
3. Fans, inlets, vents; turbulence (an LVEL-type model), validated
   against Meinders' heated cubes. (Done but the validation: forced air
   through an inlet face, a fan's operating point from the solved pressure,
   LVEL as an option; LVEL overpredicts a smooth channel by 45 %, and the
   Meinders comparison is still to do.)
4. Radiation with view factors; STEP enclosures; heatsinks as solids.
   (Done: view factors from the board's faces; conducting sinks as below,
   coloured by their field in 3D. Still to do: STEP enclosures with solved
   air, and the hover readout of a sink's field.)
   Today a sink is one isothermal node, its fins and base allowed for by fin
   efficiency and the base's spreading resistance, so it reads one
   temperature everywhere. Solved, its base and fins become conducting cells
   in the grid, joined to the part through the interface and to the air cell
   by cell, so it has a temperature everywhere: hottest in the base over the
   part, coolest at the fin tips. Generated sinks from their geometry, a
   STEP sink from its solid; a rated sink (θSA only) stays a node. The
   hover readout and the 3D colouring then show the sink's own field.
5. Speed (multithreading, multigrid, local refinement). (Multithreading
   and multigrid done, inner solves tuned; local refinement and a graphics
   card path not done. See docs/solved-air-report.md.)

It would answer most of "Still open" above: blockage, the stratified box,
and the wake and mixing factors would come out of the solve.

## Beyond steady state

* **Transients.** Heat capacity of the board, the parts and the sinks, and a
  power profile over time: warm-up time and peak temperature in a duty
  cycle. A large step: a time-stepping solver and per-node capacities.
* **Joule heating in the copper.** The model has a slot for it
  (`ThermalModel.node_heat_w`); the currents would come from FYPA's DC
  solution. *Medium, across both tools.*
* **CFD in and out.** Import a coefficient and air-temperature map from a CFD
  run (Icepak, FloTHERM, OpenFOAM) to replace the correlations where they are
  weakest, and export FYTA's power map as CFD's source. *Medium; mostly file
  formats.*
* **Uncertainty.** Run the board with the uncertain inputs (convection
  coefficient, laminate conductivity, interface, the assumed wake and mixing
  factors) varied over their ranges and report a band on each junction, not
  one number. *Medium; the solver is fast enough for tens of runs.*

## Suggested order

1. Validation of what exists (measured sink, box and board).
2. Uncertainty bands (they make the assumptions above visible in the answer).
3. Joule heating with FYPA; CFD exchange; transients as the larger projects.
