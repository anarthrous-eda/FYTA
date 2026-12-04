# Air and cooling: what HETA does, and what it could do next

*Written 4 Dec 2026, after heatsinks, airflow settings, warming air and chassis
contacts were added. For the numbers behind what exists, see
[validation.md](validation.md).*

## Where HETA stands

| Area | Now | Main limit |
|---|---|---|
| Ambient and surroundings | Air temperature; radiation surroundings at their own temperature; altitude (ISA) | One air temperature in still air |
| Airflow | Direction in the board's plane, speed or volume through a duct, bottom face's own speed, local coefficient along the flow | Flat-plate correlations: parts in the flow are not obstacles |
| Warming air | Strips along the flow carry the heat of the board, bodies and sinks under them | No mixing across strips, no wakes, channel walls take no heat |
| Heatsinks | Rated (θSA or curve), plate fin, pin fin; interface; exact base spreading; case- or board-mounted; drawn in 3D | One sink per part; pin fins not validated; orientation effects not modelled |
| Chassis contacts | Rectangle or footprint, fixed temperature or area resistance | Edited as a table, not drawn on the board |

The rest of this page lists what is missing, roughly in order of value for
effort. Each item says what it would take, so it can be planned.

## 1. Seeing the air (visualiser)

Most of the data is already computed; it is only not shown.

* **Air temperature view** and **flow arrows**: *done* (the Mode combo's
  "Air temperature"; cyan arrows inside the leading edge whenever the air is
  forced, hidden from the legend). Still open: faint lines along the strips
  (`AirStream.tube`) to show the streamlines themselves.
* **Convection coefficient view.** The coefficient per node (local, or the
  face's mean) as a map: it shows the leading-edge effect and the covered
  areas under bodies and contacts. *Small.*
* **Animated particles.** Dots drifting along the strips at the air speed,
  coloured by the air's temperature, in 2D and in 3D over the parts. Useful
  in reviews; it adds no information beyond the two views above.
  *Medium: a timer and a point overlay in the GL viewer.*
* **Contacts and duct on the board.** Draw chassis contact regions (and let
  them be dragged out in editor mode, like a placed part), and the duct's
  extent when the air is given as a volume. *Medium.*

## 2. The air around parts (directionality beyond a flat plate)

Today a tall part changes the air only by warming it. Real flow is blocked
and diverted.

* **Shadowing behind tall parts.** Parts downstream of a tall body see
  slower, more turbulent air. A first model: reduce the local coefficient in
  a wake region behind each body (a length of a few body heights, a width of
  the body's), from published array-of-blocks correlations (for example the
  channel-flow block arrays studied by Moffat and co-workers). Body heights
  and outlines are already known. *Medium; needs a sourced correlation and a
  validation case.*
* **Mixing between strips.** Let neighbouring strips exchange a share of
  their heat per unit length (a turbulent spreading rate), so a hot part's
  plume widens downstream instead of staying in its own strips. *Small to
  medium: one more term in `AirStream.march`.*
* **Natural convection plumes.** On a vertical board in still air, parts
  above a hot part sit in its plume. The same strip machinery could carry
  buoyant flow up the board, its speed from a natural-convection boundary
  layer estimate. *Medium.*
* **Board-to-board channels.** Cards in a cage: natural convection between
  parallel boards (the same Bar-Cohen and Rohsenow channel correlation HETA
  already uses for fins), and radiation between the boards. *Medium.*

## 3. Enclosures and fans

* **A sealed or vented enclosure.** One node for the air inside a box, its
  walls losing heat to the room outside (natural convection on the box's
  faces); the board sees that air temperature. This is the most common
  question after "how hot is the part": "how hot does the box get".
  *Small to medium; the walls' correlations are already in
  `convection.py`.*
* **Fan curve and system impedance.** Give a fan's pressure-flow curve and
  the duct's loss (vents, filters, the board's own drag) and find the
  operating point, so the air speed is an output rather than a guess.
  *Medium; the impedance figures are the hard input.*
* **Fan heatsinks.** A sink with its own fan, rated by a single θSA at the
  fan's speed, independent of the board's airflow. *Small: a rated sink
  flagged as not using the room's air.*

## 4. Heatsinks, further

* **A heatsink library.** Like the package library: common extrusions and
  clip-on sinks with their rated curves and sources, picked by part number.
  *Medium; the work is sourcing the data.*
* **One sink on several parts.** A shared sink joined to more than one case
  (a bar along a row of TO-220s). The model already allows any links; the
  setup needs a sink stored on its own rather than on one part. *Medium.*
* **Orientation.** Natural-convection penalties for a sink lying flat or
  with its fins across gravity, from published comparisons. *Small once a
  source is found.*
* **Pin-fin validation**, and a check of the plate-fin model against a
  measured (not calculated) rating. *Validation work.*
* **Interface library.** Gap pads, greases and phase-change materials with
  their data-sheet resistance against pressure. *Small.*
* **Heat pipes and vapour chambers** as a high-conductivity base (an
  effective in-plane conductivity). *Small for a first version.*
* **A sink from its STEP model alone.** Read fin count, spacing and height
  from the model's geometry, so a drawn sink needs no typed dimensions.
  *Medium.*

## 5. Beyond steady state

* **Transients.** Heat capacity of the board, the parts and the sinks, and a
  power profile over time: warm-up time and peak temperature in a duty
  cycle. A large step: a time-stepping solver and per-node capacities.
* **Joule heating in the copper.** The model has a slot for it
  (`ThermalModel.node_heat_w`); the currents would come from FYPA's DC
  solution. *Medium, across both tools.*
* **CFD in and out.** Import a coefficient and air-temperature map from a CFD
  run (Icepak, FloTHERM, OpenFOAM) to replace the correlations where they are
  weakest, and export HETA's power map as CFD's source. *Medium; mostly file
  formats.*
* **Uncertainty.** Run the board with the uncertain inputs (convection
  coefficient, laminate conductivity, interface) varied over their ranges
  and report a band on each junction, not one number. *Medium; the solver is
  fast enough for tens of runs.*

## Suggested order

1. Coefficient view and streamline lines (the air view and arrows are done).
2. Enclosure air node (the most common question it cannot answer).
3. Mixing between strips, then wakes behind tall parts.
4. Heatsink library, shared sinks, orientation.
5. Fan curve operating point.
6. Transients, CFD exchange and uncertainty bands as larger projects.
