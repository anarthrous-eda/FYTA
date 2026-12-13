# Solved air against a measured case: Meinders' heated cube

*13 Dec 2026, branch `feature/cfd`. Study: `studies/meinders_cube/` (case,
run script, `results.json`).*

## Summary

FYTA's 3D air solver was run on a measured case: a heated 15 mm cube in a
turbulent channel at Re_H 2750 - 4970 (Meinders, TU Delft, 1998). The
whole cube's heat transfer coefficient came out:

* **laminar (FYTA's default): within 3 % of the measurement** at Re_H 4440.
  Each face within 12 %, except the top face (+20 %);
* **LVEL turbulence: 21 - 29 % high** at every Reynolds number. The top face
  is the worst at +62 - 83 %; a finer grid changes that by only 4 points.

So the default holds up on a forced, separated flow round a component.
*Later the same day:* LVEL now carries the electronics tools' published
cap, which brings a turbulent channel from +55 % to +16 %, but no setting
of the cap moves the cube (*Tuning LVEL*, below): for air over parts,
laminar is the model to use.

## The experiment

E.R. Meinders, *Experimental study of heat transfer in turbulent flows over
wall-mounted cubes*, PhD thesis, TU Delft, 1998 (open in the TU Delft
repository); published as Meinders, Hanjalić and Martinuzzi, J. Heat
Transfer 121, 564 - 573, 1999. From the thesis:

| Item | Value | Where |
|---|---|---|
| Channel | 51 mm high, 600 mm wide | p. 39 |
| Cube | 15 mm, on the floor | p. 39 |
| Cube construction | copper core held at 75.0 °C, 1.5 mm epoxy mantle of 0.24 W/m K on the top and four sides | p. 43 - 44, 147 |
| Base plate | 0.33 W/m K | p. 41 |
| Air | 20 - 21 °C at the inlet | p. 147 |
| Oncoming flow | floor boundary layer tripped 75 cm upstream, turbulent and developing at the cube (Re_θ 660, u_τ 0.25 m/s); the roof's laminar; core about 5.0 m/s at Re_H 4440 (bulk 4.47 m/s) | p. 123 - 124, Fig. 5.2, 5.3 |
| Measured | each face's convective coefficient (radiation taken out): convective heat over area, over the face's mean surface temperature less the inlet air's | eq. 3.5, 5.6; p. 45, 156 |
| Uncertainty | about 10 % on h | ch. 3.2.4 |

The face values were read off the thesis's Fig. 5.41: marker centres
against the log axis's ticks, to about 1.5 %. The thesis gives no table.
Where the side marker is hidden behind others (Re 4000 and 4970), it was
worked out from the cube's mean and the other faces. The readings follow
the thesis's own fit h ∝ Re^0.65 to within 0.2 %.

| Re_H | Front | Top | Side | Back | Cube |
|---|---|---|---|---|---|
| 2750 | 67.7 | 35.3 | 41.1 | 44.9 | 46.8 |
| 3200 | 72.2 | 40.9 | 47.9 | 51.8 | 53.5 |
| 4000 | 78.5 | 51.8 | (59.9) | 54.2 | 60.9 |
| 4440 | 84.1 | 55.2 | 66.8 | 60.0 | 65.8 |
| 4970 | 86.1 | 61.1 | (67.4) | 61.1 | 68.6 |

W/m²K; brackets: worked out, not read.

## The model

* The channel from 4 cube heights upstream of the cube to 10 downstream,
  8 wide with symmetry sides (the real channel is 40 wide), no gravity (the
  thesis: buoyancy negligible at these Re).
* The inflow is the measured profile's shape: a 1/7-power turbulent layer
  22 mm thick on the floor and a laminar one 9 mm thick on the roof, scaled
  to the bulk speed. That puts the core at 5.1 m/s at Re 4440 (measured
  5.0). The inflow carries no turbulence of its own.
* The copper core is held at 75 °C and the epoxy conducts, so the surface
  temperatures come out of the solve as in the experiment. The floor is
  adiabatic (the base plate's slight preheating of the air is left out, as
  the thesis leaves it out).
* A graded Cartesian grid, 0.5 mm at the cube (3 cells across the epoxy),
  196k cells; 0.3 mm (337k) as the grid check.
* The wake sheds vortices, so a steady solve never settles. Each run solves
  2,500 iterations, then 1,500 more in stretches of 50, and the faces are
  averaged over those 30 stretches. The measurement is a time average
  too.

## Results

Each face's coefficient (W/m²K), the mean over the last 1,500 iterations
± its spread, and against the measurement:

| Run | Front | Back | Top | Side | Cube |
|---|---|---|---|---|---|
| Re 4440, laminar, 0.5 mm | 77.5 ± 1.0 (−8 %) | 52.6 ± 2.6 (−12 %) | 66.1 ± 3.0 (+20 %) | 62.9 ± 2.1 (−6 %) | 64.1 ± 1.3 (**−3 %**) |
| Re 4440, LVEL, 0.5 mm | 105.3 ± 0.5 (+25 %) | 55.8 ± 4.1 (−7 %) | 93.9 ± 4.1 (+70 %) | 81.3 ± 4.1 (+22 %) | 82.2 ± 2.0 (+25 %) |
| Re 4440, LVEL, 0.3 mm | 101.4 ± 0.5 (+21 %) | 54.3 ± 4.6 (−10 %) | 89.2 ± 4.2 (+62 %) | 79.5 ± 4.1 (+19 %) | 79.6 ± 2.3 (+21 %) |
| Re 2750, LVEL, 0.5 mm | 79.1 ± 0.4 (+17 %) | 40.9 ± 2.7 (−9 %) | 64.6 ± 2.8 (+83 %) | 55.8 ± 2.8 (+36 %) | 58.4 ± 1.4 (+25 %) |
| Re 4970, LVEL, 0.5 mm | 113.1 ± 0.7 (+31 %) | 59.7 ± 4.6 (−2 %) | 102.4 ± 5.3 (+68 %) | 87.3 ± 5.1 (+29 %) | 88.3 ± 2.6 (+29 %) |

Run times: 5.5 - 11 minutes each (CPU, double precision).

## What it shows

* **Laminar does well on this case.** On a grid this fine, at these
  Reynolds numbers, an unsteady laminar solve resolves the large separated
  structures itself (the horseshoe vortex, the top and side bubbles, the
  shedding wake), which carry most of the heat transfer. The whole cube is
  within the measurement's own 10 %. The top face is 20 % high.
* **LVEL over-predicts everywhere except the back face.** It adds
  eddy viscosity in the separated regions on the top and sides, where the
  real flow is slow and recirculating, so heat transfer there comes out too
  high. That is the same overshoot as in FYTA's channel check (+45 %), and
  it scales with the Reynolds number in the same way. A limit on LVEL's
  viscosity away from walls (as proposed in the report) is the fix to try;
  this case is now there to tune it on.
* **The grid is not the error.** Going from 0.5 mm to 0.3 mm moves the
  LVEL cube by 3 % and its top face by 8 points, against a 21 - 29 % error.
* **Caveats.** The face values are read off a figure (1.5 %). The inflow
  is a fitted profile without the measured turbulence. The model is 8 cube
  heights wide, not the channel's 40. The laminar result agreeing this well
  may be partly luck: the missing inflow turbulence would raise the front
  face, and the coarse grid's numerical diffusion stands in for some
  turbulence. It is a single case, forced air, a single component. It does
  not check natural convection or a populated board; a measured board is
  still the next step there.

## Tuning LVEL

*Study: `studies/lvel_tuning/` (`run.py`: the variants on this cube and on
a turbulent channel; `profiles.py`: LVEL's viscosity near the faces;
`results.json`). Run on the graphics card (single precision matrices,
FYTA's default), each cube run about 100 s; the card reproduces the
processor's runs above to a point (laminar −3.6 %, bare LVEL +24 %).*

**The cap.** FloTHERM's capped LVEL ("Revised Algebraic") holds the eddy
viscosity to `0.01 ρ L V` for a length and speed the user gives; the 0.01
was set on a channel's pressure drop. Dhinsa's AUTO_CAP (K. Dhinsa, PhD
thesis, University of Greenwich, 2006, eq. 4.12 - 4.16 and section 6.2)
works both out: L the largest wall distance over 3, V the air's
volume-averaged speed, applied only where the wall distance is over 0.125
of the local half-gap. On this cube that is about 25 times the air's
viscosity, applied 3 mm or more from the faces. Dhinsa compares Meinders'
cube by surface temperature only (no face coefficients); the capped LVEL
was closer on the top face there.

**The second case.** Air at Re_Dh 10 000 between two plates 10 mm apart at
40 °C, 120 hydraulic diameters long; Nu and friction at 100 diameters,
against Gnielinski and Petukhov (Incropera eq. 8.62, 8.21). Those are tube
correlations used on the hydraulic diameter, so a few per cent either way
is within their own fit for plates. The laminar run gives the laminar
values there (Nu 7.56, f = 96/Re), so the case itself is sound.

| Variant | Channel Nu | Channel f | Front | Back | Top | Side | Cube |
|---|---|---|---|---|---|---|---|
| Laminar | −75 % | −68 % | −7 % | −13 % | +20 % | −9 % | **−4 %** |
| Bare LVEL | +55 % | +38 % | +25 % | −7 % | +70 % | +21 % | +24 % |
| **Capped (published)** | **+16 %** | **+13 %** | +24 % | −9 % | +72 % | +20 % | +24 % |
| Capped, Re 2750 | | | +16 % | −11 % | +85 % | +37 % | +25 % |
| Capped, Re 4970 | | | +30 % | −4 % | +67 % | +30 % | +28 % |
| Cap 0.002 | −46 % | −37 % | +26 % | −12 % | +69 % | +24 % | +25 % |
| Cap 0.002 at the walls too | −47 % | −38 % | +26 % | −9 % | +75 % | +21 % | +25 % |
| Cap 0.005 at the walls too | −16 % | −11 % | +25 % | −10 % | +68 % | +17 % | +22 % |

Cube at Re 4440 unless stated, 0.5 mm, averaged as above.

**Where LVEL's excess is.** Bare LVEL's viscosity over the air's along three
lines from the faces' middles (`profiles.py`):

| Distance from the face | 0.3 mm | 0.8 - 1.0 mm | 1.3 - 1.5 mm | 2.4 mm | 4.7 mm |
|---|---|---|---|---|---|
| Above the top | 0.8 | 2.0 | 5.4 | 11 | 42 |
| Upstream of the front | 0.1 | 0.4 | 1.4 | 4.1 | 15 |
| Beside a side | 0.3 | 2.0 | 6.4 | 13 | 34 |

The faces' boundary layers here are about a millimetre thick and laminar
(15 mm faces at Re 4440). Eddy viscosity a few times the air's inside them
roughly doubles the heat they carry. That is where the +24 % comes from,
and it is the same law LVEL applies to the wall layer of a turbulent
channel, which is really turbulent. Any cap low enough to reach it
collapses the channel first (−47 % at the walls, the cube still +25 %).
LVEL decides from the local speed and wall distance only. It has no way to
know a face's boundary layer is 15 mm old and laminar, not developed and
turbulent. That needs a model that carries turbulence with the flow.

**Outcome.** FYTA's LVEL is now the capped one with the published
constants, which helps the flows it suits (ducts, channels). It is not
tuned to this cube: no setting of the cap moves the cube without breaking
the channel. For air over components, laminar is the model; it is FYTA's
default.
