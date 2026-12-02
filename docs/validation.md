# HETA validation

What HETA's thermal model has been checked against, with the numbers. The
cases are the tests' own (`tests/test_fem_closed_form.py`,
`tests/test_convection.py`, `tests/test_fypa_crosscheck.py`), and
`uv run python tools/validation_numbers.py` prints the tables below again.

These checks show that the **solver solves its equations correctly**: the
discretisation, the layer coupling, the boundary conditions and the
convection / radiation iteration. They do **not** show that the equations
describe a real board well. That depends on the inputs (the convection
correlations, the laminate's conductivity, the package models, the power),
and no comparison with a measured board has been made yet (see the end).

## The model in one paragraph

Each copper layer is a conducting sheet over one shared triangle mesh that
follows every copper edge of every layer (Triangle, quality 25°). A triangle's
sheet conductance is `k_Cu t_Cu` where it has copper plus `k_xy t` of the
laminate beside the layer (half of each neighbouring ply). Neighbouring layers
are joined node to node through the plies between them (`A / R''`, with
`R'' = Σ t / k_z` plus half of each copper layer). Plated barrels join the
layers they span (`k_Cu A_wall / dz`). The outer faces lose heat by convection
(a correlation or a fixed `h`) and by radiation, linearised as
`h_r = ε σ (T_s + T_∞)(T_s² + T_∞²)`, which is exact for `q = h_r (T_s − T_∞)`;
the coefficients depend on the face temperature, so the solve repeats until
no node moves more than 1 mK. A part with θJC and θJB adds a junction and a
case node (the JEDEC two-resistor model). The elements are linear (P1).

## Closed-form cases

| Case | HETA | Reference | Unit | Error |
|---|---|---|---|---|
| Slab, uniform heat, h 7 / 4 | 36.3636 | 36.3636 | K | +0.000 % |
| Two plies in series, top − bottom | 6.5625 | 6.5625 | K | −0.000 % |
| Fin, base heat (mesh 0.5 mm²) | 0.010442 | 0.01044 | W | +0.019 % |
| Fin, base heat (mesh 0.1 mm²) | 0.0104402 | 0.01044 | W | +0.002 % |
| Fin, rise at x = 10 mm (mesh 0.02 mm²) | 6.82335 | 6.82334 | K | +0.000 % |
| Fin, rise at x = 25 mm (mesh 0.02 mm²) | 3.85114 | 3.85113 | K | +0.000 % |
| Fin, rise at x = 50 mm (mesh 0.02 mm²) | 1.50643 | 1.50642 | K | +0.000 % |
| Fin, rise at x = 100 mm (mesh 0.02 mm²) | 0.434948 | 0.434945 | K | +0.001 % |
| Fin, base heat (mesh 0.02 mm²) | 0.01044 | 0.01044 | W | +0.000 % |
| Annular fin r 5–40 mm, hub heat | 0.358671 | 0.358294 | W | +0.105 % |
| Vertical plate 2 W, Churchill–Chu + radiation | 10.0715 | 10.0715 | K | −0.000 % |

* **Slab**: uniform heat into a 50 mm plate with fixed `h` on each face,
  `ΔT = P / ((h₁ + h₂) A)`. Exact to rounding, as a P1 model must be.
* **Two plies in series**: heat into the top sheet, out only through the
  bottom face; the top-to-bottom difference is `q'' Σ t/k`.
* **Fin**: a 100 × 2 mm, 35 µm copper strip (k 390 W/(m·K)), `h` 10 on both
  faces, its base held 10 K over ambient, tip convecting: the textbook fin
  with a convecting tip (Incropera §3.6, extended surfaces). The base heat converges as the mesh is refined (0.019 % → 0.002 % →
  0.000 %).
* **Annular fin**: a copper disc, r 5–40 mm, hub held 10 K up, rim adiabatic
  (modified Bessel functions, Incropera §3.6). The 0.1 % is the 256-sided
  polygon standing in for the circles and the 0.5 mm² mesh.
* **Vertical plate**: a 100 mm, near-isothermal plate (3 mm copper) losing 2 W
  by Churchill–Chu convection (Incropera eq. 9.26) and exact `εσ(T⁴ − T∞⁴)`
  radiation, solved with `brentq`. This checks the **iteration** (it converges
  to the temperature at which the correlation and radiation carry the power
  away), not the correlation itself.

## Convection correlations

The correlations are Incropera, DeWitt, Bergman and Lavine, *Fundamentals of
Heat and Mass Transfer*, 6th ed.: Churchill–Chu for a vertical plate (eq.
9.26, all Ra); a horizontal plate's hot face up 0.54 Ra^¼ (eq. 9.30,
10⁴–10⁷) and 0.15 Ra^⅓ (eq. 9.31, 10⁷–10¹¹); hot face down 0.27 Ra^¼ (eq.
9.32, 10⁵–10¹⁰), with the length scale area / perimeter; forced
flow over a flat plate (eqs. 7.30 and 7.38). Outside a correlation's range
HETA still uses it and says so ("outside its range") in the results. Air
properties are Incropera's Table A.4, interpolated in temperature; the 300,
350 and 400 K rows were checked against a second copy of the table, the 250
and 450 K rows only for internal consistency (ν = μ/ρ, α = k/(ρ c_p),
Pr = ν/α).

`tests/test_convection.py` checks the correlations by hand: Churchill–Chu at
Ra 10⁶, Pr 0.71 gives Nu 16.558; it matches the laminar-range form of the
same correlation (eq. 9.27) to within 7 % for Ra 10³–10⁷ (measured: −4.1,
−6.7, −6.2, −2.3, +5.5 % at 10³…10⁷; the two part to +17 % at 10⁸). HETA
uses eq. 9.26, the all-Ra form, so this spread is a fair measure of how
much the choice between two accepted forms alone moves `h`. Radiation from
ε 0.9 at 60 °C into 25 °C is 6.44 W/(m²·K).

A correlation describes an isolated flat plate. On a real board (in a box,
near other boards, with parts in the air flow) its error is larger than any
figure above and is **not quantified** here.

## Cross-check with FYPA's grid solver

FYPA (`pdnsolver/thermal.py`, copied unchanged into
`heta/thermal/fypa_grid.py` for this test only) solves the same layered
board on a square grid. A 60 mm square, two 35 µm copper layers on 1.5 mm
FR-4 (k_xy 0.81, k_z 0.29), `h` 10 W/(m²·K) on each face, 1 W into a 5 mm
patch in the middle of the top layer:

| Rise over ambient | HETA (mesh 0.25 mm²) | FYPA 1 mm cells | FYPA 0.5 mm | FYPA 0.25 mm |
|---|---|---|---|---|
| Top peak, K | 34.1415 | 36.4455 | 34.1383 | 34.1531 |
| Top mean, K | 14.2390 | 14.2390 | 14.2390 | 14.2390 |
| Bottom peak, K | 18.2039 | 18.3022 | 18.2027 | 18.2018 |

The means agree exactly (both conserve energy: `P / (2 h A)`). The peaks
agree to 0.04 % once FYPA's cells are 0.5 mm or smaller; at 1 mm FYPA's cell
averaging over the patch edge raises its peak by 7 %.

## A real layout end to end

The public Sandbox (240 × 130 mm, four layers, two internal planes, 31
barrels) with 0.5 W and 1 W in two parts meshes to 75 628 nodes × 4 layers
(302 516 unknowns with the junction nodes) and solves in about 4 s on the
development machine (MKL PARDISO, six coefficient iterations, energy balance error
8 × 10⁻⁷ W). Radiation carried about twice the convection there: at a few
watts over a large board radiation is not a correction to leave out.

## Not yet validated

* **Against a measured board.** No comparison with thermocouple or IR
  measurements has been made. Until one has, HETA's absolute temperatures
  carry the uncertainty of their inputs, chiefly the convection coefficient.
* **The two-resistor package model** against a detailed package model or a
  measurement. ROHM puts its typical error at 10–30 % on the junction rise
  ("Two-resistor model for thermal simulation").
* **Against JEDEC's θJA test.** A natural next case: the JESD51-7 high-K
  board (1.6 mm, two buried 1 oz planes; JESD51-3 for the low-K board, 1.57
  mm) in still air, board horizontal, compared with a data sheet's θJA. See
  the next steps in the handoff report.
