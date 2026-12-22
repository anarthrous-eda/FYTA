# FYTA validation

What FYTA's thermal model has been checked against, with the numbers. The
cases are the tests' own (`tests/test_fem_closed_form.py`,
`tests/test_convection.py`, `tests/test_fypa_crosscheck.py`,
`tests/test_jedec.py`), and `uv run python tools/validation_numbers.py`
prints the tables below again.

These checks show that the **solver solves its equations correctly**: the
discretisation, the layer coupling, the boundary conditions and the
convection / radiation iteration. They do **not** show that the equations
describe a real board well. That depends on the inputs (the convection
correlations, the laminate's conductivity, the package models, the power),
and no comparison with a measured board has been made yet (see the end).

## The model in one paragraph

Each copper layer is a conducting sheet over one shared triangle mesh that
follows every copper edge of every layer (Triangle, quality 25°), with small
triangles (0.005 mm²) within 3 mm of each hot part. A triangle's sheet
conductance is `k_Cu t_Cu` times its copper share plus `k_xy t` of the
laminate beside the layer (half of each neighbouring ply). On a board too
dense to follow every edge (many layers of fine copper) the mesh follows only
the outline, the vias and the hot parts' pads and bodies, and each triangle's
copper share is the exact fraction of its area that is copper (between 0
and 1). Neighbouring layers are joined node to node through the plies between
them (`A / R''`, with `R'' = Σ t / k_z` plus half of each copper layer);
laminate thicker than 0.4 mm between two copper layers is cut by up to three
hidden sheets, so heat spreads through it as well as across it (see
Spreading resistance). Plated barrels join the layers they span
(`k_Cu A_wall / dz`), each spread over the nodes inside its drilled hole by
area. A part's link to the board (its junction's through theta_JB with a
package model, else a node tied to its pads by a fallback 1 K/W in all) goes
in through its pads, each triangle taking the share of the pads' area it
covers, so every pad gets its own area's share of the link on any mesh; what a
body, heatsink or chassis contact covers is taken by area the same way. The
board's edges (perimeter × thickness) lose heat by convection (a vertical
strip as tall as the board is thick, or the faces' coefficient in moving
air) and radiation. The outer faces lose heat by convection
(a correlation or a fixed `h`) and by radiation, linearised as
`h_r = ε σ (T_s + T_∞)(T_s² + T_∞²)`, which is exact for `q = h_r (T_s − T_∞)`;
the coefficients depend on the face temperature, so the solve repeats until
no node moves more than 1 mK. A part with θJC and θJB adds a junction and a
case node (the JEDEC two-resistor model). A part's 3D body is one node that
loses heat from its top and sides; the board under it is covered and, for
parts without a two-resistor model, joined to it across the air gap. The
elements are linear (P1).

## Closed-form cases

| Case | FYTA | Reference | Unit | Error |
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
  faces, its base held 10 K over ambient, tip adiabatic (the model has no
  edge losses): the textbook fin, Incropera Table 3.4 case B. The base heat
  converges as the mesh is refined (0.019 % → 0.002 % → 0.000 %).
* **Annular fin**: a copper disc, r 5–40 mm, hub held 10 K up, rim adiabatic
  (modified Bessel functions, Incropera §3.6). The 0.1 % is the 256-sided
  polygon standing in for the circles and the 0.5 mm² mesh.
* **Vertical plate**: a 100 mm, near-isothermal plate (3 mm copper) losing 2 W
  by Churchill–Chu convection (Incropera eq. 9.26) and exact `εσ(T⁴ − T∞⁴)`
  radiation, solved with `brentq`. This checks the **iteration** (it converges
  to the temperature at which the correlation and radiation carry the power
  away), not the correlation itself.
* **Board edges**: the slab again (40 × 30 mm, near-isothermal) with edges
  1.6 mm tall at the same fixed `h`: the edge strip takes `A_edge / (2 A_face
  + A_edge)` of the heat and the rise is `P / (h (2 A_face + A_edge))`, to
  0.2 %. On a board the edges are a few per cent of the area (a 100 × 80 mm,
  1.6 mm board: 3.6 %), more on a small one. Their natural-convection
  coefficient (a vertical strip as tall as the board is thick, Churchill–Chu)
  is not validated: the faces' boundary layers meet at the edge.

## Spreading resistance

Heat entering through a small area has to spread before the board can shed
it; the extra temperature this costs is the spreading resistance, and it
sets a hot part's board temperature. Two exact solutions, both in
`fyta/thermal/closed_form.py`:

* **In a thin plate** (`plate_disc_source`): 1 W uniformly into a 2 mm
  radius disc at the centre of a 35 µm copper disc of radius 40 mm, `h` 10 on
  both faces, edge adiabatic. The fin equation solved piecewise in modified
  Bessel functions (I₀ inside the source; I₀ and K₀ outside, zero slope at
  the rim; temperature and slope continuous at the source's edge). This is
  exactly what one FYTA sheet represents.
* **Through a thick disc** (`slab_disc_source`): 1 W into a 1 mm radius
  source on the top of an isotropic disc, r 20 mm, 1.6 mm thick, k 1 W/(m·K),
  the rest of the top and the edge adiabatic, `h` 10 below. The exact
  separation-of-variables series in J₀(λₙr), J₁(λₙb) = 0 (4000 terms), the
  form used for spreading in flux channels by Yovanovich and co-workers. FYTA
  represents a thick layer by sheets, so the disc is cut into n sheets; each
  sheet's node stands for its mid-depth, so the exact answer is taken at
  half a sheet's depth.

The two derivations check each other: the thick-disc series for the thin
copper disc gives 37.3499 K against the plate solution's 37.3475 K (the
difference is the copper's own through-thickness resistance).

| Spreading | FYTA | Reference | Unit | Error |
|---|---|---|---|---|
| Thin plate, mean rise over the 2 mm source | 37.3182 | 37.3475 | K | −0.078 % |
| Thin plate, centre rise | 40.2522 | 40.2336 | K | +0.046 % |
| Thick disc, 1 sheet, mesh 0.05 mm² | 312.376 | 298.435 | K | +4.671 % |
| Thick disc, 2 sheets, mesh 0.05 mm² | 345.187 | 341.969 | K | +0.941 % |
| Thick disc, 4 sheets, mesh 0.05 mm² | 375.534 | 376.806 | K | −0.337 % |
| Thick disc, 8 sheets, mesh 0.05 mm² | 396.063 | 399.368 | K | −0.828 % |
| Thick disc, 8 sheets, mesh 0.02 mm² | 398.949 | 399.368 | K | −0.105 % |
| Thick disc, 16 sheets, mesh 0.02 mm² | 411.519 | 412.443 | K | −0.224 % |

What this means for a board: FYTA has one sheet per copper layer, so the
laminate between two copper layers is one "cut". Spreading *within* a layer
is exact to the mesh. Spreading *through* a thick laminate from a source
smaller than the laminate is thick is represented coarsely: with one sheet
the error here is 5 %, and it falls below 1 % from four sheets. The 16-sheet
row's −0.22 % is the in-plane mesh again (the 1 mm source needs a finer mesh
as the sheets thin).

**Copper on both faces, as on a board.** The cases above put each sheet's
node at its mid-depth. On a board the copper sheets are the faces
themselves, and the laminate between two of them was one step, its in-plane
share carried half by each face's sheet. That is coarser than the table
suggests: the same disc (1.6 mm, k 1, 1 mm source) with sheets on both faces
and the exact answer read at the top face (mesh 0.05 mm²):

| Hidden sheets in the 1.6 mm | FYTA, mean source rise | Exact | Error |
|---|---|---|---|
| 0 (one step, as before) | 363.2 K | 427.2 K | −15.0 % |
| 1 | 396.9 K | 427.2 K | −7.1 % |
| 2 | 408.2 K | 427.2 K | −4.5 % |
| 3 | 413.2 K | 427.2 K | −3.3 % |

On a 2-layer FR-4 board (k_xy 0.81, k_z 0.29, 35 µm copper, h 10 on both
faces, 0.5 W into a pad with a 0.3 mm trace leaving it), against the same
model with eight hidden sheets (itself still a little low), the rise at the
pad's centre:

| Board | 0 hidden | 1 | 2 | 3 |
|---|---|---|---|---|
| 1.5 mm, 1 mm pad, bottom plane | −29.5 % | −15.5 % | −9.3 % | −5.8 % |
| 1.5 mm, 3 mm pad, bottom plane | −18.6 % | −8.6 % | −4.8 % | −2.9 % |
| 1.5 mm, 1 mm pad, no bottom copper | −25.2 % | −13.3 % | −8.0 % | −5.0 % |
| 1.0 mm, 1 mm pad, bottom plane | −23.2 % | −11.1 % | −6.2 % | −3.7 % |

So FYTA now cuts laminate thicker than 0.4 mm between two copper layers by
hidden sheets into slabs of at most 0.4 mm, at most three (a 1.5 mm core:
three; a 0.5 mm one: one; thin prepreg: none). Each is a full set of mesh
nodes inside the solve, not a layer: results, views and the report show the
copper layers only. A small hot pad over a thick core still runs a few per
cent cool; the setting (Conditions, "Heat spreads through thick laminate")
turns them off for the old, faster model. `tests/test_fem_closed_form.py`
checks the disc with three hidden sheets to 4 % and with none to more than
10 % low.

## Copper coins

A copper coin (`fyta/coins.py`) is solid metal through the board's whole
thickness. Three checks against closed forms, on a 30 × 30 mm two-layer board
(1.5 mm laminate, 35 µm copper) with its faces and edges shut, so the only way
out is what the case holds; `tests/test_coins.py` runs them.

| Case | FYTA | Reference | Unit | Error |
|---|---|---|---|---|
| Bonded coin, 10 × 10 mm, 10 W through it (conforming mesh) | 0.397525 | 0.397668 | K | −0.036 % |
| The same (coverage mesh) | 0.397527 | 0.397668 | K | −0.036 % |
| Press-fit side wall, 0.5 K·cm²/W | 0.809064 | 0.796178 | K | +1.6 % |
| Press-fit side wall, 5 K·cm²/W | 8.04711 | 7.96178 | K | +1.1 % |

* **A coin as a metal column**: 10 W into the top layer over the coin, its
  bottom held: the rise is `P t / (k A)`, `t` the copper layers' centre-to-
  centre distance (1.535 mm) and `k` 386 W/(m·K) (C1100). The −0.036 % is the
  laminate's own path through its hidden sheets, kept in parallel with the
  metal (`k_z / k` of it). Both kinds of mesh give the same answer.
* **A press-fit side wall**: every layer held outside the coin, 1 W into its
  middle, so all of it crosses the wall: the mean rise along the inside of
  the wall's band is `P R'' / (perimeter × thickness)` (40 mm × 1.57 mm). The
  extra 1–1.6 % is the band's own metal in series and the corners, where the
  heat crowds.
* **Coin against copper-filled vias**: 2 W into the top over 10 × 10 mm,
  the bottom held there. The bare board's rise is 26.6 K; copper-filled
  0.3 mm vias at 1 mm pitch (100) 1.07 K, at 0.5 mm pitch (400) 0.278 K,
  0.4 mm vias at 0.5 mm pitch (half the area copper) 0.157 K; the coin
  0.0793 K. The densest array is within 1 % of the coin's resistance over its
  copper share, as it should be: a via array is a coin with holes in it.

Not validated against a measured coin board: the side wall's default
(0.5 K·cm²/W) is a PCB maker's coin-to-heatsink planning figure, not a
measured press-fit value.

## Pedestals and partial-depth coins

A pedestal is a metal-base board's base rising through the dielectric to the
circuit layer: a coin from the circuit layer to the base, of the base's metal.
The board: a 35 µm circuit layer on 0.1 mm of IMS dielectric (Ventec VT-4B1,
1.0 W/(m·K)) over a 1.5 mm copper base (C1100, 386 W/(m·K)), faces and edges
shut. 10 W into the circuit layer over a 4 × 4 mm pedestal, the base held
under it: the rise is `P t / (k A)`, `t` from the circuit layer's middle to
the base's (0.8675 mm). `tests/test_pedestals.py` runs it.

| Largest triangle | FYTA | Reference | Error |
|---|---|---|---|
| 2 mm² | 1.3802 K | 1.4046 K | −1.74 % |
| 0.5 mm² | 1.3919 K | 1.4046 K | −0.91 % |
| 0.1 mm² | 1.3992 K | 1.4046 K | −0.38 % |
| 0.02 mm² | 1.4014 K | 1.4046 K | −0.23 % |

The error falls with the mesh: the dielectric under the pedestal's edge nodes
conducts over each node's whole area, part of which lies outside the
pedestal, and a thin dielectric of 1 W/(m·K) makes that path count. What is
left at the finest mesh is the real path through the dielectric beside the
pedestal. A part's pads draw the fine mesh round them, so on a real board the
pedestal's edge is meshed finely. The same heat with no pedestal, through the
dielectric, rises 37 K: 26 times the pedestal's 1.40 K.

A coin through the top two layers of a four-layer board only (the top 0.1 mm
ply), 10 W through it: 0.0349362 K against 0.0349741 K (−0.11 %).

## JEDEC θJA

(December 2026: these moved by 0.5 to 5 % when the mesh was made fine near the
heat and each via barrel was joined over its drilled hole instead of at one
node. Before, the default mesh left them up to 8 % low and the exposed-pad
results kept rising as the mesh was refined; now each is within about 1 % of
its fine-mesh value.)

The whole chain (board model, convection, radiation and the two-resistor
package model) against data-sheet θJA. Each library package
(`fyta/data/packages.json`, one example part each, all Texas Instruments
data sheets) sits alone at the centre of a JESD51-7 high-effective-
conductivity (2s2p) board built in code (`tests/jedec_board.py`), in still
air, board horizontal, with the power that gives about 40 K at the data
sheet's θJA. FYTA's θJA is (Tj − Ta) / P.

The board, as vendor application notes summarise the standards (the JEDEC
documents themselves could not be downloaded): 114.3 × 76.2 mm, 1.6 mm FR-4;
2 oz top traces, 0.254 mm wide, running 25 mm out from each lead; two solid
1 oz buried planes, 74.2 mm square, not connected to the part; for an
exposed pad (JESD51-5), 0.3 mm vias on a 1.2 mm array, 25 µm plating,
joined to the upper plane only (Renesas TB379 Appendix A; TI SZZA017A and
SPRA953; NXP's thermal addenda). **Assumed**: the planes 0.525 mm below
each surface (TI's JEDEC-style board in SLMA002H; the sources do not give
it), the traces running straight out, the land patterns (IPC-style nominal
sizes, not the vendors' own), and the laminate (FYTA's default FR-4). The
vendors' θJA come from their own detailed simulations of this board.

| Package (JESD51-7, still air) | Data sheet θJA | FYTA θJA | Error | Model | All-pads θJB path |
|---|---|---|---|---|---|
| SOT-23-5 | 181.9 | 170.5 | −6.2 % | FEM + 2R | |
| SOT-23-6 | 92.6 | 88.5 | −4.4 % | FEM + 2R | |
| SOIC-8 | 124.7 | 116.1 | −6.9 % | FEM + 2R | |
| VSSOP-8 | 181.4 | 163.4 | −9.9 % | FEM + 2R | |
| TSSOP-14 | 124.7 | 119.9 | −3.9 % | FEM + 2R | |
| TSSOP-16 | 103.1 | 86.0 | −16.5 % | FEM + 2R | |
| TSSOP-20 | 99.7 | 83.0 | −16.7 % | FEM + 2R | |
| HTSSOP-16 PowerPAD + vias | 40.5 | 39.0 | −3.6 % | FEM + 2R (exposed pad) | 54.4 (+34 %) |
| WQFN-16 4x4 + vias | 37.2 | 48.5 | +30.5 % | FEM + 2R (exposed pad) | 46.9 (+26 %) |
| VQFN-16 3x3 + vias | 45.0 | 51.6 | +14.7 % | FEM + 2R (exposed pad) | 50.5 (+12 %) |
| VQFN-20 5x5 + vias | 32.5 | 35.3 | +8.6 % | FEM + 2R (exposed pad) | 37.6 (+16 %) |
| SOT-223 | 61.6 | 69.2 | +12.4 % | FEM + 2R | |
| TO-252 (DPAK) + vias | 45.1 | 26.0 | −42.3 % | FEM + 2R (exposed pad) | 52.1 (+15 %) |
| TO-252 (DPAK), no vias | 45.1 | 53.5 | +18.7 % | FEM + 2R (exposed pad) | 71.4 (+58 %) |
| TO-263 (D2PAK) + vias | 41.3 | 19.5 | −52.8 % | FEM + 2R (exposed pad) | 40.3 (−2 %) |
| TO-263 (D2PAK), no vias | 41.3 | 30.9 | −25.1 % | FEM + 2R (exposed pad) | 49.4 (+20 %) |

(°C/W. The last column is the same part with its junction joined to all its
pads through θJB instead of to its exposed pad through θJC(bottom).)

What it shows:

* **Leaded packages** come out 4 to 17 % below the data sheet (SOT-223 12 %
  above): FYTA runs a little cool on this board. (Before a body took its
  board face's convection coefficient, docs/eveloy-board-check.md, they
  were 7 to 19 % below and the SOT-223 5 % above.) Likely causes, in no established order: the
  assumed land patterns and straight traces (the vendors' fan-out differs),
  the plane depth, the FR-4 conductivity, the correlations, and the
  two-resistor model itself (θJB is measured to the board near the package,
  so joining it to the pads counts some board spreading twice).
* **Exposed-pad packages** with JESD51-5 vias land within −4 to +31 %. The
  exposed-pad path (θJC(bottom) to the pad) is clearly better than the
  all-pads θJB path for the PowerPAD and the VQFN-20 and about even for the
  others, so it is FYTA's default (`exposed_pad_path`).
* **DPAK and D2PAK** depend on what is under the tab, which the data sheet
  does not say. With JESD51-5 vias the exposed-pad path is far too cool
  (−42 and −53 %); without vias it gives +19 and −25 %. The board under a
  tab dominates its θJA, so for these packages FYTA's answer is only as good
  as the board you give it.

`tests/test_jedec.py` checks four leaded packages to ±25 %, the PowerPAD to
±10 % (and that the exposed-pad path beats the all-pads one there) and the
VQFN-20 to ±25 %. This is a plausibility check of the whole chain, not a
validation to a known answer: the data sheets' θJA are themselves
simulations, and the land patterns are approximate.

### ΨJB and ΨJT on the same board

FYTA reports the JEDEC characterisation parameters (JESD51-2A) of each
two-resistor part as mounted: ΨJT = (Tj − T case) / P and ΨJB = (Tj − T
board) / P, the board read on the lead's pad at the middle of the package's
longest side (JESD51-8's thermocouple). On the θJA runs above, against the
same data sheets' Ψ values (°C/W):

| Package | Data sheet ΨJB | FYTA ΨJB | Error | Data sheet ΨJT | FYTA ΨJT |
|---|---|---|---|---|---|
| SOT-23-5 | 52.7 | 86.7 | +64 % | 27.1 | 1.2 |
| SOT-23-6 | 15.5 | 15.8 | +2 % | 2.5 | 0.5 |
| SOIC-8 | 67.2 | 63.3 | −6 % | 19.2 | 3.4 |
| VSSOP-8 | 101.2 | 97.0 | −4 % | 11.8 | 2.6 |
| TSSOP-14 | 79.8 | 74.2 | −7 % | 8.4 | 3.5 |
| TSSOP-16 | 47.5 | 44.8 | −6 % | 3.0 | 1.6 |
| TSSOP-20 | 50.1 | 46.9 | −6 % | 1.8 | 1.8 |
| HTSSOP-16 PowerPAD + vias | 11.5 | 21.7 | +89 % | 0.6 | 0.7 |
| WQFN-16 4x4 + vias | 15.4 | 25.4 | +65 % | 0.3 | 0.7 |
| VQFN-16 3x3 + vias | 17.4 | 27.5 | +58 % | 1.1 | 0.7 |
| VQFN-20 5x5 + vias | 11.9 | 17.4 | +46 % | 0.3 | 0.6 |
| SOT-223 | 10.3 | 8.6 | −16 % | 2.9 | 1.6 |
| TO-252 (DPAK) + vias | 29.4 | 12.0 | −59 % | 4.5 | 1.1 |
| TO-263 (D2PAK) + vias | 23.2 | 7.5 | −67 % | 10.9 | 1.3 |

What it shows:

* **ΨJB of leaded packages** lands within −16 to +2 % (SOT-23-5 aside, whose
  data-sheet θJB and ΨJB disagree with each other by 35 C/W, unlike every other
  package): the two-resistor model joins the junction to the pads through θJB,
  and the lead's pad is where ΨJB is read, so the two are nearly the same
  thing and agree with the data sheet as θJB and ΨJB do there.
* **ΨJB of exposed-pad and power packages** is out by −67 to +89 %: their heat
  goes down the exposed pad, and the lead pad the thermocouple sits on is
  well away from that path, so its temperature depends on lands and traces
  the data sheet does not give. Treat these as the right size only.
* **ΨJT** is always smaller than the data sheet's, often by a factor of 5 to
  10: the two-resistor model's case is one node that carries only the heat
  leaving the top (1 to 6 % of it here), so it sits almost at the junction's
  temperature, whereas a real case top has a gradient across it. The model
  has nothing better to give; it is reported so the column exists and its
  size is honest, not as a validated number.

`tests/test_psi.py` checks ΨJB of three leaded packages to ±20 % and that
ΨJT is positive and below the package's θJC.

## Part bodies

`tests/test_bodies.py` checks the body node against a hand calculation: a
50 mm square of 1 mm copper (nearly isothermal), uniformly heated, with a
10 × 10 × 2 mm body on a 0.1 mm gap and fixed h = 10 W/(m² K) everywhere. The
body sits at `G_gap / (G_gap + G_air)` of the board's rise and the board at
`P / (h A_open + G_gap G_air / (G_gap + G_air))`, both within 0.2 % (the
board is not quite isothermal), and the power balances to 1e-6 W. The gap
conductance is still air, `k_air / gap` (Incropera Table A.4; 261 W/(m² K) at
0.1 mm and 25 °C), plus radiation between parallel grey plates (Incropera eq.
13.24): no convection cell forms in a layer this thin (Ra far below 1708,
Incropera §9.8).

**Two-resistor parts get no gap path.** With the gap path added to the case
of a two-resistor part, the JEDEC comparison above moved 10 to 25 % lower
for the leaded packages (SOIC-8 −12 % to −25 %, TSSOP-20 −19 % to −31 %,
SOT-223 0 % to −9 %), against little change for the exposed-pad ones. θJB
(JESD51-8) is measured with all the junction's heat going to the board,
including what crosses from the moulding into the board under it, so adding
that path again counts it twice. FYTA therefore covers the board under a
two-resistor part (no convection there, as before) and joins it across the
gap only for parts without one; the JEDEC figures above are unchanged by
part bodies, since the library packages carry no height.

Not validated: the body's top and side coefficients (flat-plate
correlations on a small body standing in the board's boundary layer), the
isothermal body, and the assumed thresholds (a 0.1 mm gap when it is not
known; an open underside above 1 mm).

Not validated: the heat margin (parts placed by hand only; a design part's
heat always goes in through its pads). A part given one has its power spread evenly
over its body inset by the margin on every side, each mesh node taking its share of
the overlapping triangle area; a part with no pads on the mesh is spread
over its whole body. The uniform flux and the area itself are the user's
assumption (roughly the die), not compared with measurement. The margin is
not used for a part with a two-resistor model: θJB is defined junction to
board through the leads, balls or exposed pad (JESD51-8), so that part's
heat stays on its pads (split over them by area, itself an assumption).

## Convection correlations

The correlations are Incropera, DeWitt, Bergman and Lavine, *Fundamentals of
Heat and Mass Transfer*, 6th ed.: Churchill–Chu for a vertical plate (eq.
9.26, all Ra); a horizontal plate's hot face up 0.54 Ra^¼ (eq. 9.30,
10⁴–10⁷) and 0.15 Ra^⅓ (eq. 9.31, 10⁷–10¹¹); hot face down 0.27 Ra^¼ (eq.
9.32, 10⁵–10¹⁰), with the length scale area / perimeter; forced
flow over a flat plate (eqs. 7.30 and 7.38). Outside a correlation's range
FYTA still uses it and says so ("outside its range") in the results. Air
properties are Incropera's Table A.4, interpolated in temperature; the 300,
350 and 400 K rows were checked against a second copy of the table. The 250
and 450 K rows were checked against a second source (Engineering ToolBox,
"Dry air properties", read 2 Dec 2026): ν, k, α and Pr agree within 2.2 %
(at 250 / 450 K: ν −1.1 / −2.2 %, k −0.1 / −0.5 %, α −1.1 / −1.8 %, Pr
0.0 / −0.3 %). Density differs by 1.2–1.3 % (the second source matches the
ideal gas, Incropera's table is lower); the correlations use ν, k, α and Pr,
not density.

`tests/test_convection.py` checks the correlations by hand: Churchill–Chu at
Ra 10⁶, Pr 0.71 gives Nu 16.558; it matches the laminar-range form of the
same correlation (eq. 9.27) to within 7 % for Ra 10³–10⁷ (measured: −4.1,
−6.7, −6.2, −2.3, +5.5 % at 10³…10⁷; the two part to +17 % at 10⁸). FYTA
uses eq. 9.26, the all-Ra form, so this spread is a fair measure of how
much the choice between two accepted forms alone moves `h`. Radiation from
ε 0.9 at 60 °C into 25 °C is 6.44 W/(m²·K).

A correlation describes an isolated flat plate. On a real board (in a box,
near other boards, with parts in the air flow) its error is larger than any
figure above and is **not quantified** here.

## Cross-check with FYPA's grid solver

FYPA (`pdnsolver/thermal.py`, copied unchanged into
`fyta/thermal/fypa_grid.py` for this test only) solves the same layered
board on a square grid. A 60 mm square, two 35 µm copper layers on 1.5 mm
FR-4 (k_xy 0.81, k_z 0.29), `h` 10 W/(m²·K) on each face, 1 W into a 5 mm
patch in the middle of the top layer:

| Rise over ambient | FYTA (mesh 0.25 mm²) | FYPA 1 mm cells | FYPA 0.5 mm | FYPA 0.25 mm |
|---|---|---|---|---|
| Top peak, K | 34.1415 | 36.4455 | 34.1383 | 34.1531 |
| Top mean, K | 14.2390 | 14.2390 | 14.2390 | 14.2390 |
| Bottom peak, K | 18.2039 | 18.3022 | 18.2027 | 18.2018 |

The means agree exactly (both conserve energy: `P / (2 h A)`). The peaks
agree to 0.04 % once FYPA's cells are 0.5 mm or smaller; at 1 mm FYPA's cell
averaging over the patch edge raises its peak by 7 %.

## Mesh quality

The mesh's quality (Conditions > Mesh) sizes the automatic largest triangle
and the triangles within 3 mm of the hot parts: against Standard, Draft's
areas are 8 and 2 times larger, Fine's half in both. One part on the JEDEC
board (natural convection, 2 W) and the QFN 10 W example, each junction's
rise against the same board meshed at a quarter of Standard's areas:

| Junction rise | Draft nodes | Draft | Standard nodes | Standard | Fine nodes | Fine |
|---|---|---|---|---|---|---|
| TO-263 (D2PAK), 37.4 K | 20 846 | −0.42 % | 57 334 | −0.15 % | 114 269 | −0.05 % |
| VQFN-20 5x5, 69.4 K | 12 763 | −1.09 % | 38 477 | −0.48 % | 74 074 | −0.18 % |
| SOT-23-5, 327.7 K | 7 982 | −0.63 % | 31 789 | −0.37 % | 63 113 | −0.13 % |
| QFN 10 W example, 144.2 K | 46 705 | −0.87 % | 76 033 | −0.34 % | 124 287 | −0.12 % |

A coarser mesh reads cool. Draft is 0.3 to 0.6 % of the rise under Standard
and ran in 0.36 to 0.74 of its time; Fine is 0.1 to 0.3 % over it and took
1.6 to 2.3 times as long. The reference is itself a mesh, not a limit: by
the trend its own error is a third to a half of Fine's.

The two sizes do not matter alike. On the three JEDEC cases, 4 times the
area over the board alone moved the rise by 0.03 to 0.07 % with 29 to 53 %
fewer nodes; 4 times the area near the heat alone moved it by 0.4 to 1.8 %.
So Draft gives up much over the board and little near the heat.

## A real layout end to end

The Altium internal test design (240 × 130 mm, four layers, two internal planes, 31
barrels) with 0.5 W and 1 W in two parts meshes to 75 628 nodes × 4 layers
(302 516 unknowns with the junction nodes) and solves in about 4 s on the
development machine (MKL PARDISO, six coefficient iterations, energy balance error
8 × 10⁻⁷ W). Radiation carried about twice the convection there: at a few
watts over a large board radiation is not a correction to leave out.

## Auto Setup on real data sheets

Auto Setup's parsers were tried on 20 Texas Instruments data sheets (read
with pypdf, kept local, not in the repository): drv8833, lm1117, lm2775,
lm324b, lm358b, lmr33630, msp430fr5994, opa2192, sn74hc245, tl431, tlv1117,
tlv70033 (not a readable PDF: reported), tlv755p, tlv9001, tps54560,
tps563201, tps62130, tps62840, tps7a02, tps7a47. The thermal information
table was read in 17, with the package names and pin counts of the columns
in most; each value read was compared by eye with the data sheet's own row.
Supply-current rows were found in 14 (none in the microcontroller's first 30
pages, the op amps opa2192 and tlv9001, the reference tl431, tps7a47 and the
unreadable file).

On a synthetic board with five of these parts (`tps563201` buck 12 V to 5 V,
`lm1117` 5 V to 3.3 V, `sn74hc245`, `drv8833`, `lm358b`, pins named as in
their data sheets), Auto Setup found:

| Part | Found | Data sheet row |
|---|---|---|
| LM1117 (SOT-223) | linear regulator, Iq 10 mA; θJC 42.5, θJB 10.4; Tj max 125 | "Quiescent current … over the junction temperature range … 10" mA max; SOT-223 column; recommended operating TJ 0–125 °C |
| TPS563201 (SOT-23-6) | switcher, Iq 500 µA, efficiency 85 % assumed; θJC 48.5, θJB 15.5 | "VIN current … TPS563201 120 200 µA TPS563208 350 500": the largest, the '08 variant's |
| SN74HC245 (TSSOP-20) | VCC 160 µA; θJC 34.0, θJB 50.7; Tj 150 | ICC max 160 µA; TSSOP column; absolute maximum |
| DRV8833 (HTSSOP-16) | VM 3 mA; θJC 32.9, θJB 28.8, θJC(bot) 4.8; Tj 150 | IVM max 3 mA; HTSSOP column |
| LM358B (SOIC-8) | V+ 2 mA (1 mA per amplifier × 2) | IQ per amplifier max 1000 µA at 30 V |

What this shows, and its limits: the values come from the right rows, but
"worst" is the largest number in a row, which can belong to a sibling
variant (TPS563208 above) or a harsher condition than yours; a motor
driver's supply current leaves out its output stage's loss; and a
regulator's loss is only as good as the loads found on its output. Each
value is shown with its text for review, and `tests/test_autosetup.py`
checks the parsers on synthetic data sheets in this layout.

## Heatsinks and the air

`tests/test_heatsinks.py` checks each new path against a published number, a
hand calculation or the energy balance.

**Spreading in a heatsink's base** (Lee, Song, Au and Moran, "Constriction/
spreading resistance model for electronics packaging", ASME/JSME 1995). FYTA
evaluates the paper's exact series (a uniform-flux disc on a plate cooled by
a uniform coefficient on its far face, sides adiabatic) rather than its
closed-form fit. The series for the source's centre reproduces the paper's
worked case and Lee's 1998 Electronics Cooling example; the model uses the
series for the source's average, which is lower:

| Case | FYTA | Published |
|---|---|---|
| ε = τ = 0.1, Bi = 1, centre | 0.6416 | 0.641 (paper) |
| ε = τ = 0.1, isothermal far face, centre | 0.3770 | 0.376 (paper, Kennedy) |
| 25 mm source on a 100 mm, 1.3 mm, k 200 plate, R0 1.0 °C/W | 0.668 °C/W | 0.66 °C/W (Lee 1998) |
| ε 0.01, τ 10, Bi 10⁶ (half-space), average | 0.4716 | 0.479 (1 − ε)^1.5 = 0.472 |

**A plate-fin sink against a manufacturer's ratings.** MyHeatSinks
S819-220-18 (https://myheatsinks.com/plate-fin-heat-sink/ and the part's
drawing, read 4 Dec 2026): 220 mm wide, 18 mm high, 4.0 mm base, 30 fins
2.50 mm thick at 7.50 mm pitch, 6063-T5. The page marks its RSA values
"calculated data": they are another model's numbers, not a measurement.
FYTA's θSA at a 50 K rise (forced) or 30 K (natural), against the rating;
positive is FYTA's θSA higher (conservative):

| Length | Natural (bare, ε 0.2) | 1 m/s ducted / open | 2 m/s | 3 m/s | 4 m/s |
|---|---|---|---|---|---|
| 100 mm | −3 % | +2 % / +21 % | +5 % / +23 % | +2 % / +19 % | −2 % / +15 % |
| 200 mm | −6 % | +1 % / +25 % | +6 % / +26 % | +5 % / +24 % | +6 % / +24 % |
| 300 mm | +3 % | +10 % / +40 % | +27 % / +54 % | +36 % / +61 % | +47 % / +74 % |

Ducted (all the air between the fins, the channel model's own assumption)
the forced model is within 8 % for the 100 and 200 mm sinks; the ratings
behave like the no-bypass case. Open, FYTA takes the channel velocity as the
approach velocity, 15 - 26 % conservative here. The 300 mm sink is
conservative by up to 47 % at speed: the composite channel model's fully
developed limit is reached sooner than the ratings assume. In still air the
model (Bar-Cohen and Rohsenow, the channel as long as the fins, vertical fins)
is within 6 % for a bare sink at a 30 K rise; at 60 K it is 31 - 38 % lower
than the rating, and black anodising roughly halves the still-air θSA through
radiation, so the rating's finish and rise matter. The first version took the
channel length of a sink lying flat as the fin height; that made it 3.5 times
too optimistic in still air and was dropped.

**The air.** A warming stream is marched down strips along the flow,
implicit at each node (`out = (C in + g T) / (C + g)`), with the node's own
exchange implicit in the linear system and the upstream air lagging one
iteration, accelerated by Irons-Tuck extrapolation. The air leaving the
board carries the convected heat to 0.1 % (exact up to the tolerance); a
strip carrying 25 times less than its face exchanges (where an explicit
update diverges) converges in 38 iterations; a typical one in 8. The local
coefficient along the flow integrates to the plate's average (to 0.5 % with
the leading edge's first 0.5 mm taken exactly; FYTA holds x at 0.5 mm, 3.5 %
low over 100 mm). Altitude scales the forced coefficient by (p/p0)^½, as the
laminar flat plate should.

**End to end** (the JEDEC D2PAK board): a rated sink on the tab lowers the
junction, passes (T_sink − T_air) / θSA exactly, and the energy balances; a
hotter room, altitude, moving air and a cold plate under the board each move
the junction the way they should.

## Enclosures, fans, mixing, wakes and the sink extras

`tests/test_cooling_extras.py`:

* **Fan operating point**: a straight curve P = 100 (1 − Q/50) Pa against a
  square-law system of 25 Pa at 25 m³/h meets at Q = (−2 + √20)/0.08 =
  30.90 m³/h, as the algebra gives (to 1e-6); a tighter system moves it
  down the curve.
* **Enclosure**: all the power leaves through the walls (to 1e-4) or through
  walls and vents together; the walls sit between the room and the box's air;
  a 200 × 150 × 60 mm box with 5 W inside runs 5 - 25 K above the room, as a
  hand estimate (about 9 W/(m² K) each side over 0.1 m²) suggests. Not
  compared with a measured box.
* **Sideways mixing**: heat put into one strip spreads to its neighbours
  downstream, and the heat the air carries out equals what the nodes gave it
  (to 1e-6). The mixing length is a user assumption; nothing here says what
  it should be for a given board.
* **Wakes**: the factors land where they should (behind the part, across
  its width, for the stated distances; nothing upstream or beside it, nothing
  behind a part under 1 mm). The distances (recirculation to about 2 heights,
  then reattachment) follow wall-mounted cube studies; the factors (0.7 and
  1.3 by default) are assumptions, and published results show downstream heat
  transfer can go either way with geometry and Reynolds number. Not validated.
* **Shared sinks**: each part's heat into the sink adds up to the sink's
  heat, the hotter part giving more, and the energy balances.
* **Libraries**: every heatsink and interface entry has a source; the
  S819-220-18 entries are the ratings compared above.
* **A sink read from its STEP model**: a 30 × 20 mm, 3 mm base with five
  1.5 mm fins, 15 mm overall, reads back as five fins 1.5 mm thick on a
  3 mm base (to a 60th of the height), and a 3 × 2 grid of posts as a pin-fin
  sink.

## Sun, sky, ground and hot objects

`tests/test_sun.py`:

* **Sun on a plate**: a thin copper plate with no power, sun absorbed at
  850 W/m² on its top, fixed h of 7 and 4 W/(m² K), rises by
  850 / 11 = 77.27 K exactly (to 1e-9). The sun shows as a negative "sun
  absorbed" route and the routes still add up to the power dissipated.
* **Each face to its own surroundings**: a near-isothermal plate, top to a
  sky at −10 °C, bottom to ground at 45 °C, settles where
  Σ h (T − T∞) + εσ(T⁴ − T_sur⁴) = 0 over its faces (to 1e-4 W/m²).
* **Hot object**: the effective surroundings are the fourth-power mean
  F T_obj⁴ + (1 − F) T_sur⁴, exact for a small grey face in black
  surroundings. The view factor helper gives (3 − √5)/2 = 0.382 for equal
  coaxial discs a radius apart (Incropera Table 13.2).
* **Sun on a box**: a sealed 200 × 150 × 60 mm box with 27 W of sun on its
  lid and nothing inside settles with its air at its walls' temperature,
  some 15 - 40 K above the room (the 5 W hand estimate above, scaled). Warm
  surroundings now heat the box and a cold sky cools it below the room; the
  earlier model drove the walls' radiation by the room's temperature.
* **End to end**: on the KiCad internal test design, sun on the board raises the hottest
  point and the routes balance; in a box the board takes no sun and the box's
  air warms.

Not validated against a measurement. Solar absorptivities are handbook values
(Engineering ToolBox, a Penn State course table); no measured value was found
for soldermask, so green mask is an assumption (0.85).

## Not yet validated

* **Against a measured board.** No comparison with thermocouple or IR
  measurements has been made. Until one has, FYTA's absolute temperatures
  carry the uncertainty of their inputs, chiefly the convection coefficient.
* **The two-resistor package model** against a detailed package model or a
  measurement. ROHM puts its typical error at 10–30 % on the junction rise
  ("Two-resistor model for thermal simulation").
* **Part bodies** against a measured board or a detailed CFD model: the
  side area's contribution, and the gap path under parts without a package
  model.
* **Heatsinks** against a measured assembly: the ratings above are a
  manufacturer's calculation; pin-fin sinks are not compared with anything;
  a sink lying flat or with its fins across gravity is modelled as if its fins
  were vertical; the interface default (0.1 mm at 1 W/(m K)) is a guess.
* **The warming air** against a measured channel or CFD: the mixing length
  and the wake factors are assumptions, nothing models blockage (air going
  round a tall part), and the channel's walls take no heat.
* **The enclosure** against a measured box: its air is one temperature, and
  heat through mounts and cables is left out.
* **Copper coins and pedestals** against a measured board, and a
  press-fit coin's side wall against a measured interface. The IMS
  dielectrics are the makers' figures (KW-ALS from a board maker's table).
* **Against a JEDEC θJA measurement.** The θJA comparison above is against
  the vendors' simulations, with approximate land patterns; the JESD51-3
  (1s) board has not been tried.
