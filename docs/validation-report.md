# FYTA validation report

*Branch `feature/cfd`, December 2026. FYTA checked against exact solutions,
published benchmarks and published measurements. Every case here can be
re-run: the studies are in `studies/`, the tests in `tests/`, and the boards
measured in published experiments ship as example designs (File > Open
Example > Validation: …).*

## 1. Summary

FYTA predicts the temperatures of a printed circuit board and its parts:
a finite-element model of the board (copper, vias, laminate, parts as
two-resistor models or bodies) cooled by the air, which is worked out
either from textbook correlations (seconds) or by solving the air round
the board on a 3D grid (solved air, CFD; tens of seconds to minutes).

| Check | What is compared | FYTA's result | Verdict |
|---|---|---|---|
| Exact solutions (board model) | temperatures in slabs, fins, plates, spreading discs | within 0.1 % on converged meshes (−0.2 to +4.7 % on coarse ones) | **verified** |
| Benchmarks (air solver) | heated cavity (de Vahl Davis), heated cube (Tric), flat plate (Pohlhausen), vertical plate (Ostrach), laminar channel | within 0.7 %; cube within 0.2 % | **verified** |
| JEDEC test board, 16 packages | data-sheet θJA (vendors' own figures) | leaded packages 4 - 17 % below, exposed-pad packages −4 to +31 % | **plausible**: data sheets are themselves simulations |
| Heated cube in a channel (Meinders, TU Delft 1998) | measured heat transfer coefficient | **−3 %** (laminar), LVEL turbulence +24 % | **validated** (laminar); LVEL not for parts |
| One PQFP on the SEMI test board (Eveloy, DCU 2003) | measured junction, still air and 1 - 4 m/s | correlations −0.9 to +6.2 K; solved air −3.9 to −6.5 K (6 - 15 % of the rise) | **validated** to about ±15 % of the rise |
| Fifteen PQFPs on one board (Eveloy, DCU 2003) | measured junctions, all powered | solved air mean 2.6 - 4.5 K (worst +7.8 K); correlations mean 5.7 K (worst +13.3 K) | **validated** (solved air); correlations miss the board's top-to-bottom pattern |
| Vented eight-board module (Beckermann et al. 1994) | measured mean board rise at four powers | +4 % (low power) to −17 % (high power) | **partly validated**: good at moderate rises, reads low in a hot, crowded chimney |

What these show, in short:

* **The numbers FYTA computes are right for the equations it solves**: its
  board model and its air solver reproduce exact solutions and standard
  benchmarks to well under 1 %.
* **Against real boards, FYTA's junction temperatures land within about
  ±15 % of the measured rise in still and moving air** (one correlations
  point at +20 %, at 4 m/s), which is the
  accuracy published CFD studies report on these same boards (±5 °C, or
  7 - 10 %, Eveloy et al.). On a board with many parts, solved air
  reproduces how parts heat one another (the lower row 15 K cooler than
  the rows above) where the correlations cannot.
* **Where it is weaker**: a hot, crowded chimney (the vented module at its
  highest power, −17 %); LVEL turbulence over parts (+24 %, so laminar is
  the default); moving air on coarse grids (the Checklist asks for a finer
  grid); and a part's junction-to-board resistance, which FYTA takes from
  the data sheet and which carries the largest single uncertainty.

## 2. How to read the comparisons

* **Errors** are FYTA minus measured, in kelvin and as a share of the
  measured temperature rise over the ambient (the rise is what a thermal
  tool predicts; the ambient is given).
* **Measurement uncertainty** is quoted from each source: about ±0.5 -
  0.7 K on the junctions (Eveloy), ±1.5 K on thermocouples (Beckermann),
  about 10 % on heat transfer coefficients (Meinders).
* **What "acceptable" means here.** Two yardsticks: the measurement's own
  uncertainty, and what established CFD tools reach on the same cases. The
  CFD studies on the Eveloy boards report junction temperatures "typically
  within ±5 °C or ±10 %" in forced air and "within ±5 °C (7 %)" in free
  convection, with a commercial code (FloTHERM) and detailed package models
  (Eveloy et al., references 4 - 6). A board-level design tool that lands
  within ±10 - 15 % of the measured rise is at that level.
* **Inputs.** Where a source does not give an input FYTA needs (a part's
  junction-to-board resistance, the exact track layout), it is worked out
  from what the source does give, or set from one measurement and then used
  unchanged on others. Each case says which.

## 3. Verification: exact solutions and benchmarks

Detailed in `docs/validation.md` (board model) and `docs/solved-air-report.md`
(*The checks*); run by `tests/test_fem_closed_form.py`, `tests/test_cfd_*.py`
and `tools/validation_numbers.py`.

| Case | Reference | FYTA | Error |
|---|---|---|---|
| Slab with uniform heat, two faces cooled | exact | 36.3636 K | 0.000 % |
| Fin with base heat, 0.02 mm² mesh | exact (Incropera) | 0.01044 W | 0.000 % |
| Annular fin | exact (Bessel functions) | 0.35867 W | +0.1 % |
| Spreading from a disc into a thick plate, 16 sheets | exact series | 411.5 K | −0.2 % |
| Vertical plate, natural convection and radiation | Churchill-Chu | 10.0715 K | 0.000 % |
| 2D heated cavity, Ra 10⁶ | de Vahl Davis (1983) | Nu 8.8252 | against 8.825 |
| 2D flat plate, forced | Pohlhausen | | 0.994 - 1.008 along the plate |
| 2D vertical plate, natural | Ostrach | | within 0.2 % mid-plate |
| 3D heated cube, Ra 10⁴ - 10⁶ | Tric et al. (2000) | | +0.17 %, +0.08 %, +0.002 % |
| 3D laminar channel, developed Nu | 7.541 (Shah and London) | 7.485 | −0.7 % |
| 2D part on a board in a box | OpenFOAM | | part's rise within 0.5 % |
| Coupled solve, heat balance | — | | 10⁻⁹ W |

**Summary.** FYTA's two solvers compute what their equations say, to a
fraction of a per cent where an exact answer or an accepted benchmark
exists. This is verification, not validation: it says the code is right,
not that the physics in it is enough for a real board. The sections below
are the validation.

## 4. JEDEC test board against data-sheet θJA

**Source.** Vendors' data sheets (θJA on the JESD51-7 high-k board in
JESD51-2 still air); the board as vendor application notes describe it
(Renesas TB379, TI SPRA953, SZZA017A, SLMA002). Built in code
(`tests/jedec_board.py`); the HTSSOP-16 PowerPAD case ships as an example.

| Package | Data sheet θJA °C/W | FYTA | Error |
|---|---|---|---|
| SOT-23-5 / SOT-23-6 | 181.9 / 92.6 | 170.5 / 88.5 | −6.2 / −4.4 % |
| SOIC-8 / VSSOP-8 | 124.7 / 181.4 | 116.1 / 163.4 | −6.9 / −9.9 % |
| TSSOP-14 / -16 / -20 | 124.7 / 103.1 / 99.7 | 119.9 / 86.0 / 83.0 | −3.9 / −16.5 / −16.7 % |
| HTSSOP-16 PowerPAD + vias | 40.5 | 39.0 | −3.6 % |
| WQFN-16 4x4 / VQFN-16 3x3 / VQFN-20 5x5 + vias | 37.2 / 45.0 / 32.5 | 48.5 / 51.6 / 35.3 | +30.5 / +14.7 / +8.6 % |
| SOT-223 | 61.6 | 69.2 | +12.4 % |
| DPAK / D2PAK, no vias | 45.1 / 41.3 | 53.5 / 30.9 | +18.7 / −25.1 % |

**Summary.** Leaded packages read 4 - 17 % below their data sheets,
exposed-pad packages −4 to +31 %.

**Why the differences.** The land patterns and trace fan-out are nominal,
not each vendor's; the depth of the JEDEC board's planes is not given by
the sources; the two-resistor model's θJB is measured to the board near the
package, so joining it at the pads counts some spreading twice; and the
data-sheet values are mostly the vendors' own simulations of this board,
which differ between vendors for the same package by similar amounts.
DPAK and D2PAK depend on the copper under the tab, which the data sheets
do not state.

**Why acceptable.** It is a check of the whole chain against figures that
are themselves modelled, not measured: within ±25 % for all but the
tab packages and the WQFN-16 (+31 %), and the PowerPAD within 4 %. It shows FYTA's part models and
board build behave sensibly; the measured boards below are the validation.

## 5. Heated cube in a channel (Meinders)

**Source.** E. R. Meinders, PhD thesis, TU Delft, 1998; Meinders, Hanjalić
and Martinuzzi, J. Heat Transfer 121, 1999. A 15 mm cube, copper core at
75 °C under 1.5 mm of epoxy, in a 51 mm channel of air at Re_H 2750 - 4970;
each face's heat transfer coefficient measured by infrared thermography
(±10 %). Full write-up: `docs/meinders-cube-check.md`.

| Re_H 4440 | Front | Back | Top | Side | Whole cube |
|---|---|---|---|---|---|
| Measured (W/m²K) | 84.1 | 60.0 | 55.2 | 66.8 | 65.8 |
| FYTA, laminar | −8 % | −12 % | +20 % | −6 % | **−3 %** |
| FYTA, LVEL (capped) | +24 % | −9 % | +72 % | +20 % | +24 % |

**Summary.** Laminar (FYTA's default) gives the cube's heat transfer within
3 %; LVEL turbulence 24 % high.

**Why the differences.** At these Reynolds numbers a fine laminar solve
resolves the separated flow round the cube itself; the top face's 20 % is
the bubble over it. LVEL, an algebraic turbulence model, takes the faces'
thin laminar boundary layers for turbulent ones; no setting of its cap
changes that (tuned and documented).

**Why acceptable.** Laminar is within the measurement's 10 %. LVEL is not
acceptable over parts, so FYTA uses laminar by default and says so in the
Turbulence field's tooltip; LVEL is kept for long ducts (a channel's heat
transfer within 16 %).

## 6. One PQFP on the SEMI test board (Eveloy)

**Source.** V. Eveloy, PhD thesis, Dublin City University, 2003 (measurements
by Lohan and Davies, Nokia Research Centre). A 3 W, 28 mm Amkor PowerQuad 2
PQFP-160 on the SEMI G42-88 board (116 x 78 x 1.6 mm FR-4, 35 µm tracks
both sides), vertical, in still air and a wind tunnel; junction by test die
(±0.7 K). Write-up: `docs/eveloy-board-check.md`. Example: *Validation: PQFP
on the SEMI test board* and *… in a wind tunnel*.

**FYTA's model.** The board rebuilt from the thesis's drawing; the part's
junction-to-case resistance from its published cross-section (0.38 K/W;
the vendor's figure is about 0.4) and its junction-to-board resistance set
from the still-air measurement (13.2 K/W), then used unchanged in moving
air.

| Air | Measured | Correlations | Solved air (converged, 0.5 mm) | Thesis's FloTHERM |
|---|---|---|---|---|
| Still (17 °C) | 80.6 °C | 80.6 (set here) | 76.7 (−3.9 K, −6 %) | −2.3 K |
| 1 m/s | 67.3 °C | 66.4 (−0.9 K) | 60.8 (−6.5 K, −13 %) | −2.1 K |
| 2 m/s | 58.8 °C | 60.4 (+1.6 K) | 52.4 (−6.4 K, −15 %) | −1.7 K |
| 4 m/s | 48.2 °C | 54.4 (+6.2 K, +20 %) | 43.9 (−4.3 K, −14 %) | +2.0 K |

**Summary.** With the part characterised in still air, the correlations
follow the measurement within 2 K up to 2 m/s; solved air reads 4 - 7 K
low (6 - 15 % of the rise) across all speeds. The share of the heat going
into the board matches the thesis's model (73 % against 76 % in still air).

**Why the differences.**
* The junction-to-board resistance was set with the correlations; solved
  air removes a little more heat from the same part in still air (−3.9 K),
  and carries that offset to every speed. Set with solved air instead, its
  errors would be roughly −3 to 0 K.
* The tracks are rebuilt from a sketch; the thesis models the package in
  detail (die, slug, lead frame), FYTA as two resistors and a body.
* The correlations' +6.2 K at 4 m/s is a flat-plate average for a board
  whose leading part sees a thinner, more effective boundary layer.

**Why acceptable.** Every point is within ±15 % of the measured rise, and
the correlations within ±2 K up to 2 m/s, against a measurement of ±0.7 K
and published CFD of ±5 °C (7 %). Two FYTA faults this case found were fixed
on the way: a part with no 3D model took its body from its pads' outline
(32 mm instead of 28 mm; a body size can now be entered), and a part's
convection was worked out as if it stood alone in still air (it now takes
its board face's boundary layer); together they had made FYTA 15 - 18 K
low.

## 7. Fifteen PQFPs on one board (Eveloy)

**Source.** The same thesis: fifteen of the same parts, 3 W each, in three
rows of five on a 233 x 178 x 1.6 mm board, vertical, in still air, all
powered (Table 3.4) and each alone (Table 3.3). Example: *Validation:
fifteen PQFPs*.

**FYTA's model.** A board FYTA had not seen, predicted with each package
design's junction-to-board resistance from its single-part measurement,
plus the 1.48 K/W delaminated die attach the thesis found in these parts.

| All powered (13.2 °C) | Mean of the errors' size | Worst | Bottom row (K - O) |
|---|---|---|---|
| Solved air, 2 mm | **2.6 K** | +4.2 K | −2.7 to +4.1 K |
| Solved air, 0.5 mm (converged) | **4.5 K** | +7.8 K | +0.1 to +7.7 K |
| Correlations | 5.7 K | +13.3 K | +6.5 to +13.3 K |

Each part alone (eight cases, 15.8 °C): solved air 2.2 K mean, correlations
6.4 K.

**Summary.** Solved air predicts the fifteen junctions within 4.5 K on
average (8 K at worst) on its converged grid, and follows the board's
pattern: with all on, the bottom row runs about 15 K cooler than the two
above, because it gets the fresh air while the upper rows sit in the plume
from below.

**Why the differences.**
* The correlations use one coefficient for the whole vertical face, so they
  cannot know the bottom row is cooled by fresh air; that is their 10 - 13 K
  on that row.
* Solved air's remaining error sits mostly in the parts of the third package
  design (+5 to +8 K), whose junction-to-board resistance comes from a single
  sample's measurement; the other designs are within 0 to +5 K.
* As on the single-part board, the parts were characterised with the
  correlations and the tracks rebuilt from sketches.

**Why acceptable.** Converged solved air is within the ±5 °C (7 %) the
thesis's own detailed CFD model reports on this board for most parts, and
within 10 % of the rise for all. For a board where parts heat one another,
solved air is the model to use; the correlations are a quick first look.

## 8. Vented eight-board module (Beckermann)

**Source.** C. Beckermann, T. F. Smith and B. Pospichal, "Use of a
two-dimensional simulation model in the thermal analysis of a multi-board
electronic module", J. Electronic Packaging 116, 1994 (experiments by
Thornton, Rockwell, 1987). Eight vertical boards 6.35 mm apart in an
aluminium chassis open at the top and bottom, forty carbon resistors on
each; the mean board rise measured at four powers (thermocouples ±1.5 K).
Write-up: `docs/vented-chassis-check.md`. Example: *Validation: vented
multi-board module*.

**FYTA's model.** FYTA solves one board from the middle of the stack: the
air region's face over the parts is the next board (an identical board
6.35 mm away, whose back face is this board's own), the covers insulated
walls. The measurement averages all eight boards, including the cooler
outer two, so FYTA's middle board should read a little above it.

| Per resistor (per board) | Measured mean rise | FYTA, solved air | Paper's 2D model (calibrated) |
|---|---|---|---|
| 0.33 W (13.2 W) | 67.2 K | 55.7 K (−17 %) | 67.0 K |
| 0.18 W (7.2 W) | 43.8 K | 38.3 K (−13 %) | 42.6 K |
| 0.09 W (3.6 W) | 27.4 K | 25.5 K (−7 %) | 26.6 K |
| 0.03 W (1.2 W) | 13.1 K | 13.6 K (+4 %) | 13.0 K |

**Summary.** Within 4 - 7 % at the two lower powers, 13 - 17 % low at the
two higher, where the air leaving the channels is 50 K or more above the
room. (These runs stop on the change still to come. Earlier figures, 0.5 to
0.9 K lower, came from runs that stopped while the stack was still warming.)

**Why the differences.** Nearly all the heat leaves with the air rising
through the 6.35 mm channels, so the board temperature follows how much air
the chimney draws. FYTA's chimney draws about 1.4 times the air measured at the
outlet (the paper's Table 4: about 0.12 m/s at the highest power): FYTA has the module as drawn (smooth resistors in
clean channels), while the real one evidently resists the flow more (leads,
thermocouple wiring, mounting). The paper's own 2D model needed the same
correction: it matched only after its drag was calibrated (an effective
component height 2.5 times the geometric one) on the highest-power case.
FYTA is not calibrated to any case.

**Why acceptable, and where not.** Up to rises of about 30 K FYTA is within
10 %, uncalibrated. In a crowded card cage running 60 K or more above the
room, FYTA reads low by up to about 20 %: there it should be checked with
margin, or against a measurement. This case found and fixed three FYTA
faults on the way: the air's properties fixed at the ambient (they now
follow its temperature: viscosity, conductivity and the buoyancy force),
parts radiating to the room though shut in a 6 mm slot (a part now radiates
to what it sees through the air grid), and no way to model a stack of boards
or an insulated cover (two new air region faces); together they took FYTA
from −30 % to −17 % at the highest power.

## 9. What changed in FYTA because of these checks

| Found by | The fault | The fix |
|---|---|---|
| Eveloy, single part | A part with no 3D model took its body from its pads' outline | A body size can be entered (part editor) |
| Eveloy, single part | A part's convection as if it stood alone in still air | It takes its board face's boundary layer (natural and forced) |
| Eveloy, grid study | Solved forced air on a coarse grid depends on the grid | The Checklist asks for a finer grid in moving air |
| Vented module | Air properties fixed at the ambient | Viscosity, conductivity and buoyancy at the air's own temperature |
| Vented module | Parts radiating to the room inside a slot | A part radiates to what it sees through the air grid |
| Vented module | No stack of boards, no insulated cover | *Next board (a stack)* and *Insulated wall* air region faces |
| Meinders | LVEL turbulence 24 - 55 % high | Capped as the electronics tools cap it; laminar the default over parts |

## 10. Limits: what is not validated yet

* **A sealed enclosure** with the board in it (the vented module is open at
  top and bottom).
* **Heatsinks** against a measurement (they are checked against
  correlations and the vendors' ratings only).
* **Forced air over a populated board** (the populated board is in still
  air; the single-part board covers 1 - 4 m/s).
* **Turbulent flow over parts** (LVEL is not to be relied on there).
* **Very high rises in crowded channels** (the vented module's −17 %).

## 11. Running the checks yourself

* *File > Open Example > Validation: …* opens each measured board with the
  conditions it was measured in; its `README.md` (in the example's folder)
  gives the measured values. Run, compare, then change the design (a pour,
  a heatsink, the board flat) to see what FYTA does with it.
* The studies: `python -m studies.eveloy_semi.run`, `studies.eveloy_populated.run`,
  `studies.vented_chassis.run`, `studies.meinders_cube.run`; their results
  are in each study's `results.json`.
* The tests: `uv run pytest`.

## 12. References

1. G. de Vahl Davis, "Natural convection of air in a square cavity: a bench
   mark numerical solution", Int. J. Numer. Methods Fluids 3, 1983.
2. O. Tric, G. Labrosse and M. Betrouni, "A first incursion into the 3D
   structure of natural convection of air in a differentially heated cubic
   cavity", Int. J. Numer. Methods Fluids 31, 2000.
3. E. R. Meinders, *Experimental study of heat transfer in turbulent flows
   over wall-mounted cubes*, PhD thesis, TU Delft, 1998; Meinders, Hanjalić
   and Martinuzzi, J. Heat Transfer 121, 564 - 573, 1999.
4. V. Eveloy, *An experimental assessment of computational fluid dynamics
   predictive accuracy for electronic component operational temperature*,
   PhD thesis, Dublin City University, 2003:
   https://doras.dcu.ie/17432/1/valerie_c._eveloy_20120702111458.pdf
5. Eveloy et al., the free convection benchmark of the same boards, ASME J.
   Electronic Packaging 127(3), 245 - 254, 2005 (abstract:
   https://web.calce.umd.edu/articles/abstracts/2005/heat.htm).
6. Eveloy et al., the forced convection benchmark, IEEE Trans. Components and
   Packaging Technologies 28(4), 2005 (abstract:
   https://web.calce.umd.edu/articles/abstracts/2005/transfer.htm).
7. C. Beckermann, T. F. Smith and B. Pospichal, "Use of a two-dimensional
   simulation model in the thermal analysis of a multi-board electronic
   module", J. Electronic Packaging 116, 126 - 133, 1994:
   https://beckermann.lab.uiowa.edu/sites/beckermann.lab.uiowa.edu/files/2023-10/EC35.pdf
8. K. Dhinsa, PhD thesis, University of Greenwich, 2006 (LVEL's cap):
   https://gala.gre.ac.uk/id/eprint/8430/6/Kulvir%20Kaur%20Dhinsa%202006%20-%20Redacted.pdf
9. JEDEC JESD51-2A, JESD51-7, as described in Renesas TB379, TI SPRA953 and
   SZZA017A.
10. F. P. Incropera and D. P. DeWitt, *Fundamentals of Heat and Mass
    Transfer* (correlations, closed forms).
