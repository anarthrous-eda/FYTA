# Solved air, phase 0: what solves the air

*Written 12 Dec 2026 on `feature/cfd`. The figures are from
`studies/cfd_engine/results.json` (`python -m studies.cfd_engine.run --openfoam`).*

FYTA is getting a second air model beside the correlations: **Solved air
(CFD)**, the air round the board solved rather than looked up. This note
records how the engine for it was chosen, and the first evidence that it
can be trusted.

## The decision

**FYTA solves the air itself**, with a Cartesian finite-volume conjugate
solver: the method the electronics cooling tools use (a structured grid
over a box of air, solids as blocked cells). It is written in Python with
Numba for its loops, runs on the processor, and ships with FYTA.

**OpenFOAM stays installed beside it as the reference** each case is
checked against. It is not shipped.

The requirements it was chosen against (agreed 12 Dec 2026):

* runs on the processor (a graphics card is an optional speed-up);
* a typical board in a box solves in under 10 minutes on an ordinary laptop;
* ships as FYTA's own code (pip wheels, no separate install, Windows);
* licence compatible with FYTA's AGPL-3.0-or-later.

## The candidates

| Engine | Licence | Run here | What was found | Verdict |
|---|---|---|---|---|
| **OpenFOAM v2606** (OpenCFD, native Windows MinGW build) | GPL-3.0-or-later | Yes | Installs without administrator rights, but its libraries need `msmpi.dll`, whose installer does (taken from conda-forge's MS-MPI package instead). Has the Boussinesq and conjugate (`chtMultiRegionSimpleFoam`) solvers. A general board needs `snappyHexMesh` or another mesher; the 2D conjugate case alone is about 400 lines of dictionaries. Installer 194 MB. | Reference only |
| **FDS 6.11.2** (NIST) | NIST's own permissive licence (use, modify, redistribute; keep the notice, credit NIST; LICENSE.md) | Yes (runs unpacked, no install) | Time-stepping large-eddy simulation for fires. In its normal (LES) mode the wall's heat transfer is an empirical correlation (Verification Guide, section 5.7, eq. 5.21): the very thing solved air is to replace. Its own heated-duct case gives a coefficient of 10.5, 5.2 and 2.9 W/m²K at 5 mm, 1 cm and 2 cm cells (Table 5.6). | Rejected |
| **Elmer** | GPL-2.0; its solver library LGPL | No | Finite elements; needs an unstructured mesh made elsewhere; little turbulence modelling. Same objections as OpenFOAM, nothing a second reference would add. | Not pursued |
| **SU2** | LGPL-2.1 | No | Aimed at aerodynamics; unstructured meshes. | Not pursued |
| **Lattice Boltzmann**: XLB (Autodesk), Palabos, OpenLB | Apache-2.0; AGPLv3; GPLv2 | No | Built for graphics cards (XLB) or clusters; a uniform grid (a 0.25 mm gap means 0.25 mm cells everywhere); time-steps to a steady state. XLB's thermal support not confirmed. | Rejected (processor requirement) |
| **FYTA's own** (`fyta/cfd/fv2d.py`, 2D prototype) | AGPL (FYTA's) | Yes | Below. | **Chosen** |

Why not ship OpenFOAM: it would work, but every board would need a mesher
that never fails on real geometry, an MPI runtime that needs administrator
rights to install, 200 MB more in the release, and a separate process to
drive and watch. The Cartesian method avoids the mesher problem entirely
(no geometry can make it fail), and the solver itself is textbook.

## The prototype, checked

`fyta/cfd/fv2d.py` is the method in two dimensions: a staggered (MAC) grid,
SIMPLEC pressure-velocity coupling, Boussinesq buoyancy, central
differencing by deferred correction, solids as blocked cells with their
own conductivity (so a solid next to air is conjugate with no special
treatment), and boundaries set face by face (wall, inlet, opening,
symmetry). Every case's energy balance closes to round-off (better than
1e-12 of the heat).

### Natural convection in a square cavity

The standard verification case: a square box, the left wall hot, the right
cold, Pr = 0.71 (de Vahl Davis 1983). Velocities in units of α/L.

| Ra | Grid | Nu | de Vahl Davis | u max | dVD | v max | dVD | Iterations |
|---|---|---|---|---|---|---|---|---|
| 10³ | 32² | 1.1179 | 1.118 | 3.660 | 3.649 | 3.708 | 3.697 | 176 |
| 10³ | 64² | 1.1177 | | 3.651 | | 3.70 | | 569 |
| 10⁴ | 48² | 2.2454 | 2.243 | 16.166 | 16.178 | 19.68 | 19.617 | 224 |
| 10⁴ | 96² | 2.2447 | | 16.175 | | 19.64 | | 736 |
| 10⁵ | 64² | 4.5249 | 4.519 | 34.714 | 34.73 | 68.76 | 68.59 | 235 |
| 10⁵ | 128² | 4.5221 | | 34.722 | | 68.65 | | 745 |
| 10⁶ | 64² | 8.8254 | 8.800 | 64.839 | 64.63 | 220.83 | 219.36 | 214 |
| 10⁶ | 96² | 8.8252 | | 64.824 | | 220.77 | | 410 |
| 10⁶ | 128² | 8.8252 | | 64.832 | | 220.66 | | 657 |

At Ra = 10⁶ de Vahl Davis's own figures are extrapolated (he puts them
within 1 %); the accurate solutions since give Nu = 8.8251 (Hortmann, Perić
and Scheuerer 1990, multigrid finite volumes) and 8.825 (Le Quéré 1991,
spectral). The prototype's 8.8252 matches both, and does not move between
the 96² and 128² grids. Every value is within 0.7 % of de Vahl Davis.

### Forced air along a heated plate

Air at 1 m/s along an isothermal plate 100 mm long, 20 K over the air
(Re = 6400, laminar), against Pohlhausen's similarity solution
(Nu_x = 0.332 Re_x^½ Pr^⅓, the correlation FYTA's forced air uses):
the local Nusselt number is within **0.994 - 1.008** of it from 10 mm to
95 mm along the plate (within 1.1 % from 5 mm), the same on a grid twice as
fine. (The first try had a free-slip lid five boundary-layer thicknesses up:
the thickening layer sped the stream up and Nu rose 6 % by the trailing edge.
The case now opens to still air there, as the theory assumes.)

### Natural convection on a vertical plate

An isothermal plate 100 mm tall, 20 K over still air (Gr = 2.7 × 10⁶),
the box round it open to the room, against Ostrach's similarity solution:
the local Nusselt number is within **0.2 %** of it from 10 mm to 75 mm up
the plate, 2.7 % over near the trailing edge (where the similarity solution
stops applying); the plate's average is 1.9 % over (the leading and
trailing edges, which boundary-layer theory leaves out, both add heat).

### A powered part on a board in a sealed box (conjugate)

A box 100 × 50 mm with its walls at 25 °C; an FR4 board 80 × 1.6 mm floating
in it; a part 10.4 × 3.2 mm (k = 20 W/m K) on the board dissipating 5 W per
metre of depth. The same 0.4 mm grid (31 250 cells) in both codes, laminar,
Boussinesq, second-order convection.

| | FYTA | OpenFOAM (`chtMultiRegionSimpleFoam`) |
|---|---|---|
| Part, hottest | 49.17 °C | 49.29 °C |
| Board, mean | 34.53 °C | 34.58 °C |
| Air, mean | 28.99 °C | 29.00 °C |
| Iterations | 1 744 | 16 000 |
| Time | 314 s | 3 686 s |

The part's rise over the walls differs by 0.12 K in 24.2 K (0.5 %), the board's and the air's means by 0.05 K and 0.01 K: the conjugate treatment (a solid cell next to an air cell, conductances by harmonic mean) agrees with OpenFOAM's coupled regions. OpenFOAM's figure is after 16 000 iterations, unchanged over the last 1 000; its solids settle slowly in a segregated conjugate solve.

## OpenFOAM on the same cavity

`buoyantBoussinesqSimpleFoam`, the same set-up, a 128² graded mesh, second-order upwind convection, SIMPLE:

| Ra | Nu | u max | v max | Iterations | Time |
|---|---|---|---|---|---|
| 10³ | 1.1175 | 3.647 | 3.70 | 14 284 | 288 s |
| 10⁴ | 2.2439 | 16.183 | 19.62 | 9 602 | 203 s |
| 10⁵ | 4.5203 | 34.777 | 68.60 | 7 272 | 150 s |
| 10⁶ | 8.8251 | 64.835 | 220.53 | 5 322 | 115 s |

At Ra = 10⁶ on 128² both codes give Nu 8.825 (FYTA 8.8252, OpenFOAM 8.8251), u max within 0.005 % and v max within 0.06 %. FYTA's prototype converged in 657 iterations to OpenFOAM's 5 322 (SIMPLEC against SIMPLE with the usual relaxation).

## Speed, and what 3D will cost

Measured on the prototype (Core Ultra 7 265K, one thread for the loops):

* Assembling an equation costs **16 ns per cell** (Numba).
* In 2D the time goes to the linear solves: a direct solve of 16 500
  unknowns takes 29 ms with SciPy's SuperLU and 3 ms with MKL PARDISO
  (already a FYTA dependency). A 3D grid of a million cells cannot be
  solved directly; it needs iterative solves (a few sweeps for momentum and
  energy, multigrid for the pressure).
* Outer (SIMPLEC) iterations to a 1e-6 tolerance: 200 - 750 on these 2D
  grids, growing with the grid. OpenFOAM's SIMPLE took several times more
  (5 000 - 14 000 on the cavities at 128², against FYTA's 200 - 750).

The grid for a real board, from `fyta/cfd/mesh.py` on a representative case
(a board 100 × 80 mm with 30 parts of 1 - 10 mm, in a box 160 × 120 × 40 mm):

| Finest / largest cell | Cells | Air cells |
|---|---|---|
| 1 mm / 5 mm | 0.53 M | 0.49 M |
| 0.5 mm / 5 mm | 2.3 M | 2.1 M |
| 0.25 mm / 4 mm | 9.4 M | 8.5 M |

The estimate for 3D, to be measured first thing in phase 2: about 0.1 - 0.15 s
per outer iteration per million cells with the loops on several threads and
multigrid for the pressure, and 500 - 1500 outer iterations, so **1 - 4
minutes at 0.5 - 1 M cells, 5 - 15 minutes at 2 - 3 M**. The 10-minute target
holds at about a million cells; finer grids will need local refinement
(instead of grid lines that run the whole way across the box), a faster outer
loop, or a start from the correlations' answer. This is the main risk.

## Trusting it

1. **Verification** (the code solves its equations): done in 2D above
   (cavity, both plates, the conjugate cross-check). In 3D: the cubic
   cavity, the same plates, grid-convergence on every case.
2. **Validation** (the equations describe the hardware):
   * Meinders and Hanjalić's heated cubes in a channel (TU Delft, 1999):
     measured local coefficients on every face of a part-like block, the
     forced-air case with turbulence (phase 3);
   * FYTA's existing still-air and JEDEC θJA cases (docs/validation.md);
   * manufacturers' heatsink curves.
3. **In the product**: the energy balance shown with every run, a two-grid
   check, and the correlations' answer beside the solved one as a sanity band.

## The risks

1. **Speed in 3D** (above).
2. **Cell count**: a fine grid line needed at one part runs the whole way
   across the box. Line merging (`snap`, half the finest cell) already stops
   slivers; local refinement may be needed in phase 5.
3. **Turbulence** (phase 3): forced air over a board is transitional; an
   algebraic model of the LVEL kind (as FloTHERM's) suits coarse grids but
   needs validating (Meinders).
4. **Radiation with view factors** (phase 4).
5. **Numba in the released app**: it compiles on first use (seconds) and
   caches beside the code; the frozen build needs a writable cache folder.

## What phase 0 and 1 built

* `fyta/cfd/fv2d.py`: the 2D prototype, with `tests/test_cfd_fv2d.py`.
* `studies/cfd_engine/`: the cases above, the OpenFOAM driver, the runner.
* `fyta/cfd/region.py`: the air region (one object with the Conditions tab's
  enclosure, placed by clearances from the board).
* `fyta/cfd/mesh.py` and `fyta/cfd/geometry.py`: the Cartesian grid over
  the region, round the board, the bodies and the heatsinks.
* The viewer: the Surroundings panel (air region, gravity), the region drawn
  in 2D and 3D, and its editor (select, drag a wall with snapping in 2D,
  drag a face's handle in 3D, its form in the editor panel).

## Reproducing

```
uv run python -m studies.cfd_engine.run --openfoam
```

OpenFOAM is looked for in `C:\CTD\Anarthrous\FYTA-CFD-engines\openfoam-v2606`
(`FYTA_OPENFOAM_DIR`), the MS-MPI DLL in `...\msmpi-extract\Library\bin`
(`FYTA_MSMPI_BIN`); without `--openfoam` only FYTA's cases run.

## Sources

* G. de Vahl Davis, "Natural convection of air in a square cavity: a bench
  mark numerical solution", Int. J. Numer. Meth. Fluids 3 (1983) 249-264.
* P. Le Quéré, "Accurate solutions to the square thermally driven cavity at
  high Rayleigh number", Computers & Fluids 20 (1991) 29-41; with Hortmann,
  Perić and Scheuerer (1990) as tabulated by Leal and Pérez Guerrero, ENCIT
  2000 paper S06P08, Table 1
  (https://www.abcm.org.br/anais/encit/2000/arquivos/s06/s06p08.pdf).
* F. P. Incropera, D. P. DeWitt, *Fundamentals of Heat and Mass Transfer*:
  eq. 7.23 (laminar flat plate), eqs. 9.19 - 9.20 (Ostrach).
* NIST, FDS 6.11.2 Verification Guide, section 5.7 (with the release,
  https://github.com/firemodels/fds/releases).
* OpenFOAM v2606 Windows build:
  https://sourceforge.net/projects/openfoam/files/v2606/
* E. R. Meinders, K. Hanjalić, R. J. Martinuzzi, "Experimental study of the
  local convection heat transfer from a wall-mounted cube in turbulent
  channel flow", J. Heat Transfer 121 (1999) 564-573.
* XLB: https://github.com/Autodesk/XLB (Apache-2.0); Palabos:
  https://palabos.unige.ch (AGPLv3); OpenLB: https://www.openlb.net (GPLv2);
  Elmer: https://github.com/ElmerCSC/elmerfem (GPL, ElmerSolver LGPL).
* COMSOL's description of the L-VEL model:
  https://doc.comsol.com/6.4/doc/com.comsol.help.cfd/cfd_ug_fluidflow_single.06.111.html
