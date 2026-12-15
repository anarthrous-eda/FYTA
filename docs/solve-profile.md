# Where a FYTA solve spends its time

Profiled 15 December 2026 on main `8265ec8`: ten designs, each solved with the
correlations, with solved air on the processor and with solved air on the
graphics card (30 runs). This note says where each run's time goes, level by
level, and splits the speed-up work into packages that agents can take on
separately. The interactive version (flame graph and tree per run) is the
companion page [FYTA solve profile](https://claude.ai/artifact/GKY5ZzqfMddX2ZwgpynDMd);
a copy is in the baseline folder (`page/`).

## What the profile says

1. **Solved air on the processor wastes a large share of its time on its smallest
   grids.** The pressure solve's multigrid sweeps its coarsest level (at most 512
   cells) 2 × 60 times per V-cycle, each sweep as two parallel Numba launches.
   On a grid that small the launches are nearly all thread start-up. That one
   level is **5 – 50 % of every solved-air run on the processor**: 50 % on the
   JEDEC board, 34 % (83 s) on the vented module. Doing the same sweeps in one
   serial call is 14 – 67 times faster and gives bit-identical results
   (measured, *Work package 1*).
2. **The board model's re-solve after each air exchange is the other big
   cost.** 0.16 – 1.3 s each, 17 – 80 exchanges a run: **8 – 44 % on the
   processor and 30 – 64 % on the graphics card**, where it is now the largest
   single item on every design.
3. **On big air grids the processor's time goes on array housekeeping.** On
   the populated board (443k cells), recomputing the air's properties, copying
   the axis permutations, converting between single and double precision and
   padding take about **25 % of the run**. None of it changes a number.
4. **The vented module's pressure solve converges slowly.** Its PCG takes 17
   iterations per solve on average (up to 48), against 3 – 4 on the other
   boards. That is **42 % of its processor run and 44 % of its graphics-card
   run**. The grid is 89 × 165 × 10, and the multigrid coarsens all three axes
   alike, which suits a grid that thin badly.
5. **A correlations run is mostly building the board model, not solving it.**
   Meshing, copper per layer and the area weights are **9 – 64 %** of each run
   (a quarter or more on every board over 100 × 100 mm). First-use imports add
   another 0.7 – 3 s per process.
6. **Runs repeat exactly.** Two runs of the QFN example agree to 0.0 K at every
   node, with both air models. So any change in an answer comes from the code
   change, and the accuracy rules below can be strict.

| Work package | What | Kind | Share of run it attacks |
|---|---|---|---|
| WP1 | Processor multigrid: coarse levels in one serial call, fused vector updates | exact | 5 – 50 % of solved air on the processor |
| WP2 | Board model re-solve per exchange | exact parts, then a tunable tolerance | 8 – 44 % processor, 30 – 64 % card |
| WP3 | Processor air iteration: properties, permutations, precision casts | exact | up to 30 % on big grids |
| WP4 | The exchange schedule, the stop test, node weights | exact (weights), tunable (schedule) | the exchange count; up to 7 % weights |
| WP5 | Multigrid convergence on thin grids | within solver tolerance | 42 – 44 % of the vented module |
| WP6 | Building the board model | exact | 9 – 64 % of a correlations run |
| WP7 | Graphics card: sync points and fused reductions | exact | 18 – 57 % of the card's runs |
| WP8 | Start-up imports | exact | 0.7 – 3 s per process |
| WP9 | Speed modes: Draft / Standard / Fine for solved air | tunable, the user's choice | the whole run |

## What was run

| Design (label) | Board | Layers | Heat | Air (solved) |
|---|---|---|---|---|
| QFN example, Altium (`qfn_altium`) | 100 × 100 mm | 4 | 10 W, 1 part | still, flat |
| QFN example, KiCad (`qfn_kicad`) | 100 × 100 mm | 4 | 10 W, 1 part | still, flat |
| Sandbox board (`sandbox`) | 100 × 80 mm | 4 | 7.2 W, 3 parts | still, flat |
| JEDEC PowerPAD (`jedec`) | 114 × 76 mm | 4 | 1 W, 1 part | still, flat |
| Populated 15-PQFP (`populated15`) | 233 × 178 mm | 2 | 45 W, 15 parts | still, vertical |
| SEMI PQFP (`semi`) | 78 × 116 mm | 2 | 3 W, 1 part | still, vertical, 1 mm grid |
| SEMI PQFP wind tunnel (`semi_wind`) | 78 × 116 mm | 2 | 3 W, 1 part | 2 m/s duct, vertical, 0.75 mm grid |
| Vented module (`vented`) | 127 × 254 mm | 4 | 13.2 W, 40 parts | still, one board of a stack |
| Internal test, Altium (`internal_altium`) | 240 × 130 mm | 4 | 6 W on J1 – J6 (test powers, added) | still, flat |
| Internal test, KiCad (`internal_kicad`) | 40 × 22 mm | 2 | 1 W on U1, U2 (test powers, added) | still, flat |

Each design's own project file was used, with only the air model and the
device changed. The two internal test designs have no powers, so 1 W was put
on each of J1 – J6 (Altium) and 0.5 W on each of U1 and U2 (KiCad). The wind
tunnel is `SEMI_PQFP.kicad_pro` with `SEMI_PQFP_wind_tunnel.fyta`.

**Machine:** Intel Core Ultra 7 265K (20 threads), 64 GB, NVIDIA RTX 5080.
Nothing else running; one run at a time.

**Method:** each run is a fresh process (`tools/profile_solve.py`): it imports,
reads the design from FYTA's caches, and calls `run_analysis`, all under
pyinstrument sampling every 1 ms. The caches were warm (board, copper, Numba
kernels), as in the GUI after a first open. The trees below show the main
thread only.

**Reading the trees:**

* The profiler adds about **20 % to solved air** (26.5 s unprofiled against
  31.8 s profiled on the QFN example) and about 10 % to the correlations. Read
  the trees for shares, not for absolute seconds.
* `wait — Waiting for worker threads` is the main thread waiting for work on
  other threads: the copper per layer, and the factorisation started ahead.
  That work itself is not sampled.
* Numba kernels don't appear as frames of their own. Their time shows as the
  `[self]` of the Python function that called them. The air solve's `[self]`
  is mostly its assembly kernels (`_momentum`, `_pressure`, `_energy`).
* On the graphics card, time shows wherever the processor waits for the card:
  almost all of it in `_dot`, where each dot product reads a number back.
* With nested grids, the fine and coarse air grids run through the same call
  path, so one multigrid "level" in the tree can be the fine grid's level 3 and
  the coarse grid's level 2 together.
* `import …` nodes are first-use imports: paid once per process. The GUI pays
  them once per session.

## Run times

Run time is `run_analysis` alone, profiled. Hottest is the hottest point, °C.

| Design | Correlations | Solved, processor | Solved, card | Air cells (proc. / card) | Exchanges | Air iterations |
|---|---|---|---|---|---|---|
| qfn_altium | 2.7 s, 173.4 | 31.8 s, 181.9 | 19.2 s, 181.9 | 43k / 79k | 22 / 23 | 550 / 575 |
| qfn_kicad | 2.6 s, 173.4 | 31.4 s, 182.5 | 18.2 s, 182.5 | 43k / 79k | 23 / 23 | 575 / 575 |
| sandbox | 1.9 s, 191.8 | 57.3 s, 172.1 | 23.9 s, 172.1 | 101k / 173k | 36 / 36 | 900 / 900 |
| jedec | 1.4 s, 63.6 | 22.5 s, 64.3 | 12.2 s, 64.8 | 37k / 73k | 20 / 21 | 500 / 525 |
| populated15 | 7.0 s, 99.0 | 134.2 s, 97.3 | 33.1 s, 97.3 | 443k / 617k | 28 / 27 | 700 / 675 |
| semi | 6.4 s, 80.6 | 64.1 s, 76.6 | 48.0 s, 76.6 | 92k / 162k | 27 / 26 | 675 / 650 |
| semi_wind | 6.5 s, 60.4 | 58.8 s, 52.7 | 45.4 s, 52.3 | 135k / 283k | 20 / 23 | 500 / 575 |
| vented | 5.3 s, 51.5 | 242.0 s, 99.1 | 140.5 s, 99.1 | 147k / 147k | 80 / 80 | 1992 / 1993 |
| internal_altium | 2.5 s, 132.0 | 36.1 s, 143.5 | 11.3 s, 143.5 | 153k / 242k | 20 / 20 | 500 / 500 |
| internal_kicad | 0.9 s, 134.2 | 8.8 s, 140.5 | 7.4 s, 140.5 | 7k / 7k | 17 / 17 | 421 / 421 |

Notes:

* On the processor the air grid is nested (a fine box round the board in a
  coarse grid). On the card it is one grid, so it has more cells and reads
  slightly differently: JEDEC 64.3 against 64.8 °C, the wind tunnel 52.7
  against 52.3 °C.
* The vented module is one board of a stack (the face above is the next
  board), which always uses one grid. So its two devices match.
* The Altium and KiCad copies of the QFN example agree exactly with the
  correlations, but differ by 0.6 K with solved air, on both devices. That is
  a difference between the two designs' geometry (their part bodies), not
  noise: each repeats exactly.
* The correlations and solved air answer differently by design (the vented
  module most of all, 51.5 against 99.1 °C). The accuracy checks here only
  ever compare a mode with its own baseline.

## Correlations: building the model costs more than solving it

Seconds per phase (profiled, including first-use imports):

| Design | Total | Imports | Load | Build model | Board solve | Rest |
|---|---|---|---|---|---|---|
| qfn_altium | 3.4 | 0.9 | 0.0 | 0.9 | 1.5 | 0.0 |
| sandbox | 2.9 | 0.9 | 0.0 | 0.5 | 1.4 | 0.1 |
| jedec | 2.3 | 0.9 | 0.0 | 0.2 | 1.1 | 0.0 |
| populated15 | 9.0 | 0.7 | 1.2 | 5.8 | 1.0 | 0.3 |
| semi | 7.4 | 0.7 | 0.2 | 2.4 | 3.9 | 0.1 |
| vented | 6.2 | 2.8 | 0.1 | 1.2 | 1.7 | 0.4 |
| internal_altium | 3.6 | 1.0 | 0.2 | 0.9 | 1.3 | 0.1 |
| internal_kicad | 1.7 | 0.9 | 0.0 | 0.2 | 0.6 | 0.0 |

The populated board shows the build at its worst (64 % of the process):

```
  9.02 s 100.0 %  main
├─  7.02 s  77.8 %  run_analysis
│  ├─  5.75 s  63.7 %  build_model › _build_model — Build the board model
│  │  ├─  1.66 s  18.4 %  build_mesh — Mesh the board (triangles)
│  │  │  └─  1.36 s  15.0 %  _triangulate (triangle: 0.91 s)
│  │  ├─  1.32 s  14.6 %  layer_copper — Copper per layer (waiting for worker threads)
│  │  ├─  1.19 s  13.2 %  area_weights — Area weights
│  │  │  └─  0.93 s  10.3 %  tri_share › coverage (shapely intersection 0.66 s)
│  │  ├─  0.77 s   8.6 %  _part_body — Part bodies on the mesh (tri_share 0.71 s)
│  │  └─  0.41 s   4.5 %  mesh finish (waiting for worker threads)
│  └─  1.00 s  11.0 %  solve — Board model solve (FEM)
├─  0.77 s   8.6 %  load_or_build_copper
└─  0.66 s   7.3 %  imports
```

The SEMI board shows the solve at its worst (1.24 million unknowns: half a
million triangles on a 2-layer board):

```
  7.38 s 100.0 %  main
├─  6.44 s  87.3 %  run_analysis
│  ├─  3.92 s  53.2 %  solve — Board model solve (FEM)
│  │  ├─  2.31 s  31.3 %  _solve_step
│  │  │  ├─  1.11 s  15.0 %  take — waiting for the factorisation started ahead
│  │  │  ├─  0.73 s   9.9 %  _pcg (PARDISO back-substitution 0.53 s)
│  │  │  └─  0.39 s   5.2 %  PARDISO factorisation
│  │  └─  0.74 s  10.1 %  conduction_matrix
│  └─  2.45 s  33.2 %  build_model
│     ├─  0.93 s  12.7 %  build_mesh (triangulate 0.49 s, contains_xy 0.31 s)
│     ├─  0.63 s   8.6 %  _part_body › tri_share (shapely polygons)
│     └─  0.52 s   7.1 %  area_weights › coverage
└─  0.74 s  10.0 %  imports
```

What it means: a correlations run is already 1 – 9 s. What is left to win is
in the build: shapely work per triangle (`tri_share`, `coverage`,
`tri_polygons`), meshing, and the wait for the copper. The factorisation is
already started ahead on a thread of its own. The imports are a fixed 0.7 – 1 s
(sometimes 2 – 3 s with a cold disk), paid once per process.

## Solved air on the processor: the small grids and the exchanges

Seconds per phase (profiled):

| Design | Total | Board re-solves | Air: pressure | Air: momentum + energy | Air: rest of iteration | Air: grid and set-up | Coarsest level alone |
|---|---|---|---|---|---|---|---|
| qfn_altium | 33.3 | 9.0 | 11.5 | 4.7 | 3.0 | 0.7 | 7.0 (22 %) |
| sandbox | 58.3 | 10.3 | 21.2 | 10.5 | 13.1 | 0.6 | 14.8 (26 %) |
| jedec | 23.5 | 5.6 | 9.3 | 4.2 | 2.2 | 0.2 | 11.3 (50 %) |
| populated15 | 135.7 | 10.7 | 18.9 | 26.7 | 69.2 | 1.5 | 7.2 (5 %) |
| semi | 67.0 | 23.2 | 15.7 | 6.0 | 8.9 | 4.1 | 10.3 (16 %) |
| semi_wind | 59.8 | 26.4 | 9.7 | 5.2 | 9.4 | 4.4 | 4.7 (8 %) |
| vented | 243.0 | 54.6 | 101.3 | 14.2 | 66.9 | 2.0 | 82.9 (34 %) |
| internal_altium | 37.1 | 3.6 | 6.9 | 3.6 | 20.1 | 0.3 | 4.6 (13 %) |
| internal_kicad | 9.8 | 2.7 | 3.2 | 1.6 | 0.5 | 0.2 | 4.2 (47 %) |

"Coarsest level alone" is the sweeps on the coarsest multigrid level, inside
the pressure and the momentum/energy columns; its share is of the run.

The QFN example, the typical case (43k cells):

```
 33.28 s 100.0 %  main
├─ 31.80 s  95.5 %  run_analysis
│  ├─ 30.66 s  92.1 %  solve_coupled — Solved air: board and air coupled
│  │  ├─ 19.88 s  59.7 %  run_air › nest.solve — Air iterations
│  │  │  └─ 19.31 s  58.0 %  fv3d.solve — Air SIMPLEC iterations (processor)
│  │  │     ├─ 11.52 s  34.6 %  solve_sym › pcg — Pressure correction (PCG + multigrid)
│  │  │     │  └─ 11.24 s  33.8 %  vcycle, level 0
│  │  │     │     └─ 10.80 s  32.4 %  vcycle, level 1
│  │  │     │        └─ 10.50 s  31.5 %  vcycle, level 2
│  │  │     │           ├─  5.82 s  17.5 %  vcycle, level 3 (coarsest: 2 x 60 sweeps) › smooth
│  │  │     │           └─  4.62 s  13.9 %  smooth (level 2: the coarse grid's coarsest)
│  │  │     ├─  4.78 s  14.4 %  solve_asym › bicgstab — Momentum / energy
│  │  │     │  └─  3.29 s   9.9 %  vcycle … (coarsest 1.17 s, level 2 1.88 s)
│  │  │     └─  1.23 s   3.7 %  [self] — the assembly kernels
│  │  ├─  8.96 s  26.9 %  fem.solve — Board model re-solves (22 exchanges, 0.41 s each)
│  │  │  ├─  5.36 s  16.1 %  _solve_step › _pcg (PARDISO back-substitution 3.18 s)
│  │  │  ├─  1.29 s   3.9 %  matrix › _find (np.insert 0.42 s)
│  │  │  └─  1.02 s   3.1 %  [self]
│  │  ├─  0.97 s   2.9 %  import scipy.interpolate (first use, in nest.py)
│  │  └─  0.49 s   1.5 %  NodeWeights — board nodes to air cells
│  └─  1.12 s   3.4 %  build_model
└─  imports 3.3 s in all (numba 0.6 s, Numba cache load 0.7 s)
```

The vented module, the slowest run (one grid, 147k cells, 80 exchanges):

```
243.02 s 100.0 %  main
└─ 241.99 s  99.6 %  run_analysis
   └─ 240.40 s  98.9 %  solve_coupled
      ├─ 182.42 s  75.1 %  run_air › fv3d.solve — Air iterations
      │  ├─ 101.33 s  41.7 %  solve_sym › pcg — Pressure (17 PCG iterations a solve, up to 48)
      │  │  ├─  91.62 s  37.7 %  vcycle, level 0
      │  │  │  └─  80.92 s  33.3 %  vcycle, level 1
      │  │  │     └─  77.92 s  32.1 %  vcycle, level 2
      │  │  │        └─  75.92 s  31.2 %  vcycle, level 3 (coarsest: 2 x 60 sweeps)
      │  │  └─   9.35 s   3.8 %  [self]
      │  ├─  36.44 s  15.0 %  [self] — the assembly kernels
      │  ├─  14.20 s   5.8 %  solve_asym › bicgstab (coarsest 6.95 s)
      │  ├─  12.49 s   5.1 %  air_properties
      │  ├─   7.90 s   3.3 %  _permuted › ascontiguousarray
      │  └─   7.65 s   3.1 %  ndarray.astype
      └─  54.57 s  22.5 %  fem.solve — Board model re-solves (80 exchanges, 0.68 s each)
         └─  41.62 s  17.1 %  _pcg (PARDISO back-substitution 33.42 s)
```

The populated board, the biggest grid (443k cells, nested):

```
135.71 s 100.0 %  main
└─ 134.19 s  98.9 %  run_analysis
   ├─ 128.53 s  94.7 %  solve_coupled
   │  ├─ 114.79 s  84.6 %  run_air › nest.solve
   │  │  └─ 112.68 s  83.0 %  fv3d.solve
   │  │     ├─ 33.72 s  24.9 %  [self] — the assembly kernels
   │  │     ├─ 26.75 s  19.7 %  solve_asym › bicgstab
   │  │     │  ├─ 10.76 s   7.9 %  [self] — numpy vector updates
   │  │     │  ├─  5.57 s   4.1 %  vcycle …
   │  │     │  ├─  3.14 s   2.3 %  prec — the Jacobi preconditioner, rebuilt each call
   │  │     │  └─  2.36 s   1.7 %  zeros_like
   │  │     ├─ 18.86 s  13.9 %  solve_sym › pcg (multigrid 14.97 s)
   │  │     ├─ 12.70 s   9.4 %  air_properties
   │  │     ├─ 10.61 s   7.8 %  _permuted › ascontiguousarray
   │  │     ├─  6.24 s   4.6 %  ndarray.astype
   │  │     └─  2.64 s   1.9 %  np.pad (the velocity correction)
   │  └─ 10.67 s   7.9 %  fem.solve (28 exchanges, 0.38 s each)
   └─  5.40 s   4.0 %  build_model
```

What it means:

* **Small and medium grids (7k – 150k cells):** the multigrid's coarse levels
  dominate. That is launch overhead, not arithmetic. The coarsest level of a
  V-cycle is 240 parallel launches over at most 512 cells: 1.8 ms parallel
  against 0.03 – 0.13 ms in one serial call. Levels under about 1,000 cells
  gain 5 – 7 times as well (benchmark in *Work package 1*).
* **Big grids (400k+ cells):** the arithmetic shows. The assembly kernels are
  a quarter of the run. The rest is numpy work around them, each pass making
  a new full-size array: `air_properties`, the axis permutations, the casts
  between single and double precision, `np.pad`, the BiCGStab vector updates.
* **Every grid:** the board model's re-solve. It costs 0.16 s per exchange on
  the small KiCad board and 1.3 s on the SEMI wind tunnel (1.24 million
  unknowns). Most of it is PARDISO back-substitutions inside the PCG.
* **SEMI:** building `NodeWeights` (where each board node sits in the air
  grid) costs 3.7 – 4.0 s, 6 % of the run. It triangulates the board's
  nodes (Delaunay) twice, once for each face, although the board mesh's own
  triangles already exist.

## Solved air on the graphics card: the board model is now the biggest item

| Design | Total | Board re-solves | Air: pressure | Air: momentum + energy | Air: rest | Set-up and exchange |
|---|---|---|---|---|---|---|
| qfn_altium | 20.2 | 8.7 (43 %) | 2.8 | 2.7 | 1.7 | 1.0 |
| sandbox | 24.9 | 9.7 (39 %) | 4.4 | 4.9 | 2.3 | 1.5 |
| jedec | 13.2 | 5.4 (41 %) | 1.9 | 2.5 | 1.3 | 0.5 |
| populated15 | 34.6 | 11.0 (32 %) | 4.9 | 4.8 | 3.1 | 3.3 |
| semi | 49.0 | 31.4 (64 %) | 3.7 | 3.3 | 1.8 | 5.0 |
| semi_wind | 46.4 | 28.6 (62 %) | 3.1 | 3.9 | 2.1 | 5.0 |
| vented | 141.5 | 54.1 (38 %) | 62.9 (44 %) | 12.2 | 5.6 | 4.1 |
| internal_altium | 12.2 | 3.6 (30 %) | 1.9 | 2.7 | 1.5 | 0.3 |
| internal_kicad | 8.3 | 2.6 (31 %) | 0.9 | 1.9 | 1.0 | 0.2 |

The QFN example on the card:

```
 20.19 s 100.0 %  main
├─ 19.16 s  94.9 %  run_analysis
│  ├─ 18.10 s  89.7 %  solve_coupled
│  │  ├─  8.69 s  43.0 %  fem.solve — Board model re-solves (23 exchanges)
│  │  │  ├─  5.17 s  25.6 %  _solve_step › _pcg (PARDISO back-substitution 3.06 s)
│  │  │  └─  1.29 s   6.4 %  matrix › _find
│  │  ├─  7.22 s  35.8 %  run_air › gpu_fv3d.solve — Air iterations (graphics card)
│  │  │  ├─  2.75 s  13.6 %  pcg (waiting in _dot 1.97 s)
│  │  │  └─  2.74 s  13.6 %  bicgstab (waiting in _dot 1.87 s)
│  │  ├─  0.99 s   4.9 %  import cupy (first use)
│  │  ├─  0.52 s   2.6 %  give_back › radiation surroundings
│  │  └─  0.47 s   2.3 %  NodeWeights
│  └─  1.04 s   5.2 %  build_model
└─  imports 0.9 s
```

What it means: the card has already taken the air's cost down to 9 – 20 ms
per air iteration on most boards (40 ms on the vented module). What remains on the card is almost all
waiting at dot products: the fixed cost of a step. The board model's
re-solves, still on the processor, are now 30 – 64 % of every run. The vented
module's pressure solve stays slow on the card (44 %) for the same reason as
on the processor: too many PCG iterations (*Work package 5*).

## Each design in a line

* **qfn_altium / qfn_kicad.** Correlations 2.7 s: board solve 44 %, build 26 %,
  imports 26 %. Solved air on the processor 32 s, three quarters of it in the
  air: pressure multigrid 35 %, the coarsest level alone 22 %. On the card
  19 s, of which 43 % is the board re-solves.
* **sandbox.** 36 exchanges, the most of the flat boards. Processor 57 s with
  the coarsest level 26 %; card 24 s, 39 % of it board re-solves.
* **jedec.** The smallest air grid of the flat boards (37k), so the coarsest
  level is half of the processor run (11 of 22.5 s). The card halves the run.
* **populated15.** The biggest grid (443k). Processor 134 s, where the
  per-iteration array work dominates; the card is 4 times faster (33 s). The
  largest correlations build (5.8 s) and the slowest load (1.2 s).
* **semi / semi_wind.** The largest board model (1.24 million unknowns): the
  re-solve per exchange is 0.86 – 1.3 s, 35 – 44 % on the processor and
  62 – 64 % on the card. `NodeWeights` 4 s. The card saves little here (64 to
  48 s and 59 to 45 s) because the board model doesn't run on it.
* **vented.** The slowest: 80 exchanges and 1,992 air iterations. The pressure
  PCG converges slowly on its thin grid (17 iterations a solve), 42 – 44 % of
  the run on either device. On the processor, add 83 s of coarsest-level
  sweeps.
* **internal_altium.** A large thin board (240 × 130 mm, 0.62 mm), 153k cells.
  Half the processor run is the rest of each iteration (array work, assembly);
  the card is 3 times faster.
* **internal_kicad.** Tiny (7k cells, one grid on both devices). The coarsest
  level is 47 % of the processor run; the card gains little (8.8 to 7.4 s)
  because there is too little work to fill it.

## Work packages for agents

### Rules every package follows

**Where.** On a branch in its own worktree (a sibling folder under
`C:\CTD\Anarthrous`), never on `main`. Packages that touch different files
can run at the same time:

| Package | Owns | Can start |
|---|---|---|
| WP1 | `fyta/cfd/linsolve.py` | now |
| WP2 | `fyta/thermal/fem.py` | now |
| WP3 | `fyta/cfd/fv3d.py` | now |
| WP4 | `fyta/cfd/coupling.py` | now |
| WP6 | `fyta/thermal/build.py`, `fyta/thermal/mesh.py` | now |
| WP7 | `fyta/cfd/gpu.py`, `fyta/cfd/gpu_fv3d.py` | now |
| WP5 | multigrid coarsening in `linsolve.py` and `gpu.py` | after WP1 and WP7 |
| WP8 | imports, many modules lightly | any time; merge last |
| WP9 | `fyta/settings.py`, the Conditions tab, the CLI | after WP2 and WP4 |

**Measuring.** The baseline is in
`C:\CTD\Anarthrous\FYTA-profiles\2026-12-15-baseline` (outside git): each
run's JSON (call tree, stage times, every part's temperatures, each layer's
hottest point), its node temperatures (`.npz`) and pyinstrument's own HTML
tree. The two tools are `tools/profile_solve.py` (one run) and
`tools/profile_report.py` (trees, phase split, comparison).

1. Install pyinstrument into a scratch folder, not the project environment:
   `uv pip install --target <scratch>\pylib pyinstrument --python .venv\Scripts\python.exe`,
   then set `PYTHONPATH` to that folder. Only `profile_solve.py` needs it.
2. Before changing anything, time the designs your package affects without
   the profiler (`--no-profile`) on your branch, into a `before` folder, using
   the baseline's labels (for example `vented_solved_cpu`). The baseline's
   own times are profiled, and the profiler adds 10 – 20 %.
3. After the change, the same runs into an `after` folder. Then run
   `tools/profile_report.py after --compare before` for the speed, and
   `tools/profile_report.py after --compare C:\CTD\Anarthrous\FYTA-profiles\2026-12-15-baseline`
   for the answer. Each line gives the speed-up and the largest change in
   any part's junction, case or board temperature or any layer's hottest
   point, in K and as a share of its rise over ambient.
4. Profile the `after` runs (without `--no-profile`) to show where the time
   went, and say what the next item in your area is.
5. One run at a time, with nothing else running. Graphics-card runs on their
   own.

Example, one design:

```
.venv\Scripts\python.exe tools\profile_solve.py ExampleDesigns\Validation_Vented_Module\Vented_Module.kicad_pro ^
    --air solved --device cpu --out after --label vented_solved_cpu --no-profile
```

The wind tunnel needs `--project ExampleDesigns\Validation_SEMI_PQFP\SEMI_PQFP_wind_tunnel.fyta`.
The internal test designs need their test powers: `--power J1=1` … `--power J6=1`,
and `--power U1=0.5 --power U2=0.5`. `run_matrix.sh` in the baseline folder
has every command.

**Accuracy.** Runs repeat exactly (0.0 K at every node), so any change in an
answer comes from the code.

* **Exact changes** (the default solve stays the same solve): every part
  temperature and every layer's hottest point within **0.01 K** of the
  baseline, on every design the package touches, both air models and both
  devices where they apply. Reordering a floating-point sum or moving between
  single and double precision can move the last digits; above 0.01 K, say
  what moved and why.
* **Within the solver's own tolerance** (a better preconditioner, a
  different but equally converged iterate): within **0.05 K, or 0.1 % of the
  rise, whichever is larger**. Show that the stopping tests are unchanged.
* **Speed modes** (the user trades accuracy for time): never change the
  default. Add the setting with today's value as its default, and put the
  faster value in a speed mode for WP9 (see there). Report the trade on every
  design: time saved against the worst change, in K and as a share of the
  rise.

**Tests.** The worktree's own tests (`tests/test_cfd_*.py`,
`tests/test_fem_*.py`, `tests/test_solver_*.py` and the rest of the suite),
`ruff check`, and the type check
(`env -u VIRTUAL_ENV uv run ty check` in a worktree with its own `.venv`).
New fast paths get a test that pins them to the old path's answer.

**Report.** A short note in the branch: what changed, the speed table (before
→ after per design), the accuracy table (worst change per design), and the
profile of what now leads. One-line commit messages.

### WP1: the processor multigrid's small levels (exact)

**Evidence.** The coarsest level is 5 – 50 % of every processor solved-air run
(table above). `Multigrid.vcycle` smooths the coarsest level with
`smooth(A, b, x, 60, …)` twice, and `smooth` calls `_rbgs_colour` (a
`parallel=True` kernel) once per colour per sweep: 240 launches per V-cycle
on at most 512 cells (`COARSEST`). Measured with
`FYTA-profiles\2026-12-15-baseline\bench_coarse.py`, float32:

| Level | Sweeps | Parallel launches | One serial call | Faster | Same answer |
|---|---|---|---|---|---|
| 8 × 8 × 8 (512) | 120 | 1.785 ms | 0.130 ms | 13.7× | yes, bit for bit |
| 7 × 7 × 5 (245) | 120 | 1.843 ms | 0.067 ms | 27.4× | yes |
| 6 × 6 × 2 (72) | 120 | 1.937 ms | 0.029 ms | 67.2× | yes |
| 12 × 12 × 4 (576) | 4 | 0.052 ms | 0.007 ms | 7.2× | yes |
| 19 × 14 × 4 (1,064) | 4 | 0.059 ms | 0.012 ms | 4.7× | yes |
| 38 × 27 × 7 (7,182) | 4 | 0.074 ms | 0.067 ms | 1.1× | yes |

Red-black Gauss-Seidel gives the same answer in any order within a colour,
so a serial kernel is exact.

**Do:**

1. A serial Numba kernel that does all of a level's sweeps (both colours, both
   directions) in one call. Use it for the coarsest level and for any level
   under a threshold (about 4,000 cells; measure where parallel starts to win
   on this machine).
2. The same for the residual, restriction and prolongation on small levels
   (each is a parallel launch per V-cycle).
3. Allocations per V-cycle: `np.zeros_like`, `np.empty_like` on every level of
   every cycle. Keep work arrays per level in the `Multigrid` object.
4. `bicgstab`: the Jacobi preconditioner's `dinv` is rebuilt with `np.where`
   at every call (2.3 % on the populated board). Build it once per matrix. Fuse
   the vector updates and dot products into a few Numba kernels (BiCGStab's
   `[self]` is 7.9 % there).
5. `Multigrid.build` coarsens the matrices again at every solve. Reuse its
   arrays across solves (the values change; the shapes don't).

**Expected:** most of the coarsest-level column back, 5 – 45 % of each
processor solved-air run (about 75 s of the vented module's 242 s, 10 s of
JEDEC's 22.5 s), plus a few per cent from items 3 – 5.

**Accuracy:** exact (bit for bit, for items 1 – 3).

### WP2: the board model's re-solve after each exchange (exact, then tunable)

**Evidence.** `ThermalModel.solve` runs once per exchange. It costs
0.16 – 1.32 s, 8 – 44 % of a processor run and 30 – 64 % on the card. Inside
it, PARDISO back-substitutions in the PCG take most of the time. Each solve
also redoes work whose answer doesn't change between exchanges:

* `_Merged(k_mat, …)` is built afresh in each `solve`, so `matrix` runs
  `_find` (a bisection search and `np.insert` over the whole pattern) at every
  exchange: 1.3 s of the QFN example's 9 s;
* the heat vector, the face areas, the body and sink nodes, and the edge
  lengths are recomputed;
* `[self]` of `solve` is 1 – 4.5 s per run.

**Do (exact first):**

1. Keep the merged pattern (`_Merged`, its `_find` result) on the model
   between solves when the coupling pattern is unchanged.
2. Cache what each solve recomputes that depends only on the mesh and the
   model (areas, node lists, heat vector without the sun).
3. Profile what is left inside `_pcg`: the back-substitution count per
   exchange, and whether the factorisation kept from the first exchange stays
   a good preconditioner as the coefficients move.

**Then (tunable, for WP9):**

4. A looser inner tolerance on the early exchanges, tightening as the
   exchange change falls (decision 39 in `docs/solved-air-report.md` left
   this to the user). Today each exchange solves to 0.001 K, while the
   coupling itself only settles to 0.05 K.
5. One linearised step per exchange instead of iterating convection and
   radiation to convergence inside each exchange: the outer exchange loop
   iterates anyway.

**Expected:** items 1 – 2 are about 15 – 25 % of the re-solve time. Items 4 – 5
could halve it, worth 5 – 30 % of a processor run and 15 – 30 % on the card,
if the final exchanges still solve tightly.

**Accuracy:** items 1 – 3 exact. Items 4 – 5: the answer at the end must meet
the exact rule if the last exchanges keep today's tolerance. Report it.

### WP3: the processor air iteration's array work (exact)

**Evidence** (populated board, 443k cells, share of the run): `air_properties`
9.4 %, `_permuted` / `ascontiguousarray` 7.8 %, `ndarray.astype` 4.6 %,
`np.pad` 1.9 %, plus `[self]` 24.9 % (the assembly kernels and their array
set-up). Internal Altium board: `air_properties` 9.7 %, `astype` 6.0 %,
`_permuted` 5.2 %.

**Do:**

1. `air_properties`: one fused Numba kernel for the three fields (today it is
   several full-size numpy passes, with `** 1.5`, every iteration). Cache the
   solid-cell masks used with it (`np.where(cs.solid, …)`).
2. The axis permutation: `fv3d.solve` copies u, v, w, p, T and μ into each
   component's axis order every iteration (`_permuted`), then back
   (`_inverse`). Kernels indexed in the field's own order, or permuted copies
   kept and updated in place, remove most of it.
3. Precision casts: the matrices and solves are float32, the fields float64
   (`air_precision` "single", the default), so every solve casts in and out
   (`astype`). Allocate the
   float32 work arrays once and cast in place (`np.copyto`), or keep the
   fields that only feed the matrices in float32.
4. The velocity correction pads p′ twice per axis (`np.pad`): a kernel that
   reads the neighbour with a bounds test.
5. `A`, `b`, `d` arrays are allocated every iteration for each axis: allocate
   once per solve.

**Expected:** 15 – 25 % of processor runs on big grids (populated,
internal_altium, vented), less on small ones.

**Accuracy:** exact. Items 1 and 3 can move the last bits; within 0.01 K.

### WP4: the exchange schedule and the stop test (tunable); node weights (exact)

**Evidence.** Runs take 17 – 80 exchanges of 25 air iterations each. Every
exchange costs a board re-solve (WP2), and the stop rule decides how many
there are: `COUPLE_TOL_K` 0.05 K with the air converged, or "settled" by a
moving mean (`SETTLE_WINDOW`, `SETTLE_SHARE`, `SETTLE_FLOOR_K`,
`SETTLE_ITERS`). `NodeWeights` triangulates the board nodes twice per run:
3.7 – 4.0 s on SEMI.

**Do (exact):**

1. `NodeWeights`: one triangulation for both faces (the nodes are the same),
   or the board mesh's own triangles (`model.mesh.tris`) with a point
   locator, which is also the board model's own interpolation.

**Do (tunable, for WP9; defaults unchanged):**

2. An exchange interval that grows as the exchange change falls (25 air
   iterations early, more later), so fewer board re-solves.
3. Accelerating the exchange (Aitken or Anderson on the exchanged h and air
   temperature), against today's fixed relaxation of 0.7.
4. A stop test on the estimated error left (as Proposal 1 of
   `fyta-solver-settings-plan.md` for the board model): change × r / (1 − r).
5. Measure the time against the error for each setting on every design, with
   the 3000-iteration answer as reference where the run settled early.

**Expected:** item 1 about 4 s on SEMI and 0.5 – 1 s elsewhere. Items 2 – 4: 20 – 40 %
fewer exchanges is plausible; the measurements decide.

**Accuracy:** item 1 exact (or within the solver tolerance if the mesh's own
triangles interpolate differently from the Delaunay ones; report it). Items
2 – 4 are speed modes.

### WP5: multigrid convergence on thin grids (within the solver's tolerance)

**Evidence.** Counted over the first 100 air iterations: the pressure PCG
takes 17.1 iterations per solve on the vented module (up to 48), against 3.2
on the QFN example and 4.0 on the populated board. It is 42 % of the vented
module's processor run and 44 % of its card run. The grid is 89 × 165 × 10:
`_coarsen` halves all three axes, so z runs out after a few levels
while x and y are still large, and the coarse levels misrepresent the thin
direction. Also seen: on the QFN example the momentum BiCGStab hit its
100-iteration limit twice in the first 100 iterations. Find out why (a
near-singular row, a solid cell, the start).

**Do:**

1. Semi-coarsening: stop coarsening an axis once it is small or its cells are
   much smaller than the others', or line smoothing in z.
2. A direct solve on the coarsest level (a small dense factorisation, kept for
   the solve) instead of 120 sweeps.
3. Check the same on the card (`gpu.py`, `GpuMultigrid`).

**Expected:** the vented module's pressure solve from 17 towards 4
iterations, which is 25 – 35 % of its run on either device; small gains
elsewhere.

**Accuracy:** within the solver's tolerance (0.05 K or 0.1 % of the rise).
The PCG stops at the same relative residual, but at a different iterate.

### WP6: building the board model (exact)

**Evidence.** 9 – 64 % of a correlations run (populated board: 5.8 of 9.0 s;
SEMI 2.4 of 7.4 s).
The parts: `build_mesh` (triangle, `contains_xy`), `area_weights` and
`_part_body` through `tri_share` / `coverage` (shapely intersections per
triangle), `disc_weights` through `tri_polygons`, and waits for the copper
per layer and the mesh's worker threads.

**Do:**

1. `tri_share` / `coverage`: vectorise. Clip only triangles that cross the
   region's boundary (those wholly inside or outside need no shapely
   intersection), with an STRtree or a bounding-box prefilter.
2. `tri_polygons`: shapely polygon creation for every triangle in
   `disc_weights`; the discs need only nearby triangles.
3. See what the worker threads are doing during the waits (`layer_copper`,
   mesh `finish`): profile them, or time them, since the sampler sees the
   main thread only.
4. Check how much the GUI already reuses between runs (`_reused_mesh` in
   `build.py`), and whether a rerun after a power or ambient change rebuilds
   anything it need not (item 4 of `fyta-solver-settings-plan.md`'s "other
   ideas").

**Expected:** a third to a half of the build on boards with many parts
(populated, SEMI).

**Accuracy:** exact.

### WP7: the graphics card's sync points (exact)

**Evidence.** On the card, the air is 18 – 57 % of a run, and most of that is
the processor waiting in `_dot`: each dot product reads one number back,
which flushes the queue. On the QFN example, `_dot` is 3.8 of the air's
7.2 s.

**Do:**

1. Fuse BiCGStab's and PCG's vector updates and reductions into fewer
   kernels, and keep the scalars (α, β, ω) on the card. Only the stopping
   test needs a value on the processor; check it every few iterations.
2. Decision 39's unfinished items: fused vector updates and fewer read-backs
   (estimated there at 1.5 – 3 s on the QFN example).
3. With WP5, the vented module's pressure iteration count.

**Expected:** 2 – 4 s on the typical boards (10 – 20 % of a card run); more on
the vented module with WP5.

**Accuracy:** exact, or within 0.01 K where a reduction's order changes.

### WP8: start-up imports (exact; low priority)

**Evidence.** 0.7 – 1.0 s per process, up to 3 s with a cold disk: `altium_monkey`
(0.4 s; `_mark_declared_public_surfaces` imports every module),
`scipy.sparse` (0.2 s), `scipy.spatial` (0.15 – 2 s), `scipy.interpolate`
from `fyta/cfd/nest.py` (1 – 2.7 s), `numba` (0.6 s) and the Numba cache load
(0.7 s), `cupy` (0.9 s).

**Do:** import lazily where the module isn't needed for every run (the Altium
importer for a KiCad design, `scipy.interpolate` in `nest.py`), and warm the
solver modules on a background thread when the GUI opens a design.

**Expected:** 0.5 – 2 s off the first run in each session; nothing on later
runs.

### WP9: speed modes for solved air (the user's choice)

**Goal.** Let the user pick a faster, less exact solve, without moving
today's answers. Extend the existing `mesh_quality` (Draft / Standard / Fine,
today the board mesh only) to solved air, as `fyta-solver-settings-plan.md`
proposes for the board model.

**Do:**

1. Collect the tunable settings from WP2 and WP4 (inner tolerance per
   exchange, exchange schedule, acceleration, stop test) and the existing
   ones (`air_fine_mm`, `air_max_mm`, `air_max_iterations`, `air_nest`,
   `air_precision`).
2. Measure, for each setting alone and then in combination, the time saved and
   the worst change on all ten designs (both devices). Plot time against
   error.
3. Propose the levels as a table for the user:
   * **Standard:** today's settings. Its answers don't move, except by exact
     changes.
   * **Draft:** at least twice as fast, every part temperature within a stated
     share of its rise (suggested starting point: 3 %), the share shown with
     the result.
   * **Fine:** finer grid and tighter tolerances, for checking.
4. Implement them once the user has chosen. The level is stored in the project
   settings, the run's summary and the report say which level ran, and a
   Draft result is marked as such (the plan's "Rules that keep it
   trustworthy").

**Accuracy:** that is the deliverable: the measured error of each level, per
design.

## Appendix A: the tools

* `tools/profile_solve.py DESIGN --air correlations|solved --device cpu|gpu|auto
  --out FOLDER --label LABEL [--project F.fyta] [--power DES=W] [--set KEY=VALUE]
  [--no-profile] [--clean]` profiles one run in a fresh process and writes
  `LABEL.json`, `LABEL.html` (pyinstrument's tree), `LABEL.pyisession` and
  `LABEL.npz` (node temperatures). `--set` overrides any thermal setting
  (for example `--set air_fine_mm=3`). Needs pyinstrument on `PYTHONPATH`.
* `tools/profile_report.py FOLDER` prints every run's phase split.
  `--text [LABEL …] [--depth N] [--min-pct P]` prints the readable trees.
  `--compare BASE` compares the answers and times with BASE, label by label.
  `--json OUT` writes everything for the interactive page.
* `C:\CTD\Anarthrous\FYTA-profiles\2026-12-15-baseline\` holds the 30 runs,
  the two runs without the profiler (`noprof_*`), `run_matrix.sh` (every
  command), `matrix.log` and `bench_coarse.py`.

## Appendix B: every run's tree

Generated by `tools/profile_report.py <baseline> --text --depth 8 --min-pct 2.5`:
nodes under 2.5 % of the process are left out. The full trees are in each
run's HTML file in the baseline folder.

```
### internal_altium_correlations_cpu  (2.5 s in the run, 3.6 s sampled in all)
  3.59 s 100.0 %  main  (profile_solve.py:41)
├─   2.55 s  70.9 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─   1.32 s  36.8 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │  ├─   0.76 s  21.2 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │  │  ├─   0.47 s  13.0 %  take  (fem.py:1706)
│  │  │  │  └─   0.47 s  13.0 %  wait  — Waiting for worker threads (their work is not sampled)
│  │  │  └─   0.19 s   5.2 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │  │     └─   0.12 s   3.4 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
│  │  │        └─   0.12 s   3.2 %  [self]
│  │  ├─   0.24 s   6.5 %  conduction_matrix  — Conduction matrix assembly  (fem.py:2007)
│  │  │  └─   0.10 s   2.8 %  [self]
│  │  ├─   0.10 s   2.7 %  [self]
│  │  └─   0.09 s   2.6 %  edge_lengths_mm  (fem.py:1855)
│  └─   1.12 s  31.1 %  build_model › _build_model  — Build the board model  (build.py:1072)
│     ├─   0.58 s  16.3 %  build_mesh  — Mesh the board (triangles)  (mesh.py:281)
│     │  └─   0.43 s  12.1 %  _triangulate  — Triangulate  (mesh.py:643)
│     │     └─   0.16 s   4.4 %  import scipy/spatial  — First-use import
│     ├─   0.30 s   8.5 %  disc_weights › _disc_weights  — Barrel / via disc weights  (build.py:609)
│     │  └─   0.24 s   6.7 %  tri_polygons › wrapper › wrapped  (decorators.py:73)
│     │     └─   0.19 s   5.3 %  polygons  (creation.py:332)
│     │        └─   0.11 s   3.1 %  [self]
│     └─   0.13 s   3.6 %  area_weights  — Area weights (heat regions on the mesh)  (build.py:546)
├─   0.79 s  22.1 %  imports  — First-use imports
│  └─   0.70 s  19.5 %  import fyta/analysis  — First-use import
├─   0.13 s   3.6 %  load_or_build_copper  — Copper shapes (cache or build)  (copper.py:234)
│  └─   0.11 s   3.2 %  build_copper  (copper.py:130)
└─   0.11 s   3.1 %  load_board  — Read the design  (board.py:306)
   └─   0.11 s   2.9 %  extract_project › _extract_project  (extract.py:2368)

### internal_altium_solved_cpu  (36.1 s in the run, 37.1 s sampled in all)
 37.15 s 100.0 %  main  (profile_solve.py:41)
└─  36.10 s  97.2 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
   ├─  34.94 s  94.1 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
   │  ├─  30.84 s  83.0 %  run_air › solve  — Air iterations (one exchange's worth)  (nest.py:205)
   │  │  └─  29.99 s  80.7 %  solve  — Air SIMPLEC iterations (processor)  (fv3d.py:699)
   │  │     ├─  10.56 s  28.4 %  [self]
   │  │     ├─   6.88 s  18.5 %  solve_sym  — Pressure correction (PCG + multigrid)  (fv3d.py:746)
   │  │     │  └─   6.78 s  18.3 %  pcg  — PCG  (linsolve.py:275)
   │  │     │     └─   6.41 s  17.3 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
   │  │     │        └─   5.86 s  15.8 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
   │  │     ├─   3.60 s   9.7 %  air_properties  (fv3d.py:680)
   │  │     ├─   3.59 s   9.7 %  solve_asym › bicgstab  — Momentum / energy (BiCGStab)  (linsolve.py:312)
   │  │     │  └─   2.72 s   7.3 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
   │  │     │     └─   2.40 s   6.5 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
   │  │     │        └─   2.28 s   6.1 %  vcycle  — Multigrid V-cycle, level 2  (linsolve.py:248)
   │  │     ├─   2.24 s   6.0 %  ndarray.astype
   │  │     └─   1.93 s   5.2 %  _permuted  (fv3d.py:538)
   │  │        └─   1.85 s   5.0 %  ascontiguousarray
   │  └─   3.59 s   9.7 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
   │     └─   1.48 s   4.0 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
   └─   1.04 s   2.8 %  build_model › _build_model  — Build the board model  (build.py:1072)

### internal_altium_solved_gpu  (11.3 s in the run, 12.2 s sampled in all)
 12.22 s 100.0 %  main  (profile_solve.py:41)
├─  11.25 s  92.0 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─  10.09 s  82.5 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
│  │  ├─   6.04 s  49.4 %  run_air › solve › solve  — Air iterations (one exchange's worth)  (gpu_fv3d.py:306)
│  │  │  ├─   2.69 s  22.0 %  bicgstab  (gpu.py:309)
│  │  │  │  ├─   1.74 s  14.2 %  _dot  (gpu.py:211)
│  │  │  │  │  ├─   1.31 s  10.7 %  [self]
│  │  │  │  │  └─   0.41 s   3.4 %  sum  (sumprod.py:13)
│  │  │  │  │     └─   0.36 s   3.0 %  ndarray.sum
│  │  │  │  ├─   0.35 s   2.9 %  [self]
│  │  │  │  └─   0.31 s   2.5 %  vcycle  — Multigrid V-cycle, level 0  (gpu.py:246)
│  │  │  ├─   1.87 s  15.3 %  pcg  (gpu.py:275)
│  │  │  │  ├─   1.26 s  10.3 %  _dot  (gpu.py:211)
│  │  │  │  │  └─   1.15 s   9.4 %  [self]
│  │  │  │  └─   0.49 s   4.0 %  vcycle  — Multigrid V-cycle, level 0  (gpu.py:246)
│  │  │  │     └─   0.37 s   3.1 %  vcycle  — Multigrid V-cycle, level 1  (gpu.py:246)
│  │  │  └─   0.33 s   2.7 %  [self]
│  │  └─   3.60 s  29.5 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │     ├─   1.53 s  12.5 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │     │  ├─   0.54 s   4.4 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │     │  └─   0.44 s   3.6 %  take  (fem.py:1706)
│  │     │     └─   0.44 s   3.6 %  wait  — Waiting for worker threads (their work is not sampled)
│  │     ├─   0.69 s   5.7 %  [self]
│  │     └─   0.38 s   3.1 %  matrix  (fem.py:1518)
│  └─   1.05 s   8.6 %  build_model › _build_model  — Build the board model  (build.py:1072)
│     └─   0.58 s   4.7 %  build_mesh  — Mesh the board (triangles)  (mesh.py:281)
│        └─   0.44 s   3.6 %  _triangulate  — Triangulate  (mesh.py:643)
└─   0.92 s   7.5 %  imports  — First-use imports
   └─   0.64 s   5.2 %  import fyta/analysis  — First-use import

### internal_kicad_correlations_cpu  (0.9 s in the run, 1.7 s sampled in all)
  1.74 s 100.0 %  main  (profile_solve.py:41)
├─   0.92 s  52.8 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─   0.56 s  32.4 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │  ├─   0.41 s  23.5 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │  │  ├─   0.25 s  14.5 %  take  (fem.py:1706)
│  │  │  │  └─   0.25 s  14.5 %  wait  — Waiting for worker threads (their work is not sampled)
│  │  │  ├─   0.09 s   5.0 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │  │  │  └─   0.06 s   3.3 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
│  │  │  │     └─   0.05 s   3.1 %  [self]
│  │  │  └─   0.06 s   3.3 %  _solver › factorize  — PARDISO factorisation  (fem.py:989)
│  │  │     └─   0.05 s   3.1 %  _call  (fem.py:933)
│  │  └─   0.09 s   5.0 %  conduction_matrix  — Conduction matrix assembly  (fem.py:2007)
│  └─   0.34 s  19.8 %  build_model › _build_model  — Build the board model  (build.py:1072)
│     ├─   0.22 s  12.5 %  build_mesh  — Mesh the board (triangles)  (mesh.py:281)
│     │  └─   0.20 s  11.5 %  _triangulate  — Triangulate  (mesh.py:643)
│     │     └─   0.15 s   8.9 %  import scipy/spatial  — First-use import
│     └─   0.08 s   4.3 %  disc_weights › _disc_weights  — Barrel / via disc weights  (build.py:609)
│        └─   0.06 s   3.3 %  tri_polygons  (mesh.py:176)
│           └─   0.06 s   3.2 %  wrapper › wrapped  (decorators.py:73)
│              └─   0.05 s   2.7 %  polygons  (creation.py:332)
└─   0.77 s  44.4 %  imports  — First-use imports
   ├─   0.68 s  39.1 %  import fyta/analysis  — First-use import
   └─   0.08 s   4.7 %  import numpy  — First-use import

### internal_kicad_solved_cpu  (8.8 s in the run, 9.8 s sampled in all)
  9.77 s 100.0 %  main  (profile_solve.py:41)
├─   8.81 s  90.2 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─   8.45 s  86.5 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
│  │  ├─   5.57 s  57.1 %  run_air › solve  — Air iterations (one exchange's worth)  (fv3d.py:699)
│  │  │  ├─   3.18 s  32.6 %  solve_sym › pcg  — Pressure correction (PCG + multigrid)  (linsolve.py:275)
│  │  │  │  └─   3.14 s  32.2 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
│  │  │  │     └─   3.08 s  31.5 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
│  │  │  │        └─   2.98 s  30.5 %  vcycle  — Multigrid V-cycle, level 2 (coarsest: 2 x 60 sweeps)  (linsolve.py:248)
│  │  │  │           └─   2.97 s  30.4 %  smooth  — Red-black Gauss-Seidel sweeps  (linsolve.py:135)
│  │  │  └─   1.68 s  17.2 %  solve_asym › bicgstab  — Momentum / energy (BiCGStab)  (linsolve.py:312)
│  │  │     ├─   1.33 s  13.6 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
│  │  │     │  └─   1.22 s  12.5 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
│  │  │     │     └─   1.20 s  12.2 %  vcycle  — Multigrid V-cycle, level 2 (coarsest: 2 x 60 sweeps)  (linsolve.py:248)
│  │  │     │        └─   1.19 s  12.2 %  smooth  — Red-black Gauss-Seidel sweeps  (linsolve.py:135)
│  │  │     └─   0.28 s   2.9 %  [self]
│  │  └─   2.66 s  27.2 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │     ├─   1.95 s  20.0 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │     │  └─   1.49 s  15.3 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │     │     ├─   0.96 s   9.8 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
│  │     │     │  └─   0.92 s   9.5 %  [self]
│  │     │     └─   0.37 s   3.8 %  <lambda> › __matmul__ › _matmul_dispatch › _matmul_vector › csr_matvec
│  │     └─   0.24 s   2.5 %  [self]
│  └─   0.34 s   3.5 %  build_model › _build_model  — Build the board model  (build.py:1072)
└─   0.91 s   9.3 %  imports  — First-use imports
   └─   0.63 s   6.4 %  import fyta/analysis  — First-use import

### internal_kicad_solved_gpu  (7.4 s in the run, 8.3 s sampled in all)
  8.35 s 100.0 %  main  (profile_solve.py:41)
├─   7.44 s  89.1 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─   7.09 s  84.9 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
│  │  ├─   3.84 s  46.0 %  run_air › solve › solve  — Air iterations (one exchange's worth)  (gpu_fv3d.py:306)
│  │  │  ├─   1.88 s  22.5 %  bicgstab  (gpu.py:309)
│  │  │  │  ├─   1.21 s  14.4 %  _dot  (gpu.py:211)
│  │  │  │  │  ├─   0.85 s  10.1 %  [self]
│  │  │  │  │  └─   0.34 s   4.1 %  sum  (sumprod.py:13)
│  │  │  │  │     └─   0.29 s   3.5 %  ndarray.sum
│  │  │  │  └─   0.32 s   3.9 %  [self]
│  │  │  ├─   0.94 s  11.2 %  pcg  (gpu.py:275)
│  │  │  │  ├─   0.56 s   6.7 %  _dot  (gpu.py:211)
│  │  │  │  │  └─   0.45 s   5.4 %  [self]
│  │  │  │  └─   0.28 s   3.4 %  vcycle  — Multigrid V-cycle, level 0  (gpu.py:246)
│  │  │  └─   0.33 s   4.0 %  [self]
│  │  ├─   2.62 s  31.4 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │  │  ├─   1.93 s  23.1 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │  │  │  ├─   1.50 s  17.9 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │  │  │  │  ├─   0.97 s  11.6 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
│  │  │  │  │  │  └─   0.93 s  11.1 %  [self]
│  │  │  │  │  └─   0.37 s   4.4 %  <lambda> › __matmul__ › _matmul_dispatch › _matmul_vector › csr_matvec
│  │  │  │  └─   0.24 s   2.9 %  take  (fem.py:1706)
│  │  │  │     └─   0.24 s   2.9 %  wait  — Waiting for worker threads (their work is not sampled)
│  │  │  └─   0.28 s   3.3 %  [self]
│  │  └─   0.26 s   3.1 %  give_back  — Air to board: h, air temperature, radiation  (coupling.py:717)
│  │     └─   0.23 s   2.7 %  surroundings  — Radiation: rays to the surroundings  (radiation.py:141)
│  │        └─   0.22 s   2.6 %  _compile_for_args  — Numba: load compiled kernels from cache  (dispatcher.py:342)
│  │           └─   0.21 s   2.5 %  compile › load_overload  (caching.py:743)
│  └─   0.34 s   4.1 %  build_model › _build_model  — Build the board model  (build.py:1072)
│     └─   0.24 s   2.8 %  build_mesh  — Mesh the board (triangles)  (mesh.py:281)
│        └─   0.21 s   2.6 %  _triangulate  — Triangulate  (mesh.py:643)
└─   0.88 s  10.6 %  imports  — First-use imports
   └─   0.62 s   7.4 %  import fyta/analysis  — First-use import

### jedec_correlations_cpu  (1.4 s in the run, 2.3 s sampled in all)
  2.29 s 100.0 %  main  (profile_solve.py:41)
├─   1.45 s  63.1 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─   1.06 s  46.1 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │  ├─   0.73 s  31.8 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │  │  ├─   0.40 s  17.6 %  take  (fem.py:1706)
│  │  │  │  └─   0.40 s  17.6 %  wait  — Waiting for worker threads (their work is not sampled)
│  │  │  ├─   0.18 s   7.9 %  _solver › factorize  — PARDISO factorisation  (fem.py:989)
│  │  │  │  └─   0.18 s   7.6 %  _call  (fem.py:933)
│  │  │  └─   0.11 s   5.0 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │  │     └─   0.09 s   3.8 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
│  │  └─   0.22 s   9.8 %  conduction_matrix  — Conduction matrix assembly  (fem.py:2007)
│  │     └─   0.11 s   4.8 %  _structure  (fem.py:2134)
│  │        └─   0.07 s   3.1 %  [self]
│  └─   0.38 s  16.5 %  build_model › _build_model  — Build the board model  (build.py:1072)
│     ├─   0.23 s  10.2 %  build_mesh  — Mesh the board (triangles)  (mesh.py:281)
│     │  └─   0.21 s   9.1 %  _triangulate  — Triangulate  (mesh.py:643)
│     │     └─   0.15 s   6.7 %  import scipy/spatial  — First-use import
│     └─   0.09 s   3.8 %  disc_weights › _disc_weights  — Barrel / via disc weights  (build.py:609)
│        └─   0.07 s   2.9 %  tri_polygons  (mesh.py:176)
│           └─   0.06 s   2.8 %  wrapper › wrapped  (decorators.py:73)
└─   0.79 s  34.6 %  imports  — First-use imports
   ├─   0.69 s  30.2 %  import fyta/analysis  — First-use import
   └─   0.09 s   4.0 %  import numpy  — First-use import

### jedec_solved_cpu  (22.5 s in the run, 23.5 s sampled in all)
 23.53 s 100.0 %  main  (profile_solve.py:41)
├─  22.49 s  95.6 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  └─  22.05 s  93.7 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
│     ├─  15.97 s  67.9 %  run_air › solve  — Air iterations (one exchange's worth)  (nest.py:205)
│     │  └─  15.52 s  66.0 %  solve  — Air SIMPLEC iterations (processor)  (fv3d.py:699)
│     │     ├─   9.28 s  39.5 %  solve_sym  — Pressure correction (PCG + multigrid)  (fv3d.py:746)
│     │     │  └─   9.19 s  39.1 %  pcg  — PCG  (linsolve.py:275)
│     │     │     └─   9.10 s  38.7 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
│     │     │        └─   8.85 s  37.6 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
│     │     ├─   4.17 s  17.7 %  solve_asym  — Momentum / energy (BiCGStab)  (fv3d.py:740)
│     │     │  └─   4.03 s  17.1 %  bicgstab  — BiCGStab  (linsolve.py:312)
│     │     │     ├─   2.94 s  12.5 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
│     │     │     │  └─   2.82 s  12.0 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
│     │     │     └─   0.94 s   4.0 %  [self]
│     │     └─   0.88 s   3.8 %  [self]
│     └─   5.57 s  23.7 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│        └─   4.37 s  18.6 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│           └─   3.60 s  15.3 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│              └─   2.94 s  12.5 %  solve › _call › [self]  — PARDISO back-substitution
└─   0.96 s   4.1 %  imports  — First-use imports
   └─   0.66 s   2.8 %  import fyta/analysis  — First-use import

### jedec_solved_gpu  (12.2 s in the run, 13.2 s sampled in all)
 13.19 s 100.0 %  main  (profile_solve.py:41)
├─  12.22 s  92.6 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─  11.82 s  89.6 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
│  │  ├─   5.62 s  42.6 %  run_air › solve › solve  — Air iterations (one exchange's worth)  (gpu_fv3d.py:306)
│  │  │  ├─   2.48 s  18.8 %  bicgstab  (gpu.py:309)
│  │  │  │  ├─   1.61 s  12.2 %  _dot  (gpu.py:211)
│  │  │  │  │  ├─   1.24 s   9.4 %  [self]
│  │  │  │  │  └─   0.36 s   2.7 %  sum  (sumprod.py:13)
│  │  │  │  └─   0.42 s   3.2 %  [self]
│  │  │  ├─   1.86 s  14.1 %  pcg  (gpu.py:275)
│  │  │  │  ├─   1.30 s   9.9 %  _dot  (gpu.py:211)
│  │  │  │  │  └─   1.22 s   9.3 %  [self]
│  │  │  │  └─   0.47 s   3.5 %  vcycle  — Multigrid V-cycle, level 0  (gpu.py:246)
│  │  │  │     └─   0.33 s   2.5 %  vcycle  — Multigrid V-cycle, level 1  (gpu.py:246)
│  │  │  └─   0.34 s   2.6 %  [self]
│  │  ├─   5.39 s  40.9 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │  │  ├─   4.22 s  32.0 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │  │  │  ├─   3.38 s  25.6 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │  │  │  │  ├─   2.75 s  20.9 %  solve › _call › [self]  — PARDISO back-substitution
│  │  │  │  │  └─   0.35 s   2.7 %  [self]
│  │  │  │  └─   0.36 s   2.7 %  take  (fem.py:1706)
│  │  │  │     └─   0.36 s   2.7 %  wait  — Waiting for worker threads (their work is not sampled)
│  │  │  └─   0.53 s   4.0 %  [self]
│  │  └─   0.40 s   3.0 %  give_back  — Air to board: h, air temperature, radiation  (coupling.py:717)
│  │     └─   0.37 s   2.8 %  surroundings  — Radiation: rays to the surroundings  (radiation.py:141)
│  └─   0.38 s   2.9 %  build_model › _build_model  — Build the board model  (build.py:1072)
└─   0.92 s   7.0 %  imports  — First-use imports
   └─   0.65 s   4.9 %  import fyta/analysis  — First-use import

### populated15_correlations_cpu  (7.0 s in the run, 9.0 s sampled in all)
  9.02 s 100.0 %  main  (profile_solve.py:41)
├─   7.02 s  77.8 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─   5.75 s  63.7 %  build_model › _build_model  — Build the board model  (build.py:1072)
│  │  ├─   1.66 s  18.4 %  build_mesh  — Mesh the board (triangles)  (mesh.py:281)
│  │  │  └─   1.36 s  15.0 %  _triangulate  — Triangulate  (mesh.py:643)
│  │  │     └─   0.91 s  10.1 %  triangulate  (tri.py:30)
│  │  ├─   1.32 s  14.6 %  layer_copper › each_layer  — Copper per layer  (mesh.py:435)
│  │  │  └─   1.31 s  14.5 %  wait  — Waiting for worker threads (their work is not sampled)
│  │  ├─   1.19 s  13.2 %  area_weights  — Area weights (heat regions on the mesh)  (build.py:546)
│  │  │  └─   0.97 s  10.8 %  tri_share  (mesh.py:209)
│  │  │     └─   0.93 s  10.3 %  coverage  (mesh.py:760)
│  │  │        └─   0.66 s   7.3 %  wrapper › wrapped › intersection  (set_operations.py:112)
│  │  ├─   0.77 s   8.6 %  _part_body  — Part bodies on the mesh  (build.py:875)
│  │  │  └─   0.71 s   7.9 %  tri_share  (mesh.py:209)
│  │  │     ├─   0.34 s   3.8 %  coverage  (mesh.py:760)
│  │  │     └─   0.26 s   2.9 %  tri_polygons › wrapper › wrapped  (decorators.py:73)
│  │  └─   0.41 s   4.5 %  finish › finish  (mesh.py:416)
│  │     └─   0.41 s   4.5 %  wait  — Waiting for worker threads (their work is not sampled)
│  └─   1.00 s  11.0 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│     └─   0.57 s   6.3 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│        └─   0.27 s   3.0 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
├─   0.77 s   8.6 %  load_or_build_copper  — Copper shapes (cache or build)  (copper.py:234)
│  └─   0.75 s   8.3 %  build_copper  (copper.py:130)
│     ├─   0.41 s   4.5 %  wait  — Waiting for worker threads (their work is not sampled)
│     └─   0.27 s   3.0 %  build_net_layer_shapes  (altium_geometry.py:2280)
├─   0.74 s   8.2 %  imports  — First-use imports
│  └─   0.66 s   7.3 %  import fyta/analysis  — First-use import
└─   0.46 s   5.1 %  load_board  — Read the design  (board.py:306)
   └─   0.34 s   3.8 %  extract_project › extract_kicad_project  (extract.py:1593)

### populated15_solved_cpu  (134.2 s in the run, 135.7 s sampled in all)
135.71 s 100.0 %  main  (profile_solve.py:41)
└─ 134.19 s  98.9 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
   ├─ 128.53 s  94.7 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
   │  ├─ 114.79 s  84.6 %  run_air › solve  — Air iterations (one exchange's worth)  (nest.py:205)
   │  │  └─ 112.68 s  83.0 %  solve  — Air SIMPLEC iterations (processor)  (fv3d.py:699)
   │  │     ├─  33.72 s  24.9 %  [self]
   │  │     ├─  26.75 s  19.7 %  solve_asym  — Momentum / energy (BiCGStab)  (fv3d.py:740)
   │  │     │  └─  22.89 s  16.9 %  bicgstab  — BiCGStab  (linsolve.py:312)
   │  │     │     ├─  10.76 s   7.9 %  [self]
   │  │     │     └─   5.57 s   4.1 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
   │  │     │        └─   4.05 s   3.0 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
   │  │     ├─  18.86 s  13.9 %  solve_sym  — Pressure correction (PCG + multigrid)  (fv3d.py:746)
   │  │     │  └─  17.38 s  12.8 %  pcg  — PCG  (linsolve.py:275)
   │  │     │     └─  14.97 s  11.0 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
   │  │     │        └─  11.04 s   8.1 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
   │  │     ├─  12.70 s   9.4 %  air_properties  (fv3d.py:680)
   │  │     ├─  10.61 s   7.8 %  _permuted › ascontiguousarray
   │  │     └─   6.24 s   4.6 %  ndarray.astype
   │  └─  10.67 s   7.9 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
   │     └─   7.81 s   5.8 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
   │        └─   7.17 s   5.3 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
   │           └─   5.40 s   4.0 %  solve › _call › [self]  — PARDISO back-substitution
   └─   5.40 s   4.0 %  build_model › _build_model  — Build the board model  (build.py:1072)

### populated15_solved_gpu  (33.1 s in the run, 34.6 s sampled in all)
 34.61 s 100.0 %  main  (profile_solve.py:41)
├─  33.07 s  95.5 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─  27.57 s  79.6 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
│  │  ├─  12.86 s  37.2 %  run_air › solve › solve  — Air iterations (one exchange's worth)  (gpu_fv3d.py:306)
│  │  │  ├─   4.88 s  14.1 %  pcg  (gpu.py:275)
│  │  │  │  └─   4.56 s  13.2 %  _dot › [self]
│  │  │  └─   4.83 s  14.0 %  bicgstab  (gpu.py:309)
│  │  │     └─   4.05 s  11.7 %  _dot  (gpu.py:211)
│  │  │        └─   3.55 s  10.3 %  [self]
│  │  ├─  10.99 s  31.7 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │  │  ├─   8.20 s  23.7 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │  │  │  └─   7.55 s  21.8 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │  │  │     ├─   5.74 s  16.6 %  solve › _call › [self]  — PARDISO back-substitution
│  │  │  │     └─   1.06 s   3.1 %  [self]
│  │  │  └─   1.16 s   3.4 %  [self]
│  │  ├─   2.16 s   6.2 %  give_back  — Air to board: h, air temperature, radiation  (coupling.py:717)
│  │  │  └─   1.95 s   5.6 %  surroundings  — Radiation: rays to the surroundings  (radiation.py:141)
│  │  │     └─   1.76 s   5.1 %  [self]
│  │  └─   1.07 s   3.1 %  __init__  — Node weights (board nodes to air cells)  (coupling.py:330)
│  │     └─   0.92 s   2.6 %  [self]
│  └─   5.25 s  15.2 %  build_model › _build_model  — Build the board model  (build.py:1072)
│     ├─   1.50 s   4.3 %  build_mesh  — Mesh the board (triangles)  (mesh.py:281)
│     │  └─   1.21 s   3.5 %  _triangulate  — Triangulate  (mesh.py:643)
│     ├─   1.23 s   3.5 %  layer_copper › each_layer  — Copper per layer  (mesh.py:435)
│     │  └─   1.22 s   3.5 %  wait  — Waiting for worker threads (their work is not sampled)
│     └─   1.11 s   3.2 %  area_weights  — Area weights (heat regions on the mesh)  (build.py:546)
│        └─   0.95 s   2.8 %  tri_share › coverage  (mesh.py:760)
└─   0.94 s   2.7 %  imports  — First-use imports

### qfn_altium_correlations_cpu  (2.7 s in the run, 3.4 s sampled in all)
  3.42 s 100.0 %  main  (profile_solve.py:41)
├─   2.66 s  77.5 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─   1.54 s  45.0 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │  ├─   0.96 s  27.9 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │  │  ├─   0.52 s  15.2 %  take  (fem.py:1706)
│  │  │  │  └─   0.52 s  15.2 %  wait  — Waiting for worker threads (their work is not sampled)
│  │  │  ├─   0.20 s   6.0 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │  │  │  └─   0.15 s   4.5 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
│  │  │  │     └─   0.15 s   4.3 %  [self]
│  │  │  └─   0.19 s   5.7 %  _solver › factorize  — PARDISO factorisation  (fem.py:989)
│  │  │     └─   0.18 s   5.4 %  _call  (fem.py:933)
│  │  └─   0.29 s   8.4 %  conduction_matrix  — Conduction matrix assembly  (fem.py:2007)
│  └─   1.09 s  31.8 %  build_model › _build_model  — Build the board model  (build.py:1072)
│     ├─   0.46 s  13.5 %  build_mesh  — Mesh the board (triangles)  (mesh.py:281)
│     │  └─   0.32 s   9.4 %  _triangulate  — Triangulate  (mesh.py:643)
│     │     └─   0.15 s   4.5 %  import scipy/spatial  — First-use import
│     ├─   0.22 s   6.4 %  layer_copper › each_layer  — Copper per layer  (mesh.py:435)
│     │  └─   0.22 s   6.3 %  wait  — Waiting for worker threads (their work is not sampled)
│     ├─   0.22 s   6.4 %  disc_weights › _disc_weights  — Barrel / via disc weights  (build.py:609)
│     │  └─   0.14 s   4.1 %  tri_polygons › wrapper › wrapped  (decorators.py:73)
│     │     └─   0.11 s   3.3 %  polygons  (creation.py:332)
│     └─   0.11 s   3.2 %  _part_body  — Part bodies on the mesh  (build.py:875)
└─   0.74 s  21.5 %  imports  — First-use imports
   └─   0.65 s  18.9 %  import fyta/analysis  — First-use import

### qfn_altium_solved_cpu  (31.8 s in the run, 33.3 s sampled in all)
 33.28 s 100.0 %  main  (profile_solve.py:41)
├─  31.80 s  95.5 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─  30.66 s  92.1 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
│  │  ├─  19.88 s  59.7 %  run_air › solve  — Air iterations (one exchange's worth)  (nest.py:205)
│  │  │  └─  19.31 s  58.0 %  solve  — Air SIMPLEC iterations (processor)  (fv3d.py:699)
│  │  │     ├─  11.52 s  34.6 %  solve_sym  — Pressure correction (PCG + multigrid)  (fv3d.py:746)
│  │  │     │  └─  11.36 s  34.1 %  pcg  — PCG  (linsolve.py:275)
│  │  │     │     └─  11.24 s  33.8 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
│  │  │     │        └─  10.80 s  32.4 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
│  │  │     ├─   4.78 s  14.4 %  solve_asym  — Momentum / energy (BiCGStab)  (fv3d.py:740)
│  │  │     │  └─   4.64 s  13.9 %  bicgstab  — BiCGStab  (linsolve.py:312)
│  │  │     │     ├─   3.29 s   9.9 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
│  │  │     │     │  └─   3.15 s   9.5 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
│  │  │     │     └─   1.09 s   3.3 %  [self]
│  │  │     └─   1.23 s   3.7 %  [self]
│  │  ├─   8.96 s  26.9 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │  │  ├─   5.36 s  16.1 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │  │  │  └─   4.22 s  12.7 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │  │  │     └─   3.18 s   9.6 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
│  │  │  │        └─   3.04 s   9.1 %  [self]
│  │  │  ├─   1.29 s   3.9 %  matrix  (fem.py:1518)
│  │  │  └─   1.02 s   3.1 %  [self]
│  │  └─   0.97 s   2.9 %  import fyta/cfd/nest  — First-use import
│  └─   1.12 s   3.4 %  build_model › _build_model  — Build the board model  (build.py:1072)
└─   1.40 s   4.2 %  imports  — First-use imports

### qfn_altium_solved_gpu  (19.2 s in the run, 20.2 s sampled in all)
 20.19 s 100.0 %  main  (profile_solve.py:41)
├─  19.16 s  94.9 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─  18.10 s  89.7 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
│  │  ├─   8.69 s  43.0 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │  │  ├─   5.17 s  25.6 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │  │  │  └─   4.07 s  20.1 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │  │  │     ├─   3.06 s  15.2 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
│  │  │  │     │  └─   2.99 s  14.8 %  [self]
│  │  │  │     └─   0.56 s   2.8 %  [self]
│  │  │  ├─   1.29 s   6.4 %  matrix  (fem.py:1518)
│  │  │  │  └─   0.78 s   3.8 %  _find  (fem.py:1469)
│  │  │  └─   1.03 s   5.1 %  [self]
│  │  ├─   7.22 s  35.8 %  run_air › solve › solve  — Air iterations (one exchange's worth)  (gpu_fv3d.py:306)
│  │  │  ├─   2.75 s  13.6 %  pcg  (gpu.py:275)
│  │  │  │  ├─   1.97 s   9.8 %  _dot  (gpu.py:211)
│  │  │  │  │  └─   1.85 s   9.2 %  [self]
│  │  │  │  └─   0.60 s   3.0 %  vcycle  — Multigrid V-cycle, level 0  (gpu.py:246)
│  │  │  └─   2.74 s  13.6 %  bicgstab  (gpu.py:309)
│  │  │     └─   1.87 s   9.3 %  _dot  (gpu.py:211)
│  │  │        └─   1.44 s   7.1 %  [self]
│  │  ├─   0.99 s   4.9 %  air_device › available  (gpu.py:35)
│  │  │  └─   0.93 s   4.6 %  import cupy  — First-use import
│  │  └─   0.52 s   2.6 %  give_back  — Air to board: h, air temperature, radiation  (coupling.py:717)
│  └─   1.04 s   5.2 %  build_model › _build_model  — Build the board model  (build.py:1072)
└─   0.94 s   4.7 %  imports  — First-use imports
   └─   0.66 s   3.3 %  import fyta/analysis  — First-use import

### qfn_kicad_correlations_cpu  (2.6 s in the run, 3.9 s sampled in all)
  3.90 s 100.0 %  main  (profile_solve.py:41)
├─   2.65 s  67.9 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─   1.50 s  38.6 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │  ├─   0.93 s  23.8 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │  │  ├─   0.51 s  13.0 %  take  (fem.py:1706)
│  │  │  │  └─   0.51 s  13.0 %  wait  — Waiting for worker threads (their work is not sampled)
│  │  │  ├─   0.20 s   5.1 %  _solver › factorize  — PARDISO factorisation  (fem.py:989)
│  │  │  │  └─   0.19 s   4.9 %  _call  (fem.py:933)
│  │  │  └─   0.19 s   4.7 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │  │     └─   0.14 s   3.5 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
│  │  │        └─   0.13 s   3.4 %  [self]
│  │  └─   0.28 s   7.3 %  conduction_matrix  — Conduction matrix assembly  (fem.py:2007)
│  └─   1.07 s  27.6 %  build_model › _build_model  — Build the board model  (build.py:1072)
│     ├─   0.47 s  12.1 %  build_mesh  — Mesh the board (triangles)  (mesh.py:281)
│     │  └─   0.33 s   8.5 %  _triangulate  — Triangulate  (mesh.py:643)
│     │     └─   0.17 s   4.5 %  import scipy/spatial  — First-use import
│     ├─   0.21 s   5.4 %  disc_weights › _disc_weights  — Barrel / via disc weights  (build.py:609)
│     │  └─   0.14 s   3.5 %  tri_polygons › wrapper › wrapped  (decorators.py:73)
│     │     └─   0.11 s   2.8 %  polygons  (creation.py:332)
│     ├─   0.21 s   5.4 %  layer_copper › each_layer  — Copper per layer  (mesh.py:435)
│     │  └─   0.21 s   5.4 %  wait  — Waiting for worker threads (their work is not sampled)
│     └─   0.11 s   2.7 %  _part_body  — Part bodies on the mesh  (build.py:875)
├─   0.80 s  20.5 %  imports  — First-use imports
│  └─   0.71 s  18.1 %  import fyta/analysis  — First-use import
├─   0.23 s   5.9 %  load_or_build_copper › build_copper  — Copper shapes (cache or build)  (copper.py:130)
│  └─   0.18 s   4.6 %  wait  — Waiting for worker threads (their work is not sampled)
└─   0.21 s   5.3 %  load_board  — Read the design  (board.py:306)
   └─   0.17 s   4.3 %  extract_project  (extract.py:2299)
      └─   0.16 s   4.1 %  extract_kicad_project  (extract.py:1593)

### qfn_kicad_solved_cpu  (31.4 s in the run, 32.7 s sampled in all)
 32.67 s 100.0 %  main  (profile_solve.py:41)
├─  31.43 s  96.2 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─  30.26 s  92.6 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
│  │  ├─  19.82 s  60.7 %  run_air › solve  — Air iterations (one exchange's worth)  (nest.py:205)
│  │  │  └─  19.21 s  58.8 %  solve  — Air SIMPLEC iterations (processor)  (fv3d.py:699)
│  │  │     ├─  11.08 s  33.9 %  solve_sym  — Pressure correction (PCG + multigrid)  (fv3d.py:746)
│  │  │     │  └─  10.94 s  33.5 %  pcg  — PCG  (linsolve.py:275)
│  │  │     │     └─  10.78 s  33.0 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
│  │  │     │        └─  10.31 s  31.6 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
│  │  │     ├─   5.35 s  16.4 %  solve_asym  — Momentum / energy (BiCGStab)  (fv3d.py:740)
│  │  │     │  └─   5.17 s  15.8 %  bicgstab  — BiCGStab  (linsolve.py:312)
│  │  │     │     ├─   3.90 s  11.9 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
│  │  │     │     │  └─   3.75 s  11.5 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
│  │  │     │     └─   1.10 s   3.4 %  [self]
│  │  │     └─   1.29 s   3.9 %  [self]
│  │  └─   9.46 s  28.9 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │     ├─   5.72 s  17.5 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │     │  └─   4.57 s  14.0 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │     │     └─   3.51 s  10.7 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
│  │     │        └─   3.37 s  10.3 %  [self]
│  │     ├─   1.32 s   4.0 %  matrix  (fem.py:1518)
│  │     └─   1.05 s   3.2 %  [self]
│  └─   1.08 s   3.3 %  build_model › _build_model  — Build the board model  (build.py:1072)
└─   0.88 s   2.7 %  imports  — First-use imports

### qfn_kicad_solved_gpu  (18.2 s in the run, 19.4 s sampled in all)
 19.43 s 100.0 %  main  (profile_solve.py:41)
├─  18.21 s  93.7 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─  17.12 s  88.1 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
│  │  ├─   9.07 s  46.7 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │  │  ├─   5.55 s  28.6 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │  │  │  └─   4.41 s  22.7 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │  │  │     ├─   3.39 s  17.4 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
│  │  │  │     │  └─   3.29 s  16.9 %  [self]
│  │  │  │     └─   0.56 s   2.9 %  [self]
│  │  │  ├─   1.29 s   6.6 %  matrix  (fem.py:1518)
│  │  │  │  └─   0.78 s   4.0 %  _find  (fem.py:1469)
│  │  │  └─   1.01 s   5.2 %  [self]
│  │  ├─   6.73 s  34.7 %  run_air › solve › solve  — Air iterations (one exchange's worth)  (gpu_fv3d.py:306)
│  │  │  ├─   2.71 s  13.9 %  pcg  (gpu.py:275)
│  │  │  │  └─   2.11 s  10.9 %  _dot  (gpu.py:211)
│  │  │  │     └─   2.02 s  10.4 %  [self]
│  │  │  └─   2.70 s  13.9 %  bicgstab  (gpu.py:309)
│  │  │     └─   1.91 s   9.8 %  _dot  (gpu.py:211)
│  │  │        └─   1.45 s   7.4 %  [self]
│  │  └─   0.52 s   2.7 %  give_back  — Air to board: h, air temperature, radiation  (coupling.py:717)
│  └─   0.99 s   5.1 %  build_model › _build_model  — Build the board model  (build.py:1072)
└─   0.93 s   4.8 %  imports  — First-use imports
   └─   0.65 s   3.4 %  import fyta/analysis  — First-use import

### sandbox_correlations_cpu  (1.9 s in the run, 2.9 s sampled in all)
  2.85 s 100.0 %  main  (profile_solve.py:41)
├─   1.92 s  67.3 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─   1.37 s  48.1 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │  ├─   0.89 s  31.3 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │  │  ├─   0.41 s  14.2 %  take  (fem.py:1706)
│  │  │  │  └─   0.41 s  14.2 %  wait  — Waiting for worker threads (their work is not sampled)
│  │  │  ├─   0.27 s   9.6 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │  │  │  └─   0.21 s   7.4 %  solve › _call › [self]  — PARDISO back-substitution
│  │  │  └─   0.18 s   6.3 %  _solver › factorize  — PARDISO factorisation  (fem.py:989)
│  │  │     └─   0.17 s   6.1 %  _call  (fem.py:933)
│  │  ├─   0.24 s   8.4 %  conduction_matrix  — Conduction matrix assembly  (fem.py:2007)
│  │  └─   0.07 s   2.6 %  [self]
│  └─   0.51 s  17.8 %  build_model › _build_model  — Build the board model  (build.py:1072)
│     ├─   0.21 s   7.2 %  _part_body › tri_share  — Part bodies on the mesh  (mesh.py:209)
│     │  └─   0.13 s   4.5 %  tri_polygons › wrapper › wrapped  (decorators.py:73)
│     │     └─   0.10 s   3.5 %  polygons  (creation.py:332)
│     └─   0.15 s   5.3 %  build_mesh  — Mesh the board (triangles)  (mesh.py:281)
│        └─   0.10 s   3.5 %  _triangulate  — Triangulate  (mesh.py:643)
└─   0.89 s  31.4 %  imports  — First-use imports
   ├─   0.79 s  27.8 %  import fyta/analysis  — First-use import
   └─   0.09 s   3.1 %  import numpy  — First-use import

### sandbox_solved_cpu  (57.3 s in the run, 58.3 s sampled in all)
 58.26 s 100.0 %  main  (profile_solve.py:41)
└─  57.26 s  98.3 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
   └─  56.72 s  97.3 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
      ├─  45.00 s  77.2 %  run_air › solve  — Air iterations (one exchange's worth)  (nest.py:205)
      │  └─  43.69 s  75.0 %  solve  — Air SIMPLEC iterations (processor)  (fv3d.py:699)
      │     ├─  21.23 s  36.4 %  solve_sym  — Pressure correction (PCG + multigrid)  (fv3d.py:746)
      │     │  └─  20.72 s  35.6 %  pcg  — PCG  (linsolve.py:275)
      │     │     └─  19.93 s  34.2 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
      │     │        └─  18.21 s  31.3 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
      │     ├─  10.48 s  18.0 %  solve_asym  — Momentum / energy (BiCGStab)  (fv3d.py:740)
      │     │  └─  10.05 s  17.2 %  bicgstab  — BiCGStab  (linsolve.py:312)
      │     │     ├─   7.72 s  13.2 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
      │     │     │  └─   7.11 s  12.2 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
      │     │     └─   2.02 s   3.5 %  [self]
      │     ├─   6.99 s  12.0 %  [self]
      │     └─   1.87 s   3.2 %  air_properties  (fv3d.py:680)
      └─  10.26 s  17.6 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
         ├─   5.78 s   9.9 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
         │  └─   4.37 s   7.5 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
         │     └─   3.25 s   5.6 %  solve › _call › [self]  — PARDISO back-substitution
         ├─   1.69 s   2.9 %  matrix  (fem.py:1518)
         └─   1.47 s   2.5 %  [self]

### sandbox_solved_gpu  (23.9 s in the run, 24.9 s sampled in all)
 24.88 s 100.0 %  main  (profile_solve.py:41)
├─  23.88 s  96.0 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  └─  23.36 s  93.9 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
│     ├─  11.60 s  46.6 %  run_air › solve › solve  — Air iterations (one exchange's worth)  (gpu_fv3d.py:306)
│     │  ├─   4.91 s  19.7 %  bicgstab  (gpu.py:309)
│     │  │  └─   3.70 s  14.9 %  _dot  (gpu.py:211)
│     │  │     └─   3.11 s  12.5 %  [self]
│     │  └─   4.41 s  17.7 %  pcg  (gpu.py:275)
│     │     └─   3.81 s  15.3 %  _dot  (gpu.py:211)
│     │        └─   3.69 s  14.8 %  [self]
│     ├─   9.74 s  39.1 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│     │  ├─   5.54 s  22.3 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│     │  │  └─   4.20 s  16.9 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│     │  │     └─   3.14 s  12.6 %  solve › _call › [self]  — PARDISO back-substitution
│     │  ├─   1.58 s   6.3 %  matrix  (fem.py:1518)
│     │  │  └─   0.91 s   3.7 %  _find  (fem.py:1469)
│     │  └─   1.40 s   5.6 %  [self]
│     └─   1.06 s   4.3 %  give_back  — Air to board: h, air temperature, radiation  (coupling.py:717)
│        └─   0.94 s   3.8 %  surroundings  — Radiation: rays to the surroundings  (radiation.py:141)
│           └─   0.69 s   2.8 %  [self]
└─   0.91 s   3.6 %  imports  — First-use imports
   └─   0.63 s   2.5 %  import fyta/analysis  — First-use import

### semi_correlations_cpu  (6.4 s in the run, 7.4 s sampled in all)
  7.38 s 100.0 %  main  (profile_solve.py:41)
├─   6.44 s  87.3 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─   3.92 s  53.2 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │  ├─   2.31 s  31.3 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │  │  ├─   1.11 s  15.0 %  take  (fem.py:1706)
│  │  │  │  └─   1.11 s  15.0 %  wait  — Waiting for worker threads (their work is not sampled)
│  │  │  ├─   0.73 s   9.9 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │  │  │  └─   0.53 s   7.2 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
│  │  │  │     └─   0.50 s   6.8 %  [self]
│  │  │  └─   0.39 s   5.2 %  _solver › factorize  — PARDISO factorisation  (fem.py:989)
│  │  │     └─   0.36 s   4.9 %  _call › [self]
│  │  ├─   0.74 s  10.1 %  conduction_matrix  — Conduction matrix assembly  (fem.py:2007)
│  │  │  ├─   0.21 s   2.9 %  [self]
│  │  │  └─   0.21 s   2.8 %  _structure › [self]
│  │  ├─   0.30 s   4.0 %  [self]
│  │  └─   0.21 s   2.9 %  edge_lengths_mm  (fem.py:1855)
│  └─   2.45 s  33.2 %  build_model › _build_model  — Build the board model  (build.py:1072)
│     ├─   0.93 s  12.7 %  build_mesh  — Mesh the board (triangles)  (mesh.py:281)
│     │  ├─   0.49 s   6.7 %  _triangulate  — Triangulate  (mesh.py:643)
│     │  │  └─   0.35 s   4.7 %  triangulate  (tri.py:30)
│     │  └─   0.31 s   4.2 %  wrapped › contains_xy  (predicates.py:1249)
│     ├─   0.63 s   8.6 %  _part_body › tri_share  — Part bodies on the mesh  (mesh.py:209)
│     │  └─   0.48 s   6.5 %  tri_polygons › wrapper › wrapped  (decorators.py:73)
│     │     └─   0.39 s   5.3 %  polygons  (creation.py:332)
│     │        └─   0.23 s   3.2 %  [self]
│     ├─   0.52 s   7.1 %  area_weights  — Area weights (heat regions on the mesh)  (build.py:546)
│     │  └─   0.50 s   6.8 %  tri_share  (mesh.py:209)
│     │     └─   0.48 s   6.5 %  coverage  (mesh.py:760)
│     │        └─   0.27 s   3.6 %  wrapper › wrapped › intersection  (set_operations.py:112)
│     └─   0.20 s   2.7 %  board_reference › area_weights › tri_share  — Area weights (heat regions on the mesh)  (mesh.py:209)
└─   0.74 s  10.0 %  imports  — First-use imports
   └─   0.66 s   8.9 %  import fyta/analysis  — First-use import

### semi_solved_cpu  (64.1 s in the run, 67.0 s sampled in all)
 67.00 s 100.0 %  main  (profile_solve.py:41)
├─  64.09 s  95.7 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─  61.74 s  92.2 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
│  │  ├─  31.09 s  46.4 %  run_air › solve  — Air iterations (one exchange's worth)  (nest.py:205)
│  │  │  └─  30.21 s  45.1 %  solve  — Air SIMPLEC iterations (processor)  (fv3d.py:699)
│  │  │     ├─  15.74 s  23.5 %  solve_sym  — Pressure correction (PCG + multigrid)  (fv3d.py:746)
│  │  │     │  └─  15.46 s  23.1 %  pcg  — PCG  (linsolve.py:275)
│  │  │     │     └─  15.00 s  22.4 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
│  │  │     │        └─  13.91 s  20.8 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
│  │  │     ├─   5.99 s   8.9 %  solve_asym  — Momentum / energy (BiCGStab)  (fv3d.py:740)
│  │  │     │  └─   5.71 s   8.5 %  bicgstab  — BiCGStab  (linsolve.py:312)
│  │  │     │     └─   4.10 s   6.1 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
│  │  │     │        └─   3.90 s   5.8 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
│  │  │     └─   4.90 s   7.3 %  [self]
│  │  ├─  23.16 s  34.6 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │  │  ├─  12.17 s  18.2 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │  │  │  └─   8.54 s  12.7 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │  │  │     └─   6.01 s   9.0 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
│  │  │  │        └─   5.69 s   8.5 %  [self]
│  │  │  ├─   4.54 s   6.8 %  [self]
│  │  │  └─   1.80 s   2.7 %  matrix  (fem.py:1518)
│  │  ├─   3.74 s   5.6 %  __init__ › [self]  — Node weights (board nodes to air cells)
│  │  └─   2.67 s   4.0 %  import fyta/cfd/nest  — First-use import
│  └─   2.27 s   3.4 %  build_model › _build_model  — Build the board model  (build.py:1072)
└─   2.69 s   4.0 %  imports  — First-use imports

### semi_solved_gpu  (48.0 s in the run, 49.0 s sampled in all)
 49.00 s 100.0 %  main  (profile_solve.py:41)
└─  47.99 s  97.9 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
   ├─  45.70 s  93.3 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
   │  ├─  31.35 s  64.0 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
   │  │  ├─  21.04 s  42.9 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
   │  │  │  └─  18.00 s  36.7 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
   │  │  │     ├─  13.35 s  27.2 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
   │  │  │     │  └─  12.65 s  25.8 %  [self]
   │  │  │     ├─   3.04 s   6.2 %  [self]
   │  │  │     └─   1.24 s   2.5 %  matvec  (fem.py:1386)
   │  │  │        └─   1.23 s   2.5 %  wait  — Waiting for worker threads (their work is not sampled)
   │  │  ├─   4.17 s   8.5 %  [self]
   │  │  └─   1.72 s   3.5 %  matrix  (fem.py:1518)
   │  ├─   8.81 s  18.0 %  run_air › solve › solve  — Air iterations (one exchange's worth)  (gpu_fv3d.py:306)
   │  │  ├─   3.73 s   7.6 %  pcg  (gpu.py:275)
   │  │  │  └─   3.18 s   6.5 %  _dot  (gpu.py:211)
   │  │  │     └─   3.07 s   6.3 %  [self]
   │  │  └─   3.34 s   6.8 %  bicgstab  (gpu.py:309)
   │  │     └─   2.51 s   5.1 %  _dot  (gpu.py:211)
   │  │        └─   2.09 s   4.3 %  [self]
   │  └─   3.86 s   7.9 %  __init__  — Node weights (board nodes to air cells)  (coupling.py:330)
   │     └─   3.70 s   7.6 %  [self]
   └─   2.23 s   4.5 %  build_model › _build_model  — Build the board model  (build.py:1072)

### semi_wind_correlations_cpu  (6.5 s in the run, 8.6 s sampled in all)
  8.63 s 100.0 %  main  (profile_solve.py:41)
├─   6.46 s  74.8 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─   4.05 s  46.9 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │  ├─   2.68 s  31.0 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │  │  ├─   1.84 s  21.3 %  take  (fem.py:1706)
│  │  │  │  └─   1.84 s  21.3 %  wait  — Waiting for worker threads (their work is not sampled)
│  │  │  ├─   0.45 s   5.2 %  _solver › factorize  — PARDISO factorisation  (fem.py:989)
│  │  │  │  └─   0.43 s   5.0 %  _call › [self]
│  │  │  └─   0.30 s   3.4 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │  ├─   0.66 s   7.6 %  conduction_matrix  — Conduction matrix assembly  (fem.py:2007)
│  │  └─   0.23 s   2.7 %  [self]
│  └─   2.32 s  26.8 %  build_model › _build_model  — Build the board model  (build.py:1072)
│     ├─   0.90 s  10.4 %  build_mesh  — Mesh the board (triangles)  (mesh.py:281)
│     │  ├─   0.47 s   5.4 %  _triangulate  — Triangulate  (mesh.py:643)
│     │  │  └─   0.28 s   3.2 %  triangulate  (tri.py:30)
│     │  └─   0.31 s   3.6 %  wrapped › contains_xy  (predicates.py:1249)
│     ├─   0.62 s   7.1 %  _part_body › tri_share  — Part bodies on the mesh  (mesh.py:209)
│     │  └─   0.47 s   5.4 %  tri_polygons  (mesh.py:176)
│     │     └─   0.45 s   5.2 %  wrapper › wrapped  (decorators.py:73)
│     │        └─   0.39 s   4.5 %  polygons  (creation.py:332)
│     │           └─   0.23 s   2.6 %  [self]
│     └─   0.48 s   5.6 %  area_weights  — Area weights (heat regions on the mesh)  (build.py:546)
│        └─   0.47 s   5.4 %  tri_share  (mesh.py:209)
│           └─   0.45 s   5.2 %  coverage  (mesh.py:760)
│              └─   0.24 s   2.8 %  wrapper › wrapped › intersection  (set_operations.py:112)
└─   2.03 s  23.5 %  imports  — First-use imports
   ├─   1.37 s  15.9 %  import fyta/analysis  — First-use import
   └─   0.65 s   7.6 %  import numpy  — First-use import

### semi_wind_solved_cpu  (58.8 s in the run, 59.8 s sampled in all)
 59.82 s 100.0 %  main  (profile_solve.py:41)
└─  58.75 s  98.2 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
   ├─  56.31 s  94.1 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
   │  ├─  26.39 s  44.1 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
   │  │  ├─  17.19 s  28.7 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
   │  │  │  └─  14.23 s  23.8 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
   │  │  │     ├─  10.60 s  17.7 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
   │  │  │     │  └─  10.07 s  16.8 %  [self]
   │  │  │     └─   2.29 s   3.8 %  [self]
   │  │  └─   3.77 s   6.3 %  [self]
   │  ├─  24.64 s  41.2 %  run_air › solve  — Air iterations (one exchange's worth)  (nest.py:205)
   │  │  └─  23.84 s  39.8 %  solve  — Air SIMPLEC iterations (processor)  (fv3d.py:699)
   │  │     ├─   9.69 s  16.2 %  solve_sym  — Pressure correction (PCG + multigrid)  (fv3d.py:746)
   │  │     │  └─   9.47 s  15.8 %  pcg  — PCG  (linsolve.py:275)
   │  │     │     └─   9.10 s  15.2 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
   │  │     │        └─   8.48 s  14.2 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
   │  │     ├─   5.42 s   9.1 %  [self]
   │  │     └─   5.23 s   8.7 %  solve_asym › bicgstab  — Momentum / energy (BiCGStab)  (linsolve.py:312)
   │  │        └─   3.72 s   6.2 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
   │  │           └─   3.45 s   5.8 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
   │  │              └─   3.23 s   5.4 %  vcycle  — Multigrid V-cycle, level 2  (linsolve.py:248)
   │  └─   4.04 s   6.8 %  __init__ › [self]  — Node weights (board nodes to air cells)
   └─   2.38 s   4.0 %  build_model › _build_model  — Build the board model  (build.py:1072)

### semi_wind_solved_gpu  (45.4 s in the run, 46.4 s sampled in all)
 46.41 s 100.0 %  main  (profile_solve.py:41)
└─  45.39 s  97.8 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
   ├─  43.15 s  93.0 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
   │  ├─  28.58 s  61.6 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
   │  │  ├─  18.11 s  39.0 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
   │  │  │  └─  15.29 s  32.9 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
   │  │  │     ├─  11.22 s  24.2 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
   │  │  │     │  └─  10.64 s  22.9 %  [self]
   │  │  │     └─   2.59 s   5.6 %  [self]
   │  │  ├─   4.24 s   9.1 %  [self]
   │  │  └─   1.70 s   3.7 %  matrix  (fem.py:1518)
   │  ├─   9.10 s  19.6 %  run_air › solve › solve  — Air iterations (one exchange's worth)  (gpu_fv3d.py:306)
   │  │  ├─   3.89 s   8.4 %  bicgstab  (gpu.py:309)
   │  │  │  └─   2.49 s   5.4 %  _dot  (gpu.py:211)
   │  │  │     └─   1.94 s   4.2 %  [self]
   │  │  └─   3.08 s   6.6 %  pcg  (gpu.py:275)
   │  │     └─   2.20 s   4.7 %  _dot  (gpu.py:211)
   │  │        └─   2.07 s   4.5 %  [self]
   │  ├─   3.73 s   8.0 %  __init__  — Node weights (board nodes to air cells)  (coupling.py:330)
   │  │  └─   3.58 s   7.7 %  [self]
   │  └─   1.21 s   2.6 %  give_back  — Air to board: h, air temperature, radiation  (coupling.py:717)
   └─   2.18 s   4.7 %  build_model › _build_model  — Build the board model  (build.py:1072)

### vented_correlations_cpu  (5.3 s in the run, 6.2 s sampled in all)
  6.19 s 100.0 %  main  (profile_solve.py:41)
├─   5.26 s  85.1 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
│  ├─   3.22 s  52.0 %  build_model › _build_model  — Build the board model  (build.py:1072)
│  │  ├─   2.25 s  36.4 %  build_mesh  — Mesh the board (triangles)  (mesh.py:281)
│  │  │  └─   2.18 s  35.2 %  _triangulate  — Triangulate  (mesh.py:643)
│  │  │     └─   2.01 s  32.5 %  import scipy/spatial  — First-use import
│  │  ├─   0.25 s   4.0 %  _part_body  — Part bodies on the mesh  (build.py:875)
│  │  │  └─   0.18 s   2.9 %  tri_share  (mesh.py:209)
│  │  ├─   0.24 s   3.9 %  area_weights  — Area weights (heat regions on the mesh)  (build.py:546)
│  │  │  └─   0.21 s   3.3 %  tri_share  (mesh.py:209)
│  │  │     └─   0.19 s   3.1 %  coverage  (mesh.py:760)
│  │  └─   0.22 s   3.5 %  disc_weights › _disc_weights  — Barrel / via disc weights  (build.py:609)
│  │     └─   0.16 s   2.5 %  tri_polygons › wrapper › wrapped  (decorators.py:73)
│  ├─   1.71 s  27.6 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
│  │  ├─   1.17 s  18.9 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
│  │  │  ├─   0.59 s   9.6 %  take  (fem.py:1706)
│  │  │  │  └─   0.59 s   9.6 %  wait  — Waiting for worker threads (their work is not sampled)
│  │  │  ├─   0.28 s   4.5 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
│  │  │  │  └─   0.21 s   3.4 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
│  │  │  │     └─   0.20 s   3.3 %  [self]
│  │  │  └─   0.26 s   4.1 %  _solver › factorize  — PARDISO factorisation  (fem.py:989)
│  │  │     └─   0.25 s   4.0 %  _call › [self]
│  │  └─   0.32 s   5.2 %  conduction_matrix  — Conduction matrix assembly  (fem.py:2007)
│  └─   0.31 s   5.0 %  _part_rows › part_routes  (fem.py:3083)
│     └─   0.22 s   3.6 %  face_areas › node_area  (mesh.py:191)
└─   0.80 s  12.9 %  imports  — First-use imports
   └─   0.71 s  11.5 %  import fyta/analysis  — First-use import

### vented_solved_cpu  (242.0 s in the run, 243.0 s sampled in all)
243.02 s 100.0 %  main  (profile_solve.py:41)
└─ 241.99 s  99.6 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
   └─ 240.40 s  98.9 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
      ├─ 182.42 s  75.1 %  run_air › solve  — Air iterations (one exchange's worth)  (fv3d.py:699)
      │  ├─ 101.33 s  41.7 %  solve_sym › pcg  — Pressure correction (PCG + multigrid)  (linsolve.py:275)
      │  │  ├─  91.62 s  37.7 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
      │  │  │  ├─  80.92 s  33.3 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
      │  │  │  │  └─  77.92 s  32.1 %  vcycle  — Multigrid V-cycle, level 2  (linsolve.py:248)
      │  │  │  │     └─  75.92 s  31.2 %  vcycle  — Multigrid V-cycle, level 3 (coarsest: 2 x 60 sweeps)  (linsolve.py:248)
      │  │  │  └─   8.69 s   3.6 %  smooth  — Red-black Gauss-Seidel sweeps  (linsolve.py:135)
      │  │  └─   9.35 s   3.8 %  [self]
      │  ├─  36.44 s  15.0 %  [self]
      │  ├─  14.20 s   5.8 %  solve_asym › bicgstab  — Momentum / energy (BiCGStab)  (linsolve.py:312)
      │  │  └─   9.70 s   4.0 %  vcycle  — Multigrid V-cycle, level 0  (linsolve.py:248)
      │  │     └─   8.06 s   3.3 %  vcycle  — Multigrid V-cycle, level 1  (linsolve.py:248)
      │  │        └─   7.17 s   2.9 %  vcycle  — Multigrid V-cycle, level 2  (linsolve.py:248)
      │  │           └─   6.95 s   2.9 %  vcycle  — Multigrid V-cycle, level 3 (coarsest: 2 x 60 sweeps)  (linsolve.py:248)
      │  ├─  12.49 s   5.1 %  air_properties  (fv3d.py:680)
      │  ├─   7.90 s   3.3 %  _permuted › ascontiguousarray
      │  └─   7.65 s   3.1 %  ndarray.astype
      └─  54.57 s  22.5 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
         └─  44.38 s  18.3 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
            └─  41.62 s  17.1 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
               └─  33.42 s  13.8 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
                  └─  32.14 s  13.2 %  [self]

### vented_solved_gpu  (140.5 s in the run, 141.5 s sampled in all)
141.47 s 100.0 %  main  (profile_solve.py:41)
└─ 140.50 s  99.3 %  run_analysis  — One run (run_analysis)  (analysis.py:423)
   └─ 138.94 s  98.2 %  solve_coupled  — Solved air: board and air coupled  (coupling.py:547)
      ├─  80.76 s  57.1 %  run_air › solve › solve  — Air iterations (one exchange's worth)  (gpu_fv3d.py:306)
      │  ├─  62.88 s  44.4 %  pcg  (gpu.py:275)
      │  │  └─  60.87 s  43.0 %  _dot  (gpu.py:211)
      │  │     └─  60.51 s  42.8 %  [self]
      │  └─  12.25 s   8.7 %  bicgstab  (gpu.py:309)
      │     └─   9.84 s   7.0 %  _dot  (gpu.py:211)
      │        └─   8.68 s   6.1 %  [self]
      └─  54.11 s  38.2 %  solve  — Board model solve (FEM, convection + radiation iterate)  (fem.py:2329)
         ├─  44.24 s  31.3 %  _solve_step  — One linear solve (PARDISO factor / PCG)  (fem.py:2989)
         │  └─  41.53 s  29.4 %  _pcg  — PCG, preconditioned by the kept factorisation  (fem.py:1567)
         │     ├─  33.57 s  23.7 %  solve › _call  — PARDISO back-substitution  (fem.py:933)
         │     │  └─  32.41 s  22.9 %  [self]
         │     └─   5.67 s   4.0 %  [self]
         └─   4.67 s   3.3 %  [self]
```
