# Against a measured board: Eveloy's single-part board

*Branch `feature/cfd`. Study: `studies/eveloy_semi/` (`case.py` the board,
part and air; `run.py` the runs, `results.json`; `sweep.py` a theta_JB
diagnostic, `sweep.json`).*

## Summary

A measured board, from published data: a 3 W PQFP-160 (body 28.0 x 28.0 x
3.40 mm) on the SEMI G42-88 test board (116 x 78 x 1.6 mm FR-4, 35 um tracks
both sides), vertical, in still air and a wind tunnel at 1, 2 and 4 m/s,
junction temperatures to +-0.7 C.

**First run:** FYTA read 15 - 18 K low in still air and at 1 m/s, both air
models. The board's own spreading checked out; the part shed too much heat
from its own surface (36 - 40 % of its power from its top and sides, the
thesis's model 24 %). Two causes: a part with no 3D model got a body as big
as its pads' outline (32.2 mm, not 28 mm), and a body's convection was
worked out as if it stood alone in still air (a 3.4 mm side as a 3.4 mm
plate, several times the board face's coefficient).

**Fixed** (*The fixes*, below): a part's body size can be entered, and a
body's top and sides take their board face's coefficient (natural air) or
the board's boundary layer where the body stands (forced air). Now the share
of the heat going into the board is within a few per cent of the thesis's
at every speed, and the correlations read:

| Air | Measured | theta_JB 6 (derived) | theta_JB 10.5 |
|---|---|---|---|
| Still | 80.6 C | -10.3 K | -3.6 K |
| 1 m/s | 67.3 C | -10.5 K | -4.2 K |
| 2 m/s | 58.8 C | -7.1 K | -1.4 K |
| 4 m/s | 48.2 C | -1.3 K | +3.6 K |

What is left is the part's own junction-to-board resistance. Worked out from
the published cross-section with an assumed 50 um insulating tape it is
6 K/W; the measured board beside the part (about 57 C, which FYTA now
matches) and the measured junction need about 10.5 K/W, which a thicker
tape and the lead frame's narrowing fingers would give. Solved air reads
4 - 5 K cooler than the correlations in still air: its part convection comes
from the air grid, not these correlations, and is still about 1.5 times the
thesis's model's; and forced air on this case is not grid-independent at
2 mm (4 m/s: +0.8 K at 2 mm, -6.2 K at 1 mm).

**Then the populated board** (*The populated board*, below): fifteen of the
same parts on a larger board, all powered, a board FYTA had not seen, with
each design's theta_JB set from its single-part measurement. Solved air
follows the measured pattern (the bottom row 15 K cooler than the rows
above) and reads about 5 K high on average when its grid has converged
(mean 5.4 K at 0.5 mm; the thesis's own model about +-5 C); the
correlations average 5.7 K but read the bottom row 10 - 13 K high. In moving
air solved air needs cells of 0.5 - 1 mm (the Checklist now says so).

## The experiment

V. Eveloy, *An experimental assessment of computational fluid dynamics
predictive accuracy for electronic component operational temperature*, PhD
thesis, Dublin City University, 2003 (open in the DCU repository); the
measurements are Lohan and Davies's and Davies et al.'s (Nokia Research
Centre, University of Limerick). Thesis page numbers:

| Item | Value | Where |
|---|---|---|
| Board | SEMI G42-88, 116 x 78 x 1.6 mm FR-4, the same 35 um tracking both sides, no planes | p. 37, Fig. 3.9 |
| Part | Amkor PowerQuad 2 PQFP-160, 28 x 28 x 3.43 mm, design II: 7.5 mm test die under a 1.7 mm copper slug exposed on top (16 mm square), 25 um die attach | p. 34 - 35, 60 - 61, Fig. 3.7, 3.23 |
| Materials | encapsulant 0.63, die attach 1.9, lead frame 302 (151 smeared), slug 398, insulating tape 0.2 W/m K | Tables 4.1, 4.2 |
| Surfaces | parts sprayed matte black (0.96), the board measured 0.92 | p. 41 |
| Still air | vertical board, free air (enclosure checked to make no difference) | p. 38, 140 - 142, Table 4.23 |
| Wind tunnel | the board vertical on its connector, air along its 78 mm width from the part's side; test section 128 x 125 mm | p. 141, Fig. 4.23, Table 4.23 |
| Measured | junction 80.6, 67.3, 58.8, 48.2 C at 0, 1, 2, 4 m/s, ambient 17 C, 3 W, +-0.7 C; case top 79.1 C in still air | Table 3.13 |
| Heat paths (their model) | still air: top 22 %, underside 18 %, leads 58 %, sides 2 % | Table 5.3 |
| Their FloTHERM model | -2.3, -2.1, -1.7, +2.0 C (laminar; k-e +0.9 at 4 m/s) | Table 5.2 |

## The model

* The board built in code. Fig. 3.9 is a sketch: the part's lead ring is
  read off it as centred 25 mm from the left edge and 54 mm below the top;
  one track runs from each of the 160 lands out to the board's edge (the
  bottom row's to the connector), the same on both sides, 0.40 mm wide for
  the first 10 mm and 0.16 mm beyond: 62 % and 25 % copper at the 0.65 mm
  pitch, as the thesis's own model's 60 % and 21 - 29 % (Fig. 4.12(b)).
* The part: 3 W, two resistors from its geometry, body 3.43 mm high on a
  0.25 mm standoff. theta_JC 0.38 K/W (die attach 0.23, die 0.12, slug
  0.03; the measured junction to top centre, 0.54 K/W for the heat through
  the slug, includes the top's hot centre). theta_JB 6 K/W (the slug 0.38,
  the tape assumed 50 um over the lip's 100 mm^2: 2.5, the lead frame 2.0,
  the leads 1.15).
* Still air: Table 4.23's domain (57.5 mm past each vertical edge, 62 mm in
  front, 61.4 mm behind, 84 mm above, a floor at the bottom edge). Wind
  tunnel: 57.5 mm upstream, 100 mm downstream, the test section's walls.
  FYTA's emissivity 0.9.

## Results (first run, before the fixes)

Junction, C, against the measurement (K, and the share of the measured rise):

| Air | Measured | Correlations | Solved air, 2 mm | Solved air, 1 mm |
|---|---|---|---|---|
| Still | 80.6 | 62.8 (-17.8, -28 %) | 64.5 (-16.1, -25 %) | 66.0 (-14.6, -23 %) |
| 1 m/s | 67.3 | 49.8 (-17.5, -35 %) | 51.8 (-15.5, -31 %) | |
| 2 m/s | 58.8 | 44.6 (-14.2, -34 %) | 49.1 (-9.7, -23 %) | 44.6 (-14.2, -34 %) |
| 4 m/s | 48.2 | 39.8 (-8.4, -27 %) | 47.5 (-0.7, -2 %); LVEL 53.4 (+5.2) | |

Sensitivity (solved air, 2 mm): theta_JB 4 / 9 K/W: -18.7 / -12.7 K in
still air, -12.3 / -7.0 K at 2 m/s. An emissivity of 0.3 (not this
experiment's: its surfaces were painted or measured at 0.92 - 0.96)
moves it 3 - 5 K up.

Run times: correlations 5 s, solved air 30 - 37 s each.

## What it shows

* **The board is about right.** FYTA's board beside the part sits about
  35 K above ambient with 1.8 W going in (19 K/W). The measured profiles
  (Fig. 5.2) give about 40 K with the thesis's 2.3 W (17.5 K/W).
* **The part sheds too much from its own surface.** FYTA's part top and
  sides carry 1.07 - 1.19 W at 62 - 64 C in still air, the thesis's model
  0.72 W at 79 C: about twice the conductance. A third of that is the
  body's footprint (32.2 mm, from the pads, not 28 mm); the rest is
  convection per area about 1.6 times the thesis's, in both air models,
  grid-independent at 1 mm. More heat leaving through the top means less
  into the board, a cooler board and a cooler junction.
* **The solved air at 2 m/s moves 4.5 K between 2 and 1 mm.** The 4 m/s
  near-match at 2 mm should not be trusted until that is checked.
* **Caveats.** The board's tracks are rebuilt from a sketch. theta_JC and
  theta_JB are worked out from the published cross-section and materials,
  not measured; the tape's thickness is assumed. The connector and the
  board's mechanical support are left out.

## The fixes

1. **A body size of a part's own** (`PartSetup.body_size_mm`; the part
   editor's *Body size*, length and width): used for a part with no 3D
   model, over its package's size and over its pads' outline. The SEMI
   case enters the vendor's 28.0 mm (Fig. A.1).
2. **A body's convection in its board face's boundary layer**
   (`ThermalModel._body_air`): in natural air the top and sides take the
   face's own coefficient (its correlation and length) at the body's
   temperature; in forced air the board's local flat-plate coefficient
   averaged over the body's run along the flow from the board's leading
   edge (`PartBody.flow_s_mm`). Before, the top took a lone plate of the
   body's size and the sides a vertical plate as tall as the body (natural)
   or the body's size (forced).

Results after the fixes, junction C (error K, share of the measured rise):

| Run | Still | 1 m/s | 2 m/s | 4 m/s |
|---|---|---|---|---|
| Measured | 80.6 | 67.3 | 58.8 | 48.2 |
| Correlations, theta_JB 6 | 70.3 (-10.3) | 56.8 (-10.5) | 51.7 (-7.1) | 46.9 (-1.3) |
| Solved air 2 mm, theta_JB 6 | 66.1 (-14.5) | 53.1 (-14.2) | 50.5 (-8.3) | 49.0 (+0.8) |
| Solved air 1 mm, theta_JB 6 | 68.0 (-12.6) | | 46.1 (-12.7) | 42.0 (-6.2) |
| Correlations, theta_JB 10.5 | 77.0 (-3.6) | 63.1 (-4.2) | 57.4 (-1.4) | 51.8 (+3.6) |
| Solved air 2 mm, theta_JB 10.5 | 72.2 (-8.4) | 58.3 (-9.0) | 55.6 (-3.2) | 54.2 (+6.0) |

The share of the heat into the board (still air): correlations 73 %, solved
air 70 % (the thesis's model 76 %); 2 m/s: 68 % and 65 % (68 %). The
board beside the part: 57.0 C in still air (measured about 57 C).

The same fixes move FYTA's JEDEC theta_JA comparison (docs/validation.md):
the leaded packages from 7 - 19 % to 4 - 17 % below the data sheets, the
SOT-223 from +5 to +12 %, the exposed-pad parts from -5 - +26 % to -4 -
+31 %.

## The grid in solved air (single-part board)

Junction error (K) with theta_JB 6 (the derived value, for comparison
between grids):

| Air | 2 mm | 1 mm | 0.5 mm |
|---|---|---|---|
| Still | -14.5 | -12.6 | -12.3 |
| 1 m/s | -14.2 | -14.5 | -13.2 |
| 2 m/s | -8.3 | -12.7 | -12.0 |
| 4 m/s | +0.8 | -6.2 | -8.6 |

Still air settles by 1 mm. Moving air does not at 2 mm: the boundary layers
over the board and the part are 1 - 2 mm thick at 2 - 4 m/s, and a 2 mm grid
cannot follow them, so it carries too little heat off (the share into the
board falls from 64 % to 50 % at 4 m/s as the grid is refined). FYTA's air
solve has no wall model that would give a fine grid's answer on a coarse
one; instead the **Checklist** now says when the smallest cell is too coarse
for the moving air: it estimates the laminar layer over the largest hot
part (5 sqrt(nu L / U)) and asks for a third of it (0.5 mm at 4 m/s, 0.75 mm
at 2 m/s, 1 mm at 1 m/s for a 28 mm part).

## The part characterised from its measurement

The derived theta_JB (6 K/W) is the least certain input. Set instead from
the part's own still-air measurement with the correlations (as a vendor's
theta_JB is measured on a standard board): design II 13.2 K/W, design III
8.7 K/W (the larger slug). With that:

| Air | Measured | Correlations | Solved air, 0.5 mm |
|---|---|---|---|
| Still | 80.6 | 80.6 (0.0, by construction) | 77.2 (-3.4) |
| 1 m/s | 67.3 | 66.4 (-0.9) | 61.4 (-5.9) |
| 2 m/s | 58.8 | 60.4 (+1.6) | 52.6 (-6.2) |
| 4 m/s | 48.2 | 54.4 (+6.2) | 44.4 (-3.8) |

## The populated board

Study: `studies/eveloy_populated/` (`case.py`, `run.py`, `results.json`).
Fifteen of the same parts at 3 W on a 233 x 178 mm board (35 um copper both
sides, no planes), vertical, in still air: a board FYTA had not seen,
predicted with each design's theta_JB from its single-part measurement above
(design I as II; the thesis: the same theta_JA), plus the delaminated die
attach the parts on this board had from their assembly (1.48 K/W, the
thesis's value; 0.33 K/W more for design I's resin film). The tracks are
rebuilt from the thesis's sketches (Fig. 3.8, 4.13).

**All fifteen powered** (Table 3.4, ambient 13.2 C), junction error (K):

| Part (design) | Measured C | Correlations | Solved 2 mm | Solved 1 mm | Solved 0.5 mm |
|---|---|---|---|---|---|
| A (I) | 94.9 | -1.4 | -1.2 | +1.9 | +2.2 |
| B (III) | 87.4 | +3.4 | +4.5 | +8.1 | +8.6 |
| C (III) | 87.9 | +3.3 | +4.4 | +7.9 | +8.5 |
| D (III) | 87.3 | +3.6 | +4.7 | +8.3 | +8.8 |
| E (III) | 85.3 | +2.6 | +3.5 | +6.8 | +7.2 |
| F (I) | 93.0 | +2.4 | -1.4 | +1.6 | +2.1 |
| G (I) | 96.1 | +2.6 | -1.7 | +1.7 | +2.4 |
| H (I) | 95.1 | +3.9 | -0.4 | +2.9 | +3.7 |
| I (I) | 92.9 | +5.9 | +1.6 | +4.9 | +5.6 |
| J (II) | 92.4 | +2.9 | -1.2 | +1.8 | +2.3 |
| K (I) | 85.9 | +6.5 | -2.1 | +0.4 | +1.0 |
| L (III) | 78.3 | +11.3 | +2.8 | +5.8 | +6.5 |
| M (III) | 76.7 | +13.3 | +4.7 | +7.7 | +8.4 |
| N (III) | 77.1 | +12.7 | +4.1 | +7.1 | +7.7 |
| O (III) | 76.7 | +10.1 | +2.1 | +4.8 | +5.4 |
| **Mean of the errors' size** | | **5.7** | **2.7** | **4.8** | **5.4** |

Top row A - E, middle F - J, bottom K - O (A, F, K on the right).

**Each part alone** (Table 3.3, ambient 15.8 C), junction error (K):

| Part | Measured C | Correlations | Solved 2 mm |
|---|---|---|---|
| C | 72.7 | +8.5 | +0.1 |
| F | 81.8 | +5.0 | -3.3 |
| G | 77.9 | +7.1 | -0.5 |
| H | 79.4 | +5.6 | -2.0 |
| I | 80.8 | +4.2 | -3.4 |
| J | 81.5 | +4.7 | -3.5 |
| K | 82.0 | +6.2 | -2.4 |
| M | 70.3 | +9.9 | +2.4 |
| **Mean of the errors' size** | | **6.4** | **2.2** |

What it shows:

* **Solved air gets the board's pattern.** With all fifteen on, the bottom
  row runs about 15 K cooler than the two above (fresh air comes in at the
  bottom; the upper rows sit in the plume from below). Solved air gives
  that; the correlations, one coefficient for the whole vertical face,
  cannot, and read the bottom row 10 - 13 K high.
* **Converged, solved air reads about 5 K high** on this board (mean 5.4 K
  at 0.5 mm, +1 to +9 K; the 2.7 K at 2 mm is partly the coarse grid's
  luck), and 3 - 6 K low on the single-part board in still and moving air
  with the same part. The thesis's own model reached about +-5 C (7 %).
* **Most of the converged error is in design III's parts** (B - E, L - O:
  +5 to +9 K; designs I and II: +1 to +6 K). Design III's theta_JB comes
  from a single sample's still-air measurement.
* **The correlations** are within 2 K on the single-part board up to 2 m/s
  with the characterised part (+6 K at 4 m/s), and 5.7 K on average on the
  populated board, its error in the bottom row.
* **Caveats.** The populated board's tracks are rebuilt from sketches; the
  delamination is added as the thesis models it; theta_JB is set with the
  correlations and used unchanged with solved air.

## After the air's properties follow its temperature

Two later solved-air changes (the air's properties at its own temperature,
and a body radiating to what it sees; docs/vented-chassis-check.md) were
run on these boards again. Single-part board with the characterised part,
solved air at 0.5 mm: still -3.9 K, 1 m/s -6.5 K, 2 m/s -6.4 K, 4 m/s
-4.3 K (before: -3.4, -5.9, -6.2, -3.8). Populated board, all powered:
mean 2.6 K at 2 mm (worst +4.2 K), 4.5 K at 0.5 mm (worst +7.8 K) (before:
2.7 and 5.4 K). docs/validation-report.md has the final figures.

## Next steps (for you to decide)

1. A measured board in an enclosure (the Beckermann vented chassis, or
   the matrix of cubes), now that open air is checked.
2. A wall model for solved forced air, if coarse grids must give fine-grid
   answers (today the Checklist asks for the finer grid).
