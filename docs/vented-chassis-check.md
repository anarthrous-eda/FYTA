# Against a measured module: the vented eight-board chassis

*Branch `feature/cfd`. Study: `studies/vented_chassis/` (`case.py`, `run.py`,
`results.json`; `results_fixed_properties.json` before the fixes below).
Example: File > Open Example > Validation: vented multi-board module.*

## The experiment

C. Beckermann, T. F. Smith and B. Pospichal, "Use of a two-dimensional
simulation model in the thermal analysis of a multi-board electronic
module", J. Electronic Packaging 116, 126 - 133, 1994 (open at the
Beckermann lab's site); experiments by Thornton (Rockwell, 1987).

| Item | Value | Where |
|---|---|---|
| Module | eight vertical boards 6.35 mm apart in an aluminium chassis open at the top and bottom | Fig. 1, Table 1 |
| Boards | 127 mm deep, 254 mm tall, 2.21 mm, ten-layer polyimide with two 2 oz planes | Section 3, Table 1 |
| Parts | forty carbon resistors per board (9.40 mm long, 3.886 mm across), eight rows up the board 19.87 mm apart, five across | Fig. 2, Table 1 |
| Chassis | boards 6.35 mm inside its top and bottom; rear cover on their back edges, front cover 6.35 mm from their front edges; covers insulated (these tests) | Section 3, 5.1 |
| Ambient | 24 C; emittances 0.8 | Table 1 |
| Measured | each board's mean rise over nine thermocouples up its middle, averaged over the eight boards, at four powers (±1.5 K) | Table 3 |

The paper gives the powers as its 2D model's heat generation per volume of
a 1.473 mm "component"; per resistor (q x 1.473 x 9.40 x 127 mm / 5):

| Per resistor | Per board | Measured mean rise | Paper's 2D model (calibrated on the first) |
|---|---|---|---|
| 0.330 W | 13.2 W | 67.2 K | 67.0 K |
| 0.180 W | 7.2 W | 43.8 K | 42.6 K |
| 0.090 W | 3.6 W | 27.4 K | 26.6 K |
| 0.030 W | 1.2 W | 13.1 K | 13.0 K |

## FYTA's model

One board from the middle of the stack (FYTA solves one board): the air
region's face over the parts is **Next board (a stack)**, an identical board
6.35 mm away whose back face is this board's own (it takes this board's
back-face temperatures each exchange, the heat it gives the channel is taken
off this board's back face, and each face radiates to the other's mean);
the front and rear covers are **Insulated walls**; the chassis's top and
bottom are open. Assumed (not in the paper): whole planes carrying the
resistors' two leads, through-hole pads 7.7 mm either side of each
resistor, the resistors' 2 K/W carbon to body and 15 K/W to the board
through two 0.8 mm leads, FYTA's FR-4 for the laminate, the other six copper
layers left out. Solved air, 1 mm smallest cell (0.5 mm moves it under 1 K).

## Results

| Per resistor | Measured | First run (properties fixed) | Final |
|---|---|---|---|
| 0.33 W | 67.2 K | 46.7 K (−30 %) | 55.7 K (−17 %) |
| 0.18 W | 43.8 K | | 38.3 K (−13 %) |
| 0.09 W | 27.4 K | | 25.5 K (−7 %) |
| 0.03 W | 13.1 K | | 13.6 K (+4 %) |

Grid: 0.33 W with properties fixed, 46.7 K at 1 mm and 47.4 K at 0.5 mm.
Each run 3 - 6 seconds on the graphics card.

The final column was run again when Standard began to stop on the change
still to come (`docs/solve-performance-rnd2.md`). The earlier runs stopped
while the stack was still warming and read 0.5 to 0.9 K lower: 55.2, 37.7,
25.0 and 12.7 K. The first run's figure was not repeated.

## What was found and fixed

At the first run FYTA's middle board read 30 % low. An audit of where the
heat went:

1. **The parts radiated 2.2 W (17 %) to the room** at 24 C, though each
   sits in a 6.35 mm slot facing the next board at about 75 C. A body
   radiated to its face's general surroundings. Now solved air casts from
   each body's top through the air grid each exchange, and the body radiates
   to what it sees (on an open board, still mostly the room). The parts'
   radiation fell to 0.4 W.
2. **The air's properties were fixed at the ambient.** In this module the
   air heats by 50 - 100 K: its viscosity and conductivity rise 15 - 30 %,
   and the ideal gas's lift per degree falls (the linear Boussinesq term
   overstates it by T/T_ref). The paper found fixed properties read its
   boards 13 % cool. Now the solve takes viscosity and conductivity by
   Sutherland's laws at each cell's temperature and the exact lift
   (`fyta.cfd.fv3d.air_properties`; setting `air_variable_properties`, on).
3. **No stack of boards and no insulated cover** in the air region: walls
   were held at the ambient. Two face kinds were added (above).

Together: −30 % to −17 % at the highest power.

## What remains, and why

Nearly all the heat (12.1 of 13.2 W) leaves with the air through the
channels, so the boards' temperature follows the air the chimney draws.
FYTA's draws about 1.4 times the air measured at the outlet (the paper's
Table 4: about 0.12 m/s at the highest power; FYTA's 0.137 m/s at the
reference density is about 0.17 m/s at the outlet's). FYTA has the module as
drawn: smooth resistors in clean channels. The real one resists the flow
more (leads, thermocouple wiring, mounting); the paper's own 2D model too
matched only after its drag was calibrated on the highest power (an
effective component height 2.5 times the geometric one). FYTA is not
calibrated. The error shrinks with the power (+4 % at 0.03 W), as a weaker
chimney is less sensitive to the missing drag.

Also: FYTA's middle board should read a little above the eight-board mean
the paper measured (the outer boards are cooler through the side walls), so
the true difference for a middle board is somewhat larger than these
figures.
