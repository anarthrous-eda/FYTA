# Validation: fifteen PQFP-160s on a populated board

Fifteen 3 W, 28 mm 160-lead PQFPs in three rows of five on a 233 x 178 x 1.6 mm
FR-4 board (35 um tracks both sides, no planes), standing vertical in still air.
Measured by Lohan and Davies, published in V. Eveloy's PhD thesis (Dublin City
University, 2003, Tables 3.3 and 3.4).

All fifteen powered (13.2 C ambient), measured junctions (C):

| Row | | | | | |
|---|---|---|---|---|---|
| Top (E D C B A) | 85.3 | 87.3 | 87.9 | 87.4 | 94.9 |
| Middle (J I H G F) | 92.4 | 92.9 | 95.1 | 96.1 | 93.0 |
| Bottom (O N M L K) | 76.7 | 77.1 | 76.7 | 78.3 | 85.9 |

* `Populated_15PQFP.fyta`: all powered, solved air at 1 mm; a scenario with H
  alone (measured 79.4 C at 15.8 C ambient).

Each package design's junction-to-board resistance comes from its single-part
measurement; the 1.48 K/W delaminated die attach these parts had is included.
Compare the air models: the correlations cannot see that the bottom row gets the
fresh air (switch Conditions > Air model). docs/validation-report.md.
