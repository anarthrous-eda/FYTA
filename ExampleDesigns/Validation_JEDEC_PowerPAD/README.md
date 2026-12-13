# Validation: the JEDEC high-k test board

An HTSSOP-16 PowerPAD on the JESD51-7 high-effective-conductivity test board
(114.3 x 76.2 x 1.6 mm, two buried 1 oz planes, 2 oz traces fanned out 25 mm,
vias under the exposed pad), horizontal in still air (JESD51-2) at 25 C.

Data sheet theta_JA: 40.5 C/W, so the 0.988 W entered gives a 40.0 K rise.
FYTA's theta_JA is the junction's rise over the power. The board is built from
the standards as vendor application notes describe them (tests/jedec_board.py);
data-sheet theta_JA values are themselves mostly vendors' simulations of this
board. docs/validation.md (JEDEC theta_JA) and docs/validation-report.md.
