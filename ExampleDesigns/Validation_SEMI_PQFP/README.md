# Validation: a PQFP-160 on the SEMI test board

A 3 W, 28 mm 160-lead PQFP (Amkor PowerQuad 2, design II) on the SEMI G42-88
test board (116 x 78 x 1.6 mm FR-4, 35 um tracks both sides), standing
vertical. Measured by Lohan and Davies (Nokia Research Centre, University of
Limerick), published in V. Eveloy's PhD thesis (Dublin City University, 2003,
Table 3.13).

| Air | Measured junction |
|---|---|
| Still (17 C ambient) | 80.6 C |
| 1 m/s | 67.3 C |
| 2 m/s | 58.8 C |
| 4 m/s | 48.2 C |

* `SEMI_PQFP.fyta`: still air, solved air at 1 mm.
* `SEMI_PQFP_wind_tunnel.fyta`: the wind tunnel at 2 m/s (scenarios for 1 and 4
  m/s), solved air at 0.75 mm (the Checklist asks for 0.5 mm at 4 m/s).

The part's junction-to-board resistance (13.2 K/W) is set from the still-air
measurement; its junction-to-case (0.38 K/W) from its published cross-section.
The tracks are rebuilt from the thesis's sketch. FYTA's results and the reasons
for the differences: docs/validation-report.md. Try: a copper pour under the
part, a heatsink, the board flat.
