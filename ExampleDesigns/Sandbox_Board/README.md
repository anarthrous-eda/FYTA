# Sandbox board

A board made in FYTA before there is a layout (File > New Sandbox Board...): 100 x 80
mm, the standard 4-layer stackup (1.6 mm FR-4: signal, ground plane, power plane,
signal), horizontal in still 25 C air.

| Part | Package | Power |
|---|---|---|
| U1 Processor | VQFN-48 7x7 | 0.8 W |
| U2 Buck regulator | VQFN-20 5x5 | 1.2 W |
| Q1 Load switch | TO-252 (DPAK) | 1 W |

The parts were drawn with editor mode's Place Part, each the size of its package.
The top and bottom layers are bare (no copper modelled), so the parts reach the
ground plane through 0.2 mm of laminate only and read hot. Two scenarios show
what the layout could change:

* *Top layer poured*: the top layer solid copper.
* *Vias under U2*: a 4 x 4 array of 0.3 mm thermal vias under the regulator.

File > Edit Sandbox Board... changes the size and stackup (try the 8-layer).
