# Copper coins and pedestals

Status of copper coin and pedestal support on `feature/copper-coins`, and the
decisions taken along the way that want a review.

## What is in

| Area | What it does | Where |
|---|---|---|
| Coin | A rectangle, an outline read from a drawing layer, or a part's exposed pad or body grown by a margin; a metal from a sourced list; bonded or press-fit | `fyta/coins.py` |
| Model | Inside the coin every layer is solid metal and the laminate is the coin's metal, in plane and through the thickness; a press-fit side wall is an area resistance | `thermal/build.py`, `thermal/fem.py` |
| Mesh | Every mesh follows the coins' outlines and a press-fit coin's side-wall band | `thermal/mesh.py` (`edges=`) |
| Settings | `ThermalSettings.coins`, saved in the project | `fyta/settings.py` |
| Scenarios | A coin under a part, to compare with a via array | `fyta/scenarios.py`, Scenarios tab |
| Results | A **Coin** heat route per part (results tab, report, CLI) | `fem.part_routes` |
| Checklist | Coins with no region; press-fit wall on the assumed value; NCAB Group's coin design tips | `fyta/checklist.py` |
| UI | Conditions › Copper coins page; *Place Copper Coin* in editor mode; coins outlined on every layer, walls in 3D, named on hover | `viewer/setup_tabs.py`, `part_editor.py`, `board_view.py` |
| From the design | *Coins From Layer…*: an Altium mechanical layer, a KiCad user layer, or a Gerber file | `fyta/coin_layers.py`, `viewer/coin_layer_dialog.py` |
| Spans | A coin through some of the layers (recessed or blind); coins on different layers may overlap (a stepped coin) | `coins.coin_span`, `build._span_heights` |
| Metal base | One copper layer is the board's metal base: its own metal, solid over the whole board, its thickness from the Stackup tab | Conditions › Materials and vias, `build._stack` |
| Pedestals | The base rising through the dielectric under a part (Kind: Pedestal), of the base's metal | Copper coins page, Scenarios tab |
| IMS dielectrics | Ventec VT-4B7 and Kinwong KW-ALS added beside Bergquist HT-04503 and Ventec VT-4B1 | `fyta/data/materials.json` |
| Pedestal rules | NCAB Group's pedestal design rules A, B, D, E, F in the Checklist | `coins.pedestal_findings` |
| Docs | Help tab, developer guide, validation | `docs/` |

Validation (docs/validation.md, Copper coins): a bonded coin against
`P t / (k A)` to 0.04 % on both kinds of mesh; a press-fit side wall against
`P R'' / (perimeter × thickness)` to 1–1.6 %; a dense copper-filled via array
converges on the coin over its copper share. Pedestals (docs/validation.md,
Pedestals and partial-depth coins): a pedestal against `P t / (k A)` to
−1.7 % on a 2 mm² mesh, falling to −0.2 % as the mesh is refined; a coin
through two of four layers to −0.11 %. Not compared with a measured board.

## Decisions to review

Each one says what was chosen and what the alternative was. Most are easy to
change.

### The model

1. **Spans.** A coin runs from the top copper to the bottom copper,
   soldermask plies included, unless it is given layers. A span's end layer
   inside the board takes the metal over its copper and the half of the
   laminate towards the span; the laminate on its far side stays laminate. A
   coin standing proud of a face is not modelled.
2. **The laminate's chain is kept in parallel inside a coin.** The coin's
   through-thickness link is added as `A (k/pitch − 1/R'')`, so the two
   together are the metal. Where thick laminate has hidden sheets, their chain
   still runs too: about `k_z/k` of the metal's conductance (−0.04 % in the
   check). The alternative, removing the hidden sheets inside a coin, would
   change the matrix's pattern per coin and gain nothing visible.
3. **Vias and plated holes inside a coin are left out** (the coin's metal is
   there instead), and the count is noted in the model notes. A hole drilled
   through a coin does remove a little metal; that is not modelled.
4. **Overlapping coins:** a later coin loses the area an earlier one covers,
   so no area counts twice. The Checklist's spacing check flags such pairs.
5. **The coin's exposed faces keep the board face's emissivity and
   convection.** Bare copper radiates far less (ε ≈ 0.05–0.2), but a coin is
   usually covered by the part above and a heatsink or contact below. A
   per-coin face finish could come later.
6. **Press-fit model.** The side wall is a band 0.1 mm wide (or a tenth of the
   short side, if less) inside the coin's outline. Across it each layer's
   sheet conducts `w h_l / R''`, so the whole wall carries
   `perimeter × thickness / R''`. The hidden laminate sheets are cut across the
   band, so heat cannot go round the interface. The answer does not depend on
   the band's width.
7. **Press-fit default 0.5 K·cm²/W.** No measured press-fit value was found.
   This is the upper end of a PCB maker's coin-to-heatsink planning range,
   20–50 mm²·K/W (AtlasPCB), so it errs towards a hotter part. The Checklist
   raises a LOW item until a figure is entered. **Please ask your board maker
   for their number.**

### Materials

8. **Coin metals**: Copper C1100 (ETP, 386 W/(m·K), the default; the same
   Ventec metal-plate table the copper foil uses), C10200 (OFHC, 391; Kyocera,
   read from a search snippet), pure annealed copper (401, an upper bound) and
   aluminium 6061-T6 (167). **Copper–molybdenum and copper–tungsten are left
   out**: their through-thickness conductivity differs from their in-plane
   value, and no supplier figure was verified. Add them when a data sheet
   gives both.

### Where the outline comes from

9. **A coin from a part** uses its exposed pad (its body when it has none),
   or its body, grown or shrunk by a margin with square corners.
10. **Coins From Layer** reads:
    - Altium: any non-copper, non-mask, non-overlay layer that has closed
      shapes. Layers 57–72 are named *Mechanical 1–16*; others *Layer N*.
    - KiCad: `User.1`–`User.9`, `Dwgs.User`, `Cmts.User`, `Eco1.User` and
      `Eco2.User`. Fab and courtyard layers are left out, because every part
      draws on them.
    - Gerber: any file you pick.

    These shapes are dropped:
    - shapes covering more than half the board (its outline drawn on the
      same layer);
    - shapes under 0.25 mm² (text strokes);
    - shapes inside another shape (a hole's circle in a coin).

    A drawn line is taken along its middle. A stroked Gerber outline is its
    inner edge grown by half the stroke, which is an estimate. Axis-aligned
    rectangles become editable rectangle coins; any other shape becomes an
    outline coin, which can only be removed and read again, not edited.
    **Allegro boards are not read**; draw a rectangle or use a part.
11. **The importers are not changed.** KiCad user layers are read again from
    the `.kicad_pcb` with the importer's own helpers, so the FYPA copies stay
    diffable.

### NCAB Group's coin design tips (Checklist, LOW, dismissable)

12. How the slide's tips were read:
    - *Same hole size in a coin*: the drill sizes of vias, plated holes and
      non-plated holes whose centres are inside the coin.
    - *Size difference ≥ 1 mm between different coins*: flagged when the
      larger of the long-side and short-side differences is between 1 µm and
      1 mm.
    - *Long − short side ≥ 1 mm; < 0.3 mm is taken as the same size*: both
      bands are flagged, with different wording (the second says it will be
      made square).
    - *Offset placement of coins by > 1 mm*: **read as an edge-to-edge gap
      of more than 1 mm between coins.** If NCAB means staggering coins so
      they do not sit in a line, this check is wrong. Please confirm.
    - *≤ 32 coins of one size*: coins whose sides match within 1 µm count
      as one size.
    - None of these affect the temperatures, so they are LOW and never block
      readiness.

### UI

13. **Coins live on the Conditions tab** (a *Copper coins* page after
    *Materials and vias*), beside the chassis contacts they usually work with.
    They are not a Board Features row: like contacts, they are drawn after a
    run (from the build), and the legend's *Copper coin* entry hides or
    shows them. Drawing them before a run, from the settings, could come
    later.
14. **Scenarios add coins** (a coin under a part, with an outline, margin,
    metal and bond) rather than override the design's list. To compare
    without a design coin, remove it from the design and add it in a
    scenario.
15. **The results table gains a "Coin / pedestal (W)" column** after "Vias
    (W)"; it is blank for parts with no coin under them. Saved column layouts are not
    affected (the table keeps none).

### Pedestals and the metal base

16. **The base is a copper layer you choose**, not found by itself. Altium
    and KiCad draw an IMS base in different ways (a thick bottom copper
    layer, or a metal "core" ply), so FYTA asks. A base drawn as a dielectric
    ply is not handled: make the stackup's bottom copper layer the base and
    give it the base's thickness on the Stackup tab.
17. **The base's thickness is the stackup's.** There is no separate base
    thickness setting: the Stackup tab already keeps a per-ply thickness in
    the project.
18. **The base is solid over the whole board**, as a scenario's "filled
    layer" is, whatever copper the design draws on it.
19. **A pedestal takes the base's metal**, whatever metal its own row names,
    and **is left out with no metal base** (a MEDIUM Checklist item says so)
    rather than becoming a coin to the far side.
20. **A pedestal's circuit layer** is its *From layer*, else its part's side,
    else the top. Its far end is always the base.
21. **NCAB's pedestal rules**, LOW and dismissable:
    - A: the plies between the circuit layer and the base add up to
      0.08–0.12 mm.
    - B: no pad on the circuit layer (or through-hole pad) within 0.25 mm of
      the pedestal. Pads that touch the pedestal are its own thermal pad and
      are not counted. This checks pads only, not traces or pours. NCAB's
      wording is "pedestal to circuit pad", so pads are what it asks about.
    - D: circuit copper over 3 oz (0.105 mm).
    - E: a base other than 0.8 / 1.0 / 1.2 / 1.5 / 2.0 mm (±0.01 mm).
    - F: a pedestal whose short side is under 0.6 mm.
    - C (the bump) has no geometry in the design: it is in the Help tab only.
    - The coin tips are not applied to pedestals, nor the pedestal rules to
      coins.
22. **IMS dielectrics.** Ventec VT-4B7 (7.0 W/(m·K)) is from Ventec's own data
    sheet. **Kinwong KW-ALS (2.0 W/(m·K)) is from a board maker's materials
    table, not Kinwong's data sheet**, which was not found. Its assumption
    says so. Please confirm the figure with NCAB or Kinwong for the boards
    you build.
23. **Accuracy at the pedestal's edge.** A thin dielectric of 1 W/(m·K) or
    more conducts at the pedestal's edge over the edge nodes' whole area. On
    a coarse mesh that runs the pedestal up to ~2 % cool, falling to 0.2 % on
    a fine one. A part's pads draw the fine mesh round them, so on a real
    board the error is at the small end.
24. **The heat route is still keyed `coin`** in the saved results, with
    "Coin / pedestal" as its column heading.

## Not done

- Coins standing proud of a face.
- Per-coin face finish (emissivity).
- A coin's own holes removing metal.
- A metal base drawn as a dielectric ply, and finding the base by itself.
- Allegro drawing layers.
- Comparison with a measured coin or pedestal board.

