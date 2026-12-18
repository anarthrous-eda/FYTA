# Copper coins and pedestals

Status of copper coin support on `feature/copper-coins`, the decisions taken
along the way that want a review, and a plan for pedestals (metal-base boards).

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
| Docs | Help tab, developer guide, validation | `docs/` |

Validation (docs/validation.md, Copper coins): a bonded coin against
`P t / (k A)` to 0.04 % on both kinds of mesh; a press-fit side wall against
`P R'' / (perimeter × thickness)` to 1–1.6 %; a dense copper-filled via array
converges on the coin over its copper share. Not compared with a measured
coin board.

## Decisions to review

Each one says what was chosen and what the alternative was. Most are easy to
change.

### The model

1. **Full-thickness coins only**, as agreed. A coin runs from the top copper to
   the bottom copper, soldermask plies included (its metal takes each layer's
   whole share of the board's thickness, `_Stack.edge_height_mm`). A coin
   recessed below a face or standing proud of it is not modelled.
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
15. **The results table gains a "Coin (W)" column** after "Vias (W)"; it is
    blank for parts with no coin under them. Saved column layouts are not
    affected (the table keeps none).

## Not done

- Coins recessed below a face or standing proud of it, and partial-depth
  coins (see pedestals below, which need the same thing).
- Per-coin face finish (emissivity).
- A coin's own holes removing metal.
- Allegro drawing layers.
- Comparison with a measured coin board.

## Pedestals (metal-base boards): plan

A pedestal board is an insulated metal substrate (IMS) board: one circuit
copper layer on a thin coated dielectric over a thick metal base. Under a hot
part the base rises through the dielectric as a **pedestal**, so the part's
thermal pad solders straight onto the base's metal. NCAB Group's pedestal
design rules give the geometry:

| | Item | Preferred |
|---|---|---|
| A | Dielectric thickness | 0.1 ± 0.02 mm |
| B | Pedestal to circuit pad | ≥ 0.25 mm |
| C | Bump of pedestal | ≤ 0.03 mm |
| D | Copper thickness | ≤ 3 oz |
| E | Copper base | 0.8 / 1.0 / 1.2 / 1.5 / 2.0 mm |
| F | Smallest pedestal | 0.6 × 0.6 mm |

Copper bases are recommended. An aluminium base without plating is possible.
The dielectric is usually a coating, not an adhesive film.

### What FYTA already has

- A thick bottom "copper" layer behaves as a metal base: a sheet with
  `k t` in plane and half its thickness in the link to the layer above.
- The coin machinery: replacing the dielectric under an outline with metal,
  node by node.

### What it needs

1. **A metal-base layer.** Let one copper layer (the bottom one, normally)
   be marked as the board's base, with its own metal: copper C1100 or
   aluminium 5052 / 6061, from the same sourced list as the coins. Today
   every copper layer uses the one conductor on Conditions › Materials. The
   Stackup tab would show the base and its metal. Altium and KiCad stackups
   for IMS boards name the base differently, so a manual "this layer is the
   base" switch comes first, with detection later.
   - **Hidden sheets in the base**: a 1.5 mm copper base is near-isothermal
     through its thickness (Biot number tiny), so one sheet is enough. An
     aluminium base under a small hot part may want one hidden sheet; the
     same `laminate_sheets` rule can cut it.
2. **Partial-depth coins (spans).** A pedestal is a coin from the circuit
   layer down to the base, not through the whole board. `Coin` gains a span
   (top and bottom copper layer), `CoinBlock.sheet` touches only the layers
   in the span, and `g_gap` only the gaps inside it. The same change gives
   recessed and blind coins in ordinary boards. In the model it is a small
   change; the UI needs a span picker and the 3D walls need the span's depth.
3. **A pedestal from a part.** As a coin from a part: the thermal pad, as
   drawn (the pad is the pedestal's top). `fit = pad`, span = circuit layer
   to base, metal = the base's.
4. **Dielectric.** IMS dielectrics are 1–10 W/(m·K), far above FR-4, so the
   area *around* the pedestal matters too. Add the coated dielectrics to the
   dielectric library with their sources (NCAB suggests a "KW-ALS"
   dielectric; its data sheet needs reading before it goes in).
5. **Checklist rules (NCAB's table)**, LOW, as the coin tips:
   - A: the dielectric between the circuit layer and the base is 0.08–0.12 mm.
   - B: no copper of another net on the circuit layer within 0.25 mm of the
     pedestal's outline (the pad's own clearance ring). This needs the copper
     shapes by net, which the board already has.
   - D: the circuit copper is at most 3 oz (0.105 mm).
   - E: the base is 0.8, 1.0, 1.2, 1.5 or 2.0 mm.
   - F: no pedestal smaller than 0.6 × 0.6 mm.
   - C (the bump) is a process tolerance with no geometry in the design;
     leave it to the Help tab.
6. **Heat routes.** The part's "coin" route covers a pedestal as well; label
   it "Coin / pedestal".
7. **Validation.** The pedestal column against `P t / (k A)` (as the coin);
   a pedestal against the same part on the plain dielectric (the expected
   drop is the dielectric's `t / (k A)`); and a published LED module on a
   pedestal (thermoelectric-separation) board for an end-to-end check,
   if one with enough detail is found.

### Order and size

| Step | Work | Size |
|---|---|---|
| 1 | Coin spans (also gives recessed and blind coins) | small |
| 2 | Metal-base layer and its metal; Stackup tab | medium |
| 3 | Pedestal from a part; scenario "pedestal under a part" | small |
| 4 | IMS dielectrics, sourced | small (reading) |
| 5 | NCAB pedestal rules in the Checklist | small–medium (rule B) |
| 6 | Validation cases and docs | small |

Steps 1 and 3 reuse the coin code almost as it is; step 2 touches the
stackup and the conductor setting, which every board uses, so it needs the
most testing.
