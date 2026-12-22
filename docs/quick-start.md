# FYTA quick-start tutorial

## What FYTA does

FYTA predicts how hot a board runs once it has settled, from its layout and the
heat each part gives off. It answers one question: with this power, in this
air, how hot does each part get, and is that under its limit?

A first run takes four steps: open the design, enter the heat, set the air
around the board, run. Try them first on an example board (**File > Open
Example**) before your own design.

## Step 1: Open your design

1. Choose **File > Open Design…** (Ctrl+O) and pick the board file: Altium
   `.PrjPcb` or `.PcbDoc`, KiCad `.kicad_pcb` or `.kicad_pro`, or Allegro `.brd`.
2. With only Gerber files, use **File > Open Gerber Design…** instead, then
   **File > Import > Pick-and-Place…** so FYTA knows where the parts are.
3. With no layout yet, **File > New Sandbox Board…** makes a plain board of the
   size and layer count you give; draw the hot parts on it in editor mode (press
   **E**, then **P**).

FYTA saves your setup at once in a `.fyta` file beside the design. It never
changes the design itself.

![FYTA launcher](images/quick-start/launcher.png)\
*The launcher: open a design, try an example board, or start a sandbox board.*

## Step 2: Enter the heat each part gives off

On the **Parts** tab, type each warm part's power in watts in its Power column.
`500mW` works too. Parts that stay cool are left at zero. The total for the
board shows at the top right of the tab.

![Parts tab](images/quick-start/parts.png)\
*The Parts tab: one row per part, with its power, package, θ values and Tj max.
The board total is at the top right.*

Enter the heat the part **loses**, not the power it **passes on**. For example:

| Part | Power it passes on | Heat it gives off (the figure to enter) |
| --- | --- | --- |
| MOSFET switching a 24 V, 20 A motor | 480 W | I² × Rds(on) plus switching loss: often 0.5 – 5 W |
| Motor driver IC | Supply voltage × motor current | Its data sheet's power dissipation |
| 5 V linear regulator from 12 V at 0.5 A | 6 W in | (12 − 5) × 0.5 = 3.5 W |
| Current-sense resistor, 5 mΩ at 20 A | | I² × R = 2 W |

There are two other ways to enter power:

- **Supply rails.** Untick *Simple*, then select the part to list its rails
  below the table, each with a voltage and current. FYTA adds them up as heat.
  Tick *Output* on a rail the part feeds, such as a regulator's output or a
  motor, and FYTA takes that power off.
- **Spread power**, under the Parts tab's buttons, puts the combined power of
  many small parts evenly over the board, on top of the parts entered one by
  one.

### Package thermal values

The power sets how hot the board gets. The package values set how much hotter
the chip inside is than the board under it, so FYTA can give each part's
junction temperature.

Pick each hot part's **package** from the library, or type its own values from
the data sheet's thermal table:

| Value | What it is | Where FYTA uses it |
| --- | --- | --- |
| θJB | Junction to board, through the pins | Heat from the chip into the board |
| θJC (top) | Junction to the top of the case | Heat out of the case top to the air or a heatsink |
| θJC (bottom) | Junction to the exposed pad or tab | Replaces θJB when the part has an exposed pad or tab |
| Tj max | Highest allowed junction temperature | The part's limit, for *Budget used* |

- FYTA works out the board and the air itself, so it takes θJB rather than the
  data sheet's θJA.
- A power MOSFET's data sheet usually gives θJC to its drain tab: enter that as
  θJC (bottom).
- Where FYTA has matched the package from the footprint name, confirm it or
  type the part's own values.

## Step 3: Describe how the board is cooled

FYTA starts with a flat board in still 25 °C air, cooled by its own surfaces.
Set what really cools your board:

| What cools it | Where to set it |
| --- | --- |
| Room or cabinet temperature, board flat or upright | Conditions tab, *Surroundings* |
| A fan or moving air | Conditions tab, *Convection*: air speed, or the fan's curve |
| A box around the board | Conditions tab, *Enclosure* |
| A heatsink on a part | Parts tab: select the part, press **Heatsink…** |
| Board or parts bolted to a metal chassis or cold plate | Conditions tab, *Contacts* |

Add every heatsink, chassis contact and airflow your product has, so the model
matches it. On a motor controller the power parts often sit on a heatsink or
against the case.

![Conditions tab, Surroundings page](images/quick-start/conditions-surroundings.png)\
*Conditions tab, Surroundings page: ambient temperature, board orientation and
radiation. The list on the left shows how each page is set.*

![Conditions tab, Convection page](images/quick-start/conditions-convection.png)\
*Conditions tab, Convection page: still air, an air speed, or a fan's curve.*

### Choosing the air model

FYTA can work out how the air cools the board in two ways. Start with
**Correlations (fast)** while you set the board up and try changes, then run
**Solved air (CFD)** to check the figures you keep.

| Air model | How it works | Run time |
| --- | --- | --- |
| Correlations (fast) | Textbook formulas for the cooling of each face, part and heatsink | Seconds |
| Solved air (CFD) | Solves the air's flow and temperature round the board, its parts and the heatsinks' fins on a 3D grid | Seconds to minutes, depending on grid and hardware |

Choose it on the Conditions tab's **Air model** page, or click the air icon
beside **Run**. The results caption names the model that produced them.

For correlations, **Solve on** defaults to **Processor**. On a large
board, try **Graphics card** and compare the time. Both use the same
temperature tolerance. Smaller boards can be slower on the card. The
Run tooltip shows which device solved the board when you request a card.

For solved air, leave **Solve quality** at **Standard** for normal runs.
**Draft (reduced accuracy)** is a preview. Its screening target is a change
of at most 3% of each part's temperature rise on Standard. Larger changes
are possible. Use Standard to check the temperatures and margins you plan
to use. **Fine** uses 20% smaller
target cells and tighter stopping tests. Compare it with Standard to
see how sensitive your result is to the numerical settings. A large
difference deserves investigation. The board mesh has its own quality
setting.

With a current Draft result, use **Analysis → Switch to Standard
and compare**. From Standard, choose **Switch to Fine and compare**.
This saves the new level and runs from rest. The Run tooltip and
Messages show the largest change in kelvin and the largest share of a
temperature rise. Each percentage uses that reading's rise above ambient
in the tighter run. If the air grid missed the board, reduce **Smallest
cell** or use Fine and confirm that the warning clears.

**Automatic** uses a supported NVIDIA graphics card when available.
The results identify the device that completed the air solve. If the
iteration limit is reached before the board settles, check the progress
log and increase the limit before relying on the temperatures.

![Conditions tab, Air model page](images/quick-start/conditions-air-model.png)\
*Conditions tab, Air model page: Correlations (fast) or Solved air (CFD). The
grid settings below apply to solved air.*

## Step 4: Run and read the results

1. Open the **Checklist** tab first. Fix every *High* item, and the *Medium*
   ones that apply to you; each has a **Fix on** button that takes you there.
2. Press **Run** (F5). A window shows the progress and identifies the
   device for solved air.
3. The **Board** tab colours the board by temperature. A flame marks the
   hottest point; hover any spot or part to read its temperature.
4. The **Temperatures** tab lists every part, worst first. *Budget used* over
   100 % means the part is over its limit; 85 % and over is a warning.
5. Under *Where the heat goes*, check that the total power matches what you
   expect the whole board to lose.

![Checklist tab](images/quick-start/checklist.png)\
*The Checklist tab: what is still set to a default, by priority, with a button
to the tab where it is set.*

![Board tab after a run](images/quick-start/board-result.png)\
*The Board tab after a run, coloured by temperature, with the flame on the
hottest point.*

![Temperatures tab](images/quick-start/temperatures.png)\
*The Temperatures tab: each part's junction temperature and budget, each
layer's hottest point, and where the heat goes.*

## Try a change in a scenario

Keep the result you just ran as the **Base design**. To see what a fan
would do on a board in still air, try the following steps.

1. Choose **Scenarios > New scenario…** and name it **Moving air**.
2. In **Conditions**, check that **Editing** shows **Moving air**. Open
   **Convection**, select **Forced (moving air)** and set **Air speed**
   to **2 m/s**. Check the entries in **Changes from base**.
3. Press **Run Scenario** or **F5**. In **Scenarios**, choose a part and
   compare its temperature and margin with the base row. Negative **ΔT**
   means cooling. A negative margin means the part is still too hot.
4. Choose **Compare on Board** to open **Swipe**. Drag the vertical line
   left and right. The base design is on the left and the scenario is on
   the right. Point at the board to read both values at the same spot.
   Open the mode menu at the top left of the canvas. Click **Change** (Δ)
   beside **Temperature** to map the difference, or click a field name
   to see the active scenario alone.
5. To try a lower power as well, select **Moving air** in **Scenarios**,
   choose **Duplicate…** and name the copy. Use the normal **Parts**
   table to change its power, then run the copy. All three runs are
   available together.
6. On Board, open the mode menu. At the bottom under **Compare against**,
   choose **Moving air**. Click **Swipe** beside a field to put Moving air
   on the left and the copy on the right. **Change** shows the copy minus
   Moving air. **Swap** reverses the pair and makes Moving air active.
   Choose **Base design** in the picker to restore the original reference.

Click the design name in the top menu bar to switch between the base and
your scenarios without leaving the current tab. The **Scenarios** row,
**Editing** in Setup, **Temperatures** and **F5** follow that selection.
After a scenario edit, Board shows copper until you run the scenario again.

Click a change to find its field. Use **↺** to inherit the base value again.
Choose **Base design** or click **×** beside the name to return to the
original setup.

## Confirming the setup

A few quick checks confirm the model matches the product before you rely on a
result.

The board's colours show the board itself. A part's junction temperature shows
when you hover the part, and on the **Temperatures** tab. The board temperature
follows the power and the cooling; the junction adds the part's package values
on top.

| Check | What to confirm | Where |
| --- | --- | --- |
| Total power | It matches what the whole board loses. A 500 W motor drive at 95 % efficiency loses about 25 W in all. | Parts tab, top right |
| Each hot part's power | It is the part's own loss, from its data sheet | Parts tab, Power column |
| Units | Values in milliwatts carry their unit, as `350mW` | Parts tab, Power column |
| Parts entered by supply rails | Rails the part feeds are ticked *Output* | Parts tab, Supply rails |
| Spread power | It covers only the small parts not entered one by one | Parts tab, Spread power |
| Package values | θJB and θJC come from the thermal table, and the package is confirmed | Parts tab |
| Cooling | Heatsinks, chassis contacts and airflow match the product | Parts tab, Conditions tab |

A quick estimate gives the board's overall level. A bare board in still air
warms on average by about **400 × total watts ÷ board area in cm²** (°C, both
faces cooling). A 10 × 20 cm board (200 cm²) losing 10 W comes to about 20 °C
over ambient; the hot parts run above that average.

For help with a setup, choose **File > Save Package…** and send the zip to
support. It holds the design and every setting.
