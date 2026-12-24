# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/help_tab.py at commit
# 4999f4b, with FYTA's own help text. AGPL-3.0-or-later; see NOTICE.
"""The Help tab: a reference with one collapsible section per tab.

The layout and styling are FYPA's (``fypa/viewer/tabs/help.py`` at commit
9a991e6, AGPL-3.0-or-later; see NOTICE): a theme-aware style block and a
heading per section that expands or collapses when clicked. The content is
FYTA's.
"""
from __future__ import annotations

from PySide6.QtWidgets import QTextBrowser, QVBoxLayout, QWidget

from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.live_theme import themed_style


def _style() -> str:
    t = _T()
    return (
        "<style>"
        f"  body {{ font-family: Segoe UI, sans-serif; font-size: 11pt;"
        f"         color: {t['fg']}; background-color: {t['bg']}; }}"
        f"  h2 {{ margin-top: 18px; color: {t['fg_strong']};"
        f"       border-bottom: 1px solid {t['border']}; padding-bottom: 2px; }}"
        f"  h3 {{ margin-top: 14px; color: {t['accent']}; }}"
        f"  p, li {{ color: {t['fg']}; }}"
        f"  a {{ color: {t['accent']}; }}"
        f"  table {{ border-collapse: collapse; margin: 6px 0;"
        f"          color: {t['fg']}; background-color: {t['bg']}; }}"
        f"  th, td {{ border: 1px solid {t['border']}; padding: 4px 10px;"
        f"           text-align: left; vertical-align: top; }}"
        f"  th {{ background-color: {t['bg_header']}; color: {t['fg_strong']};"
        f"       font-weight: 600; }}"
        f"  kbd {{ background-color: {t['bg_input']}; color: {t['code']};"
        f"        border: 1px solid {t['border']}; border-radius: 3px;"
        f"        padding: 1px 6px; font-family: Consolas, monospace; font-size: 10pt; }}"
        f"  .muted {{ color: {t['fg_dim']}; }}"
        "</style>"
    )


#: One section per tab, in tab-strip order, then the menus and the command line.
SECTIONS: tuple[tuple[str, str], ...] = (
    ("Getting started", """
<p>FYTA calculates the steady-state temperature of a board and estimates each part’s
junction temperature from its package model. Start with one operating point as your
<b>Base design</b>.
Use <a href="help:Scenarios">Scenarios and Swipe</a> to try a change on the same board.</p>
<ol>
<li><b>Open a design.</b> Choose <i>File &gt; Open Design…</i> (<kbd>Ctrl+O</kbd>) for
Altium (.PrjPcb or .PcbDoc), KiCad (.kicad_pcb or .kicad_pro) or Cadence Allegro (.brd).
For Gerber and drill files choose <i>File &gt; Open Gerber Design…</i>. Before layout,
use <i>File &gt; New Sandbox Board…</i>.</li>
<li><b>Check the heat loads.</b> On <i>Parts</i>, check that <b>Editing</b> shows
<b>Base design</b>. Enter the power each part dissipates and choose its package.</li>
<li><b>Set the cooling.</b> On <i>Conditions</i>, set the ambient temperature, orientation,
airflow and radiation. Check the layers on <i>Stackup</i> and review <i>Checklist</i>
for assumptions that could affect your result.</li>
<li><b>Run the base design.</b> Press <kbd>F5</kbd>. On <i>Board</i>, find the hottest
copper. On <a href="help:Temperatures">Temperatures</a>, check each part’s junction
temperature and margin to its limit.</li>
<li><b>Try one change.</b> In <i>Scenarios</i>, choose <b>New scenario…</b> and name it.
Use the same setup tabs to change a value. Press <b>Run Scenario</b>, select its row
and click <b>Compare on Board</b>. Drag the <a href="help:Board">Swipe divider</a>
across a hot part to compare the base on the left with your change on the right.</li>
</ol>
<p>For the base design and scenarios alike, the progress window shows the stage, elapsed time and solver progress.
<b>Stop</b> takes effect after the current step. Hover over <b>Run</b> for the last run’s
time, hottest point and margins. When the active result is current, the run button turns
grey and <kbd>F5</kbd> is disabled. Hold <kbd>Ctrl</kbd> and click the button to run again.</p>
<p>FYTA saves the base setup and named scenarios as you edit them. For a CAD layout
the project file normally sits beside the design (<kbd>&lt;design&gt;.fyta</kbd>).</p>
<p><b>Versions and sharing.</b> <i>File &gt; Save Project As…</i> (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>S</kbd>)
saves the setup to a <kbd>.fyta</kbd> of your choosing and goes on in it: a version, with
its own last run, while the design stays where it is. <i>Save a Copy…</i> saves a snapshot
and stays in the file you have open. <i>File &gt; Open Design…</i> opens any <kbd>.fyta</kbd>
with its design; if the design has moved, FYTA asks where it is. <i>Save Package…</i> puts
the design, its setup and the files they read (STEP models, pick-and-place, BOM, chassis
model, optionally the last report) in one zip for someone without the design: they unzip
it anywhere, open the <kbd>.fyta</kbd> and press Run (the last run is not in the zip).
<kbd>Ctrl</kbd>+<kbd>S</kbd> saves now and says where.</p>
<p><b>Starting again.</b> <i>File &gt; Open Design (Clean)…</i> (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>L</kbd>,
or the Clean button in the Recent list) opens the design as if FYTA had never seen it: it
reads the design again without the caches, and sets the setup saved beside it aside as
<kbd>&lt;design&gt;.fyta.bak</kbd> (with its last run), so only what the design itself
carries is shown. To bring the setup back, take the <kbd>.bak</kbd> off its name and use
<i>File &gt; Reload Design</i>, which reads the design again but keeps the setup. A
<kbd>.fyta</kbd> saved elsewhere, a Gerber design and a sandbox board keep theirs.</p>
"""),
    ("Board", """
<p>Choose the field to display from the menu beside <b>Edit</b> at the top left of the
board. Before a run only Copper is available. After a run use <kbd>M</kbd> and
<kbd>Shift+M</kbd> to cycle through the fields.</p>
<h3>Compare on Board with Swipe</h3>
<p>In <a href="help:Scenarios">Scenarios</a>, select a scenario you have run. <b>Show on Board</b>
opens the selected temperature map. <b>Compare on Board</b> opens <b>Swipe</b> in 2D.
Open the field menu beside <b>Edit</b>. Each numeric field has a <b>Swipe</b> button
and a <b>Change</b> (Δ) button. Click the field name to show the active scenario alone.
Copper has no numeric comparison.</p>
<p>At the bottom of the menu, <b>Compare against</b> starts on <b>Base design</b>.
Choose another solved scenario with matching layers to compare two alternatives.
The banner names both runs. <b>Swap</b> exchanges them and makes the other scenario
active across tabs. The tables in Scenarios still measure changes from the base.</p>
<ol>
<li>Select a layer and drag the white line or round handle across the part.
The <b>reference is on the left</b> and the <b>active scenario is on the right</b>.
Both sides share the layer, zoom and colour scale. Pan or zoom away from the handle.</li>
<li>Point at the copper to read both values and the difference at that position.
For Temperature, a negative <b>ΔT</b> means cooling. The peaks beside the layer
name can occur in different places.</li>
<li>Select the part in the <b>Parts</b> bar for <b>Base Tj</b> and <b>Scenario Tj</b>.
These are junction temperatures. Without a junction model, check the board readings
under the part instead.</li>
<li>Click <b>Change</b> on the <b>Temperature</b> row to map ΔT across
the layer. On the default scale blue means cooling and red means warming. The star
marks the largest change.</li>
</ol>
<p>Double-click the handle to centre it. With the handle focused, <kbd>Left</kbd> and
<kbd>Right</kbd> move it by 1%, or 10% with <kbd>Shift</kbd>. <kbd>Home</kbd> reveals the
whole active scenario and <kbd>End</kbd> the whole reference. The active design stays selected.</p>
<p><b>View one run.</b> Choose <b>Temperature</b>, <b>Heat flow</b> or another field
to inspect the active scenario alone. Switching to 3D leaves Swipe. Use the design name
in the top menu bar to switch scenarios without leaving Board. Choose <b>Base design</b>
or click <b>×</b> beside the name to return to the original.</p>
<p><b>No divider?</b> A scenario with no current result shows copper. Press <kbd>F5</kbd>
to run it. Swipe needs matching layers in the same order. Different meshes are fine.
For the change map, FYTA interpolates the reference field onto the active mesh.</p>
<h3>Layers and board features</h3>
<p><b>Flip board</b> with the curved arrow at the bottom right, below Home in 3D.
It turns blue when you look from below. The same side stays in view when you
switch between 2D and 3D. With both outer layers visible, an outer selection
follows the face you turn to. An inner layer stays selected.</p>
<p>The sidebar's <b>Physical layers</b>, <b>Board Features</b>, <b>Surroundings</b> and <b>3D models</b> sections
collapse and expand when their title is clicked (the arrow beside it shows which); each is
remembered across launches.</p>
<p><b>Physical layers</b> (as in FYSA): each row's eye shows or hides the layer's copper
(Shift+click: only this layer; again: the rest), the transparency button fades it a
quarter at a click, and the wire-mesh / solid button draws it as its copper outline
instead of filled. In 2D the other layers lie behind the active layer, as seen from
it, nearest in front: an outlined layer shows where the active layer has no surface (its
gaps, with <b>Copper only</b>), and once the active layer is faded every shown layer shows
through it, a solid one with its own colouring and its copper outlined in its colour, down
to the first that is not faded. Click a row to make that layer the active one (a hidden layer is
shown as well); click the active row
again, or hide it, to clear it, and the view follows the topmost shown layer. Before a run every
shown layer's copper is drawn in its colour, the active one on top. After a run the 2D
view colours the active layer by the Mode quantity, with the other shown layers as
outlines in their colours; in 3D every shown layer is coloured, and the active one
carries the outlines and the peak marker. The <i>All layers</i> row sets every layer at once. A
hidden top or bottom layer hides the part bodies standing on it. These settings are kept
in the project file.</p>
<p><b>Board Features</b> (as in FYPA): what else the board carries - <i>Pads</i>, the
<i>Overlay</i> (silkscreen), the <i>Solder mask</i> (its openings: what the design draws on
the mask layer, and the pads and untented vias it leaves bare, each grown by its mask
expansion; a Gerber design's mask file as drawn), <i>Designators</i>, <i>Vias</i>, <i>Plated TH</i> (component
holes), <i>Non Plated TH</i> (mounting holes), the <i>Board outline</i>, the <i>Copper
outline</i> and the <i>Component outline</i>; a row shows only when the design has that
feature. The component outline draws each part on the active layer's side outlined and
hatched in its status colour (the legend's), so its row has no swatch; with its eye off only
the part you pick is drawn, and its transparency fades the rest. The copper outline is the
edge of the active layer's copper, near-black, in every view (the Copper view too). On a board with dense copper these lines merge into dark blocks when
zoomed out and hide the colours under them: turn its eye off, or fade it with its
transparency button, to see them. Each row's eye shows or hides it, following the Physical
layers: a Top or Bottom feature shows while the copper layer on its side is shown, and a via
or plated hole where it reaches a shown layer (in 2D, the active layer); the board outline and
the mounting holes, on no copper layer, and the component outline whenever their eye is on. The swatch picks its colour, the transparency button fades it a quarter
at a click, and the wire-mesh / solid button draws pads, overlay and holes as outlines. The
split button gives Pads, Overlay, Solder mask and Designators separate <i>Top</i> and <i>Bottom</i> rows;
merged, the bottom side keeps a darker colour of its own. With more than one kind of via the
arrow on the Vias row lists them (through, blind, buried, micro) with their counts, each with
its own eye and colour (the Vias row's eye is half open while they differ); while a scenario that adds vias is shown, <i>Added by scenario</i>
has a row of its own. In 2D the features draw over the heatmap, the side farther from the
active layer first. In 3D they sit just off the board's outer faces, and the vias and plated
holes are the tubes (coloured by temperature in the Temperature and Change views). The relief
view keeps only the vias, holes and the board, copper and component outlines. These settings are kept in the project
file.</p>
<p><b>Surroundings</b>: what is round the board rather than on it. The <i>Air region</i> is
the box of air round the board: with an enclosure (Conditions tab) the air inside its walls,
in open air how far round the board the air will be solved. It is placed by its clearances
from the board, never by a second origin, so it moves with the board; the enclosure's
length, width and height and the board's standoff on the Conditions tab are this same box
seen from outside, and typing them there moves it. In 2D it is drawn as its outline, in 3D
as its twelve edges and, when its row is solid, faint faces. <i>Gravity</i> is an arrow
beside it pointing down: in 3D always, in 2D only for a vertical board (a flat board's down
points into the screen). <i>Air slice</i>, after a run with solved air (Conditions: Air
model), shows in 3D the air's temperature on a level plane at the height you type over the
board's top face (negative: under the bottom face), on the board's colour scale. <i>Air
velocity</i>, after a run with solved air, shows the velocity across a section or through
the volume. Click the arrow on the canvas or press <kbd>A</kbd> to toggle it.
Hover over the arrow and click the cog below it for settings. Click outside or press
<kbd>Esc</kbd> to close. Right-click the arrow to switch displays. In a narrow view,
choose <i>Air velocity settings</i> from the canvas menu.</p>
<p><i>Grid</i> keeps regular spacing. <i>Adaptive</i> favours faster air and bends.
<i>Streamlines</i> follows the velocity within the selected plane, or all three
components in the volume. Clear <i>Show paths</i> for arrowheads alone.
<i>Animate</i> moves them along the paths to show direction. Motion is illustrative.
<i>Magnitude</i> uses the <i>Air speed</i> colours. Drag the ends of that scale to
change the range used for colour, length and the minimum speed filter. Choose
<i>Uniform</i> length for direction, <i>Proportional</i> for speed or <i>Square root</i>
to bring out slower air. Click a changed slider value to reset it, or <i>Reset</i>
to restore the panel defaults while keeping the selected display.</p>
<p>Use the <i>Air velocity</i> row in <i>Surroundings</i> for the section and spacing.
Choose <i>Level</i> at a height above the top face, <i>Upright X</i> or <i>Upright Y</i>
at an offset from the board's middle, or <i>3D</i> for the whole air region.
The plan view always shows the horizontal velocity on the level section. Click the sliders beside
<i>Air velocity</i> to set the spacing along the axes in use (5 mm by default).
Click the button again or click outside to close. Press <kbd>Esc</kbd> to cancel.
Reduce the spacing on an axis to see finer detail along it. The cog's Density control
adjusts all axes together. Adaptive and Streamlines vary the spacing with the flow
and spread the arrows out in large regions. Grid uses the specified distances at
density 30, widening them when necessary to limit the number of arrows. The
<i>Air speed</i> scale's title gives the actual Grid spacing.
For Grid and Adaptive in the 3D view, use Settings &gt; Appearance &gt;
<i>Air velocity arrows</i> to choose <i>Flat</i> arrows or solid <i>3D</i> arrows
with a shaded cone for the head. Each row has an eye, a colour, transparency, and
(the region) wire or solid. Edit the region in editor
mode (below). These settings are kept in the project file.</p>
<table>
<tr><th>Mode</th><th>Meaning</th></tr>
<tr><td>Temperature</td><td>The board's temperature at the layer (°C), the copper and the
laminate between it, linear across each triangle as the model assumes. The parts' own
temperatures (junction, case) are not on this scale: see the <i>Parts</i> bar and the
<i>Temperatures</i> tab.</td></tr>
<tr><td>Heat flow</td><td>In-plane heat flow per unit width (W/m), the sheet conductance
times the temperature gradient: it shows the paths heat takes.</td></tr>
<tr><td>Power density</td><td>Where heat enters the layer (W/m²).</td></tr>
<tr><td>Air temperature</td><td>The air over the layer's nearer face (°C), where moving air
warms along the board (Conditions); the ambient everywhere otherwise. Shows which parts sit
in another's warm air. Faint lines mark the air's paths (the <i>Air paths</i> legend row).
</td></tr>
<tr><td>Convection coefficient</td><td>The coefficient off the layer's nearer face (W/m²K):
the leading edge's high values with a local coefficient, the wakes behind tall parts, and
0 where the face is covered (parts, contacts). Radiation is not included.</td></tr>
<tr><td>Copper</td><td>The board as before a run: every shown layer's copper in its
Physical layers colour, the active one on top.</td></tr>
</table>
<p>The colour scale sits on the board's bottom-left corner; drag its end handles to
narrow the range, or double-click a handle to type its value: the Min stays at or above
the bottom of the scale and below the Max, the Max above the Min and at or below the top
(the <i>Colour scale</i> box in the sidebar picks the scheme). The legend at the top right names the markers and the outline colours in
use; click a row to hide or show those marks. The vias, holes and board outline are not in
the legend: <i>Board Features</i> shows and colours them.</p>
<p>A <b>flame</b> marks the hottest point (in the Air temperature view, the warmest
air): in 2D, that of the layer on screen; in 3D, that of all the layers shown, on the
layer where it is, whichever layer is active. The legend names the layer when the flame
is not the whole board's. A <b>star</b> marks the largest change in the change view and the highest
coefficient in the Convection coefficient view. A red up triangle (<i>Heat
load</i>) sits on each part that dissipates power, and a blue down triangle
(<i>Heatsink</i>) on each heatsink, before a run as well as after; they show on the parts
of the active layer (in editor mode, of the side being edited). Hovering a part reads what
it dissipates and, after a run, what it gives its heatsink (and, for a sink on several
parts, what the sink takes in all); hovering a chassis contact reads what it takes out, and
hovering a copper coin names it.
After a run, in the Temperature view, hovering a part also reads its <b>junction</b> and
<b>case</b> temperatures after the board temperature under the cursor, when the part has a
junction model, and hovering a heatsink, anywhere inside its outline, reads the
<b>heatsink</b>'s temperature (named by the part it is on where the cursor is off that
part). Each is one value for the whole part or sink, so only the board temperature
changes as the cursor moves across it. In the change view they read their change from
the design. A part's own values sit in square brackets after its name, as in
<i>part U1 [junction … · case … · dissipates …]</i>. In 3D, with the part bodies shown, the readout reads the body or heatsink the
cursor is actually on, seen from any angle: a tall heatsink in front of the board takes
the hover, and the position and board temperature are read below the point on it under
the cursor. A body or heatsink hidden by the board, or made fainter than half opacity
in the 3D models panel, lets the cursor through to the board.
Hold <kbd>Shift</kbd> over the board (2D, outside editor mode; as in FYPA) to anchor a
thin white line at the cursor: while Shift is held the readout adds the cursor's offset
from there (dx, dy) and the difference (Δ) of the Mode quantity at the cursor from its value
there, temperatures in the unit chosen in the settings. Release Shift to clear it.
The outlines of parts with a power are
coloured by their status: red over the limit, amber over 85 % of the budget, green
within, grey without a junction model. Click a part (or pick it in the <i>Parts</i> bar)
to find it. A part clicked on the board also opens its <b>details</b> on the right, read
only: its part number, position, power, package, θ values, Tj max, body and heatsink.
With <b>Base design</b> active, its <i>Edit</i> button, <kbd>E</kbd> or the pencil button
opens editor mode with the part selected. To try a different power or package in a
scenario, edit the part on <i>Parts</i>.
Clicking bare board or <kbd>Esc</kbd> closes it.</p>
<p><b>Find a part</b> (<kbd>Ctrl+F</kbd>, or View &gt; Find part…; on the Board tab, in
editor mode or out of it): type a designator or a part number in the bar that opens
above the board and press <kbd>Enter</kbd>. The part found is selected exactly as if you
had clicked it: highlighted with its details shown, or in editor mode made the selection,
which first asks about edits not yet applied to the part you are leaving (<i>Cancel</i>
stays on it). Unlike a click, Find also reaches a part on the other side of the board,
and makes that side the active layer. Nothing is selected while you type; the bar says
how many parts match. <kbd>Enter</kbd> again (or <kbd>F3</kbd>, or the down arrow) goes to
the next match and <kbd>Shift+Enter</kbd> (<kbd>Shift+F3</kbd>, the up arrow) to the one
before; a designator that is exactly what you typed comes first, so <i>R1</i> lands on R1
before R10. Letter case does not matter. <b>*</b> stands for any run of characters and
<b>?</b> for any one, and then the whole designator or part number has to match
(<i>U1*</i>); commas separate several (<i>R1, R5, C3</i>). <i>Zoom to</i> also frames the
part found; it is remembered, and greyed in the 3D view, where Find selects without
moving the camera. <kbd>Esc</kbd> closes the bar and leaves the part selected.</p>
<p><i>View &gt; Board origin</i> marks the board origin (0 mm, 0 mm), the design's user
origin that every coordinate shown is measured from, with a circle and cross. It is
remembered for the next launch.</p>
<p><i>View &gt; Scale bar</i> shows a bar at the bottom of the 2D board view with its
length above it, to judge the size of things by. The length is always a round 1, 2 or 5
(0.5 mm, 1 mm, 2 mm, 5 mm, 10 mm and so on; µm below 0.1 mm; mil, then inches, in
imperial units) and changes as you zoom. It is not drawn in 3D, where a tilted board
has no single scale. It is on by default and remembered.</p>
<p><i>View &gt; Show Mesh</i> draws the thermal mesh, the triangles the board is solved
on, over the picture as a fine dark wireframe, as FYPA does, so you can judge how finely
each place is meshed: the triangles follow the copper's edges (on a dense board only
those of the hot parts) and are kept small round the hot parts. It is there after a run (greyed out
before one, when there is no mesh yet) and not in relief, and it is not remembered; click
<i>Hide Mesh</i> to take it away again. With <i>Copper only</i> the Copper view draws no
board, so no mesh, and the other views show the triangles cut to the copper's edges.</p>
<p><b>Relief</b> (3D only, after a run; <kbd>Z</kbd> cycles it, and from 2D switches to 3D):
each point of the board is raised by its value on the colour scale, so a hotspot is a
peak and the slopes show how fast heat spreads. <i>Per layer</i> raises each layer from
its own plane; <i>Ignoring layers</i> raises every layer from one base, so height is the
value alone, and <i>Show relief axis</i> stands a ruler beside the board that reads a
height as a value. The height follows the colour scale (narrowing Min / Max clips the
peaks); <i>Relief height</i> sets how tall the top of the scale is, as a share of the
board's larger side. Use <i>Reset to 25%</i> to restore the default height.
In the change view no change is half way up. Hovering reads the
surface under the cursor. Before a run there is no heatmap to raise, so the Relief list
and the toolbar's relief button are hidden and <kbd>Z</kbd> does nothing. As in FYPA,
which the relief view comes from.</p>
<p>With <b>moving air</b>, cyan arrows inside the board's leading edge show the way it
flows, and the duct's walls when the air is a volume or a fan's (the <i>Air flow</i> legend
row hides them). <i>View &gt; Animate Air Flow</i> sets particles drifting along it,
coloured by the air's temperature. Chassis contacts are outlined in green and copper coins
in a bright copper (in 3D, a block through the board).</p>
<p>Expand <b>3D models</b> &gt; <b>Part bodies</b> to see which fitted parts have
a body defined for the current design or scenario. You can check this list in 2D
before a run. The temperature column fills in after the run.</p>
<p>To see the bodies on the board in 3D, use <kbd>Shift+Z</kbd>, View &gt; Part Bodies
in 3D, or the chip button above the board. Each body uses its STEP model or its
outline extruded to its height. Bodies are grey until you run the design and
select <b>Temperature</b>. Heatsinks are hidden in the relief.
<b>View &gt; Model Colours</b> draws a STEP model in the colours its file
gives it (a black package, silver leads) wherever the body is not coloured by its
temperature; off, bodies are plain grey. A model whose file has no colours stays grey.
Remembered.</p>
<p><b>View &gt; Realistic Board</b> (<kbd>R</kbd>, or the board button above the board) draws
the board as it is made: the solder mask over the copper, which shows through it as a
lighter, raised trace; bare copper in its finish where the mask is open; the laminate in an
opening with no copper; the silkscreen and its texts; and the drilled holes, dark (a tented
via's under the mask). The board is lit as it would catch the light, so the gold glints as
you turn it in 3D. The menu entry, toolbar button and shortcut are available in the Copper
view, including before a run. In 2D it shows the face nearer the active layer. In
3D the board is one solid of its true thickness, so the Layer spacing slider is hidden.
Use <b>Board Features</b> to change the visible faces. Hide <i>Solder mask</i> to see the
underlying copper and laminate, or split its row to remove the coating on just one face.
<i>Overlay</i> controls printed lines and text. <i>Designators</i> controls references
separately. Only drills that reach a face appear there.</p>
<p>Each design remembers its Realistic Board feature settings separately from the layer
and result views. <b>Settings &gt; Appearance</b> supplies the default mask, finish and
silkscreen colours. Pick a swatch in Board Features to override a colour for this design.</p>
<p>The <b>canvas controls</b> show the current view. The square and cube switch between
2D and 3D. In Copper, the offset layers and finished board switch between the layer and
realistic views. In 3D, use the peaks for relief, the chip for part bodies and the sight
lines for projection. Parallel lines mean orthographic. Click <i>Fit</i> to frame the board.
When space is tight, the ellipsis opens the remaining controls.</p>
<p>For Temperature and its comparisons, <b>Isotherms</b> draws ten equally spaced levels
on the active solid layer. The same lines follow its surface in 3D, including relief.
Turn off Copper only to see them. In 2D, <b>Callouts</b> labels up to twelve heat loads.</p>
<p>To show button names, tick <i>Show toolbar captions</i> in
<b>Settings &gt; Appearance</b>.</p>
<p>The white line on the colour scale follows the cursor. Hold <kbd>Shift</kbd> and drag
on the scale to pin a reading. Right-click to release it.</p>
<p>Click the <b>Parts</b> bar below the board to open or close the table of heat loads.
After a run it includes temperatures, margins and the share of each thermal budget used.
Click a row to highlight the part. Double-click to frame it in 2D.</p>
<p><b>Standard 3D views</b> (View &gt; Standard 3D Views) turn the board to face you from
the top, bottom, front, back, left or right, or from the front right at an isometric
angle, and frame it (<kbd>Ctrl+1</kbd> to <kbd>Ctrl+7</kbd>; from 2D they switch to 3D
first). The bottom view turns the board over left to right, as Altium and KiCad do.
The <b>view cube</b> at the bottom right in 3D turns with the board: click a face for
that view, near an edge to look along it, near a corner to look from it (top front right
is the isometric view), or the house for the default view (as <kbd>0</kbd>). Its edges
show the board's axes, X red, Y green and Z blue: the three thick ones leave the ringed
origin corner (left, front, bottom) and end at the corners lettered X, Y and Z.
<b>View &gt; Orthographic 3D</b> draws 3D without perspective, so near and far parts are
the same size and a side view reads as a true elevation of the stack. Remembered.</p>
<p><b>Editor mode</b> (<kbd>E</kbd>, or the pencil button at the top left of the board,
as in FYPA): a grid follows the board plane in 2D and 3D, and every part is outlined
(parts without a power, and placed parts at any time, in grey).</p>
<ul>
<li><b>Place Part</b> (<kbd>P</kbd>, the rectangle button): drag a rectangle on the board.
It becomes a part (PP1, PP2, …) on the side shown (the bottom layer shown: the bottom;
otherwise the top). Its pads are the copper under it, and the largest piece of that
copper is its exposed pad when it is clearly the largest, so a part placed over a
thermal pad works like a QFN. Drag a placed part to move it.</li>
<li><b>Snap to grid</b> (the grid button under the editor's tools, or <kbd>G</kbd>; on
at start): while you draw a part its corners go to grid points 1 mm apart (at first)
measured from the board origin, and dragging a placed part moves it in whole grid
steps, so a part on the grid stays on it. The grid is drawn over the board in thin lines
while you place or drag, every fifth a little brighter, with coarser multiples shown
when zoomed out, and a box beside the cursor gives the point, the size being drawn or
the part's new centre. Hold <kbd>Ctrl</kbd> to draw or move freely for as long as it is
held. <kbd>G</kbd> turns snapping on or off. <kbd>Ctrl+G</kbd> (or
<b>View &gt; Placement Grid…</b>, or a right-click on the button) turns the grid on or
off and sets its spacing: round values in the units shown (0.1 to 5 mm, or 5 to 100
mil), or any other typed, with a unit if you like (<i>20mil</i>). Remembered, and in
exported settings. Typed positions in the panel are never rounded to the grid.</li>
<li><b>Click a part</b> (any part, placed or from the design) to open its panel on the
right: power, package, θ values, Tj max, its body's height and standoff, and a
<b>STEP model</b> for its body. The model's origin goes at the part's centre with z up
from the board; offset and rotate it there. When the design already has a 3D model (or
an extruded 3D body) for the part, the panel says so and shows its height and standoff
locked, as they come from the model; the STEP model field then reads <i>Replace
with</i>, for a model to use instead. Offset and rotate open only with a STEP model
chosen there, and a chosen model locks the height and standoff too. A design part keeps the design's position;
a placed part's position, size and side can be edited, or the part deleted.</li>
<li><b>Select several parts</b>: drag a box on bare board round them. Drag it
<b>upward</b> (start below where you finish) and a part is taken only when all of it is
inside the box; drag it <b>downward</b> (start above where you finish) and every part the
box touches is taken. <kbd>Shift</kbd>+drag or
<kbd>Shift</kbd>+click adds parts, <kbd>Ctrl</kbd>+drag or <kbd>Ctrl</kbd>+click adds or
takes them away. The panel shows the values they share (power, package, θ values, Tj max,
body height and standoff), with <b>*</b> in a field where they differ. <i>Apply to N</i>
writes only the fields you edit to every selected part, so typing one power gives each of
them that power; fields left on <b>*</b> are not touched.</li>
<li><b>The air region</b> (the box of air round the board, see <i>Surroundings</i>): click
one of its walls in the 2D view (or one of its edges in 3D) to select it (it turns yellow)
and open its panel. Out of editor mode the panel shows its values read only, as a part's,
with <i>Edit</i> (or <kbd>E</kbd>) into editor mode with it still selected. In editor mode
the panel holds its form: its six
<b>clearances</b> from the board (left and right from the board's lowest and highest x,
front and back from its lowest and highest y, above from the top face, below from the bottom
face), its <b>size</b> along x, y and z (typing a size keeps the two clearances on that axis
in their ratio), each <b>face</b> for the solved air (the correlations' box has walls all
round): a <i>Wall</i> (at the box's inside temperature, or the ambient in open air),
<i>Open to the room</i>, <i>Air in</i>, an <i>Insulated wall</i> (no heat through it: an
insulated cover), or, over the parts, <i>Next board (a stack)</i>: an identical board one
pitch away, as in a card cage, whose back face is this board's own, so one board stands for
the middle of a stack (set the clearance above to the gap between the boards and the one
below to 0), and the
<b>snap</b> step. Drag a wall in 2D to move it; in 3D each face has a square handle at its
centre to drag it along its own axis, outlined in that axis's colour (x red, y green, z blue,
as the view cube). While you drag, the wall's clearance from the board and the region's size
along that axis show beside the cursor. Dragged walls land on the snap grid (editor mode draws
its grid on the step; the sides on multiples of the step from the board's origin, the top
and floor by their clearance); hold <kbd>Alt</kbd> to place one freely. A wall cannot be
dragged past the board. <i>Reset</i> forgets the region's own size, so the Conditions tab's
box places it again.</li>
</ul>
<p>Placed parts and every value are kept in the project file, never in the design.</p>
<p>Board shortcuts include <kbd>Home</kbd> to fit the board (when the Swipe handle
has focus, Home reveals the scenario), <kbd>2</kbd> / <kbd>3</kbd> 2D / 3D, <kbd>0</kbd> reset
3D, <kbd>Ctrl+1</kbd> to <kbd>Ctrl+7</kbd> top, bottom, front, back, left, right,
isometric, <kbd>Z</kbd> relief, <kbd>Shift+Z</kbd> part bodies, <kbd>M</kbd> / <kbd>Shift+M</kbd> next / previous mode,
<kbd>E</kbd> editor mode, <kbd>P</kbd> place a part, <kbd>G</kbd> snap to grid on / off, <kbd>Ctrl+G</kbd> placement grid,
<kbd>B</kbd> sidebar,
<kbd>Shift+B</kbd> editor panel, <kbd>T</kbd> cursor tooltip,
<kbd>Ctrl+F</kbd> find a part, <kbd>F3</kbd> / <kbd>Shift+F3</kbd> next / previous match,
<kbd>F5</kbd> run the active design or scenario, <kbd>Esc</kbd> close Find, then clear
the highlight. In 3D, <i>Layer spacing</i>
starts at 1×, the stackup's true overall thickness. The copper layers are spaced evenly
through it. Raise the slider to separate them by up to 100×. Part bodies keep their true
height. The slider is hidden for the realistic board and the ignoring-layers relief.</p>
"""),
    ("Gerber and pick-and-place", """
<p><b>File &gt; Open Gerber Design…</b> makes a design from Gerber and drill files, as
FYPA does: pick the files, check each one's layer (from its X2 file function, a
<kbd>.gbrjob</kbd> job file, or its name) and the stackup. On Save, FYTA reads the files
first, with its progress in the window; only when they read cleanly does it write the
<kbd>.fyta</kbd> design, which then opens like any other. If they don't, the window stays
open so you can fix the files or their roles. It is on the launcher's File menu too.</p>
<p>Gerber X2 attributes give the pads their nets and parts (<kbd>.N</kbd>, <kbd>.C</kbd>,
<kbd>.P</kbd>); X3 component layers give each part's position, rotation, footprint,
manufacturer part number and height (a body with an assumed gap); a job file gives the
stackup and the board thickness. Plain Gerbers have copper but no parts: place them in
editor mode, or import a pick-and-place file. The silkscreen (<i>Top Silk</i>, <i>Bottom
Silk</i>) and solder mask (<i>Top Mask</i>, <i>Bottom Mask</i>) files are read for the
board's look: the Overlay and Solder mask rows of Board Features and the realistic board.</p>
<p><b>File &gt; Import &gt; Pick-and-Place…</b> reads an Altium, KiCad (.pos) or Eagle (.mnt)
placement file, or any CSV with designator, X, Y, rotation and side columns, and
optionally a BOM (values, manufacturer part numbers for Auto Setup). Each part the
design lacks becomes a placed part: its size is its package's when the footprint names
one in the library (otherwise 3 x 3 mm, to set in the editor), and its pads are the
copper under it. If the file's frame does not match the board, FYTA tries Y mirrored and
moved onto the board, and says which it used.</p>
"""),
    ("Allegro boards", """
<p><b>File &gt; Open Design…</b> also opens a Cadence Allegro board file (<kbd>.brd</kbd>,
Allegro 16.0 to 17.5) directly, with no Allegro or KiCad install. Files from Allegro 18.0
and later, and from before 16.0, are refused with a message naming the version; save
such a board as 17.x in Allegro, or export Gerbers and use Open Gerber Design. Eagle also
uses <kbd>.brd</kbd>: FYTA tells the two apart from the file's first bytes.</p>
<p>The board's copper layers and their names, nets, parts with their pads, tracks, vias
(blind and buried ones keep their span), copper shapes and the outline are read. Each
part's value, device type and part number come in as its parameters when the board
has them. There is no schematic, so the CAD-parameter route of Setup is not offered.</p>
<p><b>Plane layers.</b> Allegro stores a negative plane as its outline only; FYTA cuts
each pad's and via's antipad out of the plane where they are on another net, and joins
pads of the plane's own net to it solidly (the thermal-relief spokes are not drawn).</p>
<p><b>Stackup.</b> The file's layer thicknesses and materials are not read yet, so the
board opens with FYTA's default stackup (1 oz copper, 1.6 mm board), as a Gerber design
does. Set the real one on the <i>Stackup</i> tab. 3D models are not in the file either:
parts get their bodies the usual way.</p>
<p>Not affiliated with or endorsed by Cadence. Allegro is a trademark of Cadence Design
Systems.</p>
"""),
    ("Sandbox boards", """
<p><b>File &gt; New Sandbox Board…</b> (or the launcher's <i>Sandbox</i> card) makes a
board in FYTA, for a first look before there is a layout. Its window has three tabs:</p>
<ul>
<li><b>Board</b>: the outline (a rectangle, one with rounded corners, or a polygon typed
one <kbd>x, y</kbd> corner a line), its size, and mounting holes cut out of it.</li>
<li><b>Stackup</b>: a standard 1.6 mm FR-4 stackup (2, 4, 6 or 8 layers), any row
changed: each copper layer's name, its copper, the dielectric below it, and whether it is
<i>Solid</i> (copper over the whole board, as a plane or a pour), <i>Partial</i> (a routed
layer: copper over the board at its coverage's share of copper's conductivity; about
20 - 40 % for signals) or <i>Bare</i> (no copper modelled). Add Layer and Remove Layer
change the count; the soldermask covers both faces.</li>
<li><b>Copper</b>: the copper each placed part stands on, its body grown by a margin (1 mm
to begin with: its pads and the copper round them), and pours: copper rectangles on a
layer.</li>
</ul>
<p>FYTA saves the board as a <kbd>.fyta</kbd>: the file is the design, and the setup is
kept in it as with a Gerber design. It opens in editor mode: draw each part with <i>Place
Part</i> (P), enter its power and package, and run; <i>Place Copper</i> (C) draws a pour on
the layer shown. A pick-and-place file can place the parts instead (File &gt; Import
Pick-and-Place…). <b>File &gt; Edit Sandbox Board…</b> changes it all later; the parts,
conditions and scenarios stay, and the Stackup tab's thickness changes are written into the
board. A smaller board can leave parts off it: FYTA says which.</p>
<p>The copper is idealised: tracks, the pads' own shapes, pour gaps and vias are left out,
and a partial layer's pours and part copper conduct at its coverage too. A part on a bare
layer without copper under it reaches the copper below only through the laminate, so it
reads hot. A solid outer layer can spread the heat further.</p>
<p>On the <i>Sandbox board (4-layer)</i> example, run the base, then open
<a href="help:Scenarios">Scenarios</a>. Run <b>Top layer poured</b> and
<b>Vias under U2</b> separately. Set <b>Compare part</b> to U2. Click
<b>Compare on Board</b> and swipe across the regulator. Switch between the two
scenarios in the top menu bar to see which also cools U1. Return to <b>Base design</b>
before editing the sandbox itself.</p>
"""),
    ("Checklist", """
<p>What the design still needs before its results mean much: parts with no power, hot
parts with no package model, packages guessed from footprint names, junction limits
taken from the library's example parts, laminate materials assumed, conditions left at
their defaults, via plating assumed. <b>High</b>: no meaningful result until it is
done. <b>Medium</b>: computed on a default that often matters. <b>Low</b>: a refinement.
<i>Fix on</i> opens the tab where it is set; an item you accept can be dismissed.</p>
"""),
    ("Parts", """
<p>Check <b>Editing</b> before changing a part. Choose <b>Base design</b> for the
reference or choose a <a href="help:Scenarios">scenario</a> to try a different power,
supply rail, package or heatsink. Type the power in watts (<kbd>500mW</kbd> also
works), choose a package or enter θJC, θJB and Tj max from the data sheet.</p>
<p>Grey italics indicate a value from the design or library. Hover to see where it came
from. In the base design, clear an edited cell to recover that value. In a scenario,
use <b>↺</b> in <b>Changes from base</b> to inherit the base value again.</p>
<p><b>Power multiplier</b> in a scenario scales all part powers and the spread power.
Imported copper heating scales with the square of this factor. Leave the multiplier
at ×1 when you only want to change one part.</p>
<p>FYTA reads the design parameters <kbd>FYTA_POWER</kbd>, <kbd>FYTA_THETA_JC</kbd>,
<kbd>FYTA_THETA_JB</kbd>, <kbd>FYTA_TJ_MAX</kbd> and <kbd>FYTA_PACKAGE</kbd>.
The older names starting with <kbd>HETA_</kbd> also work.</p>
<p><b>Package models.</b> A part with θJC and θJB is a two-resistor model (JEDEC
JESD15-3): a junction node joined to the board under its pads through θJB and to its
top surface through θJC, which convects and radiates. Without them FYTA falls back to
a default: the part's pads are tied to a node of its own by 1 K/W in all (shared by pad
area), and its heat goes in there. Every part conducts between its own pads (a die and
its balls, a resistor's ceramic), so the heat leaves by the pads with the best copper
behind them rather than a fixed share through each. 1 K/W is not a measured value; it
is low enough that the pads run close to one temperature. Only the board temperature
under the pads is known, and the Model column says <i>FEM + pad tie</i>.</p>
<p><b>Validation examples.</b> <i>File > Open Example > Validation: …</i> opens boards
FYTA was checked against published measurements, each set up as it was measured, with
a README of the measured values in its folder: a PQFP on the SEMI test board (still air,
and a wind tunnel with scenarios for 1 and 4 m/s), fifteen PQFPs on one board, one board
of a vented eight-board module, and the JEDEC high-k test board. Keep the measured
setup as the base and run an alternative in <i>Scenarios</i>. The ΔT column compares
the two predictions. Use the README to check each one against the measurement. The validation
report (docs/validation-report.md) gives FYTA's results and the reasons for the
differences.</p>
<p>The library holds one example part per package, each value taken from that part's
data sheet (the source is in the tooltip and in <kbd>fyta/data/packages.json</kbd>). A
different part in the same package can differ widely: prefer your part's own data sheet.
Data-sheet θJB and θJC are measured on JEDEC test boards; on your board the real values
differ, which is why the two-resistor model is typically good to 10-30 %.</p>
<p><b>Exposed pads.</b> When a package has a θJC(bottom) and its footprint has an exposed
pad or tab (one pad several times larger than the rest), the junction is joined to that
pad through θJC(bottom) instead of to all its pads through θJB; the Model column says
<i>FEM + 2R (exposed pad)</i>. On a JEDEC test board this matched the data sheets' θJA
better for the PowerPAD and QFN packages checked (docs/validation.md). A scenario can
turn it off.</p>
<p><b>Heat margin.</b> A part's heat enters the board through its pads (or its exposed
pad). A part placed by hand in Editor mode has no real pads, only the copper under its
rectangle, so it can be given a <i>Heat margin</i> instead (in the editor panel): its
heat is then spread evenly over its rectangle inset by that margin on every side, so a
10 x 10 mm part with 2 mm puts its heat over the central 6 x 6 mm, roughly where the die
sits. 0 uses the whole rectangle. Parts from the design do not take a margin. Nor does a
placed part with θJC and θJB: it keeps its heat on its pads, since θJB is measured
from the junction to the board through the leads, balls or exposed pad.
A part with no pads on the board (a placed part over bare laminate) is spread over its
whole body rather than put in at one point. The spread area is an assumption, not
validated against measurement.</p>
<p><b>Spread power</b> (the "peanut butter"). Enter the main hot parts one by one and the
rest of the parts as one figure, their power added up, in <i>Spread power</i> under the
Parts tab's buttons (or in editor mode's panel with no part selected). It comes on top of
the parts' own power and goes into the outer copper of the board: <i>evenly over the
board</i> (the default), or <i>over the parts with no power</i>, each part's body taking
its share by its area, which puts the heat where those parts are. <i>Side</i> splits it
between the top and the bottom by the area of the parts with no power on each (the
default), half each, or puts it all on one side. The summary beside the buttons adds it
to the parts' total. A row named OTHER, MISC or REST in an imported sheet sets it (the
names are in Settings &gt; Part import); a scenario can change it, and its power
multiplier scales it with the parts. A spread is a smear: the hot spots of the parts it
stands for do not show, so the Checklist suggests entering the warmest of them when the
spread is more than 30 % of the board's power.</p>
<p><b>Supply rails.</b> Untick <i>Simple</i> and a part's power is the sum over its
supply rails: every rail it draws from, with the rail's voltage and the worst-case current
from that rail (|V| × I each), so a part fed from 3.3 V and 1.8 V is added up rail by rail.
Select the part to edit its rails below the table; <i>Find Supply Pins</i> adds one per
rail it has a VCC / VDD / VS-style pin on. A rail ticked <i>Output</i> is one the part
feeds (a regulator's output) and is subtracted: a regulator dissipates what it draws less
what it delivers. The sum assumes everything a part draws is dissipated in it, an upper
bound for a part that drives an outside load (a motor or LED driver), whose output should
be entered as an Output, or its power set as one figure. Tick <i>Simple</i> to use the
single figure again; the rails are kept.</p>
<p><b>Part bodies.</b> Each part's 3D body is one temperature that loses heat from its
top and its sides to the air, by convection and radiation. A body sits in the layer of air
its board face has warmed and set moving, not in still air of its own: in still air its top
and sides take the board face's own coefficient at the body's temperature; in moving air the
coefficient of the board's boundary layer where the body stands, from the board's leading
edge (higher near the front edge, lower farther back). Checked against a measured board
(a 28 mm package on a vertical test board), this puts the share of its heat going into the
board within a few per cent of the published model's. The board under it is
covered: it loses nothing to the air there. For a part without a two-resistor model
(and for parts with no power) the board under the body is joined to it across the air
gap, still air conducting plus radiation between the faces, so a tall part takes heat
off the board like a small heatsink. A two-resistor part's body is its case: its θJB
already includes what crosses into the board under it, so no gap path is added. A body
standing more than 1 mm clear has an open underside instead (assumed threshold).</p>
<p>Where the body comes from, in order: a STEP model you assign (editor mode); the
design's own 3D model (an Altium 3D body's embedded or linked STEP, or a KiCad
footprint's model, its <kbd>.wrl</kbd> looked for as <kbd>.step</kbd>); the design's
extruded body, a Gerber X3 height, or a height you enter; and, for a two-resistor part
with none of these, its package's size with no sides. Without a 3D model the body's plan is
the <i>Body size</i> you enter (length and width, in the part editor), else its package's
size, else the outline of its pads: on a QFP or a connector that is larger than the body,
so enter the size there. A model's areas come from its
triangles, so fins count; the gap is the height of its underside, so short leads do not
close it. Unknown gaps are taken as 0.1 mm (assumed, a typical solder joint).</p>
"""),
    ("Heatsinks", """
<p>Any part can have a heatsink: select it on the Parts tab and press <i>Heatsink…</i>
(or double-click its Heatsink cell), or use <i>Heatsink…</i> in editor mode's part panel.
A sink is one temperature, joined to what it sits on through its <b>interface</b> (a
resistance, or a thickness and conductivity; 0.1 mm at 1 W/m·K is assumed when you give
neither) and the <b>spreading</b> resistance of its base when the part is smaller than it
(Lee et al. 1995, exact series), and losing heat to the air around it and by radiation.</p>
<p><b>Mounted on its case</b>: joined to the part's case node, which needs its θJC (pick the
package or enter θJC and θJB); without one it takes heat from the part's body, or from
the board under the part (the Checklist says so). <b>Board-mounted</b>: the part itself is
the heatsink (a clip-on or board-level extrusion), joined to the copper under its pads;
give it no power.</p>
<p><b>Choosing the sink.</b> The dialog's <b>Heatsink</b> box says which sink it is, where it
came from and whether its θSA is <b>rated</b> (a data sheet's figure, and its curve
against air speed: used in moving air, the single θSA otherwise) or <b>computed</b> from
its shape. The sink is not typed in here: <i>Browse Library…</i> picks one,
<i>Create…</i> designs one, and <i>Edit…</i> changes the one chosen in the form it was
made in (the generator for a computed sink, the data-sheet form for a rated one). The
rest of the dialog is about this part: how the sink is mounted, <i>Turned</i> (0° lays
its fins along the part's X; the words beside it say which way they run), its offset,
the parts it is <i>Also on</i>, its name in the report, the air and base, the interface,
and the model it is drawn with.</p>
<p>Computed sinks: Teertstra et al.'s channel model for plate fins in moving air,
Bar-Cohen and Rohsenow's in still air, cylinders for pins, with fin efficiency and
radiation from the sink's envelope. Against a manufacturer's ratings (docs/validation.md)
the plate-fin model came within 8 % ducted and within 6 % in still air; an open
(unducted) sink in moving air comes out 10 - 30 % conservative, as some air goes round
it. Pin fins are not validated; elliptical pins and cross-cut fins are approximated
(below). A rated sink whose plate fins are described can be computed instead (<i>Compute
θSA from its fins instead of its rating</i>), to check one against the other. The dialog
previews the θSA it will use. Tick <i>Ducted</i> when all the air is forced between the
fins (it and the still-air factor apply only to a computed sink: a rating already
includes the air it was measured in).</p>
<p>The <b>library</b> holds manufacturers' rated sinks with their sources, and your own.
<i>Browse Library…</i> opens it as a table you can sort on any column and narrow by a
word (a part number, maker, style or the package it is made for; * and ? are wildcards),
by manufacturer and style, by length, width and height (<i>Either way round</i> also
finds a sink that fits turned 90°), and by the most θSA you can accept, in still air or
at an air speed (from each sink's curve; it starts at the Conditions tab's speed).
<i>Near the part's size</i> fills the size limits from the part the sink is for. Each
column's header also has a funnel, as in the Parts tab: click it (or right-click the
header) to keep only some of that column's values, or a range of its numbers; <i>Clear
Filters</i> clears these as well. The pane beside the table sketches the picked sink and
gives its rating, where the figures came from, and links to its data sheet and 3D model
where its maker publishes them. <i>Use This Heatsink</i> (or a double-click) chooses it.
Each entry's note says what its maker leaves unstated (a rating's test condition, for
one); the dialog repeats it under the preview. A sink rated only in moving air has no
still-air figure: used in still air it is over-credited, and the Checklist says so.</p>
<p><b>Your own sinks.</b> <i>Add Rated Heatsink…</i> in the library enters a sink from its
maker's data sheet: maker and part number, size (and its fins, for drawing), material
and finish, θSA and its curve, what it is made for, how it is attached and links to its
data sheet and model (<i>Read Size from STEP…</i> takes the size and fins from the maker's
model). It is listed under its maker's name, marked as yours. <i>Edit…</i> and
<i>Delete</i> change or remove one of yours; FYTA's own entries cannot be changed (keep an
edited copy under another part number). Your sinks are kept in
<i>custom_heatsinks.json</i> in FYTA's folder of your application data, not in the
project: a project keeps its own copy of every sink it uses.</p>
<p><b>Create…</b> opens the <b>heatsink generator</b>: the properties on the left, a 3D
preview on the right that follows them as you type. The preview's mouse works as on the
board's 3D view: <i>right-drag</i> moves it, <i>Shift + right-drag</i> turns it, the wheel
or <i>middle-drag</i> zooms, a double-click fits it; <i>Iso</i>, <i>Top</i>, <i>Front</i>
and <i>Side</i> are above it. Give the base's <b>Length</b> (along the part's X),
<b>Width</b> (its Y), the overall <b>Height</b> and the <b>Base thickness</b> (<i>Match</i>
takes the part's size; a new sink starts at 30 x 30 x 30 mm on a 5 mm base with 5 fins),
the material and finish, and the fins: <b>plate fins</b>, <b>round pins</b>,
<b>elliptical pins</b> or <b>cross-cut fins</b> (plate fins cut across by evenly spaced
slots), the fins (or an elliptical pin's long axis) running along the Length or the
Width. Plate fins are set by two of count, thickness and gap, the third following (the
outer fins sit flush with the base's sides); pins by their counts, or by their size and
the gap between them (an even grid, half a gap in from the edges). <i>Import Shape from
STEP…</i> starts from a maker's model (its size, base and plate fins or round pins).
Under the preview: the gaps and pitch these make, the surface in the air and the θSA FYTA
will compute. <i>Export STEP…</i> writes the sink as one solid, as the preview shows it
(mm, X along the Length, the base centred on the origin). <i>Create</i>
chooses it, turned on the part as designed. With <i>Keep in the heatsink library</i>
ticked it is listed in <i>Browse Library…</i> under its <b>Manufacturer</b>:
<b>Custom</b> for a sink of your own, or the maker of one you found and modelled here
(pick a maker the library knows or type a new one; <i>Link</i> keeps where you found
it). Its θSA in the library is computed. Elliptical pins and cross-cut fins are
<b>approximated</b> for now (elliptical pins as round pins of the same perimeter,
cross-cut fins as plate fins on the area the cuts leave): the dialog and the Checklist
say so.</p>
<p><b>3D models.</b> The library does not hold the makers' STEP models (they are theirs to
give out); where a maker publishes one, the dialog's <i>Get the maker's STEP model</i>
opens it, and you choose the saved file as the sink's <i>Model</i>. Makers draw their models
about any origin with any axis up, so FYTA <b>fits</b> a chosen model to the sink: stood on
its base, centred, its longer side along the sink's (<i>Fit Model to Sink</i> does it
again). The model is for drawing only: the sink's size, fins and rating are what is
solved.</p>
<p><b>Also on</b> lists other parts the same sink sits on (a bar along a row of TO-220s),
each joined through its own interface. The interface can come from the library of
materials (as K·cm²/W). <i>Base conductivity</i> gives a heat-pipe or vapour-chamber base
its maker's effective value; <i>Still-air factor</i> corrects the still-air coefficient if
you know the penalty for a sink lying flat.</p>
<p>The sink is drawn on the board, in 3D from its fins or a STEP model, coloured by its
temperature; the Temperatures tab gives its temperature and the heat through it, and the
part's <i>Heatsink</i> heat route.</p>
<p>To compare two heatsinks, run the original as the base. On <i>Parts</i>, choose
<b>New scenario…</b>, select the part and use <b>Heatsink…</b> to fit the alternative.
Keep the power fixed. Press <kbd>F5</kbd> and switch between runs on
<a href="help:Temperatures">Temperatures</a> to check <b>Heatsink (W)</b> and
<b>Tj</b>. Use Swipe to see how far the cooling extends across the board.</p>
"""),
    ("Auto Setup", """
<p>Choose <b>Base design</b> for Auto Setup. To test an alternative, create a scenario
after reviewing and applying the base values.</p>
<p><b>Auto Setup…</b> (Parts tab, or the Design menu) proposes each part's supply
rails and thermal values; you review them and apply the ticked ones. It needs the schematic's pin
names (an Altium project's compiled netlist, or a KiCad board's pin functions).</p>
<p><b>From the design:</b> each rail a part has a supply-named pin on is one of its supply rails, its
voltage from the rail's name (<kbd>+3V3</kbd> 3.3 V, <kbd>-12V</kbd> -12 V). A part with
input and output pins (VIN, VOUT) on different rails, or input and switch pins (SW, LX)
with an inductor to the output rail, is a regulator; its load is the sum of what the parts
on its output rail draw from it, and it dissipates (Vin − Vout) × Iout + Vin × Iq (linear) or
Pout × (1/η − 1) + Vin × Iq (switching).</p>
<p><b>From a data-sheet folder</b> (PDFs, matched by part number, file name first): each
rail's worst-case current, the largest value in the electrical characteristics' supply
current rows that name that supply (sleep and shutdown rows are not used; a per-channel
figure is multiplied by the channels the title gives); a switcher's efficiency (else
85 %, assumed); θJC(top), θJB and θJC(bottom) from the thermal information table, in the
column whose package matches the footprint (choose another in the review); and Tj max,
the recommended operating maximum where given, else the absolute maximum. Every value
shows the data-sheet text it came from; values not found are left for you.</p>
<p>Values you entered by hand are kept unless you tick <i>Replace</i>; values Auto Setup
set show as <i>from the data sheet</i> and become yours when you edit them. Data sheets
are laid out for people, so check what it found.</p>
"""),
    ("Import Part Data", """
<p>Import the reference values with <b>Base design</b> selected. For an alternative
load, select a scenario under <b>Editing</b> and change the power or rails on <i>Parts</i>.</p>
<p><b>Import…</b> on the Parts tab (or <b>File &gt; Import &gt; Part Data…</b>) reads each
part's power, supply rails and package values from a spreadsheet: an Excel workbook
(.xlsx), or a CSV or tab-separated file. You can also copy the cells in the spreadsheet
and paste them into the Parts table (<kbd>Ctrl+V</kbd>), or drop the file on the tab.
Parts are matched by designator (a cell may list several: <kbd>U1, U3-U5</kbd>). Nothing
changes until you press Apply.</p>
<p><b>Spread power rows.</b> A row whose designator is OTHER, MISC, REST, REMAINING (and a
few more: Settings &gt; Part import) is not a part: its power, or its rails' sum,
is the spread power. Several such rows are added up. The review shows them as one line,
<i>Spread power</i>, against the spread there is now, to edit or untick like a part.</p>
<p><b>Columns.</b> The first step shows what each column was taken to hold, by its
heading. A sheet may give a part's power three ways, and the layout is found for you:
one figure on the part's row; a row for each of its rails, with the rail's voltage and
current; or a column for each rail (<kbd>3V3 (mA)</kbd>, <kbd>1V8 (mA)</kbd>). A total
makes the part <i>simple</i>; rails become its supply rails. When a sheet has both, the
rails are used and the review flags a total that disagrees with their sum (or choose the
total instead). A rail may give its power instead of its current: the current is worked
out from the voltage. A negative current, or an <i>Output</i> column, marks a rail the
part feeds.</p>
<p><b>Units.</b> A unit in the heading (<kbd>Power (mW)</kbd>) or after the number
(<kbd>500mW</kbd>) is used as written; otherwise the column's unit, which you can
change. Thermal resistances and temperatures with no unit are in the units you have
chosen in Settings.</p>
<p><b>Rails.</b> Each rail the sheet names is matched to a net of the design
(<kbd>3V3</kbd> is <kbd>+3V3</kbd>); correct any that is wrong. A rail's voltage comes
from the sheet, else from the rail the part already has, else from the net's name; type
it where the name carries none.</p>
<p><b>Heading names.</b> Each value has a list of the headings its column may go by
(<i>Heading Names…</i>, also on Settings &gt; Part import). Case, spaces and punctuation are
ignored. A heading can belong to one value only. A column you point at a value by hand
has its heading added to that value's list on Apply, unless you untick <i>Remember</i>,
so the same sheet is read by itself next time. The <i>Part number</i> list is also the
component parameters a part's number is read from in the design, top to bottom, the first
match winning (as FYPA reads a capacitor's part number); the number shows in the Parts
tab and the board editor's panel, where you can type your own over it.</p>
<p><b>Review.</b> The second step shows every value against what the part has now: a
plain value is new, <i>a → b</i> changes a value, grey is the same as now, and red could
not be read and is left out. Double-click a value to change it; a pencil marks the ones
you changed. Untick a part to leave it alone. Rows whose designator is not in the design
are listed under the table. A blank cell leaves the part's value alone, unless you tick
<i>Blank cells clear my values</i>. Rails are merged into the rails a part has, by net,
unless you tick <i>Replace</i>.</p>
<p><b>Small parts.</b> <i>Parts under 10 mW go into the spread power</i> (the figure is
yours to change, and the tick to clear): a ferrite bead's or a pull-up's few microwatts
are not worth a heat load of their own. Such a part is not given its power, and loses any
it had; its power is added to the spread power instead, and the review says so on its
row. The spread power's row on the Parts tab says how much of it came from small parts.
Importing again replaces each part's share rather than adding it twice, and a part that
is now over the figure takes its power back out of the spread.</p>
<p><b>Pasting.</b> One copied cell goes into the selected cell as if typed. A block with
a heading row is read by its headings. A block without one goes where the selected cell
is, column by column and down the rows shown (so sort and filter first); started in the
Part column, its first column is the designators. Imported values are yours, the same as
typed ones. The table's own <i>Export table</i> file reads back unchanged.</p>
"""),
    ("Import FYPA Results", """
<p>FYPA, the power analyser, can hand FYTA two things from a solved run: each part's
power and the heat the current makes in the copper itself. In FYPA, choose <b>File &gt;
Export &gt; Heat for FYTA…</b> and tick either or both; it writes one <kbd>.fyheat</kbd>
file. In FYTA, select <b>Base design</b>, then <b>File &gt; Import &gt; FYPA Results…</b>
(or drop the file on the Parts
tab) and tick what to take in.</p>
<p><b>Part power.</b> Each part's supply rails as FYPA solved them: the voltage across its
pins and the current on each rail. A regulator gets its input rail and its output rail,
so its power is its loss; a series part (a resistor, an inductor, a switch) or a diode
gets a single figure. They open in the Import Part Data review, where you see each value
against what the part has now and nothing changes until you press Apply.</p>
<p><b>Copper heating.</b> The I²R heat in the planes, the traces and the vias, placed on
each copper layer where FYPA found it, on top of the parts' own power. FYTA keeps a copy
beside the project, so the export file can move. The Parts tab shows it under the spread
power: untick it to run without it, or Remove it. Importing again replaces it.</p>
<p><b>Checks.</b> The window says when the file looks like another board (another version
of the board file, or an outline elsewhere), and when what FYPA's supplies deliver differs
by more than 1 % from what the parts and the copper take. The Checklist says when the
board has changed since the export.</p>
<p><b>Limits.</b> The copper's heat is FYPA's at the copper temperature FYPA used; it does
not rise as FYTA's board warms. A scenario's power multiplier scales it by its square
(the current's square, at the same resistance).</p>
"""),
    ("Stackup", """
<p>Use <b>Editing</b> to choose the base or a scenario before changing a thickness
or material. To test an alternative, run the base, choose <b>New scenario…</b> and
edit the same ply here. Check <b>Changes from base</b> for mirrored edits. Press
<kbd>F5</kbd>, then use <b>Compare on Board</b> to inspect the same layer in both runs.</p>
<p>Each ply shows its thermal conductivity in the plane of the board and through it.
Copper uses the conductor on <i>Conditions</i>. Laminate and soldermask
plies use the material you choose, or the default dielectric. The published FR-4
values in FYTA's library conduct about three times better in-plane than through the
thickness (0.81 / 0.29 and 1.06 / 0.34 W/(m·K)), and they differ from each other: choose
the laminate maker's value where you know it.</p>
<p>The figures along the top are the whole board's: the effective in-plane k (the plies
side by side, each weighted by its thickness: nearly all copper) and the effective k
through it (the plies in series). Rows are tinted by kind: copper, dielectric,
soldermask. <b>Through-board resistance</b> is each ply's share of the board's resistance
to heat crossing from one face to the other, so it shows which plies' materials matter.
The cross-section beside the table draws the plies to scale (too-thin ones at a
minimum height); click a ply there to select its row. Click a material to choose
another; double-click a thickness to type a new one. An edited thickness is marked
<i>edited</i>. The reset arrow restores the original thickness in the base design.
In a scenario it restores the thickness from the base, including any edits there.</p>
<p><b>Symmetry</b> compares each ply with its mirror (the first with the last, and so on
inwards): a different kind, a thickness more than 1 % apart or a different material is
shown in amber in the table, with an amber mark beside both plies in the cross-section,
and counted in the Symmetry figure. An unbalanced stack warps as it heats and cools.</p>
<p><b>Several plies at once.</b> The key below the table also selects: click
<i>Copper</i>, <i>Dielectric</i> or <i>Soldermask</i> for every ply of that kind, or
<i>Differs from its mirror</i> for the plies flagged amber. Click the same entry again to
clear the selection; Ctrl-click an entry to add its plies or take them out. Ctrl- and
Shift-click in the table, or Ctrl-click in the cross-section, pick plies one by one. With
several plies selected, a thickness typed, a material chosen or a ↺ on any one of them is
made to all of them (copper plies keep the Conditions tab's conductor).</p>
<p><b>Auto mirror</b>, the switch beside <i>Reset thicknesses</i> (green while on), makes
each such change to the ply's mirror too, so a symmetric stack stays symmetric. A mirror of another kind is left
as it is (the status bar says so), and the middle ply of an odd stack has none. Turning
it on changes nothing by itself: it applies to the changes that follow. It is kept with
the project.</p>
"""),
    ("Conditions", """
<p>Check <b>Editing</b>. The same controls set the base conditions or change them
for the selected scenario. For a worked example, see
<a href="help:Scenarios">the moving-air comparison</a>.</p>
<p>Choose a page on the left. <b>Surroundings</b>, <b>Radiation</b>, <b>Air model</b>
and <b>Convection</b> set the environment. Use <b>Enclosure</b> and <b>Contacts</b>
for a box or chassis, <b>Materials and vias</b> and <b>Copper coins</b> for the
board construction, and <b>Mesh</b> for the board mesh. Each page name has a short
summary of its settings.</p>
<p><b>Natural convection</b> uses textbook correlations at each face's mean temperature
(Incropera, <i>Fundamentals of Heat and Mass Transfer</i>): for a horizontal board the
hot-face-up and hot-face-down plate correlations with the length scale area / perimeter,
for a vertical board Churchill and Chu's correlation. <b>Forced</b> uses the flat-plate
correlation with the air speed along the board. <b>Fixed</b> uses your coefficients.
These correlations are empirical fits for isolated flat plates; their error on a
real board (in an enclosure, near other boards, with components in the air flow) is
not quantified by FYTA and can be tens of percent.</p>
<p><b>Moving air</b>: its <i>direction</i> in the board's plane (0° along +x, 90° along
+y) sets the length the flat-plate correlation uses and which parts are downstream. Give
it as a speed, or as a fan's <i>volume flow through a duct</i> (speed = flow / duct
area). The bottom face can have its own speed. <i>Local coefficient</i> replaces the
plate's average with the local one along the flow (Incropera eq. 7.23 / 7.36): highest at
the leading edge, so a part near it runs cooler than the average says. <i>Air warms
along the board</i> follows the air in strips along the flow, in a channel of the height
you give over each face (to the lid, or the next card): each strip carries the heat of
the board, the parts and the heatsinks under it, so parts downstream see warmer air. The
strips do not mix with each other; nothing models blockage or wakes behind tall parts.</p>
<p><b>Radiation</b> is to surroundings at ambient, as a black enclosure, or at their own
temperature (an enclosure's walls); emissivity 0.9 suits soldermask and laminate. It is
often as large as natural convection. <b>Altitude</b> thins the air: convection weakens
(Re with the pressure, Ra with its square; ISA atmosphere). Outdoors the top sees the
sky and the bottom the ground: tick <i>The bottom face sees surroundings of its own</i>
and give each its temperature.</p>
<p><b>Sun and hot objects</b>. <i>Sun</i> is a fixed heat input: the irradiance landing on
each face (W/m²; MIL-STD-810's peak is 1120, a face tilted from the sun gets the cosine of
the angle) times its <i>solar absorptivity</i>, which is not the emissivity (white paint
absorbs about 0.3 of the sun but emits 0.9; polished aluminium absorbs little and emits
almost nothing, so it runs hot). The board's open faces take it at the board's absorptivity
and the parts' tops at a black moulding's; heatsinks, part sides and edges take none, and
nothing shades anything. In a box the sun falls on the box (lid and one long side) and
the board is shaded: the walls absorb it, the box's air warms even with nothing inside. It
is held at its peak (steady state), so conservative. A <i>hot object</i> (an engine, an
oven wall, a neighbouring card; or a cold window) fills a share of each face's view, the
view factor; <i>Work it out</i> gives it for a square object of the side given, centred
over the board at that distance (coaxial discs, Incropera Table 13.2). Each face then
radiates to one temperature, the fourth-power mean of the object and the surroundings; the
parts and heatsinks on a face see the same. In a box the object acts on the box. The
Results' heat routes show the sun as <i>sun absorbed</i>, negative: heat coming in.</p>
<p><b>A fan</b>: give its data-sheet curve (flow and static pressure) and the system's
resistance as one point (its pressure drop at a flow; it rises with the flow squared). FYTA
finds where they meet (the operating point) and the speed in the duct from it.</p>
<p><b>Sideways mixing</b> lets the warming air spread across the flow (a plume widens as
√(2 × mixing × distance)); <b>wakes</b> lower the coefficient up to 2 heights behind a part
taller than 1 mm (the recirculation) and raise it where the flow reattaches, falling back
over 4 more heights. The distances follow wall-mounted cube studies; the factors, and the
mixing length, are assumptions to set to what you know.</p>
<p><b>Enclosure</b>: the board in a box. All its heat leaves through the walls (natural
convection and radiation inside and out) and any air through the box (vents, or the fan's
flow), so the box's air, one temperature, follows from the power. The board sees that air
and radiates to the walls; part margins are still judged against the room. The box's
size only sets its wall area: the board's own convection is computed as in open air. The
Checklist says when the board (with its tallest parts) does not fit inside the walls, and
when a wall is so close to a board face (under about 10 mm) that the air between them
hardly circulates and the board runs warmer than computed. <b>Board standoff</b> is the
gap between the board's bottom face and the wall it faces (the floor, for a board lying
flat); it moves no temperature, but with it the Checklist judges each face's gap where the
board really sits, not the best case.</p>
<p><b>Which air model, at a glance</b>: the icon beside Run shows the air model the next
run uses: equal arrows rising off a board for the correlations, air curving over a part
for solved air (its tooltip names it). A click on it (or Analysis &gt; Air) lists both by
name, the current one marked, to pick the other; <i>Air model settings…</i> opens this
page. The results say which model made them: the RESULTS caption
over the tabs, Run's tooltip, the colour scale's title and the report's Conditions table.
With a 3D model around the board a run uses the correlations even when solved air is set:
the icon carries a warning triangle, the Checklist says so, and the results read
<i>Correlations</i>.</p>
<p><b>Air model</b>: <i>Correlations (fast)</i> is everything above, textbook formulas for
each face, part and heatsink, in seconds. <i>Solved air (CFD)</i> solves the air round the
board instead, on a 3D grid over the air region (Surroundings, and editor mode to size it):
the air's flow and temperature, laminar or with LVEL turbulence (laminar for air over the
board and its parts, within 4 % on a measured heated cube; LVEL, capped as the electronics
tools cap it, for long ducts and channels, where it reads about 16 % high, while over parts
it reads about 25 % high), round the board, the
parts' bodies and the heatsinks' fins. A generated or STEP heatsink becomes conducting
cells of the grid, joined to its part through the interface, so it has its own temperature
everywhere (hottest in the base over the part, coolest at the fin tips; its 3D colouring
shows it); a rated heatsink (θSA only) keeps its rating. It is exchanged with the board model, which keeps
its copper and vias: the air solve gives each node of the board's faces, each body and each
heatsink its convection and the temperature of the air beside it, the board model gives the
surfaces' temperatures back, until they agree. Each node of the board's faces also radiates
to what it sees through the grid (the parts beside it, the box's walls, the room through an
open side).</p>
<p>For correlations, <i>Solve on</i> defaults to <i>Processor</i>.
Try <i>Graphics card</i> for large boards. Both use the same convergence
tests. The card can take longer for small models. FYTA uses the processor
for unsupported models and if the card cannot complete a solve. The Run
tooltip shows which device finished. Solved air has its own device choice.</p>
<p><b>Solve quality</b> controls solved air separately from the board mesh.
Use <i>Standard</i> for normal runs. <i>Draft (reduced accuracy)</i> shortens the
air iteration and simplifies intermediate board solves. The screening target
is a change of at most 3% of each part's temperature rise above ambient on
Standard. The change can be larger. Check temperatures and margins in Standard
before using them. <i>Fine</i> tightens the stopping tests
and reduces both target cell sizes by 20%. A large difference between Standard
and Fine can indicate sensitivity to the grid or to wandering flow.
For the built-in air quality check, select <b>Base design</b> and run solved air at
Draft or Standard. With that result current, open <i>Analysis &gt; Air</i> and choose
<i>Switch to Standard and compare</i> or <i>Switch to Fine and compare</i>.
This saves the new setting and runs from rest. The Run tooltip and Messages
give the largest change in the reported temperatures and the largest
percentage of a rise above ambient in the tighter run. When both runs have
the same board nodes, FYTA also checks the change at every node on each
layer. If the air grid missed the board, reduce
<i>Smallest cell</i> or try Fine. Fine refines through the thickness where
the two board faces would merge. Check that the warning clears.
If a run reaches its iteration limit before settling, increase the limit and
check the result again.</p>
<p><b>Solve on</b> selects the device. <i>Automatic</i> uses a supported NVIDIA
card when available. The progress log identifies the card or processor.
If the card fails partway through, the processor takes over.
Run time depends strongly on the <i>Smallest cell</i> (at the solids' faces).
Halving it can make eight
times the cells. With <i>Fine grid only round the board</i> (on by default) those small
cells fill only a box round the board and its parts, inside a coarse grid over the rest of
the region: about half the cells, the same answer to a degree or two (on a graphics card one grid is used: it is faster there). The air's viscosity, conductivity and lift follow its own temperature, which matters where it heats by tens of degrees (a hot chimney), and each part body radiates to what it sees through the grid (in a slot or a box, the warm surfaces round it, not the room). A Standard run stops once the change still to come in each
watched temperature, estimated from how fast the board is settling, is under 0.1 K or
0.125% of its rise. Where a plume or wake keeps the temperatures wandering, the board is
solved against the mean air of the last 16 to 48 exchanges, and the results say so.
Draft and Fine stop once the temperatures, averaged over the last few exchanges, stop
moving. A rerun can start from the
last run's air if the quality and kind of flow match. Changing quality starts the
air from rest. The air under a part that sits
within 1 mm of the board is left to the board model (the gap's own link, or the part's
θJB), at every grid. Forced air comes in through the side the flow comes from (its speed, or its
volume over that side's area; a fan finds its own operating point against the pressure the
air needs); a side set to <i>Air in</i> in the region's panel is used instead. A box's walls
are held at the correlations' inner-wall temperature. In the board view the Air temperature
and Convection coefficient modes then show the solved air beside each node (the coefficient
to the room's air, as the correlations' is), and in 3D the Surroundings panel's <i>Air
slice</i> shows the air's temperature on a level plane at the height you set. The report
lists it among the assumptions. Still to come: a 3D model's enclosure with solved air (the
3D model's own solve runs instead), and validation against a measured board.</p>
<p><b>Contacts</b> are regions of a board face that touch a chassis, a cold plate
or a gap pad: a rectangle in board millimetres, or a part's footprint (a mounting hole, a
standoff), held at a temperature or joined through an area resistance in K·cm²/W (what
gap-pad and interface data sheets give: 1 K·cm²/W over 1 cm² is 1 °C/W). The face there
loses nothing to the air. Blank temperature: the ambient (the box's wall inside a box). In
editor mode, the green <i>Place Chassis Contact</i> button lets you drag one out on the face
shown.</p>
<p><b>Copper coins</b> are solid metal blocks set into the board through its whole thickness,
under a hot part, to carry its heat straight to the far face (where a heatsink or a chassis
contact usually takes it). A coin is a rectangle in board millimetres, an outline read from a
drawing layer (<i>Coins From Layer…</i>: an Altium mechanical layer, a KiCad user layer, or a
Gerber file; a line drawn round a coin is taken along its middle), or a part's exposed pad or
body grown or shrunk by a margin. Its metal comes from FYTA's sourced list (copper C1100 by
default). A <i>bonded</i> coin (plated over or soldered in) is one piece with the board's
copper; a <i>press-fit</i> coin is joined to the layers through an area resistance on its side
wall, 0.5 K·cm²/W unless you enter the board maker's figure (no measured value was found, so
FYTA takes the upper end of a maker's coin-to-heatsink range). Inside a coin every copper layer
is solid metal and the laminate is the coin's metal, in plane and through the thickness; vias
inside it are left out (the metal is there instead). In editor mode the copper-coloured
<i>Place Copper Coin</i> button lets you drag one out. The Checklist also checks the coins
against NCAB Group's coin design tips: one hole size in a coin, sizes at least 1 mm apart,
long and short sides at least 1 mm apart, coins more than 1 mm apart and at most 32 of one
size. Each part's heat routes include what goes down a coin.</p>
<p>A coin need not run through the whole board: give it a <i>From layer</i> and a <i>To
layer</i> for a recessed or blind coin. Two coins on different layers may overlap, which makes a
stepped coin.</p>
<p><b>Metal-base boards and pedestals.</b> On an insulated metal substrate board the circuit
layer sits on a thin dielectric over a thick metal base. Choose the copper layer that is the
base under <i>Materials and vias &gt; Metal base</i> and its metal (copper or aluminium);
it is solid over the whole board, as thick as the Stackup tab gives it (set its thickness
there). A <b>pedestal</b> (Kind: Pedestal on the Copper coins page, or in a scenario) is the
base rising through the dielectric under a part, so its thermal pad sits on the base's metal:
it runs from the circuit layer (its part's side, unless <i>From layer</i> says otherwise) to the
base, of the base's metal. Without a metal base a pedestal is left out. The IMS dielectrics
(Bergquist HT-04503, Ventec VT-4B1 and VT-4B7, Kinwong KW-ALS) are on the Stackup tab's
material list. The Checklist checks pedestals against NCAB Group's pedestal design rules: a
0.1 ± 0.02 mm dielectric, at least 0.25 mm from a circuit pad, at most 3 oz of circuit
copper, a base of 0.8, 1.0, 1.2, 1.5 or 2.0 mm and no pedestal under 0.6 × 0.6 mm (the
pedestal's bump, at most 0.03 mm, is the board maker's to hold).</p>
<p><b>3D models</b> (<i>File &gt; Import &gt; 3D Model…</i>, or the 3D models panel): a STEP model
of what is around the board, an enclosure, brackets, a lid, a heat spreader. FYTA reads it
part by part and looks for the design's board in it: a plate as thick as the stackup whose
outline matches the board's, turned or upside down (a second board, a mezzanine card, is not
mistaken for it). The board found and the parts on it that pair with the design's (by
position and size, by name when the names are designators) are left out: the design is used
in their place; untick a pair to keep the model's part. With no board in the file, place it
by hand: a quarter turn at a time, upside down, and where its centre goes.</p>
<p>Each other part has a <b>role</b> (3D Model tab, or right-click it in the panel):
<i>one temperature</i> (one node, like a heatsink, right for a thick metal part),
<i>conducting</i> (heat spreads through it on a voxel grid, half its wall thick by default:
for steel or plastic walls and big parts; FYTA says when one temperature flatters a part),
<i>shown only</i> or <i>left out</i>; and a <b>material</b> (conductivity and emissivity, from
FYTA's list, or your own). <b>Contacts</b> are found from the geometry on each run: faces that
touch or come within 2 mm, the board's faces and the parts' tops included, nothing between
them. Touching faces join through a dry metal joint (3 K·cm²/W) unless you give the
interface's area resistance; a gap through still air and radiation. A thin part between two
others (a gap pad) adds its own thickness over its conductivity.</p>
<p>When the model <b>is the enclosure</b>, FYTA finds the air it closes in (a flood fill of
the air around it; an opening wider than the grid lets it out, and the model is then taken
as open). The inside air is one temperature found from its own balance: everything inside
convects into it, the vents (Conditions) carry heat out. Everything inside radiates to one
mean radiant node, so the board's radiation lands on the walls; the walls' outsides lose heat
to the room. Without the stratification of a real box, view factors or air paths inside.</p>
<p><b>Vias</b> are copper barrels joining the layers they span. Each kind has its own
plating, assumed unless you set it: through vias and component holes 25 µm, blind 25,
buried 15, microvias 12 (FYPA's defaults, given as IPC-6012 Class 3's minimum
averages; ask the fabricator). What fills a via's bore adds to its wall: by default as
the design says (its IPC-4761 type, and in Altium the fill material), or every via, or
none; a fill the design does not name is the <i>Via fill material</i> chosen. For a
0.3 mm via, copper plated shut about triples the barrel's conduction, solder adds a
third, a conductive paste a few percent, an epoxy plug almost nothing. The holes of
fitted through-hole parts are taken as full of solder (their leads soldered in) unless
you switch it off. On the board each barrel's drilled hole is a ring on the layers it
reaches, and in 3D a tube between them, coloured by its ends' temperature after a run;
hover one to read its kind, drill, wall and fill. The <b>mesh</b> follows every copper edge and is fine near
the hot parts; a smaller largest triangle refines it. Its <i>Quality</i> sizes both: Draft
for quick runs while you set a design up (the Checklist says so while it is on), Standard
for the figures you keep, Fine to check that they no longer move with the mesh. On a dense board (many layers of fine
copper) it follows only the outline, the vias and the hot parts' pads and bodies, and each
triangle mixes copper and laminate by its exact share of copper on each layer; <i>Copper in
the mesh</i> chooses. Either way a part's pads, bodies, heatsinks and contacts are laid on
the board by the area they cover, so each pad's link to the part is in proportion to its
own area, however the mesh falls on it. Messages lists how long each stage of a run took.</p>
"""),
    ("Temperatures", """
<p><b>Which run am I reading?</b> The design name in the top menu bar applies to
<i>Board</i>, <i>Temperatures</i> and the setup tabs. Select a scenario there to see
its parts, layer temperatures and heat balance without leaving this tab. Choose
<b>Base design</b> to see the original. Match rows by designator as the worst parts
come first and their order can change.</p>
<p>Use <b>Export table</b> to save the current table. For a side-by-side comparison,
open <a href="help:Scenarios">Scenarios</a> and set <b>Compare part</b>. A negative
<b>ΔT</b> means the part cooled. A negative <b>Margin</b> means it still exceeds
its limit. In <a href="help:Board">Swipe</a>, read the junctions in the Parts bar.
The pointer measures the board at one spot.</p>
<p><b>Budget used</b> is the junction rise divided by the allowable rise,
(Tj − ambient) / (Tj max − ambient). Over 100% fails and 85% to 100% warns.
<b>Model</b> identifies the calculation. <i>FEM</i> uses the board model alone.
<i>FEM + 2R</i> includes the part’s two-resistor package model. <i>FEM + pad tie</i>
connects the pads of a part with no package model using a total resistance of 1 K/W.
See <a href="help:Parts">Parts</a> for package models.</p>
<p><b>Where the heat goes</b> splits the power between convection and radiation from each
face and from the parts' tops. <b>Model</b> lists the convection coefficients found, the
mesh and solver, and every assumption the numbers rest on.</p>
<h3>After an edit or when reopening a project</h3>
<p><b>Scenario.</b> Editing a scenario clears its result and leaves it selected.
If you see <i>Run Scenario (F5)</i> here and copper on Board, press <kbd>F5</kbd>.
A change to the base setup can invalidate all comparisons. FYTA recalculates the base
if needed when you run a scenario.</p>
<p><b>Base design.</b> After an edit, the previous base result can stay visible with
an amber <i>out of date</i> caption, and <i>Temperatures</i> greys its pass and fail
colours. The results caption identifies the air model
used for those numbers. The icon beside Run shows what the next run will use.</p>
<p>When you reopen a project, FYTA selects the base design. It can restore the last
base run for each assembly variant. Changed inputs or STEP models can mark it out of date.
A changed board or FYTA version can prevent it loading. <i>Open Design (Clean)</i>
and <i>Reload Design</i> skip the cached result. A clean open also sets aside the setup.
Your project saves the scenario settings. Select and run each scenario again to
restore its comparison.</p>
<h3>Read the heat paths</h3>
<p><b>Each part's heat routes</b> (the columns after Power): the net heat leaving the
part's footprint off its case top, down the vias inside the footprint, through the
laminate under it, off the board's face there, and sideways in the copper (the rest).
<b>Via share</b> is the part of its power its vias carry: how much they do. These are net
flows, so a neighbour's heat passing through mixes in.</p>
<p><b>ΨJT and ΨJB</b> are the JEDEC characterisation parameters (JESD51-2A) of each part
with a junction model, as mounted on <i>this</i> board: (Tj - T case) / power and
(Tj - T board) / power, where T board is read on the lead's pad at the middle of the
package's longest side, as JESD51-8 places the thermocouple. They turn a measurement into a
junction temperature: Tj = T measured + Ψ × power. Unlike θ values they depend on the board,
so they differ from the data sheet's (its JEDEC board, still air); the cell's tooltip gives
the data sheet's value where the package library has one. ΨJB is close to the data sheet
for leaded parts; ΨJT comes from the two-resistor model's single case node, which runs
almost at the junction's temperature, so it is smaller than the data sheet's and only its
size is meaningful.</p>
"""),
    ("Scenarios", """
<p>A scenario keeps the base design and changes just the inputs you choose. Every
comparison uses the <b>Base design</b> as its reference. To compare two alternatives
directly, read the same part in their two rows.</p>
<h3>Choose what to edit</h3>
<ul>
<li><b>New scenario…</b> starts from the base, even if a scenario is selected.
Name the trial and press <b>OK</b>. From Scenarios, FYTA opens <i>Conditions</i>.
You can also start a scenario beside <b>Editing</b> on any setup tab.</li>
<li><b>Duplicate…</b> keeps the selected scenario’s changes in a separate copy.
Use it to add a second change without losing the first trial.</li>
<li><b>Saved scenario.</b> Select its row to inspect or run it. Once you have a
scenario, the design selector in the top menu bar lets you switch runs without
leaving your current tab. Click <b>×</b> there to return to the base design.</li>
</ul>
<p>Check <b>Editing</b> and use the usual <b>Parts</b>, <b>Stackup</b> and
<b>Conditions</b> controls. Unchanged settings follow the base. Click the change
count to show or hide <b>Changes from base</b>. Click an entry to find its control.
Use <b>↺</b> beside a change to inherit that value again. <b>Reset all</b> clears
all changes in this scenario. To view the base without losing changes, switch
designs instead.</p>
<h3>Try moving air on the QFN board</h3>
<ol>
<li>Open <i>File &gt; Open Example &gt; QFN 10 W (KiCad)</i>. Use <kbd>Ctrl+Shift+S</kbd>
to save a working copy. In <b>Base design</b>, check U1 is at 10 W with a 125 °C limit.
Use 25 °C still air, horizontal with components up, radiation on,
<i>Correlations (fast)</i> and a <i>Standard</i> board mesh. Press <kbd>F5</kbd>.</li>
<li>On <i>Scenarios</i>, choose <b>New scenario…</b> and name it <b>Moving air</b>.
Under <i>Conditions &gt; Convection</i>, set <i>Mode</i> to <i>Forced (moving air)</i>.
Set <i>Air speed</i> to 2 m/s, leave direction at 0° and keep
<i>The bottom face sees the same air</i> ticked. Check that only mode and speed changed.</li>
<li>Press <b>Run Scenario</b> or <kbd>F5</kbd>. FYTA solves the base first if needed.
On <i>Scenarios</i>, set <b>Compare part</b> to <b>U1</b>. Select <b>Moving air</b>
and click <b>Compare on Board</b>.</li>
<li>Choose <b>F.Cu</b> and drag the <a href="help:Board">Swipe divider</a> across U1.
The left side shows still air and the right shows moving air. At X 107 mm, Y −100 mm
the copper cools from about 94.6 °C to 78.0 °C. Read U1’s junction change separately
in the <b>Parts</b> bar. Click <b>Change</b> on the <b>Temperature</b> row to see
where the cooling is greatest.</li>
<li>Return to <i>Scenarios</i>. Select <b>Moving air</b>, choose <b>Duplicate…</b>
and name the copy <b>Moving air, 7 W</b>. On <i>Parts</i>, check the copy is active,
set U1’s <b>Power</b> to 7 W and press <kbd>F5</kbd>.</li>
</ol>
<table>
<tr><th>Compare part · U1</th><th>Tj</th><th>ΔT from base</th><th>Margin</th></tr>
<tr><td>Base design</td><td>173.4 °C</td><td>—</td><td>−48.4 K</td></tr>
<tr><td>Moving air</td><td>156.8 °C</td><td>−16.5 K</td><td>−31.8 K</td></tr>
<tr><td>Moving air, 7 W</td><td>117.7 °C</td><td>−55.7 K</td><td>+7.3 K</td></tr>
</table>
<p><b>ΔT</b> is scenario minus base, calculated before rounding. Airflow cools U1
by 16.5 K, yet it remains 31.8 K too hot. The last row includes both changes.
Compare the two moving-air rows to isolate the power reduction, a further 39.1 K.
At 7 W U1 is below its limit but still uses 93% of its thermal budget.</p>
<h3>Read or share the comparison</h3>
<p>The upper table compares the part chosen under <b>Compare part</b> across all runs.
<b>Tj</b> means
junction temperature. <b>Board</b> means temperature under the part. If the readings
are of different kinds, ΔT is blank. The lower table compares every part in the
selected scenario with its base. Use <b>Export table</b> to save that comparison.</p>
<p><b>Show on Board</b> opens the selected result alone. <b>Compare on Board</b>
opens Temperature in 2D Swipe. To compare two scenarios, open the field menu on Board
and choose the other run under <b>Compare against</b>. The <b>Change</b> column
maps the active value minus the reference at each point. For the active run’s heat balance or a missing
result, see <a href="help:Temperatures">Temperatures</a>.</p>
<p>Choose <b>Base design</b> for placement edits, Auto Setup, imports or reports.
To include the alternatives, open <i>Reports &gt; Generate Report…</i> and tick
<b>Include the scenarios</b>.</p>
<h3>Try copper, vias or coins</h3>
<p>Select a scenario, then open <b>Copper, vias and coins…</b>. You can make a layer
solid, add a via array under a part’s largest pad or try a copper coin or pedestal.
Check the saved arrays in the list before pressing <b>Add</b>. Added vias appear pink,
have no pads of their own and are empty unless you choose a fill. When vias are the
only change, the summary gives the change per via.</p>
<p>For a coin or pedestal, choose the exposed pad or body and adjust the margin.
These additions sit alongside the list in <i>Conditions &gt; Copper coins</i>.
Editing that page in a scenario gives it its own copy of the list.</p>
"""),
    ("Units", """
<p>The Settings tab is in pages, listed on the left as on the Conditions tab:
<b>Appearance</b> (theme, colour scheme, toolbar captions, air velocity arrows and realistic board colours),
<b>Units</b>, <b>Start-up</b>, <b>Help tips</b>,
<b>Assembly variant</b> (the design's own, kept in its project file), <b>Part import</b> (IC
designators, spread power rows and import heading names), <b>Share settings</b> (export
and import them) and <b>Updates</b>. Beside each name is a word on how it is set.</p>
<p>In <b>Appearance</b>, choose a <b>Theme</b> (Dark or Light) and a <b>Colour scheme</b>
(Original or Blue). FYTA starts with Dark and Original and remembers each choice.
The canvas follows the theme. The colour scheme leaves layer colours and result scales unchanged.</p>
<p>Help tips are the cards under an amber <b>TIP</b> strip, with notes on how to use FYTA
as you reach each part of it. <b>Got it</b> or the &times; closes one; <b>Don't show
again</b> hides that tip for good (the card offers <b>Undo</b> for a few seconds); <b>Hide
all tips</b> turns them all off, after asking. Settings &gt; Help tips turns them back on,
and lists the hidden tips, each with <b>Show again</b>. A tip stays while the mouse is over
it. Status messages and errors are never tips, and always show.</p>
<p>A FYTA set up with its Windows installer looks for a new version on GitHub each time
it starts. It asks before it downloads or installs anything, and shows the release notes and the
download size. <b>Later</b> asks again another day; <b>Skip this version</b> waits for the next
one. <i>Help &gt; Check for updates</i> looks straight away, and offers a skipped version again.
Settings &gt; Updates turns the automatic check off and picks the <b>Update channel</b>:
<b>Stable</b> for finished releases, <b>Pre-release</b> for test versions of the next one too, or
<b>Latest commit</b> for the newest code that passed the tests, which can be unfinished. FYTA
won't update while a run, report, import or other task is going, or while another FYTA window
or command is open: the message says which one, and <b>Show that window</b> brings its window
to the front. The version in the zip, and FYTA run from source, don't update themselves.</p>
<p>Settings &gt; Units picks what numbers are shown and typed in, for FYTA as a whole;
project files keep SI values (mm, °C) whatever is chosen, so a project opens the same for
everyone.</p>
<table>
<tr><th>Distance</th><th>Metric</th><th>Imperial</th></tr>
<tr><td>Features, coordinates, thicknesses</td><td>mm</td><td>mil</td></tr>
<tr><td>Boxes, ducts, heatsinks, channels</td><td>mm</td><td>in</td></tr>
<tr><td>Ply thickness (report)</td><td>µm</td><td>mil</td></tr>
<tr><td>Air speed, flow, pressure</td><td>m/s, m³/h, Pa</td><td>LFM, CFM, inH2O</td></tr>
</table>
<p>Temperature is °C, °F or K. A rise or a change follows it without the offset (K with
°C or K, °F with °F), and so do thermal resistances (°C/W, °F/W, K/W). The colour scale,
the tables, the report and its CSV exports follow the setting; W, W/m·K and W/m²K stay
SI.</p>
<p>A value typed with its unit is read in that unit whatever is shown: <kbd>10mil</kbd>,
<kbd>0.5in</kbd>, <kbd>1oz</kbd> (35 µm of copper), <kbd>77F</kbd>, <kbd>300K</kbd>,
<kbd>200 LFM</kbd>, <kbd>10 cfm</kbd>, <kbd>0.1 inH2O</kbd>.</p>
"""),
    ("Accuracy", """
<p>The board model is a finite-element model of the copper layers as conducting sheets
joined through the laminate and the vias. On closed-form cases (a slab, a fin, an
annular fin, a convecting and radiating plate, spreading from a small source in a thin
plate) it agrees to better than 0.2 %, and with FYPA's thermal solver to 0.04 % on a
shared case. Spreading through a thick slab needs the slab cut into several sheets: with
eight it matches the exact answer to 0.1 %. FYTA cuts laminate thicker than 0.4 mm between
two copper layers by up to three hidden sheets (<i>Heat spreads through thick laminate</i>
in Conditions): without them a small hot pad on a 2-layer board ran 20-30 % cool, with
them a few per cent. The board's edges lose heat too (<i>Board edges lose heat</i>).
On a JEDEC 2s2p test board its θJA came
within about 20 % of the data sheets for most packages checked; see
<kbd>docs/validation.md</kbd>.</p>
<p>The answer is only as good as its inputs: the convection coefficients (empirical
correlations, error not quantified here), the laminate's conductivity, the package model
(typically 10-30 %, ROHM), and the power you enter. FYTA is a design-aid tool: treat its results as guidance and validate against
measurement.</p>
"""),
    ("Command line", """
<table>
<tr><th>Command</th><th>What it does</th></tr>
<tr><td><kbd>FYTA.py summary &lt;design&gt;</kbd></td><td>Layers, stackup, parts and
outline</td></tr>
<tr><td><kbd>FYTA.py stackup &lt;design&gt;</kbd></td><td>Plies and their thermal
materials</td></tr>
<tr><td><kbd>FYTA.py parts &lt;design&gt;</kbd></td><td>Each part's power and package
model, with their sources</td></tr>
<tr><td><kbd>FYTA.py gaps &lt;design&gt;</kbd></td><td>The Checklist</td></tr>
<tr><td><kbd>FYTA.py run &lt;design&gt; [--power U1=0.8] [--ambient 40]</kbd></td>
<td>Solve: temperatures and margins</td></tr>
<tr><td><kbd>FYTA.py scenarios &lt;design&gt; [--name N] [--json]</kbd></td><td>Solve
the saved scenarios and compare each with the design as it is</td></tr>
<tr><td><kbd>FYTA.py autosetup &lt;design&gt; [--datasheets DIR] [--apply]
[--overwrite] [--json]</kbd></td><td>Auto Setup: each part's supply rails and thermal values;
--apply writes them to the project file</td></tr>
<tr><td><kbd>FYTA.py report &lt;design&gt; [-o file|folder] [--format html|pdf|both]
[--author A] [--revision B] [--scenarios] [--json]</kbd></td>
<td>The report (with the scenarios solved, if asked). Without <kbd>-o</kbd> it goes in
the design's report folder (<kbd>Reports</kbd> beside the design unless Generate Report
chose another) as <kbd>&lt;board&gt;_FYTA_Rev&lt;revision&gt;_&lt;date&gt;</kbd>, never
over an older one</td></tr>
<tr><td><kbd>FYTA.py import-gerber FILES… -o board.fyta</kbd></td><td>A design from
Gerber, drill and job files</td></tr>
<tr><td><kbd>FYTA.py new-sandbox -o board.fyta [--size 100x80] [--preset 4-layer]
[--list-presets]</kbd></td><td>A sandbox board: a rectangle with a standard stackup</td></tr>
<tr><td><kbd>FYTA.py import-placement &lt;design&gt; pnp.csv [--bom bom.csv]</kbd></td>
<td>Add a pick-and-place file's parts as placed parts</td></tr>
<tr><td><kbd>FYTA.py gui [&lt;design&gt;]</kbd></td><td>This window</td></tr>
</table>
<p><kbd>run</kbd> and <kbd>gaps</kbd> take <kbd>--json</kbd>: the whole result as one
JSON document on standard output (progress on standard error). With
<kbd>--fail-exit</kbd> <kbd>run</kbd> exits with status 1 when a part is over its limit
(<kbd>--fail-on-warn</kbd>: also over 85 % or unmodelled), for scripts and CI. A missing
design exits with 2.</p>
<p>Every command on a design takes <kbd>--units metric|imperial</kbd> and
<kbd>--temp C|F|K</kbd> (default metric, °C) for its text output, its report and its
options' bare numbers (<kbd>--ambient 77 --temp F</kbd>); a unit typed with a value wins
(<kbd>--ambient 77F</kbd>). JSON stays SI.</p>
"""),
)


def help_html(expanded: set[str], sections=None) -> str:
    """The page: only the titles in *expanded* show their body; each heading
    is a ``toggle:<title>`` link (``toggle:*`` all, ``toggle:-`` none).
    A ``help:<title>`` link in the text opens the section and jumps to it."""
    sections = SECTIONS if sections is None else sections
    t = _T()
    link = f"color:{t['accent']}; text-decoration:none;"
    parts = [_style(),
             f"<p class='muted'><a href='toggle:*' style='{link}'>Expand all</a> "
             f"&nbsp;&middot;&nbsp; <a href='toggle:-' style='{link}'>Collapse all</a></p>"]
    for title, body in sections:
        is_open = title in expanded
        arrow = "&#9662;" if is_open else "&#9656;"
        parts.append(f"<h2><a name='{title}' href='toggle:{title}' "
                     f"style='color:{t['fg_strong']}; text-decoration:none;'>"
                     f"{arrow} {title}</a></h2>")
        if is_open:
            parts.append(body)
    return "".join(parts)


class HelpTab(QWidget):
    """Collapsible help sections (*sections* as ``(title, html)``);
    *expanded* opens to start."""

    def __init__(self, parent=None, *, sections=None, expanded: set[str] | None = None) -> None:
        super().__init__(parent)
        self.sections = SECTIONS if sections is None else sections
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        self.expanded: set[str] = set(expanded) if expanded is not None else {"Getting started"}
        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(False)
        self.browser.setOpenLinks(False)
        self.browser.anchorClicked.connect(self._on_anchor)
        themed_style(self.browser, lambda t: (
            f"QTextBrowser {{ background-color: {t['bg']}; color: {t['fg']}; }}"))
        self.browser.setHtml(help_html(self.expanded, self.sections))
        lay.addWidget(self.browser)

    def apply_theme(self) -> None:
        """The page again: its colours are written into the HTML."""
        bar = self.browser.verticalScrollBar()
        pos = bar.value()
        self.browser.setHtml(help_html(self.expanded, self.sections))
        bar.setValue(pos)

    def _on_anchor(self, url) -> None:
        action, _, key = url.toString().partition(":")
        if action == "help" and any(title == key for title, _ in self.sections):
            if key not in self.expanded:
                self.expanded.add(key)
                self.browser.setHtml(help_html(self.expanded, self.sections))
            self.browser.scrollToAnchor(key)
            return
        if action != "toggle":
            return
        if key == "*":
            self.expanded = {title for title, _ in self.sections}
        elif key == "-":
            self.expanded = set()
        else:
            self.expanded ^= {key}
        bar = self.browser.verticalScrollBar()
        pos = bar.value()
        self.browser.setHtml(help_html(self.expanded, self.sections))
        bar.setValue(pos)
