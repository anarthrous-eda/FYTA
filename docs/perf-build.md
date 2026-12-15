# Board model performance

Measured on 15 December 2026 against `8265ec8`. Preparing the board model
is common to correlations and both solved-air devices. The main comparison
uses the same board setup, copper and mesh quality as the
[solve profile](solve-profile.md). Later sections isolate individual
experiments whose savings can overlap.

## Correlations results

Each value is one fresh interpreter run of `tools/profile_solve.py` with
`--no-profile`, in seconds. The comparison isolates the board and startup
work from the other solver changes. Setup is elapsed time inside
`run_analysis` before the first solving stage, including reading the parts.
The total is all of `run_analysis`. Both exclude interpreter startup,
initial imports and loading the design. The same setup runs before a
solved-air calculation on either device. Speed is the ratio of the
totals. The last column is the largest absolute difference at any node.

| Design | Setup before | Setup after | Total before | Total after | Speed | Maximum Δ, K |
|---|---:|---:|---:|---:|---:|---:|
| QFN Altium | 0.939 | 0.686 | 2.331 | 2.069 | 1.13× | 0 |
| QFN KiCad | 1.388 | 0.744 | 2.790 | 2.097 | 1.33× | 0 |
| Sandbox | 0.468 | 0.276 | 1.787 | 1.676 | 1.07× | 0 |
| JEDEC | 0.311 | 0.172 | 1.265 | 1.099 | 1.15× | 0 |
| Populated 15-PQFP | 5.554 | 4.492 | 6.408 | 5.787 | 1.11× | 0 |
| SEMI PQFP | 2.236 | 1.227 | 6.023 | 5.039 | 1.20× | 0 |
| SEMI wind tunnel | 2.255 | 1.281 | 5.542 | 4.510 | 1.23× | 0 |
| Vented module | 1.195 | 0.968 | 3.180 | 2.862 | 1.11× | 0 |
| Internal Altium | 0.980 | 0.694 | 2.328 | 2.119 | 1.10× | 0 |
| Internal KiCad | 0.261 | 0.133 | 0.814 | 0.680 | 1.20× | 0 |
| **Sum** | **15.588** | **10.673** | **32.468** | **27.938** | **1.16×** | **0** |

The setup took 31.5% less time overall, the entire run 14.0% less.
Single runs include normal variation. The board's matrix preparation
overlaps some of setup, so a second saved in setup may save less than
a second in total. All ten runs had identical result records, including
all per-part and per-layer temperatures, power and heat routes. Every
mesh coordinate, requested point index and nodal temperature matched
exactly. Separate builds of the nine distinct boards also preserved
triangle connectivity, per-layer copper fractions, region shares and
drilled-hole node weights.

## Preparing the board matrix

A sheet has a sorted list of conducting neighbours at each node. Every
through-thickness link joins the same node number on another sheet, so
its column falls before or after all of those neighbours. We can place
the link directly and leave room for every diagonal, even at a node
with no triangles. This removes two temporary sparse matrices, a sparse
sum and a sort. When adding components and barrels, most boards can
keep the position maps at 32 bits while updating them. The preliminary
pass for PARDISO uses just the sparsity pattern.

The following timings measure pattern construction in isolation on real
meshes and component connections. They include the board stack and the
component insertion. The memory figures sum the resulting arrays in
those two objects, in decimal MB. They exclude the single-sheet pattern
and temporary arrays.

| Board | Before, s | After, s | Before, MB | After, MB |
|---|---:|---:|---:|---:|
| Internal KiCad | 0.074 | 0.034 | 34.36 | 27.25 |
| QFN KiCad | 0.275 | 0.126 | 87.21 | 76.26 |
| Populated 15-PQFP | 0.245 | 0.120 | 81.93 | 65.09 |
| SEMI PQFP | 0.727 | 0.374 | 260.30 | 206.54 |

The retained indices and insertion maps agreed element for element on
the four boards and on 250 random stacks with five sets of extra entries
each. A separate ten-board run with the new pattern and the same board
code as above took 27.263 s in `run_analysis`, compared with 27.938 s.
The two tasks partly overlap, which limits the time saved on the whole
solve. Temperatures, mesh coordinates and result records matched exactly.

For reproducible comparisons, use the same BLAS thread setting and
import order in both processes. Importing FYTA ahead of NumPy in only
one driver set `OPENBLAS_NUM_THREADS=1` in its child processes. This
changed QFN temperatures by about 10⁻¹² K. A control with the same
setting on both sides restored bitwise agreement.

An independent follow-up kept the sort buffers small when all row,
column and entry numbers fit in 32 bits. The fallback still forms its
combined row and column key at 64 bits. In four alternating trials per
version, the median time to prepare the sheet, stack and component
patterns together fell from 0.597 to 0.441 s on SEMI and from 0.197 to
0.155 s on QFN KiCad. The arrays retained on SEMI fell from 272 to 258 MB.
These measurements include preparing the sheet, which the table above
excludes. Both sorting paths matched the original on 250 random stacks
each. Five fresh correlations runs took 17.853 s before and 17.476 s
after in total with identical results. QFN KiCad ran slower in this set
of single runs, 2.005 s to 2.107 s.

### Filling the matrix and finding the outline

A directed edge occurs in exactly one triangle at the board's perimeter
and at the boundaries of holes. Counting those entries in the sheet's
existing assembly map yields the boundary in endpoint order. The model
also sums the conductance of identical hidden sheets once and writes all
sheets into the matrix separately. This avoids an extra copy of the
entire stack.

| Board | Matrix values before / after, s | Boundary before / after, s |
|---|---:|---:|
| Internal KiCad | 0.059 / 0.044 | 0.019 / 0.003 |
| QFN KiCad | 0.159 / 0.152 | 0.050 / 0.007 |
| Populated 15-PQFP | 0.154 / 0.118 | 0.054 / 0.007 |
| SEMI PQFP | 0.485 / 0.367 | 0.186 / 0.023 |

These are isolated measurements with the sparsity pattern prepared,
independent of the compact sorting trial.
Each number is the median of two timed builds per version after a
warm-up. Matrix row pointers, column indices, values and boundary lengths
matched exactly. In fresh processes these four boards and the SEMI wind
tunnel took 17.853 s in total before this change and 17.454 s after, with
no differences in results or nodal temperatures. A substantial part of
the calculation runs alongside PARDISO's reordering.

### Gaps under components

Of the nine distinct boards, the two QFN imports have active gap
connections. Their conductances change with temperature but their
positions stay fixed during a solve. The first update records the order
in which SciPy sums duplicate connections. Later updates fill the
existing entries in the same order. The first merge of the gap entries
into the board matrix now uses one insertion mask for both columns and
values. Row counts also give the new positions of the diagonal entries.

All times here are in milliseconds. First update is a single measurement,
repeat is the better of two 30-update averages, and first merge is the
median of four trials.

| Board | First update, before / after | Repeat, before / after | First merge, before / after |
|---|---:|---:|---:|
| QFN Altium | 2.06 / 3.93 | 1.46 / 0.12 | 35.46 / 12.90 |
| QFN KiCad | 1.52 / 3.87 | 1.34 / 0.11 | 33.16 / 15.90 |

The sparse rows, columns and values matched on both boards under varying
temperatures, 1,200 random duplicate sums and 250 random matrix merges.
Fresh correlations runs matched every nodal temperature and result record.
QFN KiCad took 2.399 s before and 2.260 s after. The controls had no
gap connections and illustrate the run-to-run spread. Sandbox took
1.671 s then 1.715 s and the vented module took 2.931 s then 2.906 s.

## What the workers did

Elapsed seconds in the original code, measured inside the worker functions.
Threads overlap, so their times cannot be added to the main thread's time.

| Board | Longest layer union | Longest layer clean | Longest copper share calculation |
|---|---:|---:|---:|
| Populated 15-PQFP | 1.244 | 0.213 | 2.238 |
| SEMI PQFP | 0.101 | 0.021 | Conforming mesh |
| QFN Altium | 0.216 | 0.041 | Conforming mesh |
| Vented module | 0.025 | 0.006 | Conforming mesh |

The populated board's two layers differ sharply. Combining 2,400 nets
took 1.244 s on one layer. Combining 105 nets on the other took 0.029 s.
The first worker spent 1.523 s intersecting polygons in its 2.238 s share
calculation. The second took 0.631 s in total. This board also builds a
766,131-triangle conforming mesh before the existing 600,000-triangle
limit sends it to the 155,629-triangle coverage mesh.

SEMI created 497,438 triangle polygons in 0.479 s to place a single part.
The original code already tests which triangles its boundary crosses. It
creates the polygons and builds a spatial index before doing that test.
The same cost appears in drilled-hole placement even if the holes cover
only a small part of the mesh.

## Preparing the triangles

Ordering integer coordinate pairs by x and then y preserves the original
vertex numbers and the order in which the triangulator receives edges.
The mesher still checks the actual triangle count before switching to
coverage. An over-limit mesh can be released before renumbering nodes,
matching the barrel centres or finding the winding of its triangles.
For the retained mesh, winding, area, shortest edge and any centroids
needed for copper classification now share one set of corner coordinates.

These timings replay the retained triangles of each real board. They
include renumbering, orientation, areas, edge lengths, bounding boxes
and the centroids used for conforming copper. Each figure is the median
of four alternating trials per version, in milliseconds.

| Board | Triangles | Before | After |
|---|---:|---:|---:|
| Internal KiCad | 65,509 | 19.1 | 7.8 |
| Internal Altium | 249,916 | 83.3 | 35.5 |
| QFN KiCad | 151,736 | 47.5 | 21.7 |
| QFN Altium | 151,552 | 47.2 | 21.8 |
| Vented module | 142,710 | 43.9 | 20.2 |
| Sandbox | 133,241 | 40.3 | 16.5 |
| JEDEC | 77,028 | 22.1 | 9.2 |
| Populated 15-PQFP | 155,629 | 36.7 | 17.8 |
| SEMI PQFP | 497,438 | 160.1 | 66.2 |

The arrays and shortest edges matched on all nine meshes. Separate
checks covered 250 sets of duplicate and widely separated signed integer
pairs, 500 random meshes including clockwise input and missing vertices,
and 500 calculations from empty caches with single or double precision.
The populated board also avoids 57 ms of work renumbering and orienting
the 766,131 discarded triangles, measured separately on Triangle's raw
output.

In five cold correlations runs, starting from the board optimisations
in the first table and including the saved-mesh changes below, setup
fell from 7.564 to 7.053 s. Total time fell only from 16.464 to
16.380 s. SEMI and the vented module were slower overall in this sample,
5.039 to 5.222 s and 2.862 to 2.905 s. Internal KiCad, QFN KiCad and
the populated board were faster. All five matched every nodal temperature
and result record.

The populated board still spent 1.295 s waiting for the layer unions and
1.180 s inside the two triangulations in a separate sampled run. Of that
second figure, about 0.82 s went to the oversized conforming mesh after
its edges had been prepared. Predicting that decision in advance would
save work, but a wrong prediction changes the mesh. Both the copper union
and triangulation already run in compiled libraries. Improving the first
run further calls for reducing their work while keeping the same vertices
and connectivity.

### Overlapping the copper union and edge preparation

The mesher can now begin while the original fixed-precision union runs.
The opportunity arises on a fresh build with at least four logical
processors and a layer with 4,096 or more input coordinates. Cached or
already prefetched unions take their normal path. For valid 2D polygons
on the copper grid, a second union uses integer grid units in floating
point. It starts from independent copies. If the result is valid and
still on the grid, it can supply the provisional edges.

Before passing a graph to Triangle, reporting progress or starting
matrix work, FYTA compares **every layer** with the original union.
Precision, ordered binary geometry and the spatial reference identifier
must all agree. An error in provisional work or a mismatch discards the
edges and runs the ordinary path. The original union is the one cached.
Cancellation after verification propagates normally. The tests also
reverse the order of an otherwise identical ring, move a boundary and
change precision or the spatial reference alone.

Fresh correlations runs timed the full analysis and the time through
board setup in seconds. This comparison includes the sparse region
changes below. Each populated result is the mean of two runs, with
the controls at the two ends. The others are one pair each.

| Board | Setup before / after | Full run before / after |
|---|---:|---:|
| Populated 15-PQFP | 4.374 / 3.937 | 5.478 / 5.019 |
| QFN Altium | 0.673 / 0.598 | 1.909 / 1.848 |
| QFN KiCad | 0.655 / 0.638 | 1.957 / 1.899 |
| SEMI PQFP | 1.044 / 0.948 | 4.530 / 4.454 |

All four matched the ordered copper, mesh arrays, nodal temperatures,
part and layer reports, heat routes and balance exactly. Forcing the
ring-order mismatch on the populated board took 5.367 s and also
matched. An earlier experiment that checked the union after triangulating
ran in 4.368 s, but would have given a native triangulator unverified
edges. The version above waits first. The populated board spent another
0.68 and 0.71 s waiting for the original union at that point.

### Preparing an alternative coverage graph during that wait

A coverage mesh follows the original board and component outlines.
Its edges can be prepared independently while the union is still
running. In automatic mode the trial does this on the calling thread
when the cleaned layers reach half the 40,000-vertex limit and the
regular copper check would wait. Triangle still receives the verified
conforming graph first. The actual count from that call decides whether
to triangulate the coverage graph. The alternative can be discarded.
If its preparation failed, the normal attempt still runs if needed.

These measurements varied the **board mesh quality** on the populated
15-PQFP project. Both Standard figures average two fresh runs with the
controls at the ends. Draft and Fine have one pair each.

| Mesh | Conforming triangles | Coverage triangles | Setup before / after, s | Full run before / after, s |
|---|---:|---:|---:|---:|
| Draft | 731,700 | 95,889 | 3.114 / 3.042 | 3.855 / 3.740 |
| Standard | 766,131 | 155,629 | 3.261 / 3.147 | 4.397 / 4.262 |
| Fine | 841,982 | 265,412 | 3.844 / 3.556 | 5.898 / 5.526 |

The ordered copper, mesh arrays, temperatures, weights, layer and part
reports, heat routes and balance all matched exactly within each mesh
quality. The tests also force the original mesh to be kept, end the
wait early, fail to prepare the spare graph and reject the provisional
copper. No call to Triangle precedes the copper check.

Taking the extra step of triangulating the alternative before finding
out whether it was needed took 3.586, 4.083 and 5.412 s respectively.
It would allow an unnecessary call into the native library. A separate
process trial for Standard took 4.988 s against its own 5.324 s control
and used a further 61 MiB of peak working set in the child. On SEMI,
forcing that process to run when the conforming mesh would be kept
cost 67 ms overall. Both alternatives were set aside.

## Repeated runs

FYTA already retains the last copper union, mesh, triangle shares, barrel
weights and conduction matrix in memory. With unchanged geometry a second
model build, including reading the parts but excluding the solve, took
0.503 s for the populated board, 0.084 s for SEMI and 0.034 s for QFN.
On the populated board pad reconstruction and dissolving the pad shapes
accounted for most of that repeat time.

The revised build remembers up to 64 pad outlines by the complete pad
records and mounting layer. Each call gets its own geometry. The body
size and placement still come from the current setup. A second bounded
cache remembers the original GEOS union of disjoint pad shapes. Using
them directly changed the order of summation and the last bit of 78
out of 500 synthetic weight calculations. Keeping the union order
restored exact agreement on all 500.

## Editing after reopening a saved solve

The solver can recognise a saved mesh from the ordered raw copper
geometries on each layer, including their coordinate precision. The
second check covers the outline, barrels, forced copper fills, regions
to preserve or refine, mesh settings, mesher limits and library versions.
The solve file has its own board, variant and solver checks. Reusing a
mesh still rebuilds the physical model with the current powers, materials
and conditions.

Alongside the mesh the saved result can carry up to 2 MiB of sparse
triangle shares and hole weights, each checked against the corresponding
shape or disc geometry. The first trial changed ambient temperature by
5 K and measured the build through model placement, in seconds. It
excluded loading the saved file, factorisation and solving. The
reopen column cleared in-memory geometry caches and loaded the saved
analysis. The last column is the compressed size of the sparse records
alone, rounded to decimal kB.

| Board | Build from scratch | Same session | Reopened | Sparse records, kB |
|---|---:|---:|---:|---:|
| QFN KiCad | 0.694 | 0.032 | 0.055 | 74 |
| Populated 15-PQFP | 4.284 | 0.164 | 0.448 | 191 |
| SEMI PQFP | 1.229 | 0.051 | 0.108 | 198 |
| Internal KiCad | 0.113 | 0.006 | 0.012 | 5 |

All four builds matched the fresh mesh arrays, part nodes and weights
and barrel nodes and weights. A separate full solve on internal KiCad
changed both power and ambient temperature and matched every fresh nodal
temperature exactly.

To include the solve, three separate Python processes saved a result,
ran a fresh calculation at +5 K ambient, then loaded the saved result
and recalculated at that same higher ambient. They used the same design
and copper caches. These timings include the geometry checks and model
rebuild in `run_analysis`. Opening the saved analysis is timed separately.

| Board | Fresh run, s | Reading saved solve, s | Run after opening, s |
|---|---:|---:|---:|
| Populated 15-PQFP | 5.706 | 0.078 | 1.788 |
| QFN KiCad | 2.063 | 0.083 | 1.662 |

Each run reproduced the full nodal temperature field, mesh coordinates,
triangle connectivity and per-layer copper exactly. Two worker processes
were allowed. Neither board met the size threshold to start them.
Forcing the two-worker path separately on the populated board started
the workers for the 6.477 s fresh run and skipped both after restoration.
Opening took 0.077 s and the run took 1.801 s. That check also matched
all temperatures and mesh arrays exactly.

### Reusing the pad and body weights directly

The first version recognised each area after removing the overlap
between its pads. Reopening still needed the same GEOS union to look
it up. The mesh now recognises the original ordered pad outlines before
that operation. Direct triangle shares and those after removing overlap
have separate keys. The builder takes the non-zero shares in triangle
order, so it can place a part without making a whole-board array per
region. The public `tri_share` method still returns a fresh dense array.

With the same +5 K change, these are median build times from three
runs. Before and after ran in separate Python processes. Each reopened
build cleared the geometry caches and restored the saved mesh. The last
column is one full correlation run in each process after restoring the
mesh, with the retained factorisation switched off.

| Board | Same session, ms | Reopened, ms | Reopened with solve, s |
|---|---:|---:|---:|
| Populated 15-PQFP | 179 → 137 | 471 → 313 | 1.540 → 1.372 |
| QFN KiCad | 30 → 22 | 52 → 32 | 1.493 → 1.427 |
| Internal KiCad | 4 → 6 | 9 → 7 | 0.507 → 0.499 |

The mesh, area weights and original and changed nodal temperatures
matched byte for byte. The time saved depends on how many pads need
combining. The short internal example shows little difference. These
runs show no consistent improvement on the first solve from scratch.

### Remembering each footprint and finding its reference lead

Heat routes use the nodes inside the body and pads with a 1 µm edge
allowance. Building that buffered polygon again on each edit took a
substantial share of a repeated build. Its node numbers now share the
mesh's existing region and saved-file budgets. Matching both shapes is
required. The board reference calculation for ψJB also filters all
leads of a package together, retaining pad order for equal distances.

Using a recorded mesh, the same build ran twice with each version
after warm-up. The table gives the means in milliseconds. The final
column is the raw size of the extra footprint arrays in the existing
2 MiB allowance. It excludes compression.

| Board | Build before | Build after | Footprint nodes, kB |
|---|---:|---:|---:|
| Populated 15-PQFP | 133.9 | 50.4 | 383 |
| SEMI PQFP | 41.2 | 19.8 | 323 |
| QFN KiCad | 17.3 | 12.5 | 84 |
| Vented module | 92.4 | 86.4 | 102 |
| Sandbox | 11.5 | 10.3 | 92 |
| Internal KiCad | 2.2 | 1.7 | 6 |

Every part's footprint, heat and reference node lists and weights
matched. The lead search alone on the populated board took 19.3 ms
before and 10.3 ms after. STEP reads were a small target in this
test set. The QFN KiCad example read nine bodies from two models in
6.2 ms with the model cache available. The populated example used
no STEP models. Of its 99 ms resolving bodies on the first call,
93 ms went into the pad outlines. Resolving them again took 4.3 ms.

### Small component areas and their nearest nodes

When the corners of the covered triangles number less than one eighth
of the nodes on the board, their node numbers are compacted for the
area sum. This avoids clearing and scanning an array the size of the
whole board per part. Each bin gets the same values in the same order.
Heat and shade retain their respective orders of multiplication and
division by three.

For a body's nearest air node the distance to any sample puts an upper
bound on the minimum distance. Checking one node in 128 gives a cheap
bound. A strip twice that far either side of the body's centre includes
every possible minimum, with room for rounding. The final distance
calculation visits those candidates in the original order, so ties
still give the first node.

The vented module's 120 recorded regions took 23.9 ms for their sums
and 4.2 ms with compact bins. Searching for the centres of 45 regions
on the populated board took 31.1 ms before and 4.5 ms with the strip.
These isolated tests include extra centre searches on some parts. The
table measures the actual model build on a retained mesh. Each entry
is the median of six calls in one process. The vented module averages
two such medians per version with the controls at the two ends.

| Board | Build before, ms | Build after, ms |
|---|---:|---:|
| Vented module | 85.0 | 56.8 |
| Populated 15-PQFP | 54.1 | 52.9 |
| QFN KiCad | 13.6 | 10.9 |
| SEMI PQFP | 21.4 | 16.0 |
| Internal Altium | 13.7 | 11.6 |

All five matched every part and body weight, air node, shaded area
and reference in the first and repeated builds. Nodal temperatures,
part and layer reports, heat routes and balances also matched in the
first analysis. The complete vented analysis took 2.623 s before and
2.423 s after. In the other four single pairs the whole-run changes
ranged from 25 ms faster to 235 ms slower. Those variations elsewhere
in the solve exceed the savings measured on the model builds.

### Repeating a placement after changing the power

Three calculations were still recurring on a retained mesh. One was
constructing the rotated body from the pads. Its 64-entry cache now
checks the exact pad records, mounting layer, centre, angle and body
dimensions. It holds WKB bytes so concurrent calls get their own
geometry. The other two were finding the reference lead and the air
node. The mesh can retain copies of the reference nodes and weights
under the exact body, pads and omitted pad outlines. The air node is
keyed by the body's centroid, with a limit of 1,024 entries per mesh.

Across seven designs, each of five versions ran six times after
warm-up with the order reversed on alternate rounds. All 210 model
builds matched the control's mesh, copper, shade and part, body and
barrel data. The sum of the seven median times was 182.6 ms. With
one change at a time it fell to 146.9 ms for the outlines, 153.5 ms
for the reference and 156.2 ms for the air nodes. Together the three
took 107.6 ms. The vented module went from 70.6 to 28.0 ms and the
populated board from 51.5 to 35.0 ms.

The conduction matrix and its structure are reused only after checking
the arrays on which they depend. Hashing the same contiguous bytes
with SHA-256 took 9.9 ms compared with 41.6 ms for the previous 20-byte
BLAKE2b digest. These are sums of medians of eight alternating pairs
per design on this CPU. Only these two in-memory keys changed. File
identities and saved-result checks retain their existing format.

Seven fresh paired correlations analyses and repeats with the ambient
raised by 2 K then checked the combined geometry and key changes.
All 14 comparisons converged with matching mesh, part, body, contact,
barrel, nodal, balance and report digests. On the repeats, time to
the first board solve dropped from 54 to 22 ms on the vented module,
41 to 29 ms on the populated board and 15 to 8 ms on the internal
Altium example. The remaining four differences were 2 ms or less.
Whole-run times were more variable. For example, vented went from
369 to 321 ms on the repeat and SEMI from 1,216 to 1,218 ms.

### Where correlations still spend time

The ten cold Standard calculations ran again in fresh processes with
the saved geometry weights, solver and convection changes in place.
These timings precede the experiments with parallel placement and
moving the part reporting work. Function timers included work in
other functions called from each one. Background threads overlapped
the caller, so these rows do not add up to the total.

| Ten runs combined | Seconds |
|---|---:|
| Complete analyses | 24.996 |
| Before the first board solve | 9.148 |
| Meshing with copper | 5.413 |
| Placing bodies and drilled holes | 1.360 |
| Footprint and reference nodes for reporting | 0.484 |
| PARDISO symbolic analysis on the worker | 8.182 |
| Caller waiting for symbolic preparation | 7.160 |
| Numerical factorisation | 2.174 |
| Direct substitutions | 1.864 |

The populated board spent 2.72 s in meshing alone. The two SEMI
runs together spent 3.12 s waiting for symbolic preparation. These
waits made it worth checking which parts of the calculation could
start before the reporting work finished.

### Parallel placement

Each trial repeated placement on the same triangles, clearing the
region weights each time. Up to eight threads previously worked
together on large intersections within a single region. The trial
divided them between regions. Times below are means in milliseconds for
rebuilding the model with the mesh already available. Each case
had three ordinary runs and two per alternative, except SEMI which
had two and one respectively.

| Design | Ordinary | 2 regions, 4 threads each | 4 regions, 2 threads each | 8 regions, 1 thread each |
|---|---:|---:|---:|---:|
| Populated 15-PQFP | 658 | 496 | 398 | 367 |
| Vented module | 552 | 414 | 344 | 309 |
| QFN KiCad | 213 | 174 | 171 | 159 |
| QFN Altium | 196 | 161 | 168 | 166 |
| Sandbox | 104 | 90 | 73 | 73 |
| SEMI PQFP | 372 | 374 | 411 | 540 |

All 90 repeats on the ten projects agreed exactly with their own
first build on the exposed areas, parts, bodies, heatsinks, contacts,
barrels and heat sources. With one large part as on SEMI there is
too little independent work, and dividing its intersections remains
faster. The other designs benefit most when several large parts
can be placed together.

A separate trial timed the choice of which vertices to test against
a region. Marking the first vertex of each uncut triangle, then taking
the marked vertices in order, gave the same decisions as sorting.
Across 51 selections from SEMI, QFN KiCad and the populated board,
marking was faster every time. On SEMI the sum of the median times
fell from 33.3 to 17.3 ms. Each method ran four times per selection.
Very small regions still suit a local sort that need not visit the
rest of the board.

The selected path only places regions in parallel on a fresh mesh
with at least four regions and four available cores. It shares the
eight-worker budget between regions and intersections. Each worker
reads its own geometry and the main thread collects results in part
order. A failed region calculation falls back to ordinary placement.
On a rerun the existing sparse weights take precedence.

The following pairs include vertex marking and the guarded placement
change. One fresh process ran each version, alternating which came
first between designs. The placement column measures from the return
of the mesh builder until the board model starts preparing its matrix.

| Design | Placement before and after, ms | Whole correlations analysis, s |
|---|---:|---:|
| Populated 15-PQFP | 805 → 435 | 4.619 → 4.327 |
| Vented module | 602 → 336 | 2.343 → 2.056 |
| QFN KiCad | 202 → 179 | 2.172 → 1.892 |
| SEMI PQFP | 391 → 353 | 5.040 → 4.382 |
| Internal Altium example | 297 → 231 | 1.791 → 1.707 |
| Sandbox | 110 → 82 | 1.525 → 1.477 |

All six pairs converged with identical mesh and copper data, parts,
body attachments, nodal temperatures, heat routes, balance and
reports. SEMI retained ordinary placement. Most of its whole-run
difference arose in other stages, including factorisation. These
measurements predate the later local geometry and native solver changes.

### Preparing the first factorisation

The nodes used to report board temperatures and routes do not affect
the areas carrying power or the solver's matrix. A trial found them
after starting the symbolic analysis. If placement stops at that
point, it drops only the analysis started for that model. The trial
also gave PARDISO the positions of the diagonal after inserting the
couplings between the board, bodies, heatsinks and air. It could then
locate the upper triangle directly, as it already did on a plain board.

The first pair on each design timed a fresh Standard correlation
calculation. Each then ran again with the air temperature raised by
2 K. The two versions alternated which went first.

| Project | First run, s | Waiting for symbolic preparation, s | Edited run, s |
|---|---:|---:|---:|
| QFN KiCad | 1.890 → 1.931 | 0.576 → 0.576 | 0.325 → 0.322 |
| Sandbox | 1.534 → 1.461 | 0.490 → 0.452 | 0.502 → 0.447 |
| Vented module | 2.272 → 2.083 | 0.681 → 0.561 | 0.370 → 0.351 |
| Populated 15-PQFP | 4.602 → 4.505 | 0.473 → 0.251 | 0.402 → 0.420 |
| SEMI PQFP | 4.321 → 4.411 | 1.459 → 1.418 | 1.241 → 1.216 |
| Internal KiCad | 0.583 → 0.665 | 0.262 → 0.265 | 0.108 → 0.119 |
| **Total** | **15.202 → 15.055** | **3.940 → 3.522** | **2.949 → 2.875** |

The shortened wait is clearest on the two boards with many components.
The effect on the entire run is smaller and three first runs took
longer. The edited runs did no symbolic analysis. Every pair converged
and agreed exactly on mesh arrays, part weights, all temperatures,
reports, heat routes, balance and iteration count.

Four more measurements per version replayed the same input to
PARDISO, timing only preparation of the arrays. On QFN KiCad the
mean fell from 47.2 to 21.5 ms, and on Sandbox from 41.6 to
20.4 ms. The upper triangle map fell from 17.70 to 8.85 MB and
from 15.60 to 7.80 MB respectively. The vented module already used
that map and changed from 28.3 to 28.5 ms. The full CSR pattern,
one-based solver indices and every entry of the map matched.

### Optional C++ packing

The Windows extension can prepare the same upper triangle in two
passes. It checks the column order and finds the diagonal in each
row, then copies the upper entries and their original positions.
Each thread writes separate rows. The ordinary NumPy path remains
available if the extension is absent, older, or cannot handle the
pattern. The loader used by correlations does not import Numba.

The trial built the extension with Zig. These are medians of three
alternating trials on the same assembled patterns. They include
retaining the pattern for later checks and exclude the call into
PARDISO. The comparison already uses the improved NumPy diagonal
lookup above. Every input array and index map matched.

| Design | Stored entries | NumPy, ms | C++ 1 thread, ms | C++ 4 threads, ms | C++ 8 threads, ms |
|---|---:|---:|---:|---:|---:|
| SEMI PQFP | 10,740,842 | 67.78 | 46.83 | 25.10 | 23.49 |
| QFN KiCad | 3,968,460 | 25.02 | 17.09 | 9.66 | 8.38 |

The improvement applies to preparing a new factorisation. Reusing
an existing one skips this step altogether.

In six paired correlations runs, time from requesting the packed
matrix to entering PARDISO fell from 60 to 25 ms on SEMI, 37 to
9 ms on the populated board and 38 to 14 ms on the vented module.
The time saved in this interval ranged from 4 to 35 ms. Other work
overlaps it. The whole first analysis was faster on four boards and
slower on two. For example, SEMI went from 4.382 to 4.187 s and the
sandbox from 1.459 to 1.508 s. Raising the ambient by 2 K for a repeat
skipped packing in every case. All twelve comparisons converged with
identical mesh, nodal, report and route digests, without loading Numba.

## Initial guesses for natural convection

The first calculation starts from a uniform board temperature. Once
the first linear solve has located the hot spots, the overall level of
that temperature field can still be wrong. Adding the same offset to
all the temperatures leaves internal conduction unchanged. The heat
lost at the boundaries gives an estimate of the offset needed to
balance the input power.

An experiment compared six ways to use that estimate. Seven boards
with natural convection each had one ordinary solve, then six more
on the same model. The first board tried the alternatives in the
order below, the next in reverse and so on. All could reuse the
factorisation. Each started without a previous temperature field.
These are totals for the board solves, including the corrections.

| When the estimate was applied | Nonlinear steps | CG steps | Time, s | Worst change at any unknown, K |
|---|---:|---:|---:|---:|
| Never | 32 | 48 | 3.080 | 0 |
| Uniform start only | 32 | 55 | 3.010 | 0.000015 |
| After the first step | 30 | 41 | 2.741 | 0.000089 |
| After each of the first two | 28 | 36 | 2.618 | 0.000086 |
| After every intermediate step | 28 | 35 | 2.624 | 0.000072 |
| Uniform start and every intermediate step | 29 | 43 | 2.807 | 0.000073 |

The first two corrections cost 51 ms in total. Each took one Newton
step on the total heat loss. The face slopes came from the convection
correlation at two temperatures 0.01 K apart and the derivative of
the radiation flux. For the edges and parts the estimate used 1.2
times their conductance. Each correction was limited to 75% of the
last step's size and could remove at most 75% of the smallest positive
rise. The ordinary iteration still decides convergence, computes heat
routes and supplies all reported temperatures.

### Starting a fresh calculation

Each side of each pair used a fresh Python process and the same board
and copper files. The first board ran the ordinary version first, the
next ran the two corrections first, alternating throughout. The whole
run is `run_analysis`. The board solve includes matrix construction
and factorisation. Every result converged at 0.001 K. A third run on
each mesh used 0.00001 K without a correction. The last column shows
the maximum difference from that tighter run over **all** unknowns,
in millionths of a kelvin.

| Board | Whole run, s | Board solve, s | Nonlinear steps | CG steps | Difference from tighter run, µK |
|---|---:|---:|---:|---:|---:|
| QFN KiCad | 1.848 → 1.764 | 1.248 → 1.212 | 5 → 4 | 5 → 4 | 4.7 → 9.3 |
| Populated 15-PQFP | 4.800 → 4.551 | 1.078 → 1.058 | 5 → 4 | 10 → 9 | 5.8 → 36.8 |
| SEMI PQFP | 4.337 → 4.316 | 3.388 → 3.368 | 5 → 5 | 10 → 7 | 72.6 → 12.5 |
| Internal KiCad | 0.600 → 0.574 | 0.488 → 0.464 | 4 → 4 | 6 → 4 | 36.7 → 0.2 |
| Vented module | 2.321 → 2.202 | 1.604 → 1.405 | 4 → 3 | 6 → 3 | 1.2 → 1.6 |
| JEDEC PowerPAD | 0.971 → 0.967 | 0.827 → 0.820 | 4 → 4 | 4 → 4 | 4.2 → 0.3 |
| Internal Altium | 1.766 → 1.758 | 1.126 → 1.138 | 5 → 4 | 7 → 5 | 0.1 → 0.8 |
| QFN Altium | 1.915 → 1.723 | 1.407 → 1.200 | 5 → 4 | 5 → 4 | 4.7 → 9.3 |
| Total | 18.557 → 17.854 | 11.166 → 10.664 | 37 → 32 | 53 → 40 | |

Together the eight runs were 3.8% quicker and their board solves
4.5% quicker, including 84 ms spent on the corrections. With one
fresh pair per board, individual times include variation in meshing
and factorisation. Internal Altium's board solve took 12 ms longer.
The correction changed the last digits and moved five boards further
from their tighter results. The maximum difference between the two
ordinary-tolerance results was 0.0000852 K at any unknown, 0.0000666 K
at a part and 8.73 µW on any heat route. The largest absolute heat
imbalance was 1.21 × 10⁻¹¹ W.

The correction is confined to standalone natural convection with a
Standard board mesh, the default tolerance and no previous starting
field. Solved air keeps its own starting calculation, including when
its first step uses correlations. Separate surroundings, sunlight,
forced air, fixed temperatures, heatsinks, contacts, enclosures,
distributed sources and add-on solids are excluded. A solve that
fails to converge retries without the correction.

The two runs on each of QFN KiCad, populated 15-PQFP, internal KiCad
and the vented module then continued with three edits. They increased
ambient temperature by 5 K, increased power by 5%, then returned to
the original ambient at 90% power. Each used its own preceding result.
The largest difference during the twelve edits was 4.11 × 10⁻⁸ K.
Additional tests covered swapping a 1 W load between parts, the desktop
worker, reopening saved temperatures, switching to the first air solve
and 24 plate calculations without MKL.

### Where the upward plate changes equation

At a Rayleigh number of 10⁷ the upward natural convection correlation
switches from a fourth root to a cube root. The heat loss has a jump
there. A test plate had a length chosen to reach that change at a 40 K
rise. The tests varied radiation, pressure, input power and the share of
the load concentrated at a corner. Three of the first 140 trials with
the estimate appeared to converge when both ordinary and tighter
iterations stalled. Another needed the retry.

The solver now leaves the estimate off whenever heating a plate could
reach that jump. For a surface above ambient, ΔT divided by the absolute
film temperature is less than two. The kinematic viscosity ν and thermal
diffusivity α in the air table both increase with temperature. Evaluating
them at ambient therefore gives an upper bound of **2gL³/(να)** on the
Rayleigh number. The largest such bound for the horizontal boards in
the table above was 4.20 × 10⁶. Vertical plates have a continuous
correlation.

With that guard, the same 140 checks agreed on convergence. In 122
cases both versions converged and the largest difference from the
0.000001 K reference was 0.000226 K. In 18 cases neither version
converged. These remain unresolved calculations.

The same bound protects the starting field after a power edit.
In 60 changes from a lower power, supplying that field had led to two
more apparent convergences at the jump. Once guarded, 46 runs converged
and 14 stalled, matching the ordinary and tighter starts. The largest
difference from the tighter result was 0.000083 K.

## Correlations after editing a power or the ambient temperature

The desktop can supply the previous result as a starting point on the
same board. The first solve estimates a uniform temperature rise from
the power, exposed area, convection and radiation. On a repeat the ratio
of the two uniform estimates scales the previous rise at every unknown.
This retains the hot spots and allows for the change in the amount of
heat each face can shed. Using the old rises unchanged sometimes made
the linear solve take more steps and lost time overall.

The estimate is only an initial iterate. The solver still checks the
residual, heat balance and largest temperature change. If a restart
fails to converge, it retries from the ordinary start. A single CLI
analysis, solved air and a forced repeat with no change keep their usual
starting points.

Reuse requires a converged positive-power result, the very same mesh,
the same retained conduction matrix and the same order of unknowns.
The conditions must agree except for ambient temperature. Each part's
power must remain between half and twice its previous value. A large
shift in the location of the heat can otherwise make the old field a
poor guess. The check excludes a restored or copied mesh, sunlight,
separate radiation surroundings, spread heat, warming streams, fixed
regions, heatsinks, contacts, enclosures and add-on solids.

### Paired edits

Each board started with one standard solve. The same process then ran
each edit with and without the previous result, alternating their order.
Both could use the retained mesh and factorisation. The previous result
for the next edit came from the restart series. The times below include
building the model, solving and reporting in `run_analysis`. Each pair
compares one starting point with the other.

| Board | Edits | First +5 K edit, ms | Whole sequence, s | Worst part change, K | Worst layer peak change, K |
|---|---:|---:|---:|---:|---:|
| QFN KiCad | 4 | 409 → 280 | 1.647 → 1.303 | 0.000013 | 0.000013 |
| Populated 15-PQFP | 8 | 487 → 308 | 3.793 → 2.950 | 0.000040 | 0.000040 |
| SEMI PQFP | 4 | 1,034 → 752 | 4.550 → 3.174 | 0.000041 | 0.000048 |
| Internal KiCad | 8 | 137 → 96 | 1.064 → 0.916 | 0.000120 | 0.000125 |
| QFN Altium | 2 | 390 → 288 | 0.817 → 0.610 | 0.000013 | 0.000013 |
| Sandbox | 2 | 474 → 438 | 0.928 → 0.885 | 0 | 0 |
| JEDEC PowerPAD | 2 | 167 → 178 | 0.346 → 0.351 | 0.000012 | 0.000012 |
| SEMI wind tunnel | 2 | 746 → 545 | 1.520 → 1.041 | < 0.000001 | < 0.000001 |
| Vented module | 2 | 527 → 321 | 1.020 → 0.704 | 0.000018 | 0.000017 |
| Internal Altium | 2 | 371 → 341 | 0.735 → 0.605 | 0.000022 | 0.000022 |

The second edit raised all powers by 5%. On the first four boards the
sequence continued. The single-load boards changed the ambient and
power again. The multi-load boards varied two
powers in opposite directions, reached both individual limits, then
made a much more uneven distribution and swapped the hot and cool
parts. Further changes in ambient tested restarts from each uneven
distribution. All four edits outside the power limits used the ordinary
start and matched it exactly. Sandbox also used the ordinary start on
both edits because it has a heatsink. Its difference in timing gives
an idea of run-to-run variation. On the small JEDEC example the
restart took 11 ms longer on the first edit and saved 6 ms on the second.

Across all 36 edits elapsed time fell from 16.419 to 12.540 s, a 23.6%
reduction. The 30 edits that used the restart took 14.303 and 10.462 s,
a 26.9% reduction. The different initial iterate changes the last digits.
The largest change at any unknown was 0.0001253 K and the largest
balance error was 1.4 × 10⁻¹¹ W. Twelve checks against runs with the
temperature tolerance tightened from 0.001 to 0.00001 K found a largest difference
of 0.0000441 K with the ordinary start and 0.0000623 K with the restart.

Another set of 12 comparisons timed just the board solve on the first four
designs. Each started from its original result, with the ambient raised
by 5 K, all powers raised by 5%, or the ambient lowered by 10 K and
powers raised by 20%. Three alternatives scaled the old field directly
by the power ratio and added an offset. The offset applied the remaining
change in estimated rise to one of three reference temperatures. Scaling
the field by the estimated rise ratio had the shortest total time.

| Initial iterate | Nonlinear steps | PCG back-substitutions | Total, s | Largest change at any unknown, K |
|---|---:|---:|---:|---:|
| Ordinary | 57 | 104 | 5.871 | 0 |
| Ratio of estimated rises | 37 | 74 | 4.217 | 0.000158 |
| Power ratio and offset from the uniform estimate | 44 | 86 | 4.399 | 0.000104 |
| Power ratio and offset from the face area mean | 43 | 78 | 4.554 | 0.000119 |
| Power ratio and offset from the face node mean | 44 | 89 | 5.069 | 0.000137 |

### Comparing scenarios with the same design

Each Standard correlations scenario that changes only the room
temperature or part powers can start from the design as submitted.
The base solve still starts normally. The desktop, report and CLI use
the same rule. Scenario results never supply the next scenario's
starting field. The base must have converged, its settings and resolved
parts must still match the project and the same matrix and mesh checks
apply. A change to the stack, a filled layer or an array of vias keeps
the ordinary start. So do other mesh qualities and a tighter tolerance.

The comparison used Internal KiCad, QFN KiCad, the vented module,
populated 15-PQFP, SEMI PQFP, SEMI wind tunnel, Internal Altium and
JEDEC PowerPAD. Each ran the same list forwards and backwards with
both methods, alternating which method went first across the designs.
The first four edits below were applied to all eight projects. Four
projects also had enough active parts to change two heat loads separately.
Each time covers `run_scenario` with a solved base already available.

| Edit from the original design | Pairs | Ordinary, s | From base, s | Nonlinear steps | Largest change at any unknown, K |
|---|---:|---:|---:|---:|---:|
| Room +5 K | 16 | 7.467 | 5.742 | 62 → 46 | 0.0000624 |
| All powers +5% | 16 | 7.442 | 5.845 | 64 → 46 | 0.0000768 |
| Room +15 K, powers +25% | 16 | 8.057 | 7.018 | 64 → 58 | 0.0000413 |
| Room −10 K, powers −10% | 16 | 7.878 | 6.802 | 62 → 54 | 0.0000636 |
| One part −25%, another +25% | 8 | 2.561 | 2.250 | 32 → 28 | 0.0000254 |
| **Total** | **72** | **33.405** | **27.657** | **284 → 232** | **0.0000768** |

The time saving was 17.2% overall. The two SEMI cases accounted for
4.82 s of the 5.75 s saved. On QFN KiCad the whole list changed by
less than 2 ms and its +15 K, +25% edit was slower, 0.749 to 0.914 s
for the pair of runs.

All runs converged with the usual 0.001 K tolerance. Changing the order
of the list changed no temperature rise at the 10⁻¹¹ K resolution of the
comparison. The two methods agreed on the status counts. Their largest
differences were 0.0000763 K in a reported part temperature, 0.0000757 K
in a scenario's temperature change and 19.6 µW in a heat route.
The largest absolute imbalance was 1.4 × 10⁻¹¹ W. For the +15 K, +25%
edit a separate run at 0.00001 K gave a largest difference of 0.0000441 K
with the ordinary start and 0.0000401 K starting from the base. Five
individual comparisons were slightly further from that tighter check.

A preceding scenario can have displaced the original mesh. Offering the
base mesh again, still subject to its full geometry check, avoided another
build when returning from a filled copper layer to the +5 K edit. The
return took 1.458 → 0.807 s on QFN KiCad and 3.557 → 0.781 s on populated
15-PQFP. The largest temperature change between methods was 0.0000702 K.
Tests also changed vias between scenarios, supplied a stale project,
cancelled a solve and forced a failed start to check the retry.

The desktop checks whether the project, base result and scenario
definition still match the running calculation. Stopping the run
discards its progress and result, including a result already queued
for display. Changing the selection alone keeps the result under the
scenario that ran. Closing the window requests cancellation and allows
up to five seconds for the worker to finish before releasing the
solver. If the worker is still running, the window stays open. Nine
focused tests covered cancellation, changing projects, editing or
removing the scenario and closing a window during a calculation.

## Saving solved air and preparing the view

The window receives a result after the worker takes its snapshot and
prepares the hover lookup. Compression follows on the same worker. The
result is already visible while it writes, but another solve has to wait
for the worker to finish. On reopening, loading and the hover lookup both
run before the window has the result.

For a large snapshot the worker now compresses up to eight 1 MiB blocks
in parallel. They are written in order as standard gzip members. At most
two blocks per thread are in flight. The earlier reader can still read
both pickles. The temporary file replaces the last result only when it is
complete. If a worker cannot start, the remaining blocks are processed
on one thread.
Opening checks the final gzip checksum even when the last pickle ends
just before it.

This first table uses stored Standard GPU results before adding the
index described below, with the imports and solver version key already
loaded. Each figure is the median of three alternating
trials in milliseconds. Each total comes from the duration of that stage
or group of stages. A solve or a fresh board import is outside these timings.

| Stage | QFN Altium before | After | SEMI before | After |
|---|---:|---:|---:|---:|
| Take the snapshot | 29 | 28 | 92 | 60 |
| Prepare the hover lookup | 59 | 39 | 179 | 127 |
| Worker ready to show the result | 91 | 67 | 264 | 187 |
| Compress and write after showing it | 370 | 82 | 1,039 | 140 |
| Total to finish the worker | 475 | 150 | 1,286 | 326 |
| Reload and prepare the view | 166 | 138 | 425 | 380 |

The 33.70 MB QFN snapshot compressed to 13.263 MB before and 13.266 MB
after. SEMI's 89.05 MB snapshot compressed to 35.111 and 35.121 MB.
Peak allocations tracked by Python during the write fell from 27.6 to
14.3 MB on QFN and from 83.0 to 14.2 MB on SEMI. The snapshot code was
unchanged, so the spread in snapshot times is run-to-run variation.
The original reader accepted both new files. Mesh indices, nodal
temperatures, air fields and interpolation maps matched exactly after a
round trip. Both copies produced the same starting fields after increasing
ambient temperature by 3 K.

A separate compression trial found no benefit from keeping threads alive
between saves. Storing less compressible blocks uncompressed took 77 ms
instead of 147 ms on SEMI, but added 1.96 MB. The implementation keeps
level one for the body. Reading the whole QFN file into memory before
unpickling was slower and raised peak allocations from 36 to 108 MB.
The interpolation maps occupied only 36 kB compressed on QFN and 106 kB
on SEMI. Keeping them preserves their benefit when the nodes and air
sampling points match.

The hover lookup already has triangle centroids in its search tree.
Using those centroids for the reach of each triangle avoids gathering
all three corners a second time. The inherited zero reference field now
shares one value across the triangles. In a separate test on SEMI the
lookup took 183 ms before and 137 ms after. Peak Python-tracked
allocations fell from 160 to 66 MB and retained allocations from 52 to
40 MB. The lookup returned the same triangle numbers and interpolation
weights on all nine meshes and 100 random trials.

### Opening a solved-air result in the viewer

When a project requests solved air, has no chassis and has a saved file
for its requested variant and project version, a background thread can
load the air classes and the spatial index library and compute the solver
version key while the board loads. It uses the same single thread as the
normal air warm-up. It does no graphics card work. A clean open, a missing
file and correlations skip this preparation.

The filename is only a hint. The board reader can still resolve a different
variant. In particular, a project with no explicit variant might select one
from its Altium file. The normal reader checks the resolved variant,
design, solver version and setup as before. Preparation never opens a
saved result or changes which one can be used.

These are the two measured times per version in seconds, after a warm-up
for each design. Each run used a fresh Python process to call the viewer's
`_LoadWorker.run` with the saved result and its air model selected. Timings
include project, board, copper, features, result and hover lookup. They
exclude interpreter startup, importing the main window and drawing it.

| Stored result | Original order | With preparation |
|---|---:|---:|
| QFN Altium, Standard GPU | 1.139, 1.097 | 0.693, 0.789 |
| SEMI, Standard GPU | 0.882, 0.962 | 0.843, 0.752 |
| Internal KiCad, correlations | 0.213, 0.209 | 0.216, 0.200 |

Both trials restored every result and its original hottest temperature.
The correlations control queued no preparation and never imported the
air solver. The trials above already use the revised hover lookup and
gzip writer, so their effect is separate from that of import order.

### Reading the gzip members in parallel

The next trial added the compressed lengths of the gzip members to the
header. The largest index added 434 bytes to the whole file. A bounded
queue delivers the inflated blocks in order to the normal pickle reader.
Each block must fit the length limit and pass its own gzip checksum. The
previous loader still read all three files, and the new reader accepted
both forms of older file, a single gzip stream and several members with
no index. All three boards preserved the nodal results, air fields,
interpolation maps and starting fields at 3 K higher ambient.

These are medians of three alternating trials in milliseconds. Both
versions already use the revised hover lookup and parallel writer. The
modules and solver version key were loaded. The memory columns show
peak allocations during the read as tracked by Python in decimal MB.

| Standard GPU | Load before / indexed | Load and prepare view | Peak MB |
|---|---:|---:|---:|
| QFN Altium | 105 / 40 | 143 / 81 | 35.5 / 39.3 |
| SEMI | 276 / 76 | 410 / 236 | 91.8 / 96.3 |
| Vented module | 133 / 43 | 171 / 78 | 45.4 / 51.5 |

In a new process the first read can overlap the imports described above.
On two measured full calls to the viewer's load worker per version, the
mean on QFN changed from 784 to 740 ms, SEMI from 687 to 685 ms and the
internal KiCad correlations control from 240 to 235 ms. The short first
load gave little evidence of an improvement.

When opening another result in the same process, all four indexed trials
beat all four controls on each board. These are medians in milliseconds
for alternating calls to the same viewer worker after a warm-up per
version. Every number is measured independently. Both versions include
the earlier import preparation where applicable.

| Design | Before the read | Reading the result | Preparing the view | Total to return |
|---|---:|---:|---:|---:|
| QFN Altium | 21 / 20 | 103 / 41 | 41 / 40 | 166 / 102 |
| SEMI | 25 / 66 | 254 / 85 | 145 / 147 | 422 / 297 |
| Vented module | 13 / 14 | 126 / 46 | 34 / 34 | 172 / 92 |
| Internal KiCad, correlations | 7 / 5 | 27 / 18 | 12 / 12 | 46 / 35 |

The first value is the original time and the second uses the index. Two
of the indexed SEMI trials spent longer in board loading, before the
reader ran. The slowest of those took 350 ms overall, against 413 ms for
the fastest control.

An independent experiment examined duplicate temperatures. Reconstructing
the board and hidden sheet temperatures and the local air temperatures
from the saved rises and ambient reduced the compressed size from 13.27
to 9.77 MB on QFN and 35.12 to 25.64 MB on SEMI. The arrays matched on
this machine. It required embedding NumPy operations in the pickle and
repeating floating-point additions on the reader's machine. The files
keep the actual temperatures.

## Candidate filtering and clipping

For a few boundary segments we can compare the triangle bounding boxes to
the segment boxes directly. For many segments we mark their bounding boxes
on a coarse grid. Summing the occupied grid cells inside each triangle's
bounding box rules out definite misses. If a segment and a triangle touch,
both boxes cover at least one common cell. This filter can admit extra
triangles and never discards a crossing. The exact geometry library, GEOS,
still determines which triangles touch and computes their areas. The mesh
and heat distribution retain their original resolution.

| Work measured in isolation | Before | Prototype | Largest change in triangle share |
|---|---:|---:|---:|
| SEMI, all three part regions | 1.217 s | 0.269 s | 0 |
| Populated, slower layer's copper shares | 2.238 s | 0.839 s | 0 |

The prototype tested twelve clipping workers. Six took 0.297 s and
0.918 s respectively. The implementation caps these batches at eight
workers and budgets per-layer concurrency separately. Each thread owns
its triangles and an independent copy of its clipping pieces. Intersections
are collected in the same order for the area sum.

On QFN, indexing only triangles near a drilled hole reduced the time to
place all holes from 0.192 s to 0.062 s. Changing the order in which the
spatial index returns triangles affected the last bit of the area sums.
The largest absolute change in a normalised hole weight was 1.12 × 10⁻¹⁶.
The next trial indexed a diagonal of each triangle's bounding box, then
built polygons for the returned candidates. It preserved the original
box order and all measured weights, and took 0.128 s on QFN.

### Cutting a large number of pad outlines

The triangles away from the boundary need only an inside or outside
test. Their first vertices can coincide, so one test per distinct vertex
is enough. For a triangle that meets the boundary, touching a box along
one edge contributes zero area. Excluding those pairs keeps the order
of all the remaining intersections. GEOS also builds the small parts'
bounding boxes in one call. Batches now divide among up to eight workers
with at least 250 intersections each.

Where the original copper union is still running, a second thread can
also dissolve groups of pads during the wait. It uses separate copies of
the geometry and the same 64-entry cache as the ordinary lookup. On the
populated board this work took 146 to 158 ms in the background. The
remaining pad unions on the main thread took 5 ms, down from 145 to
155 ms. The background work takes at most 512 KiB of input geometry.

| Board | Setup before / after, s | Whole analysis before / after, s |
|---|---:|---:|
| Populated 15-PQFP | 3.826 / 3.529 | 4.939 / 4.619 |
| QFN KiCad | 0.635 / 0.498 | 1.906 / 1.737 |
| SEMI PQFP | 0.964 / 0.952 | 4.391 / 4.358 |
| Vented module | 0.754 / 0.776 | 2.275 / 2.303 |

The populated result averages two fresh runs with each version. A
separate run with the clipping changes alone took 3.612 s to set up
and 4.706 s overall. The other three boards have one comparison each.
On QFN KiCad, 97 ms of the apparent gain came from faster reading of
part bodies before clipping, so that pair overstates the gain. The
vented board took 28 ms longer. All four gave identical mesh and copper
arrays, part weights and references, nodal temperatures, heat routes,
balances and reports. All 1,159,271 individual triangle shares replayed
on nine example meshes also matched exactly.

### Choosing which side of an intersection to index

With many short edges a triangle can meet several boundary segments.
For up to eight candidate triangles per segment, GEOS now prepares the
whole boundary and tests each candidate once. A long edge crossing many
triangles still uses the triangle index. On the populated board's larger
layer the boundary tests took 117 ms, down from 225 ms. Over its component
areas they took 65 ms, down from 119 ms. On SEMI the triangle index took
41 ms on the pad region, against 101 ms preparing the boundary.

The timings overlap the work on the other layer and on placing parts.
Two fresh runs of each version gave the following averages. Placement
runs from the first use of the new triangles through to the start of
the board solve.

| Board | Placement, ms | Whole analysis, s |
|---|---:|---:|
| Populated 15-PQFP | 825 → 797 | 4.800 → 4.929 |
| Vented module | 575 → 549 | 2.398 → 2.341 |

On the populated board the time to reach placement varied from 2.810
to 3.111 s, larger than the local gain. These runs therefore give no
evidence of a whole-run improvement on that board. The four whole
analyses and all 1,159,271 individual shares used in the previous check
matched exactly again.

## Alternatives checked

A trial constructed unrotated rectangular pads in a single geometry
call per part. The 15 pad groups on the populated example took 96.7
and 88.3 ms with the usual construction and 77.7 and 70.2 ms in the
trial. The resulting pad unions matched exactly. The first call saved
about 19 ms and later calls already use cached outlines. Duplicating
the importer's rectangle and layer handling just for those pads would
give little benefit.

On the QFN example a Clipper2 union of the largest copper layer completed
in 0.007 s, against 0.196 s for GEOS at fixed precision. Both had the same
area before simplification. Rearranging ring vertices changed how the
simplification cut corners and left 1.206 mm² of differing copper. GEOS's
disjoint-subset union also changed the simplified shapes. Both options
were rejected.

A different test kept GEOS, expressed the already aligned coordinates
in integer grid units, performed a floating-point union there and converted
back to millimetres. The populated board's largest layer then took 0.209 s
against 1.255 s, QFN's 0.015 s against 0.206 s. The resulting geometries
matched byte for byte on both boards. Those timings exclude the cost of
checking whether a layer is safe for the shortcut. An intersection away
from the grid or a boundary passing very close to a vertex could otherwise
move when the normal fixed-precision union snaps it.

Checking all noded edges and their minimum clearance raised these times
to 0.413 s and 0.034 s. The results still matched the shipped boards, but
7 of 250 synthetic layers had changed vertices after simplification.
That version therefore failed the accuracy check.
Even a stricter check missed two cases across 1,800 synthetic layers.
The production code keeps the original fixed-precision copper union.

### Preparing copper while opening a project

An offscreen desktop trial started a union on one thread while a
project opened. It made private geometry copies and offered the result
only to a solve with the same copper. The test used fresh copies of
the two KiCad designs, with 10 W entered for U1 on QFN to match its
design property. Both had a power setup and no saved result.

| Board | Open then immediately run, s | Run after a pause, s | Additional thread CPU time, s | Work still running after an immediate close, s |
|---|---:|---:|---:|---:|
| Populated 15-PQFP | 5.798 → 5.580 | 4.234 → 3.624 | 1.28 | 1.096 |
| QFN KiCad | 2.361 → 2.281 | 1.783 → 1.665 | 0.20 | 0.084 |

The first pair on each design started with the load worker and ended
after `run_analysis`. The second averages two pairs timing only
`run_analysis`, started 1.65 s and 0.40 s respectively after the
worker handed over the design. Opening, repainting twelve times and
switching between designs showed no clear slowdown. The mesh arrays,
layer copper, temperatures, part weights, reports and heat routes matched
exactly, including after switching from the populated board while its
union was still running.

Opening without solving also spent that CPU time and used roughly
6 MiB more working memory. The windows closed promptly, but GEOS
could not stop the ongoing union. The trial was set aside. The normal
application starts the union only when calculating.

### Symmetry of the board mesh

An exact half-board solve needs a partner for every node across the
symmetry plane, then matching triangles, materials, powers and boundary
conditions. The nine distinct board meshes failed the first check.
Reflecting across either centre line or rotating by 180° matched at
most 27.80% of the nodes within 10⁻⁷ mm on QFN Altium, 19.09% on the
populated board and 0.17% on SEMI. Even allowing 0.0005 mm, none of
those transforms matched 29% on any board. A symmetric calculation
would need a deliberately different mesh and separate accuracy checks.

## First import in a new process

KiCad, Gerber and sandbox designs use the Altium importer's record types.
The parser itself is now loaded only on the paths that read Altium.
The timings below isolate that change, with identical solver code on
both sides. Each run launched the checkout's Python interpreter in a
fresh process. One warm-up preceded five alternating runs per version
(three for Altium). The numbers are median wall seconds, including
interpreter startup. CuPy, CUDA and pynavlib were hidden from imports to
simulate a checkout without the optional extras.

| Command on the internal test design | Before | After |
|---|---:|---:|
| `python -c "import fyta.analysis"` | 0.707 | 0.406 |
| `python FYTA.py --help` | 0.439 | 0.137 |
| `summary`, KiCad, `--clean` | 0.743 | 0.427 |
| `run`, KiCad, `--clean --power U1=500mW --mesh-area 4 --json` | 1.005 | 0.707 |
| `summary`, Altium, `--clean` | 0.871 | 0.900 |

Help and summary text matched. The solve's peak temperature, power,
verdict, part rows and heat routes matched. The Altium process still
imports its parser and showed no speed benefit. Its extraction cache
uses the source file's hash and will refresh once after this edit.

## Filling the solved-air grid

The grid marks each heatsink cell by the parity of the crossings below
its centre. Searching the sorted horizontal coordinates gives the
small rectangle under each triangle. The search widens each edge by
one floating-point step and then checks the original inclusive bounds.
The original nudges, barycentric test and strict height comparison
still apply. Each crossing flips a bit at the first centre above it.
A cumulative XOR along the vertical axis includes coincident crossings
and handles cavities and separate shells.

The closure check groups integer vertex and edge coordinates by their
bytes. It keeps the original rounding and visits the odd edges in the
original triangle order. A second check is only needed after capping a
hole. The triangle array, all three sets of grid faces and the owner of
each cell matched. The table gives median milliseconds for constructing
the solids and grid in four trials per version in alternating order.

| Generated sink | Cells | Before | Crossing change | With closure change |
|---|---:|---:|---:|---:|
| 5 plate fins | 120,900 | 2.61 | 2.13 | 1.89 |
| 4 × 4 pins | 2,457,039 | 56.77 | 44.11 | 42.59 |
| 8 × 8 pins underneath | 4,065,633 | 200.86 | 100.30 | 85.79 |
| 6 × 6 elliptical pins underneath, 15° | 13,684,176 | 681.43 | 265.81 | 274.40 |
| Cross-cut, 45°, central region | 201,720 | 15.83 | 15.04 | 13.38 |
| 12 × 12 pins, 30°, central region | 337,080 | 113.78 | 73.12 | 42.90 |

The nominal grid spacing was 0.45 to 3 mm with finer lines along the
fins. The two underside examples used the thin-board check on a
0.23 mm board. The last two examples used a separate 4 × 4 mm region
through the centre of the array after the first timing run reached
its time limit. These are geometry timings only. A large grid still
needs sufficient memory and time for a flow calculation.

### Writing to the owner array in place

The strict interior of each solid's bounds is one contiguous interval
per axis. Marking a slice of the owner array avoids copying out a box
of cells and copying it back. A footprint can use the two axes directly
through broadcasting. The table covers only building the grid with the
solids already prepared and both changes above in place. Five sets of
solids came from saved GPU solves, with ten alternating measurements
on each. The two generated sinks used four. All axes and owner arrays
matched. Peak temporary space is from a separate run with Python's
allocation tracer, subtracting the final owner array.

| Design | Grid before, ms | Grid after, ms | Peak temporary MiB before → after |
|---|---:|---:|---:|
| QFN Altium | 2.39 | 2.21 | 0.07 → 0.05 |
| Populated 15-PQFP | 5.51 | 3.50 | 0.50 → 0.24 |
| SEMI PQFP | 1.02 | 0.92 | 0.15 → 0.06 |
| Vented module | 7.43 | 4.21 | 0.63 → 0.27 |
| SEMI wind tunnel | 1.97 | 1.72 | 0.20 → 0.08 |
| 8 × 8 pins | 97.33 | 71.60 | 8.84 → 4.00 |
| 6 × 6 elliptical pins | 282.58 | 175.83 | 33.39 → 7.99 |

### Conducting heatsink contacts

A generated or imported conducting sink exchanges heat through the
base cells touching the part. Setup now compares adjacent planes of
the existing owner array. It keeps only the contact indices and the
volumes of those cells, in the same order as the original full-grid
mask. A rated sink continues to use its own thermal node.

These measurements use three generated sinks underneath a board, with
a 10 × 10 mm body at the base. The setup times are medians of four
alternating runs. The exchange column covers only imposing the heat,
reading the base temperature and summing that heat again, with seven
timings per version. Peak allocations during contact setup were
measured separately.

| Sink | Grid cells | Contact setup, ms | Traced peak, MiB | Per exchange, ms |
|---|---:|---:|---:|---:|
| 6 plate fins | 160,380 | 1.47 → 0.27 | 3.56 → 0.37 | 0.047 → 0.008 |
| 8 × 8 pins | 4,112,097 | 46.0 → 14.4 | 86.5 → 7.8 | 1.80 → 0.35 |
| 6 × 6 elliptical pins, 15° | 13,726,152 | 152.2 → 46.3 | 288.2 → 25.8 | 17.18 → 4.07 |

The largest grid had 72,352 contact cells. Their retained indices and
volumes used 1.10 MiB against 117.81 MiB for the full mask and volume
array. Contact indices, volumes and heat calculations matched in all
three trials. A short GPU solve on the chassis fixture with a plate-fin
sink, then another with power raised by 18%, reproduced the original
fields and conductance exactly. Both compared the first 50 iterations.

## Board radiation in solved air

For a clear board face, every ray sees a region side. The shortcut
requires the entire half-space in front of the face to contain no
solid cells, including off to the side. All six sides must have the
same finite radiation temperature. A stack or insulated side can
change temperature during the calculation, so those cases always
keep tracing. The clear case still adds the fourth power 96 times
in order, divides by 96 and takes the vector fourth root. Substituting
the common temperature directly can change the last bits. The result
is projected onto the board nodes once and retained for that solve.

These are median milliseconds in five shuffled replays of the face
operation on saved GPU results. The old path traced the rays once on
the card and evaluated and projected their temperatures at every
exchange. The table excludes the first use of the card and compiler.
Every nodal result matched.

| Design | Face | Patches | Exchanges | Full view, ms | Clear view, ms |
|---|---|---:|---:|---:|---:|
| QFN Altium | Top | 1,156 | 23 | 4.07 | 0.13 |
| QFN Altium | Bottom | 1,156 | 23 | 3.85 | 0.12 |
| Populated 15-PQFP | Bottom | 11,392 | 27 | 21.12 | 0.41 |
| SEMI PQFP | Bottom | 1,862 | 26 | 16.48 | 0.56 |
| SEMI wind tunnel | Bottom | 2,520 | 23 | 17.51 | 0.61 |

Seven paired board solves used two exchanges with a prescribed air
field on a JEDEC board. Tests varied power from 0.3 to 9.7 W, the
top and bottom surroundings, and the wall, opening, insulation and
stack settings. The nodal and projected temperatures, exchange history,
heat routes and balance matched exactly.

Full GPU runs with and without the clear-face check settled after
575 air iterations on QFN Altium and 650 on SEMI. Increasing the
dissipating parts' powers by 18% and starting from the previous air
took 500 and 700 iterations respectively. All four pairs matched
byte for byte on the board and air fields, and on the recorded
histories, balances and reports. This comparison preceded the native
radiation kernel. QFN's first analysis went from 3.050 to 2.975 s
but its repeat took 1.560 s, up from 1.492 s. The view operation is
small compared with the run-to-run variation.

### Evaluating the other views

An optional C++ kernel accumulates the fourth powers in ray order,
using the existing hit map. It checks both cell and side indices
before use. Each thread owns whole patches. The NumPy fourth root
and temperature conversion are unchanged. The existing Numba kernel
still handles unsupported layouts or a missing extension.

On five GPU solutions, all results agreed, including a replay with
different temperatures on the six sides. With both paths warm, the
median difference across all views on any one design was under 0.09 ms
per exchange in 11 shuffled trials. The largest slowdown was on the
populated design, 0.34 to 0.43 ms. A separate CUDA kernel had to upload
the temperatures and synchronise on each call. In 11 shuffled trials
on each of the same five solutions it took 0.39–1.16 ms per exchange,
against 0.08–0.40 ms for Numba. Even its fastest case, QFN Altium,
took over four times as long as the corresponding CPU calculation.

The useful difference comes on first use when nothing else needs the
compiler. In a fresh process with Numba's disk cache available, the
first SEMI evaluation took 209.87 ms with Numba and 0.24 ms with C++.
The following checks used compiled board operations and the GPU,
capping each run at 50 air iterations to isolate startup. They stopped
at the limit after two exchanges. These runs check numerical agreement
and timing only. They do not show converged temperatures.

| Design | View evaluation, Numba then C++, ms | Analysis, Numba then C++, s |
|---|---:|---:|
| QFN Altium, both faces clear | No evaluation | 1.444 → 1.548 |
| SEMI, obstructed top, first compile | 565.71 → 0.40 | 4.998 → 4.207 |
| Vented module, stack, cached compile | 184.96 → 1.79 | 2.162 → 2.153 |

Digests covered all nodal and air fields, face temperatures, routes,
balances, part and layer reports and exchange histories. They matched
for each pair. The QFN control and Vented timings illustrate how
variation outside the kernel can outweigh a saving within it.

### Loading the CPU compiler on demand

With compiled board kernels available, a GPU solve may never need the
CPU air kernels. These modules can now register their functions without
loading Numba. The first call on the host installs the ordinary Numba
dispatchers for the module together, under a lock. The CPU warm-up
explicitly includes the linear solver. With no compiled board extension
or with Numba already loaded, registration works as before.

Each row below compares two fresh processes, both using the compiled
board extension and the GPU. The last column includes Python imports,
loading the problem, analysis and reporting. Timings stop at the same
50 air iterations as above. The results are for startup and agreement,
with both runs stopping at the limit.

| Design | Importing the view calculation before and after, ms | Through the first analysis, s |
|---|---:|---:|
| QFN Altium | 276 → 4.0 | 3.243 → 3.054 |
| Vented module | 216 → 3.3 | 2.929 → 2.584 |
| SEMI | 193 → 4.5 | 5.651 → 5.131 |

The same field and report digests matched. All three GPU runs finished
without loading Numba. A separate CPU control on the vented module
matched through all 14 short analyses, but the direction of the timing
difference changed when reversing the order. There is no demonstrated
speed improvement for the CPU solver here.

## CPU nested grids

In a nested air solve the points where the fine grid samples the coarse
grid stay fixed. Each boundary plane now keeps the eight coarse indices
and their trilinear weights for each sampled value. Temperature and
pressure share the same table. Each velocity component uses its own
staggered grid. At a fine centre outside the coarse centres the first
or last interval still gives the extrapolated value. The products and
sums follow the original x, y, z order.

On one KiCad QFN CPU solve the old and new methods processed the same
coarse solution at each of 69 transfers. All normal and tangential
velocities, fixed values, temperatures and pressures matched at every
transfer. The largest nodal difference from the separately launched
baseline solve was 3.71 × 10⁻¹² K. Total time in the boundary calculation
went from 0.285 s to 0.075 s, including building the tables. The tables
used 3,634,688 bytes.
Twelve exact tests cover single and double precision in both the grid
coordinates and the fields, all face normals, points beyond the coarse
centres and a one-cell axis. The new path also
avoids loading `scipy.interpolate` when importing the nesting module.
With the analysis and coupling modules already loaded, importing nesting
and the mesh's SciPy spatial dependencies took 0.201 s before and 0.092 s
after, medians of three fresh processes per version after one warm-up.

## Warm starts after a change to the air grid

After an edit moves a grid line, a compatible previous solution still
supplies the initial pressure, temperature and three velocity fields.
The interpolation now prepares six short tables of neighbour indices
and distances, one per axis at faces and one per axis at centres. It
uses the same axis calculation as nested grids, with the nearest old
position used where the new grid goes beyond the old one. The weights
are multiplied and accumulated in the previous order, in slabs of
roughly 65,536 points. The earlier calculation built dense arrays of
query points five times. An unchanged grid keeps its direct copy path.

The following replay shifted the saved GPU solution's target grid by
0.5 mm along x and 0.1 mm along y and added a plane between two z
planes. Times are means of two transfers per version in opposite
orders after one run each to trace memory. Peak allocations include
the five returned fields. The first measurement on QFN also includes
importing SciPy's interpolation module on the original path.

| Design | Target cells | Transfer before and after, ms | Traced peak before and after, MiB |
|---|---:|---:|---:|
| QFN Altium | 54 × 54 × 28 | 62 → 11 | 27.3 → 4.7 |
| Populated 15-PQFP | 150 × 137 × 31 | 743 → 85 | 118.1 → 29.4 |
| SEMI PQFP | 66 × 72 × 35 | 185 → 22 | 30.9 → 7.9 |
| Vented module | 89 × 165 × 11 | 175 → 31 | 30.0 → 7.9 |
| SEMI wind tunnel | 80 × 68 × 53 | 324 → 35 | 53.5 → 13.3 |

All five transferred fields matched byte for byte on every design.
Two GPU checks reduced the requested cell size by 6% and restarted
from the saved solution. The QFN grid changed from 54 × 54 × 27 to
56 × 56 × 27. The vented grid changed from 89 × 165 × 10 to
90 × 174 × 10. Each comparison stopped at 50 iterations to check the
first two exchanges. The fields, histories, heat balances and reports
matched. These short runs do not establish convergence.
