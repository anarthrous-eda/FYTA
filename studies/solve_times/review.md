# Review of the solve-time work

**15 December 2026, branch `perf/solve-times`.**

- **Reviewed:** `8265ec8..ed4f490`. That is the solve-time work as it stood in
  the working tree, committed unchanged as `ed4f490`.
- **Fixed during the review:** `594ef81`.

## Verdict

**Ready to merge after the four actions under [Before merging](#before-merging).**

- **Speed:** the work delivers what it claims. Solved air is 5.1× faster on
  the graphics card and 3.2× faster on the processor. Correlations are 1.5×
  faster.
- **Standard results:** in practice unchanged. The largest change at any
  part or layer reading was 0.00008 K, and at any board node 0.00009 K.
- **Draft:** a further 3.1× on the card. Its worst part change was 1.2 % of
  rise, well inside its 3 % target.
- **Problems found:**
  - No correctness bugs.
  - One setup problem: the compiled library in the working copy cannot be
    loaded from your account.
  - The compiled C++ library gave no measurable speed-up. It is the largest
    piece of avoidable complexity.

## Independent measurement

The original code (`8265ec8`) and the new code (`ed4f490`, with the native
library built) were compared.

- **Designs and setups:** all ten designs, default (Standard) settings.
- **How each run was made:** one fresh process per run, no profiler. Each new
  run came straight after its original, so any background load affected both
  alike.
- **Machine:** Core Ultra 7 265K and RTX 5080.
- **What was compared:** every part's junction, case and board temperature,
  each layer's hottest point, and every board node.
- **Where the files are:** the runs and the comparison script are kept
  outside the repository, in `FYTA-profiles/2026-12-15-review`.

| All ten designs, `run_analysis` seconds | Original | New | Faster | Largest change at a reading | Largest change at a node |
|---|---:|---:|---:|---:|---:|
| Correlations, processor | 33.2 | 21.6 | 1.5× | 0.00008 K | 0.00009 K |
| Solved air, graphics card | 365.8 | 71.7 | **5.1×** | 0.00001 K | 0.00002 K |
| Solved air, processor | 721.5 | 224.9 | **3.2×** | 0.00005 K | 0.00009 K |
| Draft on the card vs Standard on the card | 71.7 | 23.0 | 3.1× | 0.65 K (1.2 % of rise) | 1.52 K |

These agree with `docs/solve-performance.md`, which gave 3.86× and 2.92×
from earlier builds.

Every Standard run took the same number of exchanges as the original and
stopped for the same reason.

### Solved air per design

| Design | Card, original | Card, new | Faster | Processor, original | Processor, new | Faster |
|---|---:|---:|---:|---:|---:|---:|
| QFN Altium | 18.7 | 2.5 | 7.4× | 38.5 | 7.8 | 5.0× |
| QFN KiCad | 18.0 | 2.5 | 7.2× | 28.1 | 7.6 | 3.7× |
| Sandbox | 23.7 | 7.4 | 3.2× | 54.8 | 17.8 | 3.1× |
| JEDEC | 12.2 | 1.7 | 7.0× | 21.2 | 5.6 | 3.8× |
| Populated 15 | 33.3 | 13.9 | 2.4× | 128.0 | 53.3 | 2.4× |
| SEMI | 49.8 | 7.4 | 6.7× | 58.3 | 18.3 | 3.2× |
| SEMI wind tunnel | 51.8 | 20.0 | 2.6× | 60.1 | 26.5 | 2.3× |
| Vented module | 140.5 | 10.9 | 12.9× | 280.1 | 70.4 | 4.0× |
| Internal Altium | 10.9 | 3.4 | 3.2× | 42.1 | 14.6 | 2.9× |
| Internal KiCad | 6.9 | 2.0 | 3.5× | 10.4 | 3.1 | 3.4× |

### Draft against Standard, on the card

| Design | Faster | Largest change at a part or layer | As % of rise |
|---|---:|---:|---:|
| QFN Altium | 1.5× | 0.34 K | 0.28 % |
| QFN KiCad | 1.6× | 0.38 K | 0.32 % |
| Sandbox | 5.2× | 0.65 K | 0.49 % |
| JEDEC | 1.8× | 0.13 K | 0.79 % |
| Populated 15 | 2.3× | 0.29 K (1.52 K at a node) | 0.48 % |
| SEMI | 2.2× | 0.14 K | 0.40 % |
| SEMI wind tunnel | 6.0× | 0.30 K | **1.21 %** |
| Vented module | 5.0× | 0.27 K | 0.39 % |
| Internal Altium | 2.2× | 0.00 K, because the air grid misses the thin board, as the code warns | — |
| Internal KiCad | 2.6× | 0.04 K | 0.08 % |

Draft's change at a single board node can be several times its change at a
reading: on Populated 15 it is 1.52 K against 0.29 K. The docs already say
so; keep that warning.

### The native C++ library saves no measurable time

I timed four runs on the new code twice: once with the compiled board library
and once with it hidden, so the portable path ran. The answers were
identical, and the times agree within run-to-run noise:

| Run | Native, s | Portable, s |
|---|---:|---:|
| Populated 15, correlations | 4.10 | 4.01 |
| SEMI, card | 7.15 | 7.20 |
| Vented module, card | 11.08 | 10.69 |
| QFN Altium, processor | 7.89 | 7.90 |

The library is about 2,000 lines, counting its C++, loader, build tool and
tests. It is Windows-only and built by hand, and no automated test exercises
it. Its own write-up (`docs/perf-fem.md`) estimates 0.3 – 0.5 s saved per
run. That is lost in the noise here.

### Validation against measured boards

I re-ran the published validation cases on both versions:
- **SEMI PQFP:** Eveloy's single part, 0.5 mm, calibrated θJB, at 0, 1, 2
  and 4 m/s.
- **Populated board:** Eveloy's fifteen parts, all powered, 0.5 mm.
- **Vented module:** Beckermann, 1 mm, at four powers.
- **Meinders cube:** 400 air iterations of the Re_H 4440 laminar case.

Both versions ran on the graphics card, since `auto` picks it in both.

| Case | Original | New | Change |
|---|---|---|---|
| Meinders cube, face coefficients | | | bit-identical |
| Populated board, 15 junctions | mean error 4.5 K, worst +7.8 K | the same | 0.000 K |
| SEMI, still air | Tj 76.707 °C (−6.1 % of rise) | 76.712 | +0.004 K |
| SEMI, 1 m/s | 60.834 (−12.9 %) | 60.867 (−12.8 %) | +0.033 K |
| SEMI, 2 m/s | 52.420 (−15.3 %) | 52.226 (−15.7 %) | **−0.194 K** |
| SEMI, 4 m/s | 43.887 (−13.8 %) | 44.229 (−12.7 %) | **+0.342 K** |
| Vented, 0.33 / 0.03 W per resistor | mean rise 55.173 / 12.702 K | the same | 0.000 K |
| Vented, 0.18 W | 37.799 K | 37.866 K | +0.067 K |
| Vented, 0.09 W | 25.103 K, converged after 118 exchanges | 25.127 K, stopped at the 3,000-iteration limit | +0.023 K |

- **Rounded figures:** every one is unchanged except the SEMI range. The
  forced-air junction error moves from "−6 to −15 %" to "−6 to −16 %".
- **Forced wakes:** the forced SEMI runs at 0.5 mm shift by up to 0.34 K,
  about 1 % of the rise. This is far more than the 0.00002 K seen on the
  example boards at their saved settings, but still well inside the
  measured error. These are the wakes that never fully settle. The
  answer depends on where the run stops, and the new graphics card path
  stops at a slightly different point.
- **Vented 0.09 W:** the case now ends at the iteration limit instead of
  converging, with almost the same answer.
- **Speed:**
  - SEMI: 45 s → 9 – 20 s per run.
  - Vented: 147 – 198 s → 11 – 14 s per run.
- **To do:** if this is merged, regenerate the validation figures with the
  new code. `docs/validation-report.md` and the website table quote
  "−3.9 to −6.5 K (6 – 15 %)". The new code gives "−3.9 to −6.6 K
  (6 – 16 %)".

## Tests and checks

| Check | Result |
|---|---|
| Ruff, ty | pass |
| Full test suite, portable path | 1,412 passed, 46 skipped (the native tests) |
| Native and board tests, library built | 146 passed |
| Graphics card tests on the RTX 5080 | 179 passed |
| Five independent code reviews | no blockers, no correctness bugs |

The reviews covered:
- board solver and C++;
- model build, mesh and caches;
- processor air and coupling;
- graphics card;
- settings, UI, docs and rules.

The reviewers' own checks found no differences from the original code:
- **Mesh and model:** `build_mesh` and the model weights are bit-identical
  to the original on synthetic boards.
- **Processor air:** the linear solvers and `fv3d` are bit-identical over 60
  iterations in five configurations.
- **Graphics card:** the single-precision shortcuts were tested against
  double precision on 760 adversarial cases, with no bit differences.

## Fixed in `594ef81`

1. **The native library now reports its state.** It said nothing when it was
   missing, stale or blocked. It now logs once: in use, not built, older than
   its sources, or could not be loaded, with the reason.
2. **The card's board solve could break if the block size changed.** Its
   block reduction assumed exactly 256 threads. The size now comes from
   `_THREADS`, with a compile-time check.
3. **A failed board solve on the card is now a warning.** It was logged only
   at debug level, so the switch to the processor went unseen.
4. **The docs gave a menu that doesn't exist.** They said
   "Analysis → Air → Switch to Standard and compare". The action is
   **Analysis → Switch to Standard and compare**, and it is also on the air
   model chip's menu.
5. **The docs didn't say everything Draft changes.** Draft also leaves
   exchanges undamped, settles over three 12-iteration exchanges and predicts
   stack wall temperatures. All three are now in `docs/solve-performance.md`.
6. **`docs/solve-profile.md` linked a private page.** The link and the
   absolute paths to this machine are removed.
7. **An existing Altium importer comment named a client board.** The comment
   (`fyta/importers/altium/extract.py`) also quoted one of its figures. It
   predates this work and is now reworded generically.
   **FYPA and FYSA still carry the same name.** It is in their own copies of
   `extract.py`, and in FYPA's `cli.py`, `viewer/panels/layers.py` and
   `tests/test_hatched_polygon_pour.py`. It is also in all three repos'
   history.

## Before merging

1. **Replace the locked native library in the working copy.**
   `fyta\thermal\_board_setup.cp312-win_amd64.pyd` was built inside the
   other agent's Windows sandbox, and your own account cannot read it ("Access
   is denied"). So every run you make silently uses the portable path. Close
   the other agent, then delete the file. If Explorer refuses, open the
   file's **Properties → Security → Advanced** and change the owner to
   yourself first. Then either rebuild it (`tools\build_board_setup.py`, see
   the developer guide) or leave it out; see item 2.

2. **Decide whether to keep the C++ library. I recommend removing it.**
   - **Why remove it:** it adds about 2,000 lines and a hand-run Windows build
     step. It also brings a packaging dependency on whoever built the
     release, and a code path CI never runs. The measurements above show no
     time saved.
   - **What removing it involves:** `_board_setup.cpp`, the `_board_*.h`
     headers, `_compiled_exchange.py`, `_native.py`'s loader,
     `fyta/_jit.py`'s check, `tools/build_board_setup.py`, the native tests,
     the spec entries and the cache-key entry. The Numba path it shadows
     stays.
   - **If you keep it:** add a CI job that builds and tests it, and make
     `build_dist` build it or refuse to package without it.

3. **Cut the experiment logs down to a user doc.**
   - **What's there:** `docs/` now holds about 9,000 lines of experiment
     notes: `perf-gpu.md`, `perf-fem.md`, `perf-build.md`,
     `solve-experiments.md` and `solve-profile.md`. They are written partly
     in the first person and as session logs.
   - **`docs/solve-performance.md`:** it still calls its figures "interim".
     It also describes the benchmark queue and the other agent's local
     files.
   - **Suggestion:** replace its figures with the table above and drop the
     session notes. Move the five logs into `studies/solve_times/notes/` (or
     out of the repository). Check the links between them afterwards.

4. **State that Standard is "within tolerance", not "identical".** With
   correlations, the start point now depends on what ran before:
   - the previous result, after a power or ambient edit;
   - a heat-balance guess, on a fresh natural-convection run.

   So the GUI and a fresh command-line run can differ in the last digits,
   always within the board's 0.001 K tolerance. A one-line note in
   `docs/solve-performance.md` is enough.

## Worth doing later

These are not blocking. Most of them are about complexity, which is the main
long-term cost of this work.

- **Many switches in `fyta/thermal/fem.py`.** These module flags multiply the
  number of code paths: `REFACTOR_AIR`, `PREDICT_AIR`, `REFRESH_AIR`,
  `FAST_EXCHANGE`, `ANALYSE_AHEAD` and `SUPERLU_ORDER_ROWS`. Fix the ones
  that are settled and remove their other branches.
- **Three copies of the same work.**
  - The board's multigrid hierarchy is in Numba, C++ and CUDA.
  - The exchange kernels are in NumPy, Numba and C++.

  Removing the C++ library (item 2 above) takes one copy out of each.
- **Hard-to-maintain single precision on the card.**
  - About 400 lines of error-bound arithmetic in `fyta/cfd/gpu.py` keep the
    single-precision results bit-identical, and they rely on proofs in
    `perf-gpu.md`.
  - Two parts save little and could go: the simpler first-colour division
    (0.2 – 2.7 %) and the two-plane last-grid kernel (one grid shape only).
  - Otherwise state the bit-identical rule in the module docstring.
- **Fine can take many board solves on a stack.** On a natural-flow stack,
  Fine counts its exchange limit in air iterations. An exchange can then be
  as short as about six iterations, so a run could make hundreds of board
  solves. Cap the number of exchanges as well. This only affects Fine, which
  is opt-in.
- **Stop can be slow.** The thread pools in `build.py` (trial union) and
  `coupling.py` (triangulation and card warm-up) wait for their background
  work on exit. So Stop, or an error, can be delayed by seconds on a large
  board.
- **Closing the window can do nothing visible.** It waits up to 5 s for a
  scenario worker, then ignores the close without a message.
- **The verdict changes for Draft and stopped runs.** The CLI and JSON verdict
  turns from PASS to WARN for every Draft run, and for runs that hit the
  iteration limit or miss the board. So `--fail-exit --fail-on-warn` now
  fails every Draft run. This is documented, but scripts that read the
  verdict will see it change.
- **A label under the air cell sizes breaks the no-notes rule.** It always
  shows "Standard targets X near solids …", even on Standard, where it only
  repeats the two fields above it. Show it for Draft and Fine only, or move
  it into the tooltip (AGENTS.md section 7).
- **Small leftovers:**
  - `AirQuality.exchange()` ignores `change_k`.
  - `layer_copper` and `share_weights` are no longer used outside tests.
  - `coupling.py` imports `fyta.viewer.mesh_locator`, so core code now
    depends on the viewer package.
  - The solve cache's code key skips an unreadable `.pyd` without saying so.
  - README doesn't list `--board-device`.
