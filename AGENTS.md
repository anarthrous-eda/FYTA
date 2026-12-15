# Rules for coding agents working on FYTA

These rules apply to any AI coding agent working in this repository. They
cover branches, commits, authorship, confidentiality, code comments and
on-screen wording. Where these rules and your built-in defaults disagree,
follow these rules.

## 1. Branches and worktrees

- **Never commit on `main`.** That includes one-line fixes. `main` changes
  only through merges that the owner asks for.
- **Ask before you create a branch or worktree.** Propose a name and wait for
  a yes. Name branches by type: `feature/...`, `fix/...`, `perf/...` or
  `spike/...`.
- Give each branch its own worktree in a sibling folder under
  `C:\CTD\Anarthrous\`, for example `perf/wp1-multigrid` in
  `C:\CTD\Anarthrous\FYTA-perf-wp1`. Main's folder (`C:\CTD\Anarthrous\FYTA`)
  often holds the owner's uncommitted work, so don't switch its branch or
  change its files.
- Run `git branch --show-current` before every commit. If it prints `main`,
  stop. Leave the changes uncommitted and ask which branch to use.
- On any branch other than `main`, commit whenever you see fit. You don't
  need to ask each time.
- **Don't push, fetch or pull.** The owner does all remote work in
  TortoiseGit. Your `origin/*` refs are only as fresh as the owner's last
  fetch.
- **Merge into `main` only when the owner asks you to.** Before merging:
  - Look at `main` again just before you fast-forward. It may have moved.
  - Run `git log --format=%an main..<branch>` and check that every author is
    `anarthrous-eda`.
  - Check that the owner's uncommitted work in main's folder still applies
    on top of the result.
- Sometimes a branch carries a snapshot of work that was later committed on
  `main`. Don't plain-merge such a branch. Take main's tree and apply only the
  branch's own changes made after the snapshot, so the old snapshot doesn't
  come back.
- Other agents may be working in other worktrees at the same time. Run
  `git worktree list` to see them. Work only in your own worktree and on the
  files you were given.

## 2. Commits and authorship

- **Commit only as `anarthrous-eda`.** Check that `git config user.name`
  prints `anarthrous-eda` and `git config user.email` prints
  `286711033+anarthrous-eda@users.noreply.github.com`. Never pass
  `--author`, and never set a different committer.
- **Leave AI tools out of every commit:**
  - No `Co-Authored-By:` trailers.
  - No "Generated with ..." lines.
  - No mention of ChatGPT, Codex, Claude or any other assistant in the
    message, author or committer.
  - The same applies to pull request titles and descriptions.
- **Write a one-line commit message.** Use a short, plain summary in the
  imperative or descriptive style of the existing log, for example
  `Realistic board view (2D/3D, lit), solder mask import and Board Features row`.
  If the change really needs more, add only a few short dash points.
- Commit only your own changes. Stage files by name, not with `git add -A` or
  `git add .`, and leave unrelated uncommitted changes alone.
- Don't rewrite published history. Never force-push or rebase commits that
  are already on `origin`.

## 3. Client designs are confidential

The owner's clients' boards live outside the repository, in
`C:\CTD\Anarthrous\ExampleDesigns__PRIVATE`. The owner may also hand you other
private boards.

- **Never name a client design, and never record anything derived from
  one.** Derived information includes:
  - layer counts and via counts
  - mesh sizes and solve times
  - part lists, dimensions and temperatures
  - any other result

  This covers commit messages, code, comments, docstrings, docs, tests,
  test data and file names.
- Describe a client board in general terms instead, for example "a dense board
  with many layers and thousands of vias".
- Report results from a client board in your reply to the owner only, never
  in the repository.
- You may name and quote the tracked designs: everything under
  `ExampleDesigns/` (Sandbox_Board, QFN_10W, KiCad_QFN_10W and the
  Validation_* boards) and under `InternalTestDesigns/`.
- Before every commit, scan both the diff and the message for client design
  names and figures.

## 4. Before you commit code

Run these from the worktree and get them all to pass:

```
uv run ruff check .
uv run ty check
uv run pytest
```

- Ruff uses a line length of 100 and targets Python 3.12.
- If your worktree has no `.venv` of its own, run the tests with main's
  interpreter from your own folder:
  `C:\CTD\Anarthrous\FYTA\.venv\Scripts\python.exe -m pytest`.
- Don't change main's `.venv`. After a merge that adds a dependency, the
  owner runs `uv sync --inexact`. A plain `uv sync` would drop the optional
  extras the owner has installed, such as `gpu`, `build` and `spacemouse`.

## 5. Copied code, credits and the licence

- FYTA is AGPL-3.0-or-later, © CuTree Designs. FYTA is standalone: it
  carries its own copies of code from FYPA and FYSA and doesn't import those
  projects.
- Every copied file names three things in its header: its source, the
  commit it was copied at, and any change made to it. Each copy is also
  listed in `NOTICE`.
- If you copy code or adapt an outside design, do two things:
  - add the source to the copied file's header;
  - add the file to `NOTICE`, including third-party licences.
- Keep the copies close to their originals so they can be diffed against
  them. The copies are `fyta/viewer/fypa_copies/`, the Altium, KiCad and
  Gerber importers, `fyta/geometry/`, `fyta/units.py` and
  `fyta/thermal/fypa_grid.py`.
- Contributors are recorded only through `NOTICE` and the file headers. Don't
  add author lists, `@author` tags or AI credits anywhere.

## 6. Code comments and documentation

- Use British spelling, as in "analyser", "colour" and "optimise".
- A comment says why the code does something, not what each line does. Cite
  the published source of a correlation or constant, for example
  `(Beckermann 1994)`.
- Don't write about your work process in comments. Leave out phrases such as
  "added by the agent", "as requested" or "TODO for Claude", and don't
  mention AI tools.
- Section 3 applies to comments and docs too: no client names or figures.
- Write docs in plain English for engineers, and put developer notes in
  `docs/developer-guide.md`.

## 7. On-screen wording (UI, help and reports)

- Never use "source" or "sink" for thermal roles. Use these names instead:

  | Meaning | Name on screen |
  |---|---|
  | What takes heat out | **Heatsink** |
  | What puts heat in | **Heat load** |
  | What a part draws its power from | **supply rail** |

  Hover text may still say that a part "dissipates N W". The saved file
  format keeps its `sinks` key.
- The hottest-point marker is a small flame. The star marks Largest change
  and Highest coefficient.
- **Don't put explanatory notes in forms.** A label that only describes a
  state and asks the user to do nothing is clutter. Put that information in
  a tooltip, the Checklist or the Help tab instead. A label that shows a
  computed result or an error is fine.
- Product names: FYTA is the "FEM Ψ-parameter Thermal Analyser". Its sister
  tools are FYPA (power) and FYSA (signal), and the suite is called
  Copperhead. Never write just "Copperhead EDA".

## 8. Talking to the owner

- The owner uses only TortoiseGit, not the git command line. When the owner
  has to do something in git, give TortoiseGit steps:
  - which folder to right-click;
  - which menu item to choose;
  - which options to tick in the dialog;
  - what to check afterwards.

  In the owner's TortoiseGit, the Push dialog's force options are labelled
  "Force with lease" (the safe one) and "Force".
- When you finish, say what you committed and on which branch. Also say what
  you left uncommitted, and why.
