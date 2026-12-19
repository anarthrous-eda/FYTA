"""Judge solved-air runs against settled references, within an error budget.

    python -m studies.solve_times.matrix --out runs/ref --mode gpu --trial reference
    python -m studies.solve_times.budget reference runs/ref
    python -m studies.solve_times.budget check runs/ref runs/standard --today runs/before
    python -m studies.solve_times.budget noise runs/a runs/b runs/c
    python -m studies.solve_times.budget replay runs/ref
    python -m studies.solve_times.budget phases runs/a runs/b runs/c

A run stops on one exchange of many, and on an unsteady plume or wake the
exchange it stops on decides its answer. Comparing two such runs with each
other says little. Each is compared here with a settled reference: a run
taken on until its board stopped moving, or, where it never stops, the mean
of its readings over the exchanges after the fall has ended.

Every command reads the exchanges recorded in a run's JSON by
``tools/profile_solve.py``. Runs made before the record existed are refused.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Standard may differ from the settled reference by this much at any
#: reading: the larger of a fixed step and a share of the reading's rise.
BUDGET_K = 0.2
BUDGET_SHARE = 0.0025
#: A reference is a mean over at least this many exchanges where the board
#: never stops moving.
MEAN_EXCHANGES = 60
#: A reference whose readings range by less than this is taken as still.
SETTLED_K = 0.02


@dataclass
class Trace:
    """The exchanges of one run, one row each."""
    label: str
    ambient_c: float
    names: list[str]
    readings: np.ndarray          # (exchanges, readings), C
    change_k: np.ndarray
    seconds: np.ndarray
    air_iterations: np.ndarray
    air_converged: np.ndarray
    stopped: str
    run: dict
    #: The readings of the board reported: the last exchange's, or those of
    #: a board solved against the mean air of *averaged* exchanges.
    reported: np.ndarray
    averaged: int = 0

    @property
    def watched(self) -> np.ndarray:
        """The columns the coupling's own stopping tests see."""
        return np.array([n == "peak" or n.endswith(" junction") or n.startswith("heatsink ")
                         for n in self.names])


def load(path: Path) -> Trace:
    run = json.loads(path.read_text(encoding="utf-8"))
    rec = run.get("air_trace")
    if not rec:
        raise ValueError(f"{path} has no recorded exchanges. Run it again with this version.")
    readings = np.asarray(rec["readings"], float)
    if readings.ndim != 2 or readings.shape != (len(rec["change_k"]), len(rec["names"])):
        raise ValueError(f"Incomplete record of exchanges in {path}")
    if not np.isfinite(readings).all():
        raise ValueError(f"Non-finite reading in {path}")
    return Trace(run["label"], float(run["results"]["ambient_c"]), list(rec["names"]), readings,
                 np.asarray(rec["change_k"], float), np.asarray(rec["seconds"], float),
                 np.asarray(rec["air_iterations"], int), np.asarray(rec["air_converged"], bool),
                 str(run["model"].get("air_stopped")), run,
                 np.asarray(rec.get("reported", readings[-1]), float), int(rec.get("averaged", 0)))


def labels(folder: Path) -> list[str]:
    return sorted(f.stem for f in folder.glob("*_solved_*.json"))


def allowed(values: np.ndarray, ambient_c: float) -> np.ndarray:
    """The budget at each reading (K)."""
    return np.maximum(BUDGET_K, BUDGET_SHARE * np.abs(values - ambient_c))


def tail_ratio(change: np.ndarray, steps: int = 8) -> float | None:
    """The ratio by which the change per exchange is falling, from the last
    *steps* exchanges. None where it is not falling steadily."""
    c = np.asarray(change[-(steps + 1):], float)
    if len(c) < 4 or np.any(c <= 0):
        return None
    slope = np.polyfit(np.arange(len(c)), np.log(c), 1)[0]
    ratio = float(np.exp(slope))
    # A plume's jitter has no trend. Require most single steps to fall too.
    falling = np.mean(c[1:] < c[:-1])
    return ratio if ratio < 0.995 and falling >= 0.7 else None


def fall_end(change: np.ndarray) -> int:
    """The exchange after which the change per exchange stops falling: five
    after the first that is no larger than any in the last third of the
    run. The readings lag the change, hence the margin."""
    c = np.asarray(change, float)
    level = float(np.max(c[-max(3, len(c) // 3):]))
    first = int(np.argmax(c <= level))
    return min(len(c), first + 5)


@dataclass
class Settled:
    """A reference answer and how far it can be trusted."""
    values: np.ndarray
    #: How far the settled answer may still be from *values* (K).
    doubt: np.ndarray
    #: The range each reading moved over in the exchanges averaged (K).
    spread: np.ndarray
    kind: str
    exchanges: int
    note: str = ""


def settle(t: Trace) -> Settled:
    """The settled answer of a reference run."""
    x, c = t.readings, t.change_k
    zero = np.zeros(x.shape[1])
    if t.stopped == "converged":
        # It stopped moving. What is left is the tail of its last steps.
        ratio = tail_ratio(c)
        step = np.abs(x[-1] - x[-2]) if len(x) > 1 else zero
        left = step * ratio / (1.0 - ratio) if ratio is not None else step
        return Settled(x[-1], left, zero, "stopped", 1,
                       "" if ratio is None else f"falling by {ratio:.2f} per exchange")
    start = fall_end(c)
    window = x[start:]
    n = len(window)
    if n < 12:
        return Settled(x[-1], np.full(x.shape[1], np.inf), zero, "unsettled", n,
                       "the change was still falling at the limit")
    half = n // 2
    drift = np.abs(window[half:].mean(axis=0) - window[:half].mean(axis=0))
    # Neighbouring exchanges are not independent. Use the means of six
    # batches for the standard error.
    batches = np.array([b.mean(axis=0) for b in np.array_split(window, 6)])
    error = batches.std(axis=0, ddof=1) / np.sqrt(len(batches))
    spread = np.ptp(window, axis=0)
    if float(spread.max()) < SETTLED_K:
        return Settled(x[-1], spread, spread, "still", n)
    note = "" if n >= MEAN_EXCHANGES else f"only {n} exchanges after the fall"
    return Settled(window.mean(axis=0), np.maximum(drift, 2.0 * error), spread, "mean", n, note)


def _worst(error: np.ndarray, limit: np.ndarray) -> int:
    return int(np.argmax(np.abs(error) / limit))


def cmd_reference(args) -> int:
    print("| Run | Kind | Exchanges used | Worst doubt, K | At | Largest range, K | Note |")
    print("|---|---|---:|---:|---|---:|---|")
    bad = 0
    for label in labels(args.reference):
        t = load(args.reference / f"{label}.json")
        s = settle(t)
        i = int(np.argmax(s.doubt))
        ok = float(s.doubt[i]) <= 0.5 * BUDGET_K
        bad += not ok
        print(f"| {label} | {s.kind} | {s.exchanges} of {len(t.readings)} | "
              f"{float(s.doubt[i]):.3f}{'' if ok else ' (!)'} | {t.names[i]} | "
              f"{float(s.spread.max()):.3f} | {s.note} |")
    print("\nDoubt: the change still to come where a run stopped, or the larger of the drift "
          "between the two halves of the averaged exchanges and twice the standard error "
          "of their mean.")
    return int(bad > 0)


def _final(t: Trace, names: list[str]) -> np.ndarray:
    if t.names != names:
        raise ValueError(f"{t.label} reports different readings from its reference")
    return t.reported


def compare(ref: Trace, run: Trace) -> dict:
    s = settle(ref)
    if not np.isclose(ref.ambient_c, run.ambient_c, rtol=0, atol=1e-9):
        raise ValueError(f"{run.label} has a different ambient from its reference")
    error = _final(run, ref.names) - s.values
    limit = allowed(s.values, ref.ambient_c)
    i = _worst(error, limit)
    rise = abs(float(s.values[i]) - ref.ambient_c)
    return {"label": run.label, "error_k": float(error[i]), "allowed_k": float(limit[i]),
            "at": ref.names[i], "share": 100.0 * abs(float(error[i])) / rise if rise else 0.0,
            "within": bool(np.all(np.abs(error) <= limit)),
            "doubt_k": float(s.doubt[i]), "kind": s.kind,
            "exchanges": len(run.readings), "air_iterations": int(run.air_iterations[-1]),
            "seconds": float(run.run["seconds"]["run_analysis"]),
            "stopped": run.stopped + (f", mean of {run.averaged}" if run.averaged else ""),
            "errors": error, "limits": limit}


def cmd_check(args) -> int:
    failed = 0
    for folder in args.runs:
        print(f"\n{folder}")
        print("| Run | Worst reading | Error, K | Allowed, K | Share of rise | Today, K | "
              "Exchanges | Run, s | Stopped | |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---|---|")
        total = 0.0
        for label in labels(folder):
            path = args.reference / f"{label}.json"
            if not path.is_file():
                continue
            ref = load(path)
            row = compare(ref, load(folder / f"{label}.json"))
            today = ""
            verdict = "ok" if row["within"] else "OVER"
            if args.today is not None and (args.today / f"{label}.json").is_file():
                before = compare(ref, load(args.today / f"{label}.json"))
                # Where today's run is itself over budget, do no worse.
                today = f"{before['error_k']:+.3f}"
                excess = float(np.max(np.abs(row["errors"]) - np.maximum(
                    np.abs(before["errors"]), row["limits"])))
                verdict = "ok" if row["within"] else "no worse" if excess <= 0 else "OVER"
            failed += verdict == "OVER"
            total += row["seconds"]
            print(f"| {label} | {row['at']} | {row['error_k']:+.3f} | {row['allowed_k']:.3f} | "
                  f"{row['share']:.2f} % | {today} | {row['exchanges']} | {row['seconds']:.2f} | "
                  f"{row['stopped']} | {verdict} |")
        print(f"Total {total:.1f} s")
    return int(failed > 0)


def cmd_noise(args) -> int:
    print("| Run | Largest spread, K | At | Exchanges | Stopped |")
    print("|---|---:|---|---|---|")
    for label in labels(args.runs[0]):
        runs = [load(f / f"{label}.json") for f in args.runs if (f / f"{label}.json").is_file()]
        if len(runs) < 2:
            continue
        final = np.array([_final(t, runs[0].names) for t in runs])
        spread = np.ptp(final, axis=0)
        i = int(np.argmax(spread))
        print(f"| {label} | {float(spread[i]):.4f} | {runs[0].names[i]} | "
              f"{', '.join(str(len(t.readings)) for t in runs)} | "
              f"{', '.join(t.stopped for t in runs)} |")
    return 0


def standard_stop(t: Trace, e: int, *, window: int = 10) -> str | None:
    """Standard's own two tests at exchange *e* (counted from 0)."""
    from fyta.cfd.coupling import settled
    from fyta.cfd.quality import STANDARD
    if t.change_k[e] < STANDARD.couple_tol_k and t.air_converged[e]:
        return "converged"
    track = list(t.readings[max(0, e + 1 - 2 * window):e + 1][:, t.watched])
    if settled(track, t.ambient_c, window=window, share=STANDARD.settle_share,
               floor_k=STANDARD.settle_floor_k):
        return "settled"
    return None


def estimate_stop(t: Trace, e: int, *, share: float = 0.00125, floor_k: float = 0.1):
    """The estimate of what remains: 0 for the last exchange, or the window
    of exchanges whose mean is the answer."""
    from fyta.cfd.coupling import MEAN_WINDOWS, stop_test, wandering
    watched = t.readings[:, t.watched]
    track = list(watched[max(0, e + 1 - MEAN_WINDOWS[-1]):e + 1])
    # A mean is allowed once any earlier eight exchanges looked like a wake.
    wake = any(wandering(list(watched[k - 8:k]), t.ambient_c, share, floor_k)
               for k in range(8, e + 1))
    return stop_test(track, t.change_k[:e + 1], t.ambient_c, share, floor_k, means=wake)


RULES = {"standard": standard_stop, "estimate": estimate_stop}


def cmd_replay(args) -> int:
    print("| Run | Rule | Stops at | Air iterations | Seconds | Error there, K | Allowed, K | "
          "At | |")
    print("|---|---|---:|---:|---:|---:|---:|---|---|")
    for label in labels(args.reference):
        t = load(args.reference / f"{label}.json")
        s = settle(t)
        limit = allowed(s.values, t.ambient_c)
        for name in args.rule:
            rule = RULES[name]
            found = ((e, rule(t, e)) for e in range(len(t.readings)))
            stop, how = next(((e, h) for e, h in found if h is not None), (None, None))
            if stop is None:
                print(f"| {label} | {name} | never | | | | | | |")
                continue
            # A window: the mean of its exchanges stands for the board
            # solved against their mean air.
            window = how if isinstance(how, int) and how > 0 else 1
            error = t.readings[stop + 1 - window:stop + 1].mean(axis=0) - s.values
            i = _worst(error, limit)
            name = name if window == 1 else f"{name}, mean of {window}"
            print(f"| {label} | {name} | {stop + 1} | {int(t.air_iterations[stop])} | "
                  f"{float(t.seconds[stop]):.2f} | {float(error[i]):+.3f} | "
                  f"{float(limit[i]):.3f} | {t.names[i]} | "
                  f"{'ok' if np.all(np.abs(error) <= limit) else 'OVER'} |")
    return 0


def phases(run: dict) -> tuple[float, float, float]:
    """Seconds building the model, from there to the end of the first
    exchange, and in the remaining exchanges."""
    events = run["events"]
    begin = next(t for t, _kind, text in events if text.startswith("Solving the air"))
    first = next(t for t, _kind, text in events if re.match(r"exchange 1: ", text))
    return begin, first - begin, run["seconds"]["run_analysis"] - first


def cmd_phases(args) -> int:
    print("| Run | Run, s | Build, s | Start-up, s | Exchanges, s | Exchanges | ms per exchange | "
          "Repeats |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    totals = np.zeros(4)
    for label in labels(args.runs[0]):
        rows, counts = [], []
        for folder in args.runs:
            path = folder / f"{label}.json"
            if path.is_file():
                run = json.loads(path.read_text(encoding="utf-8"))
                rows.append((run["seconds"]["run_analysis"], *phases(run)))
                counts.append(run["model"]["air_exchanges"])
        mid = np.median(np.array(rows), axis=0)
        totals += mid
        n = statistics.median(counts)
        each = 1000.0 * mid[3] / (n - 1) if n > 1 else 0.0
        print(f"| {label} | {mid[0]:.2f} | {mid[1]:.2f} | {mid[2]:.2f} | {mid[3]:.2f} | "
              f"{n:g} | {each:.0f} | {len(rows)} |")
    print(f"| **All** | **{totals[0]:.1f}** | **{totals[1]:.1f}** | **{totals[2]:.1f}** | "
          f"**{totals[3]:.1f}** | | | |")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("reference", help="How well each reference run settled")
    a.add_argument("reference", type=Path)
    a.set_defaults(run=cmd_reference)
    a = sub.add_parser("check", help="Each run's final readings against the budget")
    a.add_argument("reference", type=Path)
    a.add_argument("runs", type=Path, nargs="+")
    a.add_argument("--today", type=Path, help="Runs of the present version, for comparison")
    a.set_defaults(run=cmd_check)
    a = sub.add_parser("noise", help="The spread between repeats that should agree")
    a.add_argument("runs", type=Path, nargs="+")
    a.set_defaults(run=cmd_noise)
    a = sub.add_parser("replay", help="Where a stopping rule would end each reference run")
    a.add_argument("reference", type=Path)
    a.add_argument("--rule", choices=tuple(RULES), nargs="+", default=list(RULES))
    a.set_defaults(run=cmd_replay)
    a = sub.add_parser("phases", help="Median build, start-up and exchange times")
    a.add_argument("runs", type=Path, nargs="+")
    a.set_defaults(run=cmd_phases)
    args = p.parse_args()
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
