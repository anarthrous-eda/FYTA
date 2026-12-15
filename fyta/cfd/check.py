"""Compare a solved-air result with a tighter check on the same design."""
from __future__ import annotations

from fyta.cfd.quality import DRAFT_TARGET_PERCENT

NEXT_LEVEL = {"draft": "standard", "standard": "fine"}


def _grids(air):
    yield air.grid, air.result, air.grid.owner < 0
    if air.nested is not None and air.outer_result is not None:
        outer = air.nested.outer
        use = outer.owner < 0
        # A cell inside the fine grid must not count a second time.
        use[tuple(slice(lo, hi) for lo, hi in air.nested.box)] = False
        yield outer, air.outer_result, use


def grid_key(air) -> bytes:
    """Compare readings only on identical cells with the same fluid mask."""
    import hashlib

    import numpy as np

    key = hashlib.sha256()
    for grid, _, use in _grids(air):
        key.update(np.asarray(use.shape, np.int64).tobytes())
        for faces in (grid.xf, grid.yf, grid.zf):
            key.update(np.asarray(faces, np.float64).tobytes())
        key.update(np.packbits(use).tobytes())
    return key.digest()


_BLOCK = 65_536


def _blocks(grids):
    """Two air solutions are already resident. Limit extra space to a few planes."""
    import numpy as np

    for _, result, use in grids:
        nx, ny, nz = use.shape
        width = max(1, _BLOCK // (ny * nz))
        for lo in range(0, nx, width):
            hi = min(lo + width, nx)
            mask = use[lo:hi]
            count = np.count_nonzero(mask)
            if not count:
                continue
            out = np.empty((count, 4))
            out[:, 0] = result.T[lo:hi][mask]
            for axis, field in enumerate((result.u, result.v, result.w)):
                # Centred as for AirSolution.velocity_at, from the two faces.
                a = np.moveaxis(field[lo:hi + (axis == 0)], axis, 0)
                avg = 0.5 * (a[:-1] + a[1:])
                out[:, axis + 1] = np.moveaxis(avg, 0, axis)[mask]
            yield out


def samples(air):
    """Temperature and three velocity components at the fluid cell centres."""
    import numpy as np

    grids = list(_grids(air))
    out = np.empty((sum(np.count_nonzero(use) for _, _, use in grids), 4))
    start = 0
    for block in _blocks(grids):
        out[start:start + len(block)] = block
        start += len(block)
    return out


def field_changes(first, second) -> dict:
    """Compare two previously saved fields in the same order as samples()."""
    if first.shape != second.shape or first.ndim != 2 or first.shape[1] != 4:
        raise ValueError("Air field dimensions differ")
    return _compare_blocks((first[i:i + _BLOCK], second[i:i + _BLOCK])
                           for i in range(0, len(first), _BLOCK))


def _compare_blocks(pairs):
    """Each cell has equal weight, irrespective of volume or block size."""
    import numpy as np

    count = 0
    t_max = v2_max = sum_t2 = sum_v2 = 0.
    for a, b in pairs:
        delta = b - a
        if not np.isfinite(delta).all():
            raise ValueError("Non-finite difference in the air")
        t = delta[:, 0]
        v2 = np.einsum("ij,ij->i", delta[:, 1:], delta[:, 1:])
        count += len(t)
        t_max = max(t_max, float(np.abs(t).max()))
        v2_max = max(v2_max, float(v2.max()))
        sum_t2 += float(np.sum(t * t))
        sum_v2 += float(v2.sum())
    if not count:
        return {"cells": 0}
    return {"cells": count, "max_k": t_max, "rms_k": (sum_t2 / count)**0.5,
            "max_velocity_m_s": v2_max**0.5, "rms_velocity_m_s": (sum_v2 / count)**0.5}


def _air_change(first, second):
    if not all(getattr(air, "grid", None) is not None for air in (first, second)):
        return None
    if grid_key(first) != grid_key(second):
        return {"different_grids": True}
    try:
        return _compare_blocks(zip(_blocks(_grids(first)), _blocks(_grids(second)), strict=True))
    except ValueError:
        # Keep the board readings available from an unsettled run.
        return {"invalid_fields": True}


def _node_change(run, check) -> dict | None:
    """Compare at the same coordinates, including points away from the peaks."""
    import numpy as np

    if not check.layer_rows:
        return None
    first, second = run.model.mesh.xy, check.model.mesh.xy
    if first is not second and not np.array_equal(first, second):
        return None
    worst = None
    for layer, before, after in zip(check.layer_rows, run.result.t_nodes,
                                    check.result.t_nodes, strict=True):
        change = after - before
        node = int(np.argmax(np.abs(change)))
        delta = float(change[node])
        if not np.isfinite(delta):
            return None
        if worst is None or abs(delta) > abs(worst["delta_k"]):
            worst = {"layer": layer.name, "xy_mm": second[node].tolist(), "delta_k": delta,
                     "checked_c": float(after[node])}
    return worst


def _largest_share(readings):
    return max((d for d in readings if d["rise_percent"] is not None),
               key=lambda d: d["rise_percent"], default=None)


def difference(run, check) -> dict:
    """Sensitivity of this board to one tighter air level.

    The reference rise uses the tighter solution's own temperature and
    ambient for each reading. The worst K and worst percentage can be
    at different parts. Do not report a finite percentage of zero rise.
    """
    readings = []

    def add(name, before, after):
        if before is None or after is None:
            return
        change = after - before
        rise = abs(after - check.result.ambient_c)
        readings.append({"at": name, "delta_k": change, "checked_c": after,
                         "rise_percent": 100 * abs(change) / rise if rise else None})

    add("board peak", run.result.t_max_c, check.result.t_max_c)
    parts = {p.designator: p for p in check.part_rows}
    complete = len(parts) == len(run.part_rows)
    start = len(readings)
    for p in run.part_rows:
        q = parts.get(p.designator)
        if q is None:
            complete = False
            continue
        for field in ("junction", "case", "board"):
            key = f"t_{field}_c"
            before, after = getattr(p, key), getattr(q, key)
            if (before is None) != (after is None):
                complete = False
            add(f"{p.designator} {field}", before, after)
    part_readings = readings[start:]
    for a, b in zip(run.layer_rows, check.layer_rows, strict=True):
        add(f"layer {a.name}", a.t_max_c, b.t_max_c)
    worst = max(readings, key=lambda d: abs(d["delta_k"]))
    relative = _largest_share(readings)
    part = _largest_share(part_readings)
    missed = any(getattr(a.air, "board_cells", None) == 0 for a in (run, check))
    draft = run.air_quality == "draft" and check.air_quality == "standard"
    # A non-zero change at zero rise has no percentage. An unresolved
    # surface, a missing reading or an unfinished solve cannot pass a check.
    within = None
    if (draft and part and complete and not missed and run.air.device == check.air.device
            and all(a.result.converged and a.air.stopped in ("settled", "converged")
                    for a in (run, check))
            and all(d["rise_percent"] is not None or d["delta_k"] == 0 for d in part_readings)):
        within = part["rise_percent"] <= DRAFT_TARGET_PERCENT
    return {"quality": check.air_quality, "device": check.air.device,
            "air_board_cells": getattr(check.air, "board_cells", None),
            "missed_board": missed,
            "stopped": check.air.stopped, "seconds": check.elapsed_s,
            "air_settling": getattr(check.air, "settling", None),
            "converged": check.result.converged, "counts": check.counts,
            "max_delta_k": abs(worst["delta_k"]), "max_delta_at": worst["at"],
            "max_rise_percent": relative["rise_percent"] if relative else None,
            "max_rise_at": relative["at"] if relative else None, "readings": readings,
            "max_part_rise_percent": part["rise_percent"] if part else None,
            "max_part_rise_at": part["at"] if part else None,
            "draft_target_percent": DRAFT_TARGET_PERCENT if draft else None,
            "draft_within_target": within,
            "largest_node_change": _node_change(run, check),
            "air_changes": _air_change(run.air, check.air)}


def summary(comparison: dict) -> str:
    """Largest temperature and rise differences for a completed check."""
    pct = comparison["max_rise_percent"]
    warning = (" The air grid missed the board in at least one run. Refine the grid "
               "before interpreting these differences." if comparison["missed_board"] else "")
    relative = (f" Largest share of a nonzero rise {pct:.3g}% at "
                f"{comparison['max_rise_at']}." if pct is not None else "")
    part = comparison.get("max_part_rise_percent")
    if part is not None and comparison["max_part_rise_at"] != comparison["max_rise_at"]:
        relative += f" Largest change relative to part rise {part:.3g}% at {comparison['max_part_rise_at']}."
    if (target := comparison.get("draft_target_percent")) is not None:
        status = {True: "within target", False: "target exceeded", None: "inconclusive"}
        relative += (f" Draft check against {target:g}% of each part's Standard rise"
                     f" — {status[comparison['draft_within_target']]}.")
    point = comparison.get("largest_node_change")
    node = (f" Largest node change {abs(point['delta_k']):.4g} K on {point['layer']}."
            if point else "")
    field = comparison.get("air_changes") or {}
    air = ""
    if field.get("different_grids"):
        air = " The air grids differ, so only board and part temperatures are compared."
    elif field.get("invalid_fields"):
        air = " Invalid air readings prevent an airflow comparison. Check convergence."
    elif field.get("cells"):
        air = (f" Largest air changes at cell centres {field['max_k']:.4g} K and "
               f"{field['max_velocity_m_s']:.4g} m/s.")
    return (f"Largest change among reported temperatures {comparison['max_delta_k']:.4g} K at "
            f"{comparison['max_delta_at']}.{relative}{node}{air}{warning}")


def describe(previous, current) -> str:
    """Short comparison for the GUI after switching to a tighter quality."""
    if (current.air is None or previous.air is None
            or previous.air.device != current.air.device):
        return "The two runs used different devices or air models. No quality comparison is available."
    if ({p.designator for p in previous.part_rows} != {p.designator for p in current.part_rows}
            or [l.name for l in previous.layer_rows] != [l.name for l in current.layer_rows]):
        return "The board changed between runs. No quality comparison is available."
    level = f"{previous.air_quality.title()} to {current.air_quality.title()}."
    provisional = (" A solve did not settle. Treat the differences as provisional."
                   if any(a.air_unsettled or not a.result.converged for a in (previous, current))
                   else "")
    return f"{level} {summary(difference(previous, current))}{provisional}"
