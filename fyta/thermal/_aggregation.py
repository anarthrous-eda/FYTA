"""Build the fixed multigrid preconditioner for the sparse board on the GPU.

One hierarchy per board, built in double precision on the host. A coarse
unknown stands for a small group of strongly conducting nodes. Smooth
that interpolation, drop small weights, normalise the row, then form the
coarse matrix R A P with R the transpose of P. The parallel sparse products
assign whole output rows to workers. There is no cross-thread summation.

The original fine matrix remains the system to solve. Coarsening affects
convergence speed only. Check the answer on the host at every solve.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg, sparse

from fyta._jit import cpu_kernels
from fyta.thermal._native import board_setup as _extension
from fyta.thermal._native import worker_count

njit, prange = cpu_kernels()

#: At most this many unknowns in the explicitly inverted coarse system.
_DENSE = 512
#: Bound the number of neighbours and the size of the sparse intermediates.
_GROUP_SIZE = 20
_STRONG = 0.30
_DROP = 0.055


@njit(cache=True, parallel=True)
def _weights(ip, jj, a):
    n = len(ip) - 1
    scale = np.zeros(n, np.float64)
    relax = np.empty(n, np.float64)
    for i in prange(n):
        total, diag = 0.0, 0.0
        for k in range(ip[i], ip[i + 1]):
            total += abs(a[k])
            if jj[k] == i:
                diag = a[k]
        if diag > 0:
            scale[i] = 1.0 / np.sqrt(diag)
            # Even an obtuse triangle can have a positive off-diagonal.
            # Bounding the absolute row sum keeps the eigenvalues of
            # D A below two for the symmetric Jacobi pre/post-smoother.
            relax[i] = 1.35 / max(total, 1.8 * diag)
        else:
            relax[i] = 0.0
    strongest = np.zeros(n, np.float64)
    for i in prange(n):
        for k in range(ip[i], ip[i + 1]):
            j = jj[k]
            if i != j:
                strongest[i] = max(strongest[i], -a[k] * scale[i] * scale[j])
    return scale, strongest, relax


@njit(cache=True)
def _groups(ip, jj, a, scale, strongest):
    """Greedy seeds, then attach each leftover node to its strongest neighbour."""
    n = len(scale)
    group = np.full(n, -1, np.int32)
    sizes = np.zeros(n, np.int32)
    count = 0
    for i in range(n):
        if group[i] >= 0:
            continue
        near = False
        if strongest[i] > 0.0:
            for k in range(ip[i], ip[i + 1]):
                j = jj[k]
                if group[j] >= 0 and -a[k] * scale[i] * scale[j] >= _STRONG * strongest[i]:
                    near = True
                    break
        if near:
            continue
        group[i] = count
        size = 1
        for k in range(ip[i], ip[i + 1]):
            j = jj[k]
            if group[j] >= 0:
                continue
            value = -a[k] * scale[i] * scale[j]
            if value > 0 and value >= _STRONG * max(strongest[i], strongest[j]):
                group[j] = count
                size += 1
                if size == _GROUP_SIZE:
                    break
        sizes[count] = size
        count += 1
    for i in range(n):
        if group[i] >= 0:
            continue
        best, score = -1, 0.0
        for k in range(ip[i], ip[i + 1]):
            j = jj[k]
            g = group[j]
            if g < 0 or sizes[g] >= _GROUP_SIZE:
                continue
            value = -a[k] * scale[i] * scale[j]
            if value > score:
                score = value
                best = g
        if best < 0:
            best = count
            count += 1
        group[i] = best
        sizes[best] += 1
    return group, count


@njit(cache=True, parallel=True)
def _interpolation(ip, jj, a, relax, group, m, workers):
    """P = (I - D A) P0. P0 has one unit entry per fine row."""
    n = len(ip) - 1
    cols = np.empty(len(jj) + n, np.int32)
    vals = np.empty(len(cols), np.float64)
    pp = np.zeros(n + 1, np.int32)
    for block in prange(workers):
        pos = np.full(m, -1, np.int32)
        for i in range(block * n // workers, (block + 1) * n // workers):
            # Reserve one place beyond A's row for the identity. The
            # offset is also a stamp to reuse pos without clearing it.
            start = ip[i] + i
            end = start + 1
            g = group[i]
            cols[start], vals[start], pos[g] = g, 0.0, start
            for k in range(ip[i], ip[i + 1]):
                h = group[jj[k]]
                p = pos[h]
                if p < start:
                    cols[end], vals[end], pos[h] = h, a[k], end
                    end += 1
                else:
                    vals[p] += a[k]
            peak = 0.0
            for k in range(start, end):
                v = (1.0 if k == start else 0.0) - relax[i] * vals[k]
                vals[k] = v
                peak = max(peak, abs(v))
            total = 0.0
            dest = start
            for k in range(start, end):
                v = vals[k]
                if v != 0 and abs(v) >= _DROP * peak:
                    vals[dest], cols[dest] = v, cols[k]
                    total += v
                    dest += 1
            if abs(total) > 1e-14:
                for k in range(start, dest):
                    vals[k] /= total
            pp[i + 1] = dest - start
    for i in range(n):
        pp[i + 1] += pp[i]
    pj = np.empty(pp[n], np.int32)
    pv = np.empty(pp[n], np.float64)
    for i in prange(n):
        start = ip[i] + i
        for k in range(pp[i], pp[i + 1]):
            pj[k] = cols[start + k - pp[i]]
            pv[k] = vals[start + k - pp[i]]
    return pp, pj, pv


@njit(inline="always")
def _coarse_row(i, rp, rj, ra, ip, jj, a, pp, pj, pa, pos, start, limit, cols, values):
    """Compute one row of R A P in input order, without storing A P.

    Beyond the scratch limit, count the remaining columns exactly. A
    position also acts as a stamp. Even if a row does not fit, it needs
    only one new stamp, so a dense product cannot wrap the 32-bit index.
    """
    dest = start
    for r in range(rp[i], rp[i + 1]):
        row = rj[r]
        for k in range(ip[row], ip[row + 1]):
            col = jj[k]
            product = ra[r] * a[k]
            for p in range(pp[col], pp[col + 1]):
                j = pj[p]
                slot = pos[j]
                if slot < start:
                    if dest < limit:
                        pos[j] = dest
                        cols[dest] = j
                        values[dest] = product * pa[p]
                    else:
                        pos[j] = max(start, limit)
                    dest += 1
                elif slot < limit:
                    values[slot] += product * pa[p]
    return dest


@njit(cache=True, parallel=True)
def _segments(rp, rj, ra, ip, jj, a, pp, pj, pa, edges, slots):
    """Give each worker a segment for its own part of the sparse product."""
    m, workers = len(rp) - 1, len(edges) - 1
    counts = np.empty(m, np.int32)
    offsets = np.empty(m, np.int32)
    cols = np.empty(slots, np.int32)
    values = np.empty(slots, np.float64)
    for block in prange(workers):
        pos = np.full(m, -1, np.int32)
        start = slots * block // workers
        limit = slots * (block + 1) // workers
        for i in range(edges[block], edges[block + 1]):
            end = _coarse_row(i, rp, rj, ra, ip, jj, a, pp, pj, pa, pos, start, limit, cols, values)
            counts[i] = end - start
            if end <= limit:
                offsets[i] = start
                start = end
            else:
                offsets[i] = -1
                start = limit + i + 1
    return counts, offsets, cols, values


@njit(cache=True, parallel=True)
def _compact(rp, rj, ra, ip, jj, a, pp, pj, pa, ci, offsets, cols, values, workers):
    """Copy the completed rows. Only recompute rows beyond their segment."""
    m = len(rp) - 1
    cj = np.empty(ci[-1], np.int32)
    cv = np.empty(ci[-1], np.float64)
    for block in prange(workers):
        pos = np.empty(0, np.int32)
        for i in range(block * m // workers, (block + 1) * m // workers):
            start = ci[i]
            offset = offsets[i]
            if offset >= 0:
                for k in range(ci[i + 1] - start):
                    cj[start + k] = cols[offset + k]
                    cv[start + k] = values[offset + k]
            else:
                if not len(pos):
                    pos = np.full(m, -1, np.int32)
                _coarse_row(i, rp, rj, ra, ip, jj, a, pp, pj, pa, pos, start, ci[i + 1], cj, cv)
    return cj, cv


def _galerkin(r, matrix, p, limit, workers):
    """Balance work by restriction entries. Check the exact size before compaction."""
    m = r.shape[0]
    if limit < 1:
        raise ValueError("Coarse grid too dense")
    args = (r.indptr, r.indices, r.data, matrix.indptr, matrix.indices, matrix.data,
            p.indptr, p.indices, p.data)
    edges = np.searchsorted(r.indptr, np.linspace(0, r.nnz, workers + 1, dtype=np.int32))
    edges[-1] = m
    counts, offsets, cols, values = _segments(*args, edges, limit)
    if int(counts.sum(dtype=np.int64)) > limit:
        raise ValueError("Coarse grid too dense")
    ci = np.empty(m + 1, np.int32)
    ci[0] = 0
    np.cumsum(counts, dtype=np.int64, out=ci[1:])
    cj, cv = _compact(*args, ci, offsets, cols, values, workers)
    return sparse.csr_matrix((cv, cj, ci), shape=(m, m))


def _arrays(matrix):
    from fyta.thermal._native import indices

    return indices(matrix.indptr), indices(matrix.indices), matrix.data


def hierarchy(matrix: sparse.csr_matrix):
    """Return levels (A, P, R, D) and the dense coarsest solver.

    Give difficult patterns to the usual CPU solver before allocating a
    large coarse matrix. The ordinary board has roughly nine entries per
    row and leaves about a sixth of its unknowns after coarsening.
    """
    levels = []
    workers = worker_count()
    native = _extension()
    if (native is not None and
            (matrix.nnz + matrix.shape[0] >= 50_000_000 or
             any(a.dtype != t or not (a.flags.c_contiguous and a.flags.aligned)
                 for a, t in zip(_arrays(matrix), (np.int32, np.int32, np.float64), strict=True)))):
        native = None
    prolongation = getattr(native, "prolongation", None)
    coarse_matrix = getattr(native, "coarse_matrix", None)
    budget = 6 * matrix.nnz
    while (n := matrix.shape[0]) > _DENSE:
        if matrix.nnz + n >= 2**31:
            raise ValueError("Sparse interpolation exceeds 32-bit row offsets")
        if len(levels) >= 12:
            raise ValueError("Board matrix did not coarsen")
        if not callable(prolongation):
            ip, jj, a = _arrays(matrix)
            scale, strongest, relax = _weights(ip, jj, a)
            if not (np.all(relax > 0) and np.isfinite(relax).all()):
                raise ValueError("Invalid board diagonal")
            group, m = _groups(ip, jj, a, scale, strongest)
            if m > 0.9 * n:
                raise ValueError("Board matrix did not coarsen")
            pp, pj, pv = _interpolation(ip, jj, a, relax, group, m, workers)
        else:
            pp, pj, pv, relax, m = prolongation(
                _arrays(matrix), workers, _GROUP_SIZE, _STRONG, _DROP)
        p = sparse.csr_matrix((pv, pj, pp), shape=(n, m))
        r = p.T.tocsr()
        budget -= matrix.nnz + 2 * p.nnz
        limit = min(budget, 3 * matrix.nnz // 2, 50_000_000)
        levels.append((matrix, p, r, relax))
        if not callable(coarse_matrix):
            matrix = _galerkin(r, matrix, p, limit, 2 * workers)
        else:
            ci, cj, cv = coarse_matrix(_arrays(r), _arrays(matrix), _arrays(p), limit, workers)
            matrix = sparse.csr_matrix((cv, cj, ci), shape=(m, m))
    coarse = matrix.toarray()
    # SciPy's own LAPACK. NumPy's spreads this small inverse over every
    # core when NumPy is loaded before FYTA limits it, and takes 20 times
    # as long.
    inverse = linalg.inv(coarse, check_finite=False)
    if not np.isfinite(inverse).all():
        raise ValueError("Nonfinite coarse solve")
    return levels, inverse
