// Sparse setup and board operations for FYTA. The hierarchy uses the same
// row order and double precision as fyta/thermal/_aggregation.py.
// Compile without floating-point contraction. No Python API calls in workers.
#include "_board_native.h"
#include "_board_upper.h"
#include "_board_product.h"
#include "_board_radiation.h"
#include "_board_fields.h"

namespace {
// Form a first graph matching before assigning the remaining nodes to
// their strongest neighbour. The decision at i can depend on earlier rows.
Index group_nodes(const Matrix& a, const double* scale, const double* best, Index* group,
                  Index* sizes, double strength, Index cap) {
    Index count = 0;
    for (int i = 0; i < a.rows; ++i) {
        if (group[i] >= 0) continue;
        bool near_group = false;
        if (best[i] > 0) {
            const double cutoff = strength * best[i];
            for (int k = a.ptr[i]; k < a.ptr[i+1]; ++k) {
                const int j = a.col[k];
                if (group[j] >= 0 && -a.value[k] * scale[i] * scale[j] >= cutoff) {
                    near_group = true;
                    break;
                }
            }
        }
        if (near_group) continue;
        group[i] = count;
        int size = 1;
        for (int k = a.ptr[i]; k < a.ptr[i+1]; ++k) {
            const int j = a.col[k];
            if (group[j] >= 0) continue;
            const double weight = -a.value[k] * scale[i] * scale[j];
            if (weight > 0 && weight >= strength * fmax(best[i], best[j])) {
                group[j] = count;
                if (++size == cap) break;
            }
        }
        sizes[count++] = size;
    }
    for (int i = 0; i < a.rows; ++i) {
        if (group[i] >= 0) continue;
        double score = 0;
        int at = -1;
        for (int k = a.ptr[i]; k < a.ptr[i+1]; ++k) {
            const int j = a.col[k], g = group[j];
            if (g < 0 || sizes[g] >= cap) continue;
            const double weight = -a.value[k] * scale[i] * scale[j];
            if (weight > score) {
                score = weight;
                at = g;
            }
        }
        if (at < 0) at = count++;
        group[i] = at;
        ++sizes[at];
    }
    return count;
}

// Reserve an additional slot per row for the diagonal of I - D A.
// The offset doubles as a stamp. A position from a prior row is smaller.
void smooth_row(const Matrix& a, int i, double relax, double drop, const Index* group,
                Index* pos, Index* counts, Index* col, double* value) {
    const int start = a.ptr[i] + i;
    int end = start + 1;
    col[start] = group[i];
    pos[group[i]] = start;
    value[start] = 0.;
    for (int k = a.ptr[i]; k < a.ptr[i+1]; ++k) {
        int j = group[a.col[k]], slot = pos[j];
        if (slot < start) {
            col[end] = j;
            value[end] = a.value[k];
            pos[j] = end++;
        } else {
            value[slot] += a.value[k];
        }
    }
    double peak = 0.;
    for (int k = start; k < end; ++k) {
        value[k] = (k == start ? 1. : 0.) - relax * value[k];
        if (fabs(value[k]) > peak) peak = fabs(value[k]);
    }
    int dest = start;
    double total = 0.;
    for (int k = start; k < end; ++k) {
        const double v = value[k];
        if (v != 0 && fabs(v) >= drop * peak) {
            value[dest] = v;
            col[dest++] = col[k];
            total += v;
        }
    }
    if (fabs(total) > 1.e-14) {
        for (int k = start; k < dest; ++k) value[k] /= total;
    }
    counts[i+1] = dest - start;
}

int workers_for(int requested, int work, int width) {
    // A workspace for every slice must fit alongside the actual hierarchy.
    int max_slices = max_size / width;
    int count = requested < max_slices ? requested : max_slices;
    if (work < count) count = work;
    return count < 1 ? 1 : count;
}

PyObject* prolongation(PyObject*, PyObject* args) {
    PyObject* input;
    int requested, cap;
    double strength, drop;
    if (!PyArg_ParseTuple(args, "Oiidd", &input, &requested, &cap, &strength, &drop)) return nullptr;
    Matrix a;
    if (!a.read(input) || !a.valid(a.rows) || requested < 1 || requested > max_workers
            || cap < 2 || !(strength > 0 && strength <= 1) || !(drop > 0 && drop <= 1))
        return invalid("Invalid fine grid");
    const int n = a.rows;
    int m = 0;
    Array<double> relax(n);
    if (!relax) return nullptr;
    Array<Index> group(n);
    if (!group) return nullptr;
    {
        Array<double> scale(n), best(n);
        Array<Index> sizes(n);
        if (!scale || !best || !sizes) return nullptr;
        const int w = workers_for(requested, n / 4000, n), blocks = 4 * w;
        Py_BEGIN_ALLOW_THREADS
        parallel(w, blocks, [&](int block) {
            const int end = boundary(block+1, n, blocks);
            for (int i = boundary(block, n, blocks); i < end; ++i) {
                double sum = 0., diag = 0.;
                for (int k = a.ptr[i]; k < a.ptr[i+1]; ++k) {
                    sum += fabs(a.value[k]);
                    if (a.col[k] == i) diag = a.value[k];
                }
                scale[i] = diag > 0 ? 1. / sqrt(diag) : 0.;
                relax[i] = diag > 0 ? 1.35 / (sum > 1.8*diag ? sum : 1.8*diag) : 0.;
                group[i] = -1;
                sizes[i] = 0;
            }
        });
        parallel(w, blocks, [&](int block) {
            const int end = boundary(block+1, n, blocks);
            for (int i = boundary(block, n, blocks); i < end; ++i) {
                double peak = 0.;
                for (int k = a.ptr[i]; k < a.ptr[i+1]; ++k) {
                    int j = a.col[k];
                    double weight = -a.value[k] * scale[i] * scale[j];
                    if (i != j && weight > peak) peak = weight;
                }
                best[i] = peak;
            }
        });
        bool ok = true;
        for (int i = 0; i < n && ok; ++i) ok = relax[i] > 0 && isfinite(relax[i]);
        if (ok) m = group_nodes(a, scale.data, best.data, group.data, sizes.data, strength, cap);
        Py_END_ALLOW_THREADS
    }
    if (!m) return invalid("Invalid board diagonal");
    if (m > 0.9 * n) return invalid("Board matrix did not coarsen");
    const int w = workers_for(requested, n / 1600, m);
    Array<Index> pp(n+1), col(a.entries+n), scratch(w*m);
    Array<double> value(a.entries+n);
    if (!pp || !col || !scratch || !value) return nullptr;
    Py_BEGIN_ALLOW_THREADS
    parallel(w, w, [&](int k) {
        Index* pos = scratch.data + k*m;
        memset(pos, 0xff, sizeof(Index)*m);
        const int end = boundary(k+1, n, w);
        for (int i = boundary(k, n, w); i < end; ++i) {
            smooth_row(a, i, relax[i], drop, group.data, pos, pp.data, col.data, value.data);
        }
    });
    pp[0] = 0;
    for (int i = 0; i < n; ++i) pp[i+1] += pp[i];
    Py_END_ALLOW_THREADS
    Array<Index> pj(pp[n]);
    Array<double> pv(pp[n]);
    if (!pj || !pv) return nullptr;
    Py_BEGIN_ALLOW_THREADS
    parallel(w, w, [&](int block) {
        const int end = boundary(block+1, n, w);
        for (int i = boundary(block, n, w); i < end; ++i) {
            int src = a.ptr[i] + i;
            for (int k = pp[i]; k < pp[i+1]; ++k, ++src) {
                pj[k] = col[src];
                pv[k] = value[src];
            }
        }
    });
    Py_END_ALLOW_THREADS
    return Py_BuildValue("NNNNi", pp.transfer(), pj.transfer(), pv.transfer(), relax.transfer(), m);
}

// Accumulate R A P directly. A column beyond this worker's reservation
// still contributes to the count. Only overflowing rows need another pass.
struct Product {
    Matrix r, a, p;

    int row(int i, int start, int limit, Index* col, double* value, Index* pos) const {
        int next = start;
        for (int j = r.ptr[i]; j < r.ptr[i+1]; ++j) {
            const int fine = r.col[j];
            for (int k = a.ptr[fine]; k < a.ptr[fine+1]; ++k) {
                const int q = a.col[k];
                const double part = r.value[j] * a.value[k];
                for (int t = p.ptr[q]; t < p.ptr[q+1]; ++t) {
                    const int dest = p.col[t], slot = pos[dest];
                    if (slot < start) {
                        if (next < limit) {
                            pos[dest] = next;
                            col[next] = dest;
                            value[next] = part * p.value[t];
                        } else {
                            pos[dest] = start > limit ? start : limit;
                        }
                        ++next;
                    } else if (slot < limit) {
                        value[slot] += part * p.value[t];
                    }
                }
            }
        }
        return next;
    }

    // Split by restriction entries to balance the amount of fine-grid work.
    int edge(int k, int w) const {
        if (k == w) return r.rows;
        const int key = boundary(k, r.entries, w);
        int lo = 0, hi = r.rows;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (r.ptr[mid] < key) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }
};

PyObject* coarse_matrix(PyObject*, PyObject* args) {
    PyObject *r, *a, *p;
    int limit, requested;
    if (!PyArg_ParseTuple(args, "OOOii", &r, &a, &p, &limit, &requested)) return nullptr;
    Product op;
    if (!op.r.read(r) || !op.a.read(a) || !op.p.read(p) || requested < 1 || requested > max_workers
            || limit < 1 || limit > max_size || op.a.rows != op.p.rows
            || !op.r.valid(op.a.rows) || !op.a.valid(op.a.rows) || !op.p.valid(op.r.rows))
        return invalid("Invalid coarse product");
    int m = op.r.rows, w = workers_for(requested, op.r.entries / 3800, m);
    Array<Index> ci(m+1), offsets(m), col(limit), scratch(w*m);
    Array<double> value(limit);
    if (!ci || !offsets || !col || !scratch || !value) return nullptr;
    bool fits = true;
    Py_BEGIN_ALLOW_THREADS
    parallel(w, w, [&](int k) {
        Index* pos = scratch.data + k*m;
        memset(pos, 0xff, m * sizeof(Index));
        int start = boundary(k, limit, w), stop = boundary(k+1, limit, w);
        int end = op.edge(k+1, w);
        for (int i = op.edge(k, w); i < end; ++i) {
            int next = op.row(i, start, stop, col.data, value.data, pos);
            ci[i+1] = next - start;
            if (next <= stop) {
                offsets[i] = start;
                start = next;
            } else {
                offsets[i] = -1;
                start = stop + i + 1;
            }
        }
    });
    ci[0] = 0;
    for (int i = 0; i < m; ++i) {
        if (ci[i+1] > limit - ci[i]) {
            fits = false;
            break;
        }
        ci[i+1] += ci[i];
    }
    Py_END_ALLOW_THREADS
    if (!fits) return invalid("Coarse grid too dense");

    Array<Index> cj(ci[m]);
    Array<double> cv(ci[m]);
    if (!cj || !cv) return nullptr;
    Py_BEGIN_ALLOW_THREADS
    parallel(w, w, [&](int k) {
        Index* pos = nullptr;
        const int end = boundary(k+1, m, w);
        for (int i = boundary(k, m, w); i < end; ++i) {
            int src = offsets[i];
            if (src >= 0) {
                for (int j = ci[i]; j < ci[i+1]; ++j, ++src) {
                    cj[j] = col[src];
                    cv[j] = value[src];
                }
            } else {
                if (!pos) {
                    pos = scratch.data + k*m;
                    memset(pos, 0xff, m * sizeof(Index));
                }
                op.row(i, ci[i], ci[i+1], cj.data, cv.data, pos);
            }
        }
    });
    Py_END_ALLOW_THREADS
    return Py_BuildValue("NNN", ci.transfer(), cj.transfer(), cv.transfer());
}

PyMethodDef methods[] = {
    {"matrix_vector", matrix_vector, METH_VARARGS, "Ordered CSR product or residual."},
    {"change_entries", change_entries, METH_VARARGS, "Gather entries or update the diagonal."},
    {"cg_update", cg_update, METH_VARARGS, "Update the CG solution and residual."},
    {"cg_direction", cg_direction, METH_VARARGS, "Update the CG search direction."},
    {"peak_change", peak_change, METH_VARARGS, "Peak absolute value or change, including NaNs."},
    {"face_terms", face_terms, METH_VARARGS, "Convection, radiation and tangent at each node."},
    {"finish_terms", finish_terms, METH_VARARGS, "Complete the linearised film equations."},
    {"mean_fourth", mean_fourth, METH_VARARGS, "Ordered mean of fourth powers seen by each patch."},
    {"prepare_laminate", prepare_laminate, METH_VARARGS, "Validate and retain a fixed laminate."},
    {"laminate_product", laminate_product, METH_VARARGS, "Ordered board product or residual."},
    {"upper_triangle", upper_triangle, METH_VARARGS, "Pack the upper CSR triangle for PARDISO."},
    {"prolongation", prolongation, METH_VARARGS, "Smoothed prolongation and relaxation."},
    {"coarse_matrix", coarse_matrix, METH_VARARGS, "Sparse Galerkin product R A P."},
    {nullptr}
};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_board_setup", nullptr, -1, methods};
}  // namespace

#define LABEL(x) #x
#define SOURCE_ID(x) LABEL(x)

PyMODINIT_FUNC PyInit__board_setup() {
    import_array();
    PyObject* m = PyModule_Create(&module);
    if (m && PyModule_AddStringConstant(m, "source_id", SOURCE_ID(FYTA_BOARD_BUILD)) < 0) {
        Py_DECREF(m);
        return nullptr;
    }
    return m;
}
