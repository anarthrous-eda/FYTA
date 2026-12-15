// Products for one repeated laminate, with the same double precision
// operations in the same row order as _exchange.matvec.
#pragma once
#include "_board_native.h"

namespace {
// Store the CSR pattern of the outer rows and one hidden sheet, and
// the fixed values of that sheet. No pointer refers to a Python array.
struct Laminate {
    double* weight;
    Index* ptr;
    Index* col;
    int base;
    int width;
    int top;
    int sheets;
    int active;
};
constexpr char laminate_name[] = "fyta.thermal._board_setup.Laminate";

void release_laminate(PyObject* handle) {
    PyMem_Free(PyCapsule_GetPointer(handle, laminate_name));
}

bool same_value(double a, double b) {
    return memcmp(&a, &b, sizeof(double)) == 0 && isfinite(a);
}

// The first sheet couples to the copper above and the next hidden
// sheet. The last sheet sees its copper first, then the previous
// hidden sheet. A possible middle sheet sees a neighbour on each side.
bool repeated(const Matrix& m, int base, int width, int top, int sheets) {
    for (int i = 0; i < width; ++i) {
        int first = base+i, last = first+(sheets-1)*width;
        int p = m.ptr[first], q = m.ptr[last], mid = m.ptr[first+width];
        int size = m.ptr[first+1]-p;
        if (size < 3 || m.ptr[last+1]-q != size || m.col[p] != top+i ||
                m.col[p+size-1] != first+width || m.col[q] != top+width+i ||
                m.col[q+1] != last-width) return false;
        double w = m.value[p];
        if (!same_value(w, m.value[p+size-1]) || !same_value(w, m.value[q]) ||
                !same_value(w, m.value[q+1])) return false;
        if (sheets == 3 && (m.ptr[first+width+1]-mid != size || m.col[mid] != first ||
                m.col[mid+size-1] != last || !same_value(w, m.value[mid]) ||
                !same_value(w, m.value[mid+size-1]))) return false;
        for (int j = 1; j < size-1; ++j) {
            int col = m.col[p+j];
            if (col < base || col >= base+width || m.col[q+1+j] != col+(last-first) ||
                    !same_value(m.value[p+j], m.value[q+1+j])) return false;
            if (sheets == 3 && (m.col[mid+j] != col+width ||
                    !same_value(m.value[p+j], m.value[mid+j]))) return false;
        }
    }
    return true;
}

PyObject* prepare_laminate(PyObject*, PyObject* args) {
    PyObject* obj;
    int base, width, top, sheets;
    if (!PyArg_ParseTuple(args, "Oiiii", &obj, &base, &width, &top, &sheets)) return nullptr;
    Matrix m;
    if (!m.read(obj) || base < 0 || width < 1 || top < 0 || (sheets != 2 && sheets != 3) ||
            top+2LL*width > base || base+1LL*sheets*width != m.rows || !m.valid(m.rows))
        return invalid("Invalid laminate matrix or dimensions");
    int n = base+width, entries = m.ptr[n], active = m.ptr[base];
    size_t weights = (entries-active)*sizeof(double), offsets = (n+1)*sizeof(Index);
    size_t columns = entries*sizeof(Index);
    size_t bytes = sizeof(Laminate)+weights+offsets+columns;
    if (bytes > 64*1024*1024 || !repeated(m, base, width, top, sheets)) Py_RETURN_NONE;

    // A single bounded allocation. The capsule owns immutable, validated
    // indices even if the caller later changes or drops the source arrays.
    auto* p = static_cast<Laminate*>(PyMem_Malloc(bytes));
    if (!p) return PyErr_NoMemory();
    p->base = base;
    p->width = width;
    p->top = top;
    p->sheets = sheets;
    p->active = active;
    p->weight = reinterpret_cast<double*>(p+1);
    p->ptr = reinterpret_cast<Index*>(p->weight+(entries-active));
    p->col = p->ptr+n+1;
    memcpy(p->weight, m.value+active, weights);
    memcpy(p->ptr, m.ptr, offsets);
    memcpy(p->col, m.col, columns);
    PyObject* result = PyCapsule_New(p, laminate_name, release_laminate);
    if (!result) PyMem_Free(p);
    return result;
}

template<bool Three, bool Residual>
void board_rows(const Laminate& m, int workers, const double* a, const double* x,
                double* out, const double* rhs) {
    constexpr int batch = 2048;
    int n = m.width, end = m.base+n;
    parallel(workers, (end+batch-1)/batch, [&](int block) {
        int i = block*batch, hi = (i+batch < end) ? i+batch : end;
        for (; i < hi && i < m.base; ++i) {
            double v = 0.;
            for (int k = m.ptr[i]; k < m.ptr[i+1]; ++k) v += a[k]*x[m.col[k]];
            out[i] = Residual ? rhs[i]-v : v;
        }
        for (; i < hi; ++i) {
            int j = m.top+(i-m.base), last = i+(Three ? 2*n : n);
            int first = m.ptr[i], stop = m.ptr[i+1]-1;
            double w = m.weight[first-m.active];
            double up = 0.+w*x[j], down = 0.+w*x[j+n], mid = 0.;
            if constexpr (Three) mid = 0.+w*x[i];
            down += w*x[last-n];
            for (int k = first+1; k < stop; ++k) {
                double value = m.weight[k-m.active];
                int col = m.col[k];
                up += value*x[col];
                if constexpr (Three) mid += value*x[col+n];
                down += value*x[col+(Three ? 2*n : n)];
            }
            up += w*x[i+n];
            if constexpr (Three) {
                mid += w*x[last];
                out[i+n] = Residual ? rhs[i+n]-mid : mid;
            }
            out[i] = Residual ? rhs[i]-up : up;
            out[last] = Residual ? rhs[last]-down : down;
        }
    });
}

PyObject* laminate_product(PyObject*, PyObject* args) {
    PyObject *handle, *values, *input, *output, *source;
    int workers;
    if (!PyArg_ParseTuple(args, "OiOOOO", &handle, &workers, &values, &input, &output, &source))
        return nullptr;
    auto* p = static_cast<Laminate*>(PyCapsule_GetPointer(handle, laminate_name));
    if (!p) return nullptr;
    int n = p->base + p->sheets*p->width;
    const double *a = vector_data(values, p->active), *x = vector_data(input, n);
    const double* rhs = source == Py_None ? nullptr : vector_data(source, n);
    double* out = vector_data(output, n, true);
    if (workers < 1 || workers > max_workers || !a || !x || !out ||
            overlaps(out, n, a, p->active) || overlaps(out, n, x, n) ||
            (source != Py_None && (!rhs || overlaps(out, n, rhs, n))))
        return invalid("Invalid or overlapping laminate vectors");
    auto apply = p->sheets == 3 ? (rhs ? board_rows<true,true> : board_rows<true,false>)
                               : (rhs ? board_rows<false,true> : board_rows<false,false>);
    Py_BEGIN_ALLOW_THREADS
    apply(*p, workers, a, x, out, rhs);
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}
}  // namespace
