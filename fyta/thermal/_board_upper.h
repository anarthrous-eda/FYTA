// Pack PARDISO's one-based upper triangle, retaining the original CSR
// offsets for later numerical factorisations of the same pattern.
#pragma once
#include "_board_native.h"

namespace {
PyObject* upper_triangle(PyObject*, PyObject* args) {
    PyArrayObject *ptr, *columns;
    int workers;
    if (!PyArg_ParseTuple(args, "O!O!i", &PyArray_Type, &ptr, &PyArray_Type, &columns,
                          &workers)) return nullptr;
    const bool wide = PyArray_TYPE(ptr) == NPY_INT64;
    if (workers < 1 || workers > max_workers ||
            PyArray_NDIM(ptr) != 1 || !PyArray_ISCARRAY_RO(ptr) || !PyArray_ISNOTSWAPPED(ptr) ||
            PyArray_NDIM(columns) != 1 || !PyArray_ISCARRAY_RO(columns) ||
            !PyArray_ISNOTSWAPPED(columns) || PyArray_TYPE(columns) != NPY_INT32 ||
            (!wide && PyArray_TYPE(ptr) != NPY_INT32) || PyArray_SIZE(ptr) < 2 ||
            PyArray_SIZE(ptr) > max_size || PyArray_SIZE(columns) > max_size)
        return invalid("Unsupported row pointers, column indices or thread count");

    const int n = static_cast<int>(PyArray_SIZE(ptr)) - 1;
    const int nnz = static_cast<int>(PyArray_SIZE(columns));
    const auto* col = static_cast<const Index*>(PyArray_DATA(columns));
    const void* offsets = PyArray_DATA(ptr);
    auto row = [&](int i) {
        return wide ? static_cast<const npy_int64*>(offsets)[i]
                    : static_cast<const Index*>(offsets)[i];
    };
    if (row(0) != 0 || row(n) != nnz) return invalid("Incorrect CSR limits");
    Array<Index> start(n), ia(n + 1);
    if (!start || !ia) return nullptr;
    bool valid[max_workers] = {};
    int size = 0;
    Py_BEGIN_ALLOW_THREADS
    parallel(workers, workers, [&](int k) {
        const int end = boundary(k+1, n, workers);
        for (int i = boundary(k, n, workers); i < end; ++i) {
            const auto lo = row(i), hi = row(i+1);
            if (lo < 0 || lo >= hi || hi > nnz) return;
            Index prev = -1, diag = -1;
            for (int p = static_cast<int>(lo); p < hi; ++p) {
                const Index j = col[p];
                if (j <= prev || j >= n) return;
                if (j == i) diag = p;
                prev = j;
            }
            if (diag < 0) return;
            start[i] = diag;
            ia[i+1] = static_cast<int>(hi) - diag;
        }
        valid[k] = true;
    });
    bool ok = true;
    for (int k = 0; k < workers; ++k) ok &= valid[k];
    if (ok) {
        ia[0] = 1;
        for (int i = 0; i < n; ++i) {
            size += ia[i+1];
            if (size > nnz) { size = 0; break; }
            ia[i+1] = size + 1;
        }
    }
    Py_END_ALLOW_THREADS
    if (!size) return invalid("Expected sorted CSR with one diagonal entry per row");

    Array<Index> upper(size), ja(size);
    if (!upper || !ja) return nullptr;
    Py_BEGIN_ALLOW_THREADS
    parallel(workers, workers, [&](int k) {
        const int end = boundary(k+1, n, workers);
        for (int i = boundary(k, n, workers); i < end; ++i) {
            int src = start[i];
            for (int p = ia[i]-1; p < ia[i+1]-1; ++p, ++src) {
                upper[p] = src;
                ja[p] = col[src] + 1;
            }
        }
    });
    Py_END_ALLOW_THREADS
    return Py_BuildValue("NNN", upper.transfer(), ia.transfer(), ja.transfer());
}
}  // namespace
