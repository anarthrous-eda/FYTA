// Board boundary contributions and the host residual between air exchanges.
// Row sums retain CSR order. A worker owns every output it changes.
#pragma once
#include "_board_native.h"

namespace {
int length(PyObject* object) {
    if (!PyArray_Check(object)) return -1;
    auto* a = reinterpret_cast<PyArrayObject*>(object);
    if (PyArray_NDIM(a) != 1 || PyArray_SIZE(a) > max_size) return -1;
    return static_cast<int>(PyArray_SIZE(a));
}

template<int Count>
struct Fields {
    int n;
    int workers;
    double* data[Count];

    // The inputs can have hidden rows after the exterior ones. The outputs
    // are disjoint, with precisely one value per row of this calculation.
    bool read(PyObject* tuple, int size, int w, int inputs, bool equal_lengths = false) {
        if (size <= 0 || w < 1 || w > max_workers ||
                !PyTuple_Check(tuple) || PyTuple_GET_SIZE(tuple) != Count) return false;
        n = size;
        workers = w;
        for (int j = 0; j < Count; ++j) {
            PyObject* arg = PyTuple_GET_ITEM(tuple, j);
            int m = length(arg);
            if (m < n || ((equal_lengths || j >= inputs) && m != n)) return false;
            data[j] = vector_data(arg, m, j >= inputs);
            if (!data[j]) return false;
            if (j >= inputs) {
                for (int i = 0; i < j; ++i) {
                    if (overlaps(data[j], n, data[i], n)) return false;
                }
            }
        }
        return true;
    }

    double* operator[](int i) const { return data[i]; }

    template<class Loop>
    void each(Loop loop) const {
        const int blocks = (n + 8191) / 8192;
        Py_BEGIN_ALLOW_THREADS
        parallel(workers < blocks ? workers : blocks, blocks, [&](int k) {
            const int end = boundary(k+1, n, blocks);
            for (int i = boundary(k, n, blocks); i < end; ++i) loop(i);
        });
        Py_END_ALLOW_THREADS
    }
};

PyObject* face_terms(PyObject*, PyObject* args) {
    int workers, n;
    PyObject* arrays;
    double ambient, multiplier, kelvin;
    if (!PyArg_ParseTuple(args, "iiOddd", &workers, &n, &arrays, &ambient, &multiplier, &kelvin))
        return nullptr;
    Fields<11> a;
    if (!a.read(arrays, n, workers, 5)) return invalid("Invalid face arguments");
    const double *temperature = a[0], *surround = a[1], *area = a[2], *air = a[3], *gc = a[4];
    double *weight = a[5], *gr = a[6], *tangent = a[7];
    double *diag = a[8], *extra = a[9], *newton = a[10];
    a.each([&](int i) {
        const double t = temperature[i], s = surround[i] + kelvin;
        const double squares = t*t + s*s;
        const double w = multiplier * (t+s) * squares * area[i];
        const double g = w * 1.e-6;
        // NumPy's power can round differently from two multiplies. Use the
        // original cube before reusing its storage for the area mean.
        const double c = g * (4. * weight[i] / ((t+s) * squares) - 1.);
        weight[i] = w;
        gr[i] = g;
        tangent[i] = c;
        newton[i] += c;
        diag[i] += g;
        diag[i] += gc[i];
        extra[i] += g * (surround[i] - ambient);
        extra[i] += gc[i] * air[i];
    });
    Py_RETURN_NONE;
}

PyObject* finish_terms(PyObject*, PyObject* args) {
    int workers, n;
    PyObject* arrays;
    if (!PyArg_ParseTuple(args, "iiO", &workers, &n, &arrays)) return nullptr;
    Fields<5> a;
    if (!a.read(arrays, n, workers, 3)) return invalid("Invalid boundary arguments");
    const double *rise = a[0], *power = a[1], *newton = a[2];
    double *diag = a[3], *extra = a[4];
    a.each([&](int i) {
        diag[i] += newton[i];
        extra[i] = power[i] + (extra[i] + newton[i] * rise[i]);
    });
    Py_RETURN_NONE;
}

PyObject* cg_update(PyObject*, PyObject* args) {
    int workers;
    double alpha;
    PyObject *arrays, *initial;
    if (!PyArg_ParseTuple(args, "iOOd", &workers, &arrays, &initial, &alpha)) return nullptr;
    const int n = length(initial);
    Fields<4> a;
    if (!a.read(arrays, n, workers, 2, true)) return invalid("Invalid CG update");
    const double *x = vector_data(initial, n), *p = a[0], *ap = a[1];
    double *out = a[2], *r = a[3];
    // Only the first step writes to a new vector. A shifted or partial
    // overlap could let one worker read another worker's result.
    if (!x || (x != out && overlaps(x, n, out, n)) || overlaps(x, n, r, n))
        return invalid("Invalid CG starting vector");
    a.each([&](int i) {
        out[i] = x[i] + alpha * p[i];
        r[i] -= alpha * ap[i];
    });
    Py_RETURN_NONE;
}

PyObject* cg_direction(PyObject*, PyObject* args) {
    int workers, n;
    double beta;
    PyObject* arrays;
    if (!PyArg_ParseTuple(args, "iiOd", &workers, &n, &arrays, &beta)) return nullptr;
    Fields<2> a;
    if (!a.read(arrays, n, workers, 1, true)) return invalid("Invalid CG direction");
    const double* z = a[0];
    double* p = a[1];
    a.each([&](int i) { p[i] = p[i] * beta + z[i]; });
    Py_RETURN_NONE;
}

PyObject* peak_change(PyObject*, PyObject* args) {
    int workers;
    PyObject *first, *second;
    if (!PyArg_ParseTuple(args, "iOO", &workers, &first, &second)) return nullptr;
    const int n = length(first);
    const double* x = n > 0 ? vector_data(first, n) : nullptr;
    const double* y = n > 0 && second != Py_None ? vector_data(second, n) : nullptr;
    if (workers < 1 || workers > max_workers || !x || (second != Py_None && !y))
        return invalid("Invalid peak arguments");
    double maxima[max_workers];
    Py_BEGIN_ALLOW_THREADS
    parallel(workers, workers, [&](int k) {
        double hi = 0.;
        const int end = boundary(k+1, n, workers);
        for (int i = boundary(k, n, workers); i < end; ++i) {
            const double v = fabs(y ? x[i] - y[i] : x[i]);
            if (isnan(v)) {
                hi = v;
                break;
            }
            if (hi < v) hi = v;
        }
        maxima[k] = hi;
    });
    Py_END_ALLOW_THREADS
    double hi = 0.;
    for (int k = 0; k < workers; ++k) {
        if (isnan(maxima[k])) return PyFloat_FromDouble(maxima[k]);
        if (hi < maxima[k]) hi = maxima[k];
    }
    return PyFloat_FromDouble(hi);
}

PyObject* change_entries(PyObject*, PyObject* args) {
    int workers;
    PyObject *buffer, *positions, *packed, *changes;
    if (!PyArg_ParseTuple(args, "iOOOO", &workers, &buffer, &positions, &packed, &changes))
        return nullptr;
    const bool write = changes != Py_None;
    const int n = length(positions), count = length(buffer);
    double* data = count > 0 ? vector_data(buffer, count, write) : nullptr;
    double* base = n > 0 ? vector_data(packed, n, !write) : nullptr;
    const double* change = write && n > 0 ? vector_data(changes, n) : nullptr;
    if (!data || !base || (write && !change) || n > count || workers < 1 || workers > max_workers)
        return invalid("Invalid matrix entry arguments");

    auto* ix = reinterpret_cast<PyArrayObject*>(positions);
    const bool wide = PyArray_TYPE(ix) == NPY_INT64;
    const void* pos = PyArray_DATA(ix);
    if ((!wide && PyArray_TYPE(ix) != NPY_INT32) ||
            !PyArray_ISCARRAY_RO(ix) || !PyArray_ISNOTSWAPPED(ix) ||
            ranges_overlap(pos, PyArray_NBYTES(ix), write ? data : base,
                           (write ? count : n) * sizeof(double)) ||
            overlaps(data, count, base, n) || (write && overlaps(data, count, change, n)))
        return invalid("Unsupported positions or overlapping matrix entries");
    auto index = [&](int i) {
        return wide ? static_cast<const npy_int64*>(pos)[i] : static_cast<const Index*>(pos)[i];
    };
    // Complete validation before writing. A duplicate could otherwise
    // allow two workers to change the same entry.
    bool valid[max_workers] = {};
    bool ok = true;
    Py_BEGIN_ALLOW_THREADS
    parallel(workers, workers, [&](int k) {
        const int first = boundary(k, n, workers), last = boundary(k+1, n, workers);
        auto previous = first ? index(first-1) : -1;
        for (int i = first; i < last; ++i) {
            const auto j = index(i);
            if (j <= previous || j >= count) return;
            previous = j;
        }
        valid[k] = true;
    });
    for (int k = 0; k < workers; ++k) ok &= valid[k];
    if (ok) {
        parallel(workers, workers, [&](int k) {
            const int first = boundary(k, n, workers), last = boundary(k+1, n, workers);
            if (write) {
                for (int i = first; i < last; ++i) data[index(i)] = base[i] + change[i];
            } else {
                for (int i = first; i < last; ++i) base[i] = data[index(i)];
            }
        });
    }
    Py_END_ALLOW_THREADS
    if (!ok) return invalid("Positions must increase strictly and lie inside the matrix");
    Py_RETURN_NONE;
}

PyObject* matrix_vector(PyObject*, PyObject* args) {
    PyObject *csr, *vector, *dest, *source;
    int workers;
    if (!PyArg_ParseTuple(args, "iOOOO", &workers, &csr, &vector, &dest, &source)) return nullptr;
    Matrix a;
    if (workers < 1 || workers > max_workers || !a.read(csr))
        return invalid("Invalid board matrix");
    const int n = a.rows;
    const double* x = vector_data(vector, n);
    const double* rhs = source == Py_None ? nullptr : vector_data(source, n);
    double* out = vector_data(dest, n, true);
    if (!x || !out || overlaps(out, n, x, n) || overlaps(out, n, a.value, a.entries) ||
            (source != Py_None && (!rhs || overlaps(out, n, rhs, n))) ||
            ranges_overlap(out, n*sizeof(double), a.ptr, (n+1)*sizeof(Index)) ||
            ranges_overlap(out, n*sizeof(double), a.col, a.entries*sizeof(Index)))
        return invalid("Invalid or overlapping residual");

    bool valid[max_workers] = {};
    Py_BEGIN_ALLOW_THREADS
    parallel(workers, workers, [&](int k) {
        const int first = boundary(k, n, workers), last = boundary(k+1, n, workers);
        for (int i = first; i < last; ++i) {
            const int lo = a.ptr[i], hi = a.ptr[i+1];
            if (lo < 0 || hi < lo || hi > a.entries) return;
            double sum = 0.;
            for (int j = lo; j < hi; ++j) {
                const int c = a.col[j];
                if (unsigned(c) >= unsigned(n)) return;
                sum += a.value[j] * x[c];
            }
            out[i] = rhs ? rhs[i] - sum : sum;
        }
        valid[k] = true;
    });
    Py_END_ALLOW_THREADS
    for (int k = 0; k < workers; ++k) {
        if (!valid[k]) return invalid("Invalid matrix entry");
    }
    Py_RETURN_NONE;
}
}  // namespace
