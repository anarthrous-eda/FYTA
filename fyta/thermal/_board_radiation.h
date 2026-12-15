// Ordered fourth-power mean for rays already traced by the card or CPU.
#pragma once
#include "_board_native.h"

namespace {
PyObject* mean_fourth(PyObject*, PyObject* args) {
    PyArrayObject *rays, *cells;
    PyObject* sides;
    double kelvin;
    int workers;
    if (!PyArg_ParseTuple(args, "O!O!Odi", &PyArray_Type, &rays, &PyArray_Type, &cells,
                          &sides, &kelvin, &workers)) return nullptr;
    if (PyArray_NDIM(rays) != 2 || !PyArray_ISCARRAY_RO(rays) || !PyArray_ISNOTSWAPPED(rays) ||
            PyArray_TYPE(rays) != NPY_INT32 || PyArray_SIZE(rays) > max_size ||
            PyArray_DIM(rays, 1) < 1 || PyArray_DIM(rays, 1) > max_size ||
            PyArray_SIZE(cells) > max_size || workers < 1 || workers > max_workers)
        return invalid("Unsupported radiation view or thread count");
    const int n = static_cast<int>(PyArray_DIM(rays, 0));
    const int width = static_cast<int>(PyArray_DIM(rays, 1));
    const int size = static_cast<int>(PyArray_SIZE(cells));
    const auto* hits = static_cast<const Index*>(PyArray_DATA(rays));
    const double* field = vector_data(reinterpret_cast<PyObject*>(cells), size);
    const double* side = vector_data(sides, 6);
    if (!field || !side) return invalid("Invalid cell or side temperatures");
    Array<double> out(n);
    if (!out) return nullptr;
    if (n < 256) workers = 1;
    bool valid[max_workers] = {};
    double fourth[6];
    for (int i = 0; i < 6; ++i) {
        const double t = side[i] < 0. ? side[5] : side[i];
        const double sq = t * t;
        fourth[i] = sq * sq;
    }
    Py_BEGIN_ALLOW_THREADS
    parallel(workers, workers, [&](int k) {
        const int end = boundary(k+1, n, workers);
        for (int i = boundary(k, n, workers); i < end; ++i) {
            double sum = 0.;
            for (int j = 0; j < width; ++j) {
                const int hit = hits[i*width+j];
                if (hit < -6 || hit >= size) return;
                if (hit < 0) {
                    sum += fourth[-1-hit];
                } else {
                    const double temp = field[hit];
                    double t = isfinite(temp) ? temp + kelvin : 0.;
                    if (t < 0.) t = side[5];
                    const double sq = t * t;
                    sum += sq * sq;
                }
            }
            out[i] = sum / width;
        }
        valid[k] = true;
    });
    Py_END_ALLOW_THREADS
    for (int k = 0; k < workers; ++k) if (!valid[k]) {
        PyErr_SetString(PyExc_IndexError, "Invalid radiation cell or side index");
        return nullptr;
    }
    return out.transfer();
}
}  // namespace
