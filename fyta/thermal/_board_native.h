// Shared NumPy validation, allocation and CPU workers for the Windows board extension.
#pragma once
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Python.h>
#include <numpy/arrayobject.h>
#include <windows.h>
#include <math.h>
#include <limits.h>
#include <stdint.h>

namespace {
using Index = npy_int32;
static_assert(sizeof(Index) == 4 && sizeof(double) == 8);
constexpr int max_size = 50000000;
constexpr Index max_workers = 32;

inline Index boundary(int block, int n, int blocks) {
    return static_cast<int>(static_cast<long long>(block) * n / blocks);
}

// The caller participates and waits for the last block before any of
// its buffers are released. A failed pool request still runs serially.
template<class Job>
struct Work {
    Job& job;
    volatile LONG next;
    int blocks;

    void run() {
        for (;;) {
            int k = InterlockedIncrement(&next);
            if (k >= blocks) return;
            job(k);
        }
    }
    static void CALLBACK worker(PTP_CALLBACK_INSTANCE, void* context, PTP_WORK) {
        static_cast<Work*>(context)->run();
    }
};

template<class Job>
void parallel(int workers, int blocks, Job job) {
    Work<Job> work{job, -1, blocks};
    PTP_WORK handle = workers > 1 ? CreateThreadpoolWork(Work<Job>::worker, &work, nullptr) : nullptr;
    if (handle) {
        for (int w = 1; w < workers; ++w) SubmitThreadpoolWork(handle);
    }
    work.run();
    if (handle) {
        WaitForThreadpoolWorkCallbacks(handle, FALSE);
        CloseThreadpoolWork(handle);
    }
}

// Output arrays belong to NumPy, including on the exceptional paths.
template<class T>
struct Array {
    PyArrayObject* owner;
    T* data;

    explicit Array(npy_intp n) {
        const int dtype = sizeof(T) == 4 ? NPY_INT32 : NPY_FLOAT64;
        owner = PyErr_Occurred() ? nullptr :
            reinterpret_cast<PyArrayObject*>(PyArray_SimpleNew(1, &n, dtype));
        data = owner ? static_cast<T*>(PyArray_DATA(owner)) : nullptr;
    }
    Array(const Array&) = delete;
    ~Array() { Py_XDECREF(owner); }
    explicit operator bool() const { return owner != nullptr; }
    T& operator[](npy_intp i) { return data[i]; }
    PyObject* transfer() {
        auto* result = reinterpret_cast<PyObject*>(owner);
        owner = nullptr;
        return result;
    }
};

double* vector_data(PyObject* obj, int size, bool writable = false) {
    if (!PyArray_Check(obj)) return nullptr;
    auto* a = reinterpret_cast<PyArrayObject*>(obj);
    if (PyArray_NDIM(a) != 1 || PyArray_TYPE(a) != NPY_FLOAT64 || !PyArray_ISCARRAY_RO(a) ||
            !PyArray_ISNOTSWAPPED(a) || PyArray_SIZE(a) != size ||
            (writable && !PyArray_ISWRITEABLE(a))) return nullptr;
    return static_cast<double*>(PyArray_DATA(a));
}

bool ranges_overlap(const void* x, size_t nx, const void* y, size_t ny) {
    auto a = reinterpret_cast<uintptr_t>(x), b = reinterpret_cast<uintptr_t>(y);
    return a < b + ny && b < a + nx;
}

bool overlaps(const double* x, int nx, const double* y, int ny) {
    return ranges_overlap(x, nx*sizeof(double), y, ny*sizeof(double));
}

struct Matrix {
    int rows;
    int entries;
    const Index* ptr;
    const Index* col;
    const double* value;

    bool read(PyObject* obj) {
        if (!PyTuple_Check(obj) || PyTuple_GET_SIZE(obj) != 3) return false;
        PyArrayObject* arrays[3];
        for (int k = 0; k < 3; ++k) {
            PyObject* o = PyTuple_GET_ITEM(obj, k);
            if (!PyArray_Check(o)) return false;
            auto* a = reinterpret_cast<PyArrayObject*>(o);
            if (PyArray_NDIM(a) != 1 || !PyArray_ISCARRAY_RO(a) || !PyArray_ISNOTSWAPPED(a)
                    || PyArray_TYPE(a) != (k == 2 ? NPY_FLOAT64 : NPY_INT32)
                    || PyArray_SIZE(a) > max_size) return false;
            arrays[k] = a;
        }
        rows = static_cast<int>(PyArray_SIZE(arrays[0])) - 1;
        entries = static_cast<int>(PyArray_SIZE(arrays[1]));
        if (rows <= 0 || entries != PyArray_SIZE(arrays[2])) return false;
        ptr = static_cast<Index*>(PyArray_DATA(arrays[0]));
        col = static_cast<Index*>(PyArray_DATA(arrays[1]));
        value = static_cast<double*>(PyArray_DATA(arrays[2]));
        return ptr[0] == 0 && ptr[rows] == entries;
    }

    bool valid(int columns) const {
        for (int i = 0; i < rows; ++i) if (ptr[i] > ptr[i+1]) return false;
        for (int k = 0; k < entries; ++k) if (col[k] < 0 || col[k] >= columns) return false;
        return true;
    }
};

PyObject* invalid(const char* message) {
    PyErr_SetString(PyExc_ValueError, message);
    return nullptr;
}
}  // namespace
