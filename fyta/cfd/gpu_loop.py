"""Optional device control of the air and board iterations on CUDA 12.

CuPy can record straight-line graphs. For a loop whose length is known
only on the GPU, use cudaConditionalNodeParams from the same CUDA
runtime. The per-equation CuPy graphs remain available on every driver.
Every air iteration still tests convergence. Per-iteration callbacks
and LVEL use one iteration per launch.
"""
from __future__ import annotations

import ctypes as ct
import logging
from contextlib import contextmanager, suppress
from functools import cache
from importlib import import_module
from typing import Any

import numpy as np

from fyta.cfd import gpu

# CUDA 12 cudaGraphNodeParams from driver_types.h. Only the conditional
# variant of its fixed-size union is needed. Every reserved byte is zero.
_PTR = ct.c_void_p
_UINT = ct.c_uint
_HANDLE = ct.c_uint64
_SIZE = ct.c_size_t
_ref = ct.byref


class _Node(ct.Structure):
    _fields_ = [
        ("type", _UINT), ("reserved0", _UINT * 3),
        ("handle", _HANDLE), ("condition", _UINT), ("size", _UINT),
        ("bodies", ct.POINTER(_PTR)), ("unused", _HANDLE * 27),
    ]


@cache
def _runtime() -> Any:
    """Use the same optional runtime as CuPy, never a system search by filename."""
    cp = gpu._cp
    if ct.sizeof(_PTR) != 8 or ct.sizeof(_Node) != 256:
        raise NotImplementedError("Unsupported CUDA graph layout")
    version = cp.cuda.runtime.runtimeGetVersion()
    if not 12040 <= version < 13000 or cp.cuda.runtime.driverGetVersion() < 12040:
        raise NotImplementedError("CUDA 12.4 to 12.9 required")
    library = import_module("cuda.pathfinder").load_nvidia_dynamic_lib("cudart")
    if not library.abs_path:
        raise NotImplementedError("CUDA runtime location unknown")
    rt = ct.CDLL(library.abs_path)
    p = ct.POINTER
    signatures = {
        "RuntimeGetVersion": [p(ct.c_int)],
        "GraphCreate": [p(_PTR), _UINT],
        "GraphConditionalHandleCreate": [p(_HANDLE), _PTR, _UINT, _UINT],
        "GraphAddEmptyNode": [p(_PTR), _PTR, p(_PTR), _SIZE],
        "GraphAddNode": [p(_PTR), _PTR, p(_PTR), _SIZE, p(_Node)],
        "StreamBeginCaptureToGraph": [_PTR, _PTR, p(_PTR), _PTR, _SIZE, _UINT],
        "StreamGetCaptureInfo_v2": [_PTR, p(ct.c_int), p(_HANDLE), p(_PTR), p(p(_PTR)), p(_SIZE)],
        "StreamEndCapture": [_PTR, p(_PTR)],
        "GraphInstantiateWithFlags": [p(_PTR), _PTR, _HANDLE],
        "GraphLaunch": [_PTR, _PTR],
        "GraphExecDestroy": [_PTR],
        "GraphDestroy": [_PTR],
    }
    for name, args in signatures.items():
        fn = getattr(rt, "cuda" + name)
        fn.argtypes = args
        fn.restype = ct.c_int
    loaded = ct.c_int()
    if rt.cudaRuntimeGetVersion(_ref(loaded)) or loaded.value != version:
        raise NotImplementedError("CuPy and graph runtime versions differ")
    return rt


class ConditionalGraph:
    """Record the graph once on a private stream, then own the executable.

    CUDA copies the graph when instantiating it. The original and its
    branches can then be destroyed. The kernels still name the same arrays,
    so retain the allocator and its backing blocks for the full lifetime.
    """

    def __init__(self):
        self._exec = _PTR()
        self._rt = _runtime()
        self._stream = gpu._cp.cuda.Stream(non_blocking=True)
        self._pool, self._backing = gpu._graph_pool(self)
        self._graph, self._last = _PTR(), _PTR()

    def __enter__(self):
        self._call("GraphCreate", _ref(self._graph), 0)
        return self

    def __exit__(self, kind, error, trace):
        try:
            if kind is None:
                self._call("GraphInstantiateWithFlags", _ref(self._exec), self._graph, 0)
        finally:
            if self._graph.value:
                self._call("GraphDestroy", self._graph)
                self._graph = _PTR()

    def __del__(self):
        if self._exec.value:
            with suppress(Exception):
                self._call("GraphExecDestroy", self._exec)

    def _call(self, function: str, *args):
        code = getattr(self._rt, "cuda" + function)(*args)
        if code:
            raise RuntimeError(f"cuda{function} failed with code {code}")

    @contextmanager
    def capture(self, body=None):
        # The private pool can grow during capture. Relaxed mode permits
        # the allocator to do so without invalidating the capture.
        target = self._graph if body is None else body
        last = _ref(self._last) if body is None and self._last.value else None
        stream = self._stream.ptr
        with self._stream, gpu._cp.cuda.using_allocator(self._pool.malloc):
            self._call("StreamBeginCaptureToGraph", stream, target, last, None,
                       int(last is not None), 2)
            try:
                yield
                if body is None:
                    # Snapshot the tail before end_capture releases the list.
                    status, nodes, count = ct.c_int(), ct.POINTER(_PTR)(), _SIZE()
                    self._call("StreamGetCaptureInfo_v2", stream, _ref(status), None,
                               None, _ref(nodes), _ref(count))
                    if count.value != 1 or not nodes or not nodes[0]:
                        raise RuntimeError("Expected one graph predecessor")
                    self._last = _PTR(nodes[0])
            finally:
                try:
                    self._call("StreamEndCapture", stream, _ref(_PTR()))
                except RuntimeError:
                    # CUDA invalidated the capture and its graph.
                    self._graph = _PTR()
                    raise

    def handle(self):
        handle = _HANDLE()
        self._call("GraphConditionalHandleCreate", _ref(handle), self._graph, 0, 1)
        return np.uint64(handle.value)

    def body(self, handle, *, repeat: bool):
        # The driver owns the child graph and its containing array.
        node = _Node(type=13, handle=int(handle), condition=int(repeat), size=1)
        parent, self._last = self._last, _PTR()
        self._call("GraphAddNode", _ref(self._last), self._graph, _ref(parent), 1, _ref(node))
        if not node.bodies or not node.bodies[0]:
            raise RuntimeError("Conditional graph unavailable")
        return node.bodies[0]

    @contextmanager
    def repeat(self, handle):
        """Record several conditional nodes inside one outer loop."""
        inner = self.body(handle, repeat=True)
        parent, last = self._graph, self._last
        self._graph, self._last = _PTR(inner), _PTR()
        try:
            yield
        finally:
            self._graph, self._last = parent, last

    def launch(self):
        self._call("GraphLaunch", self._exec, gpu._cp.cuda.get_current_stream().ptr)


# NVRTC has the intrinsic but does not predeclare it in device-only code.
# The result, step and half slots are those of State in gpu.py.
_INTRINSIC = r"""
extern "C" __device__ __attribute__((cudart_builtin))
void cudaGraphSetConditional(unsigned long long, unsigned int);
"""


_DECIDE = _INTRINSIC + r"""
extern "C" __global__ void decide(unsigned long long handle, const double* state, int limit) {
    bool proceed = state[0] < 0 && (limit ? state[2] < limit : !state[7]);
    cudaGraphSetConditional(handle, proceed);
}
"""


_AIR = _INTRINSIC + r"""
extern "C" __global__ void start(unsigned long long loop, double* history) {
    history[0] = 0.;
    cudaGraphSetConditional(loop, 1);
}
extern "C" __global__ void next_step(unsigned long long loop, const double* limits,
                                    const double* change, double* history) {
    int i = int(history[0]);
    history[0] = i + 1;
    for (int j=0; j<5; ++j) history[1 + 5*i + j] = change[j];
    // Match advance's divisions and strict comparisons, even at a threshold.
    double velocity = 0.;
    for (int j=0; j<3; ++j) velocity = fmax(velocity, change[j] / limits[3]);
    double mass = change[3] / limits[5], temp = change[4] / limits[4], tol = limits[2];
    bool done = i+1 + limits[1] > 5 && mass < tol && velocity < tol && temp < tol;
    bool again = i+1 < limits[0] && isfinite(velocity) && isfinite(temp) && !done;
    cudaGraphSetConditional(loop, again);
}
"""


class _Window:
    """Keep all five residuals for each step, even on early convergence."""

    size = 25

    def __init__(self):
        cp = gpu._cp
        self._start = cp.RawKernel(_AIR, "start")
        self._next = cp.RawKernel(_AIR, "next_step")
        self._start.compile()
        self._next.compile()
        self._limits = cp.empty(6, np.float64)
        self._records = cp.empty(1 + 5 * self.size, np.float64)
        # A pooled allocation may be larger than the live records.
        self._send = np.frombuffer(cp.cuda.alloc_pinned_memory(self._limits.nbytes),
                                   np.float64, count=self._limits.size)
        self._receive = np.frombuffer(cp.cuda.alloc_pinned_memory(self._records.nbytes),
                                      np.float64, count=self._records.size)

    @contextmanager
    def capture(self, plan, changes):
        cuda = gpu._cp.cuda
        rt = cuda.runtime
        loop = plan.handle()
        with plan.capture():
            rt.memcpyAsync(self._limits.data.ptr, self._send.ctypes.data, self._limits.nbytes,
                           rt.memcpyHostToDevice, cuda.get_current_stream().ptr)
            self._start((1,), (1,), (loop, self._records))
        with plan.repeat(loop):
            yield
            with plan.capture():
                self._next((1,), (1,), (loop, self._limits, changes, self._records))
        with plan.capture():
            rt.memcpyAsync(self._receive.ctypes.data, self._records.data.ptr, self._records.nbytes,
                           rt.memcpyDeviceToHost, cuda.get_current_stream().ptr)

    def run(self, plan, count, start, tol, u_ref, dt_ref, m_ref):
        self._send[:] = count, start, tol, u_ref, dt_ref, m_ref
        plan.launch()
        gpu._cp.cuda.get_current_stream().synchronize()
        steps = int(self._receive[0])
        if not 1 <= steps <= count:
            raise RuntimeError("Invalid CUDA iteration count")
        return self._receive[1:1 + 5 * steps].reshape(steps, 5)


def can_overlap(nbytes: int) -> bool:
    """Budget two private momentum workspaces only on small or medium grids."""
    try:
        _runtime()
        free, _ = gpu._cp.cuda.runtime.memGetInfo()
    except Exception:
        return False
    # Leave room for graph scratch, the board solver and other applications.
    # Large grids already occupy the card with one component at a time.
    return nbytes <= min(free // 4, 96 * 1024**2)


class DeviceLoop(ConditionalGraph):
    """Record the five equations, optionally with their outer iteration."""

    def __init__(self, equations, finish, *, changes=None, momentum=None):
        super().__init__()
        self._extra_pools = []
        self._decide = gpu._cp.RawKernel(_DECIDE, "decide")
        self._decide.compile()
        self.window = _Window() if changes is not None else None
        with self:
            if self.window is None:
                self._step(equations, finish, momentum)
            else:
                with self.window.capture(self, changes):
                    self._step(equations, finish, momentum)

    def _velocities(self, equations, prepare):
        # All three equations read the same old fields and face viscosities.
        # Each branch has its own matrix, vectors and convergence state.
        with self.capture():
            prepare()
        parent, main = self._last, self._pool
        tails = []
        for i, (equation, assemble) in enumerate(equations):
            self._last = parent
            if i:
                # CuPy reductions can borrow temporary memory. Capturing
                # sequentially in one pool would alias it during replay.
                self._pool, owners = gpu._graph_pool(self)
                self._extra_pools.append(self._pool)
            self._record(equation, assemble)
            tails.append(self._last.value)
            if i:
                self._backing.extend(owners)
        self._pool = main
        # Join before any correction overwrites the shared face fields.
        dependencies = (_PTR * len(tails))(*tails)
        self._last = _PTR()
        self._call("GraphAddEmptyNode", _ref(self._last), self._graph,
                   dependencies, len(tails))

    def _step(self, equations, finish, momentum):
        if momentum is not None:
            self._velocities(equations[:3], momentum)
            equations = equations[3:]
        for equation, assemble in equations:
            self._record(equation, assemble)
        with self.capture():
            finish()

    def _record(self, eq, assemble):
        loop = self.handle()
        repeat = (loop, eq._state, np.int32(eq.maxiter))
        if eq.symmetric:
            # Check the initial pressure residual before the first V-cycle.
            # Each loop entry already guarantees an active CG solve, so
            # the preconditioner need not read that status at every row.
            with self.capture():
                assemble()
                eq._initial()
                self._decide((1,), (1,), repeat)
            with self.capture(self.body(loop, repeat=True)):
                eq._cg()
                self._decide((1,), (1,), repeat)
            return
        if eq.mg is not None:
            # The energy equation often finishes at the first half step.
            # Skip a whole V-cycle then. Branching costs as much as the
            # lighter Jacobi preconditioner used for velocity.
            tail = self.handle()
            with self.capture():
                assemble()
                eq._step(True, pause=True)
                self._decide((1,), (1,), (tail, eq._state, np.int32(0)))
            with self.capture(self.body(tail, repeat=False)):
                eq._omega()
            with self.capture():
                eq._finish_bi()
                self._decide((1,), (1,), repeat)
        else:
            with self.capture():
                assemble()
                eq._step(True)
                self._decide((1,), (1,), repeat)
        with self.capture(self.body(loop, repeat=True)):
            eq._step(False)
            self._decide((1,), (1,), repeat)


def prepare(equations, finish, *, changes=None, momentum=None):
    """Capture changes no solution field, so a rejected plan is safe to discard."""
    if momentum is not None:
        try:
            return DeviceLoop(equations, finish, changes=changes, momentum=momentum)
        except Exception:
            # The caller can now release the extra workspaces and retry.
            logging.getLogger(__name__).debug("Using serial momentum equations", exc_info=True)
            return None
    if changes is not None:
        try:
            return DeviceLoop(equations, finish, changes=changes)
        except Exception:
            logging.getLogger(__name__).debug("Using one CUDA air step at a time", exc_info=True)
    try:
        return DeviceLoop(equations, finish)
    except Exception:
        logging.getLogger(__name__).debug("Using per-equation CUDA graphs", exc_info=True)
        return None


# The status and step slots match the double array in gpu_board._System.
_BOARD = _INTRINSIC + r"""
extern "C" __global__ void again(unsigned long long handle, const double* state, int limit) {
    cudaGraphSetConditional(handle, state[4] == 0.0 && state[5] < limit);
}
"""


class _BoardLoop(ConditionalGraph):
    """Run the same board iteration until the residual passes or CG fails."""

    def __init__(self, iteration, state, limit):
        super().__init__()
        self._again = gpu._cp.RawKernel(_BOARD, "again")
        self._again.compile()
        with self:
            handle = self.handle()
            args = (handle, state, np.int32(limit))
            with self.capture():
                self._again((1,), (1,), args)
            with self.capture(self.body(handle, repeat=True)):
                iteration()
                self._again((1,), (1,), args)


def board_loop(iteration, state, limit):
    """A GPU without conditional nodes can still run fixed groups of steps."""
    try:
        return _BoardLoop(iteration, state, limit)
    except Exception:
        logging.getLogger(__name__).debug("Using fixed board iteration groups", exc_info=True)
        return None
