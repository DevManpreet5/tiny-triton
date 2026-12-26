"""The NVIDIA driver through ctypes. The driver itself compiles the PTX, so no CUDA toolkit is needed.

Names and signatures are from the CUDA driver API docs. Some symbols end in _v2: that is what cuda.h maps the
plain name to.
"""

import ctypes
import functools
from ctypes import POINTER, c_char_p, c_int, c_size_t, c_uint, c_uint64, c_void_p

from .ir import CompileError
from .ptx import Ptx

LOG_BUFFER, LOG_SIZE = 5, 6  # CU_JIT_ERROR_LOG_BUFFER and CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
SIGNATURES = {
    "cuInit": [c_uint], "cuDeviceGet": [POINTER(c_int), c_int], "cuDevicePrimaryCtxRetain": [POINTER(c_void_p), c_int],
    "cuCtxGetCurrent": [POINTER(c_void_p)], "cuCtxSetCurrent": [c_void_p], "cuStreamSynchronize": [c_void_p],
    "cuMemAlloc_v2": [POINTER(c_uint64), c_size_t], "cuMemFree_v2": [c_uint64],
    "cuMemcpyHtoD_v2": [c_uint64, c_void_p, c_size_t], "cuMemcpyDtoH_v2": [c_void_p, c_uint64, c_size_t],
    "cuModuleLoadDataEx": [POINTER(c_void_p), c_void_p, c_uint, POINTER(c_int), POINTER(c_void_p)],
    "cuModuleGetFunction": [POINTER(c_void_p), c_void_p, c_char_p],
    "cuLaunchKernel": [c_void_p, *[c_uint] * 7, c_void_p, POINTER(c_void_p), POINTER(c_void_p)],
}  # fmt: skip


class Driver:
    def __init__(self):
        try:
            self.lib = ctypes.CDLL("libcuda.so.1")
        except OSError:
            raise RuntimeError(
                "No NVIDIA driver found, so this kernel can't run here. tiny_triton.check() works without a GPU."
            ) from None
        for name, arguments in SIGNATURES.items():
            getattr(self.lib, name).argtypes = arguments
        self.lib.cuGetErrorName.argtypes = [c_int, POINTER(c_char_p)]
        self.call("cuInit", 0)

    def error(self, code):
        name = c_char_p()
        self.lib.cuGetErrorName(code, ctypes.byref(name))
        return (name.value or b"unknown error").decode()

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code:
            raise RuntimeError(f"{name} failed: {self.error(code)}")

    def context(self):
        """Torch's context if there is one, otherwise the primary context of the first GPU."""
        current = c_void_p()
        self.call("cuCtxGetCurrent", ctypes.byref(current))
        if not current.value:
            device = c_int()
            self.call("cuDeviceGet", ctypes.byref(device), 0)
            self.call("cuDevicePrimaryCtxRetain", ctypes.byref(current), device)
            self.call("cuCtxSetCurrent", current)
        return current.value

    def load(self, ptx, name):
        """Let the driver compile PTX. If it refuses, show its log and the PTX line it means."""
        module, function, log = c_void_p(), c_void_p(), ctypes.create_string_buffer(8192)
        options = (c_int * 2)(LOG_BUFFER, LOG_SIZE)
        values = (c_void_p * 2)(ctypes.cast(log, c_void_p), c_void_p(len(log)))
        text = ptx.text()
        code = self.lib.cuModuleLoadDataEx(ctypes.byref(module), text.encode() + b"\0", 2, options, values)
        if code:
            message, lines = log.value.decode(errors="replace"), text.split("\n")
            numbers = [int(part.split(";")[0]) for part in message.split("line ")[1:] if part.split(";")[0].isdigit()]
            shown = "".join(f"\n  PTX line {n}: {lines[n - 1].strip()}" for n in numbers if n <= len(lines))
            raise CompileError(f"The driver did not accept the PTX: {self.error(code)}\n{message}{shown}")
        self.call("cuModuleGetFunction", ctypes.byref(function), module, name.encode())
        return function

    def launch(self, function, grid, threads, params, stream=None):
        pointers = (c_void_p * len(params))(*[ctypes.addressof(p) for p in params])
        # The 0 is for dynamic shared memory. Ours is declared in the PTX.
        self.call("cuLaunchKernel", function, *grid, threads, 1, 1, 0, stream, pointers, None)


@functools.cache
def driver():
    return Driver()


def start(compiled, grid, addresses, scalars, stream=None):
    """Launch a kernel. addresses: array name -> address on the GPU. Compiles it the first time."""
    cuda, thread = driver(), compiled.thread
    context = cuda.context()
    if context not in compiled.loaded:
        compiled.loaded[context] = cuda.load(Ptx(thread), thread.name)
    params = []
    for p in thread.params:
        if p.name in addresses:
            params.append(c_uint64(addresses[p.name]))
        else:
            params.append(ctypes.c_float(scalars[p.name]) if p.dtype == "f32" else c_int(scalars[p.name]))
    cuda.launch(compiled.loaded[context], grid, thread.attrs["threads"], params, stream)


def run_gpu(compiled, memory, scalars, grid):
    """Copy a Memory to the GPU with all its guard areas, run the kernel on it and copy it back."""
    cuda, base = driver(), c_uint64()
    cuda.context()
    size, host = memory.cells.nbytes, memory.cells.ctypes.data
    cuda.call("cuMemAlloc_v2", ctypes.byref(base), size)
    try:
        cuda.call("cuMemcpyHtoD_v2", base, host, size)
        start(compiled, grid, {n: base.value + a for n, a in memory.addresses().items()}, scalars)
        cuda.call("cuStreamSynchronize", None)
        cuda.call("cuMemcpyDtoH_v2", host, base, size)
    finally:
        cuda.call("cuMemFree_v2", base)
