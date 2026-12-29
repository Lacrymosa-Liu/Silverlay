"""Optional OpenCL evaluation of small batches of face-relative light fields."""
from __future__ import annotations

import numpy as np

from . import gpu

_KERNEL = r"""
#pragma OPENCL FP_CONTRACT OFF
float lobe(float x, float y, float4 p) {
    float u = (x - p.x) / p.z, v = (y - p.y) / p.w;
    return exp(-.5f * (u*u + v*v));
}
__kernel void fields(__global const float* xs, __global const float* ys,
                     __global const float4* params, __global float* out) {
    int i = get_global_id(0), j = get_global_id(1);
    float x = xs[i], y = ys[i];
    float a = lobe(x, y, params[2*j]);
    float4 second = params[2*j+1];
    if (second.z > 0.f) a = fmax(a, lobe(x, y, second));
    out[j*get_global_size(0) + i] = a < .001f ? 0.f : a;
}
"""

_context = None
_kernel = None
_BUDGET = 64 * 1024 * 1024


def _compile(ctx):
    import pyopencl as cl
    return cl.Kernel(cl.Program(ctx, _KERNEL).build(), "fields")


def fields(layout, specs):
    """Return None to keep the original CPU calculation for the entire batch."""
    global _context, _kernel
    x, y = layout.x, layout.y
    count = len(specs)
    total = (2 + count) * x.nbytes
    if (not gpu.enabled() or x.dtype != np.float32 or x.size < 65536
            or count < 2 or total > _BUDGET):
        return None
    with gpu._LOCK:
        try:
            gpu._init()
            if (count * x.nbytes > gpu.STATUS["max_allocation_bytes"]
                    or total * 4 > gpu.STATUS["memory_bytes"]):
                return None
            if _context is not gpu._CTX:
                # Remember a failed build for this context. Other kernels
                # still run, even if a driver rejects this program.
                _context, _kernel = gpu._CTX, None
                _kernel = _compile(_context)
            if _kernel is None:
                return None
            import pyopencl as cl
            params = np.zeros((count, 2, 4), np.float32)
            for j, (centres, sx, sy) in enumerate(specs):
                for i, centre in enumerate(np.atleast_2d(centres)):
                    delta = (centre - layout.centre) / layout.scale
                    params[j, i] = delta @ layout.across, delta @ layout.down, sx, sy
            output = np.empty((count, *x.shape), np.float32)
            dest = cl.Buffer(_context, cl.mem_flags.WRITE_ONLY, output.nbytes)
            _kernel(gpu._QUEUE, (x.size, count), None, gpu._input(x), gpu._input(y),
                    gpu._input(params), dest)
            cl.enqueue_copy(gpu._QUEUE, output, dest).wait()
            gpu.STATUS.update(calls=gpu.STATUS["calls"] + 1, last_operation="face_fields")
            return output
        except Exception as error:
            gpu.failed(error)
            return None
