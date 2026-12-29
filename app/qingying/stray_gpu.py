"""Compare isolated hair ridges on the existing local OpenCL queue.

The CPU still filters each orientation and computes the final subpixel fit.
An in-order queue preserves the serial tie-breaking rule across orientations.
Only admitted peaks return to the host, in their original site order.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import gpu

_CONTEXT = _PROGRAM = None
_MIN_SITES = 131_072
_SOURCE = r"""
#pragma OPENCL FP_CONTRACT OFF
__kernel void ridge(__global const float *plane, __global const int *sites,
                    __global float *best, __global float4 *votes,
                    int bank, int step, int axis, int fine) {
    int i = get_global_id(0);
    if (abs(axis) == 1) votes[i] = (float4)(0.f);
    int p = sites[i];
    float l = plane[p-bank], r = plane[p+bank], center = plane[p];
    float contrast = .5f*(l+r) - center;
    float score = (fine ? fine*contrast : fabs(contrast)) - .25f*fabs(l-r);
    if (!(score > best[i])) return;
    if (!fine) best[i] = score;
    float polarity = copysign(1.f, contrast);
    float lo = (plane[p-step] - center)*polarity;
    float hi = (plane[p+step] - center)*polarity;
    if (lo >= 0.f && hi > 0.f) {
        if (fine) best[i] = score;
        votes[i] = (float4)(score*polarity, lo, hi, (float)axis);
    }
}
__kernel void scatter(__global const int *sites, __global const float4 *votes,
                      __global float *image) {
    int i = get_global_id(0);
    image[sites[i]] = votes[i].x;
}
__kernel void suppress(__global const int *sites, __global const float4 *votes,
                       __global const float *image, __global const float *best,
                       __global float4 *out, volatile __global unsigned int *counter,
                       int width, unsigned int capacity) {
    int i = get_global_id(0);
    float4 vote = votes[i];
    float value = fabs(vote.x);
    if (!(value > .77f*best[i])) return;
    int p = sites[i], step = vote.w > 0.f ? 1 : width;
    float pol = copysign(1.f, vote.x);
    if (!(image[p-step]*pol < value && image[p+step]*pol <= value)) return;
    uint ix = atomic_inc(counter);
    if (ix < capacity)
        out[ix] = (float4)((float)i, vote.y, vote.z, copysign(fabs(vote.w), pol));
}
"""


def select(base, sites, best, directions, bank, fine_sign, limit):
    """None delegates to CPU; an empty tuple is a completed empty search."""
    if (not gpu.enabled() or len(sites) < _MIN_SITES or len(sites)*8 < base.size
            or base.dtype != np.float32 or sites.dtype != np.int32 or best.dtype != np.float32):
        return
    try:
        with gpu._LOCK:
            return _select(base, sites, best, directions, bank, fine_sign, limit)
    except Exception as error:
        # Inputs remain unmodified even if the queue fails halfway through.
        gpu.failed(error)
        return


def _program(cl, ctx):
    """Called under the GPU lock. A rejected build disables only this program."""
    global _CONTEXT, _PROGRAM
    if _CONTEXT is not ctx:
        _CONTEXT, _PROGRAM = ctx, None
        _PROGRAM = cl.Program(ctx, _SOURCE).build()
    return _PROGRAM


def _select(base, sites, best, directions, bank, fine_sign, limit):
    gpu._init()
    import pyopencl as cl
    ctx, queue = gpu._CTX, gpu._QUEUE
    n = len(sites)
    capacity = min(limit, n)
    # One full plane, site coordinates, best score, four floats per vote
    # and a bounded list of survivors. The budget also keeps site indices
    # below 2**24, so the compact float4 records preserve integer IDs.
    needed = base.nbytes + 24*n + capacity*16 + 4
    if needed > min(128 << 20, gpu.STATUS['memory_bytes']//8):
        return
    if max(base.nbytes, 16*n) > gpu.STATUS['max_allocation_bytes']:
        return
    if not queue.device.single_fp_config & cl.device_fp_config.ROUND_TO_NEAREST:
        return
    program = _program(cl, ctx)
    if program is None:
        return
    operation = cl.Kernel(program, 'ridge')
    flags = cl.mem_flags
    pixels = cl.Buffer(ctx, flags.READ_WRITE, base.nbytes)
    ids = cl.Buffer(ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=sites)
    high = cl.Buffer(ctx, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=best)
    votes = cl.Buffer(ctx, flags.READ_WRITE, n*16)
    # Keep the exact CPU filter arithmetic and border handling for every
    # orientation. Reuse the device plane with an in-order queue.
    filtered = [np.empty_like(base, order='C') for _ in range(2)]
    copies = [None, None]
    width = base.shape[1]
    for i, (kernel, u, v) in enumerate(directions):
        slot = i % 2
        if copies[slot] is not None:
            copies[slot].wait()
        frame = cv2.filter2D(base, -1, kernel, dst=filtered[slot])
        copies[slot] = cl.enqueue_copy(queue, pixels, frame, is_blocking=False)
        d = round(bank*u) + width*round(bank*v)
        step = round(u) + width*round(v)
        # One-based orientation; sign chooses the duplicate-check axis.
        axis = i+1 if abs(np.float32(u)) >= abs(np.float32(v)) else -(i+1)
        operation(queue, (n,), None, pixels, ids, high, votes,
                  np.int32(d), np.int32(step), np.int32(axis), np.int32(fine_sign or 0))
    count = np.zeros(1, np.uint32)
    counter = cl.Buffer(ctx, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=count)
    out = cl.Buffer(ctx, flags.WRITE_ONLY, capacity*16)
    cl.enqueue_fill_buffer(queue, pixels, np.float32(0), 0, base.nbytes)
    cl.Kernel(program, 'scatter')(queue, (n,), None, ids, votes, pixels)
    cl.Kernel(program, 'suppress')(queue, (n,), None, ids, votes, pixels, high,
                                   out, counter, np.int32(width), np.uint32(capacity))
    cl.enqueue_copy(queue, count, counter)
    table = None
    if 1 < count[0] <= capacity:
        table = np.empty((int(count[0]), 4), np.float32)
        cl.enqueue_copy(queue, table, out)
    gpu.STATUS.update(calls=gpu.STATUS['calls']+1, last_operation='hair_ridges')
    if table is None:
        return ()
    # Atomic append order is unspecified. Sort unique input indices before
    # linking, then apply the CPU parabolic fit in exactly the same order.
    position, lo, hi, signed = table[np.argsort(table[:, 0])].T
    coords = np.float32([(u, v, round(u)*u + round(v)*v) for _, u, v in directions])
    nx, ny, step = coords[abs(signed).astype(np.intp)-1].T
    offset = .5*(lo-hi)/(lo+hi)*step
    return position.astype(np.intp), nx.copy(), ny.copy(), offset, np.sign(signed)
