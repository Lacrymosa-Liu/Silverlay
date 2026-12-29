"""Optional OpenCL passes for dense interior hair tiles.

Keep the CPU reference in hair_colour. Inputs are short-lived float32 planes.
A failed hair build must leave the existing grade/detail program usable.
"""
from __future__ import annotations

import time

import numpy as np

from . import gpu

_program = None
_context = None
_MIN_PIXELS = 65_536


def directions():
    """Ordered 5-tap half lines in the same row order as filter2D."""
    for angle in np.linspace(0., np.pi, 8, endpoint=False):
        dx, dy = float(np.cos(angle)), float(np.sin(angle))
        distance = np.arange(-4, 1) / max(abs(dx), abs(dy))
        row = np.rint(4 + dy * distance).astype(int)
        col = np.rint(4 + dx * distance).astype(int)
        order = np.argsort(row * 9 + col)
        yield dx, dy, row[order], col[order]


_KERNELS = r"""
#pragma OPENCL FP_CONTRACT OFF

float ramp(float a) {
    float t = clamp(a, 0.f, 1.f);
    return t*t*(3.f - 2.f*t);
}

// Distance at most four. The dispatcher requires both dimensions >= 9.
int mirror(int x, int n) { return min((int)abs(x), 2*n - x - 2); }

__kernel void hair_lines(int w, int h, __global float *out,
                         __global const float *image,
                         __global const float *tx, __global const float *ty,
                         __global const float2 *axes, __global const int2 *offset) {
    int i = get_global_id(0), x = i%w, y = i/w;
    float best = 0.f;
    for (int j = 0; j < 8; ++j) {
        float crossing = fabs(tx[i]*axes[j].y - ty[i]*axes[j].x);
        if (crossing <= .20f) continue;
        float a = 0.f, b = 0.f;
        for (int k = 0; k < 5; ++k) {
            int2 l = offset[5*j+k], r = offset[5*j+4-k];
            a = fma(image[mirror(y+l.y,h)*w + mirror(x+l.x,w)], .2f, a);
            b = fma(image[mirror(y-r.y,h)*w + mirror(x-r.x,w)], .2f, b);
        }
        float along = .5f*(a+b);
        float score = along*ramp((crossing-.20f)/.40f);
        score *= ramp((fabs(along) - .33f*fabs(a-b))/.40f);
        if (fabs(score) > fabs(best)) best = score;
    }
    out[i] = best;
}

// OpenCV INTER_LINEAR + WARP_RELATIVE_MAP rounds each relative offset to
// 1/32 px before adding the tile origin. Replicate the outermost sample.
float4 interpolate(__global const float4 *data, int w, int h, int x, int y, float2 d) {
    int2 q = convert_int2_rte(d*32.f);
    float2 f = convert_float2(q & 31)*(1.f/32.f);
    int u = x + (q.x >> 5), v = y + (q.y >> 5);
    int x0 = clamp(u,0,w-1), x1 = clamp(u+1,0,w-1);
    int y0 = clamp(v,0,h-1)*w, y1 = clamp(v+1,0,h-1)*w;
    return data[y0+x0]*((1.f-f.x)*(1.f-f.y)) + data[y0+x1]*(f.x*(1.f-f.y))
         + data[y1+x0]*((1.f-f.x)*f.y) + data[y1+x1]*(f.x*f.y);
}

// Project the local tangent onto both sides of a lock, then measure only
// departures from its neighbouring illumination. Donors are packed as
// (lightness, support, coherence, coverage).
__kernel void hair_relief(int w, int h, __global float *out,
                          __global const float *tx, __global const float *ty,
                          __global const float4 *axes, __global const float4 *donors,
                          __global const float *y, __global const float *disorder,
                          __global const float *stride) {
    int i = get_global_id(0), col = i%w, row = i/w;
    float4 src = donors[i];
    if (src.w <= .65f || src.y <= .66f) { out[i] = 0.f; return; }
    float2 t = (float2)(tx[i], ty[i]);
    float2 sides, weights;
    for (int j = 0; j < 2; ++j) {
        float step = j ? stride[0] : -stride[0];
        float4 f = interpolate(axes, w, h, col, row, step*t);
        float2 d = (float2)(f.x*t.x + f.y*t.y, f.y*t.x + (1.f-f.x)*t.y);
        float bend = sqrt(d.x*d.x + d.y*d.y);
        float4 v = interpolate(donors,w,h,col,row,(2.f*step/fmax(.45f,bend))*d);
        sides[j] = v.x;
        weights[j] = ramp((bend-.58f)/.34f)*ramp((f.z-.02f)/.35f)*ramp((v.y-.56f)/.37f);
    }
    float steady = ramp((src.z-.05f)/.36f)*sqrt(weights.x*weights.y);
    float middle = .5f*(sides.x + sides.y), side = fabs(sides.x - sides.y);
    float delta = middle - src.x, ratio = side/(2.4f+.65f*fabs(middle));
    float valid = ramp((src.y-.66f)/.30f)*ramp((src.w-.65f)/.32f);
    float stable = steady*valid*(1.f/(1.f+ratio*ratio))*ramp((fabs(middle)-.15f)/.85f);
    float intent = ramp((fabs(delta)-.24f*side-.11f)/(.39f*fabs(middle)+.7f));
    float gap = clamp(delta*stable*intent, -.32f*y[i], .35f*y[i]+.4f);
    out[i] = gap*(.14f+.78f*disorder[i]);
}

__kernel void hair_profiles(int w, int h, __global float *out,
                            __global const float *tx, __global const float *ty,
                            __global const float4 *axes, __global const float4 *bands,
                            __global const float *room, __global const float4 *steps) {
    int i = get_global_id(0), x = i%w, y = i/w, n = w*h;
    float2 axis = (float2)(tx[i], ty[i]);
    float2 sum = .56f*bands[i].xy, total = (float2)(.56f);
    for (int j = 0; j < 4; ++j) {
        float span = steps[j].x;
        float inside = ramp((room[i] - span - .5f)/2.f);
        if (j && inside == 0.f) break;
        for (int dir = -1; dir <= 1; dir += 2) {
            float step = span*dir;
            float4 f = interpolate(axes,w,h,x,y,.5f*step*axis);
            float2 drift = (float2)(f.x*axis.x + f.y*axis.y, f.y*axis.x + (1.f-f.x)*axis.y);
            float norm = sqrt(drift.x*drift.x + drift.y*drift.y);
            float4 p = interpolate(bands,w,h,x,y,(step/fmax(.46f,norm))*drift);
            if (!j) {
                int k = dir < 0 ? 4 : 6;
                out[k*n+i] = p.x;
                out[(k+1)*n+i] = p.y;
            }
            float valid = inside*ramp((norm-.69f)/.28f);
            valid *= ramp((fmin(f.w,p.z)-.62f)/.33f);
            valid *= .20f+.80f*ramp((fmin(f.z,p.w)-.07f)/.29f);
            float2 weight = valid*steps[j].yz;
            sum += weight*p.xy;
            total += weight;
        }
    }
    out[i] = sum.x;
    out[n+i] = sum.y;
    out[2*n+i] = total.x;
    out[3*n+i] = total.y;
}

// Five radii, with separate support for narrow and broad fibres. A line
// hidden by another person, scalp or background must not supply a donor.
__kernel void hair_trace(int w, int h, __global float *out,
                         __global const float *tx, __global const float *ty,
                         __global const float4 *data, __global const float *reach,
                         __global const float *steps) {
    int i = get_global_id(0), n = w*h, x = i%w, y = i/w;
    float2 axis = (float2)(tx[i], ty[i]);
    float4 acc = (float4)(0.f);
    float crossing = 0.f, repair = 0.f;
    for (int j = 0; j < 5; ++j) {
        float span = steps[j];
        if (reach[i] <= span) continue;
        float4 a = interpolate(data,w,h,x,y,-span*axis);
        float4 b = interpolate(data,w,h,x,y, span*axis);
        float valid = ramp((reach[i]-span)/2.f);
        valid *= ramp((fmin(a.z,b.z)-.52f)/.40f);
        valid *= ramp((fmin(a.w,b.w)-.055f)/.27f);
        float u = (a.x-b.x)/6.f, v = (a.y-b.y)/7.f;
        valid /= 1.f+u*u;
        float trust = j < 3 ? valid/(1.f+v*v) : 0.f;
        acc += (float4)(.5f*(a.x+b.x)*valid, valid, .5f*(a.y+b.y)*trust, trust);
        if (j == 1) {
            float p = a.x+a.y, q = b.x+b.y;
            float diff = .5f*(p+q) - (data[i].x+data[i].y);
            float contrast = fabs(diff)-.55f*fabs(p-q);
            crossing = valid*ramp((contrast-.76f)/3.8f);
            repair = crossing*clamp(diff,-20.f,20.f);
        }
    }
    out[i] = acc.x;
    out[n+i] = acc.y;
    out[2*n+i] = acc.z;
    out[3*n+i] = acc.w;
    out[4*n+i] = crossing;
    out[5*n+i] = repair;
}
"""


def _run(name, shape, planes, arrays):
    global _program, _context
    h, w = shape
    with gpu._LOCK:
        gpu._init()
        import pyopencl as cl
        start = time.perf_counter()
        nbytes = planes * h * w * 4
        total = nbytes + sum(a.nbytes for a in arrays)
        if nbytes > gpu.STATUS["max_allocation_bytes"] or total*4 > gpu.STATUS["memory_bytes"]:
            return
        if _context is not gpu._CTX:
            _context, _program = gpu._CTX, None
            _program = cl.Program(_context, _KERNELS).build(options=[])
        if _program is None:
            return
        flags = cl.mem_flags
        inputs = [cl.Buffer(gpu._CTX, flags.READ_ONLY | flags.COPY_HOST_PTR,
                            hostbuf=np.ascontiguousarray(a)) for a in arrays]
        result = np.empty((planes, h, w), np.float32)
        dest = cl.Buffer(gpu._CTX, flags.WRITE_ONLY, result.nbytes)
        event = cl.Kernel(_program, name)(gpu._QUEUE, (w*h,), None, np.int32(w), np.int32(h),
                                         dest, *inputs)
        cl.enqueue_copy(gpu._QUEUE, result, dest).wait()
        gpu.STATUS.update(calls=gpu.STATUS["calls"] + 1, last_operation=name,
                          last_kernel_ms=(event.profile.end-event.profile.start)/1.e6,
                          last_total_ms=(time.perf_counter()-start)*1000)
        return result


def _eligible(image):
    return (gpu.enabled() and image.ndim == 2 and image.dtype == np.float32 and image.size >= _MIN_PIXELS
            and min(image.shape) >= 9 and image.size <= 1_382_400)


def line_support(residual, tx, ty):
    if (not _eligible(residual) or not (tx.dtype == ty.dtype == np.float32)
            or not (residual.shape == tx.shape == ty.shape)):
        return
    try:
        dirs = list(directions())
        axes = np.float32([(x, y) for x, y, _, _ in dirs])
        offsets = np.int32([(c-4, r-4) for _, _, row, col in dirs for r, c in zip(row, col)])
        data = _run("hair_lines", residual.shape, 1, (residual, tx, ty, axes, offsets))
        if data is not None:
            return data[0]
    except Exception as error:
        gpu.failed(error)


def profiles(tx, ty, axes, sample, room, unit, distances):
    inputs = (tx, ty, axes, sample, room)
    if (not _eligible(tx) or any(a.dtype != np.float32 for a in inputs)
            or not (tx.shape == ty.shape == room.shape)
            or not (axes.shape == sample.shape == (*tx.shape, 4)) or len(distances) != 4):
        return
    try:
        steps = np.float32([(d*unit, 1.-d/17. if d <= 11. else 0., 1.-d/31., 0.) for d in distances])
        data = _run("hair_profiles", tx.shape, 8, (*inputs, steps))
        if data is not None:
            return data[:2], data[2:4], (data[4:6], data[6:])
    except Exception as error:
        gpu.failed(error)


def relief(field, centre, mass, mask, y, disorder, scale):
    tx, ty, coherence = field
    if not _eligible(y) or not isinstance(disorder, np.ndarray):
        return
    planes = (*field, centre, mass, mask, disorder)
    if any(a.shape != y.shape or a.dtype != np.float32 for a in planes):
        return
    try:
        axes = np.dstack((tx*tx, tx*ty, coherence, mask))
        donors = np.dstack((centre, mass, coherence, mask))
        inputs = tx, ty, axes, donors, y, disorder, np.float32([3.8*scale])
        data = _run("hair_relief", y.shape, 1, inputs)
        if data is not None:
            return data[0]
    except Exception as error:
        gpu.failed(error)


def trace(tx, ty, data, reach, steps):
    inputs = tx, ty, data, reach, steps
    if (not _eligible(tx) or any(a.dtype != np.float32 for a in inputs)
            or not (tx.shape == ty.shape == reach.shape)
            or data.shape != (*tx.shape, 4) or steps.shape != (5,)):
        return
    try:
        return _run("hair_trace", tx.shape, 6, inputs)
    except Exception as error:
        gpu.failed(error)
