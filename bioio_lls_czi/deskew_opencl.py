#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
OpenCL port of ``deskew.deskew``: the same transform, conventions and arithmetic.

``deskew.deskew(..., backend="opencl")`` calls this; it is not meant to be used
directly. One work item per output voxel does what the NumPy version does per plane:
blend the listed raw rows, interpolate linearly along the scan, treat 0 as no-data,
round. The scan positions are computed in double precision as NumPy does, floating
point contraction is off, and the no-data mask is used exactly when NumPy would use
it (a raw row with a zero in it), so results agree with the NumPy backend to the
last count except for a handful of exact .5 ties.

Output planes are processed in chunks that only upload the raw rows they read.
Requires pyopencl (``pip install bioio-lls-czi[gpu]``) and a device with fp64.
"""

from typing import Any, Dict, Tuple

import numpy as np

###############################################################################

KERNEL = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

__kernel void deskew(__global const ushort* raw,   // (nz, nyb, nx): rows y_lo..
                     __global ushort* out,         // (nzo, nx, onx): planes z_lo..
                     __global const uchar* rowzero,// per raw row (full stack): has a 0
                     const int nz, const int ny, const int nx, const int onx,
                     const int y_lo, const int nyb, const int z_lo, const int x_lo,
                     const double W, const double a, const double b, const double s,
                     const double yoff, const double xoff,
                     const int nrows, __constant double* dys, __constant float* wts)
{
    const int xr = get_global_id(0);               // raw x = output y
    const int X = x_lo + (int)get_global_id(1);
    const int Zd = z_lo + (int)get_global_id(2);
    const size_t o = ((size_t)get_global_id(2) * nx + xr) * onx + get_global_id(1);
    const double yc = (double)(ny - 1) - (double)Zd / s + yoff;
    if (yc < 0.0 || yc > (double)(ny - 1)) { out[o] = 0; return; }
    const double xs = (double)X + xoff;
    float res = 0.0f, wsum = 0.0f, wtot = 0.0f;
    for (int r = 0; r < nrows; r++) {
        const double yr = yc + dys[r];
        if (yr < 0.0 || yr > (double)(ny - 1)) continue;
        const int y0 = (int)floor(yr);
        double wyd = yr - (double)y0;
        if (y0 == ny - 1) wyd = 0.0;
        const float wy = (float)wyd, wy1 = (float)(1.0 - wyd);
        const int masked = rowzero[y0] || (wyd != 0.0 && rowzero[y0 + 1]);
        double zr = (W - xs - b * yr) / a;
        if (!(zr >= -0.5 && zr <= (double)nz - 0.5)) continue;
        zr = fmin(fmax(zr, 0.0), (double)(nz - 1));
        const int i0 = min((int)floor(zr), nz - 2);
        const float w = (float)(zr - (double)i0), w1 = 1.0f - w;
        float v[2], m[2];
        for (int k = 0; k < 2; k++) {
            const size_t p = ((size_t)(i0 + k) * nyb + (y0 - y_lo)) * nx + xr;
            const float s0 = (float)raw[p];
            v[k] = s0; m[k] = s0 > 0.0f ? 1.0f : 0.0f;
            if (wyd != 0.0) {
                const float s1 = (float)raw[p + nx];
                v[k] = s0 * wy1 + s1 * wy;
                m[k] = m[k] * wy1 + (s1 > 0.0f ? 1.0f : 0.0f) * wy;
            }
        }
        const float wt = wts[r];
        res += wt * (v[0] * w1 + v[1] * w);
        wsum += masked ? wt * (m[0] * w1 + m[1] * w) : wt;
        wtot += wt;
    }
    float val = 0.0f;
    if (wsum > 0.5f * fmax(wtot, 1e-6f)) val = rint(res / wsum);
    out[o] = (ushort)fmin(fmax(val, 0.0f), 65535.0f);
}
"""

_state: Dict[str, Any] = {}


def _ctx() -> Tuple[Any, Any, Any, Any]:
    if not _state:
        try:
            import pyopencl as cl
        except ImportError as e:
            raise ImportError(
                "The opencl backend needs pyopencl: pip install bioio-lls-czi[gpu]"
            ) from e
        ctx = cl.create_some_context(interactive=False)
        _state["cl"] = cl
        _state["ctx"] = ctx
        _state["q"] = cl.CommandQueue(ctx)
        prg = cl.Program(ctx, KERNEL).build(
            options=["-cl-fp32-correctly-rounded-divide-sqrt"]
        )
        _state["k"] = cl.Kernel(prg, "deskew")
    return _state["cl"], _state["ctx"], _state["q"], _state["k"]


def deskew(
    raw: np.ndarray,
    geom: Tuple[float, float, float, int, int],
    yoff: float,
    xoff: float,
    rows: Tuple[Tuple[float, float], ...],
    out: np.ndarray,
    x_lo: int = 0,
    max_bytes: int = 3 << 30,
) -> np.ndarray:
    """
    raw (nz, ny, nx) uint16 -> out (onz, nx, columns) uint16, in place. ``geom`` is
    ``deskew.geometry()``'s (a, b, s, onz, onx); ``out`` holds the deskewed columns
    from ``x_lo`` on; ``max_bytes`` bounds the device memory used per chunk of
    output planes.
    """
    cl, ctx, q, kern = _ctx()
    nz, ny, nx = raw.shape
    a, b, s, onz, _ = geom
    onx = out.shape[2]
    W = nz * a + ny * b
    mf = cl.mem_flags
    dys = np.array([r[0] for r in rows], np.float64)
    wts = np.array([r[1] for r in rows], np.float32)
    span = int(np.ceil(max(abs(d) for d in dys))) + 2
    rowzero = np.zeros(ny, np.uint8)
    for y in range(ny):
        rowzero[y] = not raw[:, y, :].all()
    d_rz = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=rowzero)
    d_dys = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=dys)
    d_wts = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=wts)
    # output planes per chunk: the raw band (2/s rows per plane) plus the output slab
    per_plane = 2 * nx * (onx + nz * (1 / s))
    nzo = max(1, min(onz, int(max_bytes // per_plane)))
    for z_lo in range(0, onz, nzo):
        z_hi = min(onz, z_lo + nzo)
        yc = [(ny - 1) - z / s + yoff for z in (z_lo, z_hi - 1)]
        y_lo = max(0, int(np.floor(min(yc))) - span)
        y_hi = min(ny, int(np.ceil(max(yc))) + span + 1)
        band = np.ascontiguousarray(raw[:, y_lo:y_hi, :])
        d_raw = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=band)
        d_out = cl.Buffer(ctx, mf.WRITE_ONLY, (z_hi - z_lo) * nx * onx * 2)
        kern(
            q,
            (nx, onx, z_hi - z_lo),
            None,
            d_raw,
            d_out,
            d_rz,
            np.int32(nz),
            np.int32(ny),
            np.int32(nx),
            np.int32(onx),
            np.int32(y_lo),
            np.int32(y_hi - y_lo),
            np.int32(z_lo),
            np.int32(x_lo),
            np.float64(W),
            np.float64(a),
            np.float64(b),
            np.float64(s),
            np.float64(yoff),
            np.float64(xoff),
            np.int32(len(rows)),
            d_dys,
            d_wts,
        )
        host = np.empty((z_hi - z_lo, nx, onx), np.uint16)
        cl.enqueue_copy(q, host, d_out)
        q.finish()
        out[z_lo:z_hi] = host
        d_raw.release()
        d_out.release()
    return out
