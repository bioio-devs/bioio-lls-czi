import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

###############################################################################

ANGLE = 30.0  # degrees; the LLS7 sheet angle, not recorded in the CZI metadata

# Sampling-grid convention, calibrated against ZEN's own output. These do not change
# the transform; they line the sampling grid up with ZEN's so that the residual
# against ZEN is interpolation rounding only.
YOFF = 1.0
XOFF = 0.15

RowWeights = Tuple[Tuple[float, float], ...]

# Raw rows blended into each output plane, as (raw-row offset, weight) pairs. A raw
# row is half an output plane in z (sin 30 = 1/2), so "zen" reads every other row,
# as ZEN does; "all" folds the skipped rows back in with a tent filter one output
# plane wide, which only averages noise down (0.59x).
ROWS: Dict[str, RowWeights] = {
    "zen": ((0.0, 1.0),),
    "all": ((-1.0, 0.25), (0.0, 0.5), (1.0, 0.25)),
}

BACKENDS = ("numpy", "opencl")

###############################################################################


def geometry(
    nz: int, ny: int, px: float, dz: float, angle: float = ANGLE
) -> Tuple[float, float, float, int, int]:
    """
    Compute the deskew geometry of a raw stack.

    Parameters
    ----------
    nz: int
        Number of raw scan planes.
    ny: int
        Raw rows per plane.
    px: float
        Lateral pixel size in um.
    dz: float
        Scan step in um.
    angle: float
        Light-sheet angle to the coverslip in degrees.

    Returns
    -------
    geometry: Tuple[float, float, float, int, int]
        The shear per raw plane, the cos term per raw y, the sin term, the output
        nz and the output nx.
    """
    # b and s stay numpy float64 scalars on purpose: under NumPy 2 promotion they
    # carry the float32 planes to float64, which a Python float would not
    a = dz / px  # deskewed x per raw z plane
    b = np.cos(np.deg2rad(angle))  # deskewed x per raw y
    s = np.sin(np.deg2rad(angle))  # deskewed z per raw y
    out_nz = int(round(ny * s))
    out_nx = int(round(nz * a + ny * b))
    return a, b, s, out_nz, out_nx


def deskewed_shape(
    raw_shape: Tuple[int, int, int], px: float, dz: float, angle: float = ANGLE
) -> Tuple[int, int, int]:
    """
    Parameters
    ----------
    raw_shape: Tuple[int, int, int]
        The raw (nz, ny, nx) shape.
    px: float
        Lateral pixel size in um.
    dz: float
        Scan step in um.
    angle: float
        Light-sheet angle to the coverslip in degrees.

    Returns
    -------
    shape: Tuple[int, int, int]
        The (Z, Y, X) shape of the deskewed stack.
    """
    nz, ny, nx = raw_shape
    _, _, _, out_nz, out_nx = geometry(nz, ny, px, dz, angle)
    return out_nz, nx, out_nx


def deskew(
    raw: np.ndarray,
    px: float,
    dz: float,
    angle: float = ANGLE,
    rows: RowWeights = ROWS["zen"],
    backend: str = "numpy",
    workers: Optional[int] = None,
    planes: Optional[Sequence[int]] = None,
    columns: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Deskew a raw Lattice Lightsheet 7 stack onto the grid ZEN uses.

    Parameters
    ----------
    raw: np.ndarray
        The raw (skewed) stack, scan planes first.
    px: float
        Lateral pixel size in um.
    dz: float
        Scan step in um.
    angle: float
        Light-sheet angle to the coverslip in degrees.
    rows: RowWeights
        (raw-row offset, weight) pairs blended into each output plane; see ``ROWS``.
    backend: str
        "numpy" runs here over ``workers`` threads (planes are independent);
        "opencl" runs the same arithmetic on the GPU (``deskew_opencl``).
    workers: Optional[int]
        Threads for the numpy backend. Default: the CPUs available to the process.
    planes: Optional[Sequence[int]]
        Output planes to compute (numpy backend only); the others stay zero.
        Default: all of them.
    columns: Optional[Tuple[int, int]]
        Output X range [start, stop) to compute; the result is that wide.
        Default: all of them.

    Returns
    -------
    deskewed: np.ndarray
        The uint16 deskewed stack, (out_nz, nx, out_nx) for a raw (nz, ny, nx).
    """
    nz, ny, nx = raw.shape
    a, b, s, out_nz, out_nx = geometry(nz, ny, px, dz, angle)
    W = nz * a + ny * b
    x_lo, x_hi = columns or (0, out_nx)
    out = np.zeros((out_nz, nx, x_hi - x_lo), np.uint16)
    if backend == "opencl":
        from . import deskew_opencl

        return deskew_opencl.deskew(
            raw, (a, b, s, out_nz, out_nx), YOFF, XOFF, rows, out, x_lo
        )
    if backend != "numpy":
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")

    xs = np.arange(x_lo, x_hi) + XOFF

    def plane(Zd: int) -> None:
        yc = (ny - 1) - Zd / s + YOFF  # raw row centred on this output plane
        res = np.zeros((len(xs), nx), np.float32)
        wsum = np.zeros((len(xs), nx), np.float32)  # weight that landed on data
        wtot = np.zeros((len(xs), nx), np.float32)  # nominal weight
        if yc < 0 or yc > ny - 1:
            return  # off the stack: blank, as ZEN leaves it
        for dy, wt in rows:
            yr = yc + dy
            if yr < 0 or yr > ny - 1:
                continue  # side row off the stack: renormalise
            y0 = int(np.floor(yr))
            wy = yr - y0
            if y0 == ny - 1:
                wy = 0.0
            S = raw[:, y0, :].astype(np.float32)
            M = (S > 0).astype(np.float32) if not S.all() else None
            if wy:
                S1 = raw[:, y0 + 1, :].astype(np.float32)
                if M is not None or not S1.all():
                    M = (
                        (S > 0) * (1 - wy) + (S1 > 0) * wy
                        if M is None
                        else M * (1 - wy) + (S1 > 0) * wy
                    )
                S = S * (1 - wy) + S1 * wy
            zr = (W - xs - b * yr) / a  # raw scan index for each output x
            # ZEN keeps samples up to half a plane past either end of the scan (the
            # nearest plane stands in), so coverage is one column wider each side
            ok = (zr >= -0.5) & (zr <= nz - 0.5)
            zr = np.clip(zr, 0, nz - 1)
            i0 = np.minimum(np.floor(zr).astype(np.int64), nz - 2)
            w = (zr - i0).astype(np.float32)
            if not ok.any():
                continue
            # zr is monotonic in x, so the covered columns are one contiguous run;
            # slicing it and blending in place avoids several plane-sized copies
            covered = np.flatnonzero(ok)
            ok = slice(covered[0], covered[-1] + 1)
            ii = i0[ok]
            ww = w[ok][:, None]
            lerp = S[ii]
            lerp *= 1 - ww
            upper = S[ii + 1]
            upper *= ww
            lerp += upper
            lerp *= np.float32(wt)
            res[ok] += lerp
            if M is None:  # no gaps in these rows: full weight
                wsum[ok] += wt
            else:
                wsum[ok] += wt * (M[ii] * (1 - ww) + M[ii + 1] * ww)
            wtot[ok] += wt
        # Zero means "no data": a camera never reads 0 (baseline 100), but a stitched
        # skewed canvas is zero wherever no slab reaches. Samples are renormalised
        # over the data they actually have, and a voxel resting on less than half
        # its nominal support is left empty (the same half-sample rule as the ends).
        good = wsum > 0.5 * np.maximum(wtot, 1e-6)
        np.divide(res, wsum, out=res, where=good)
        res[~good] = 0
        out[Zd] = np.clip(np.rint(res.T), 0, 65535).astype(np.uint16)

    wanted = range(out_nz) if planes is None else [int(z) for z in planes]
    if workers is None:
        # the CPUs this process may run on (a SLURM allocation), where the OS says
        workers = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        )
    if workers > 1:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(plane, wanted))
    else:
        for Zd in wanted:
            plane(Zd)
    return out
