#!/usr/bin/env python
# -*- coding: utf-8 -*-

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from . import deskew as deskew_module

###############################################################################

CAMERA_OFFSET = 100.0  # sCMOS baseline; shading is multiplicative above this
ERODE = 3  # px trimmed off each deskew coverage edge
SCAN_BLANK = 12  # planes tested for blanks at each end of a slab
WEDGE_PLANES = 5  # planes the coverage wedge is fitted from
ROUNDINGS = ("trunc", "rint")

###############################################################################


@dataclass(frozen=True)
class SlabGeometry:
    """
    Where a deskewed slab of one geometry has data.

    Parameters
    ----------
    nz: int
        Number of deskewed planes.
    lo: int
        First non-blank plane.
    hi: int
        Last non-blank plane, inclusive.
    cx0: float
        Start of the valid X range at plane 0.
    cx1: float
        End of the valid X range at plane 0.
    cslope: float
        Columns the valid X range shifts per plane: valid X is
        ``[cx0 + cslope * j, cx1 + cslope * j)`` at plane ``j``.
    """

    nz: int
    lo: int
    hi: int
    cx0: float
    cx1: float
    cslope: float


@dataclass(frozen=True)
class Plan:
    """
    Where each deskewed slab sits on the stitched Z axis, and the crop.

    Parameters
    ----------
    slabs: Tuple[SlabGeometry, ...]
        The geometry of each slab.
    offsets: Tuple[int, ...]
        The z offset between consecutive slabs, one fewer than slabs.
    z0: Tuple[int, ...]
        Absolute z of each slab's plane 0.
    zmin: int
        Absolute z of the first stitched plane.
    nz: int
        Number of stitched planes.
    x0: int
        First column kept.
    x1: int
        Column after the last one kept.
    ny: int
        Rows per plane.
    overlaps: Tuple[int, ...]
        Planes shared by consecutive slabs, one fewer than slabs.
    """

    slabs: Tuple[SlabGeometry, ...]
    offsets: Tuple[int, ...]
    z0: Tuple[int, ...]
    zmin: int
    nz: int
    x0: int
    x1: int
    ny: int
    overlaps: Tuple[int, ...]


@lru_cache(maxsize=4)
def probe(
    raw_shape: Tuple[int, int, int],
    px: float,
    dz: float,
    angle: float,
    rows: deskew_module.RowWeights,
) -> SlabGeometry:
    """
    Find where a deskewed slab of this geometry has data, without reading pixels.

    Parameters
    ----------
    raw_shape: Tuple[int, int, int]
        The raw (nz, ny, nx) shape of a slab.
    px: float
        Lateral pixel size in um.
    dz: float
        Scan step in um.
    angle: float
        Light-sheet angle to the coverslip in degrees.
    rows: deskew.RowWeights
        The deskew row weights.

    Returns
    -------
    geometry: SlabGeometry
        The non-blank plane range and the deskew coverage wedge.

    Notes
    -----
    The geometry is probed on a deskewed stack that is non-zero everywhere, as real
    camera data is (baseline about 100).
    """
    raw = np.full(raw_shape, 100, np.uint16)
    nz, _, w = deskew_module.deskewed_shape(raw_shape, px, dz, angle)
    covered: Dict[int, np.ndarray] = {}

    def plane(z: int) -> np.ndarray:
        """True where a real slab has data in deskewed plane ``z``."""
        z = int(z)
        if z not in covered:
            out = deskew_module.deskew(
                raw, px, dz, angle, rows, planes=[z], workers=1
            )
            covered[z] = out[z] != 0
        return covered[z]

    def frac(z: int) -> float:
        # every 8th pixel each way: enough to tell a blank plane from a real one
        return float(plane(z)[::8, ::8].mean())

    lo = 0
    while lo < min(SCAN_BLANK, nz) and frac(lo) < 0.01:
        lo += 1
    hi = nz - 1
    while hi > nz - 1 - SCAN_BLANK and frac(hi) < 0.01:
        hi -= 1

    # valid X is a contiguous column range that slides linearly with z
    zs = np.linspace(lo, hi, WEDGE_PLANES).round().astype(int)
    left, right = [], []
    for z in zs:
        good = np.where(plane(z).mean(axis=0) > 0.5)[0]
        if not good.size:
            raise RuntimeError(f"deskewed plane {z} is empty")
        left.append(good[0])
        right.append(good[-1] + 1)
    pl = np.polyfit(zs, left, 1)
    pr = np.polyfit(zs, right, 1)
    # a poor fit means the sampling hit something unexpected and the crop cannot
    # be trusted
    resid = max(
        np.abs(np.polyval(pl, zs) - left).max(),
        np.abs(np.polyval(pr, zs) - right).max(),
    )
    if resid > 3.0:
        raise RuntimeError(
            f"coverage wedge is not linear in z (residual {resid:.1f} px)"
        )
    return SlabGeometry(
        nz=nz,
        lo=lo,
        hi=hi,
        cx0=max(0.0, float(pl[1])),
        cx1=min(float(w), float(pr[1])),
        cslope=float(0.5 * (pl[0] + pr[0])),
    )


def cover(slab: SlabGeometry, j: int) -> Tuple[int, int]:
    """
    Find the valid column range of one slab plane.

    Parameters
    ----------
    slab: SlabGeometry
        The slab's geometry.
    j: int
        The slab plane.

    Returns
    -------
    columns: Tuple[int, int]
        The valid [start, stop) columns, ``ERODE`` pixels in from each edge.

    Notes
    -----
    The tolerance keeps rounding noise out of the fitted edges: a wedge that really
    starts at column 0 can come back from the fit as 1e-13, and a bare ceil() would
    then throw away a column of real data.
    """
    tol = 1e-6
    x0 = int(np.ceil(slab.cx0 + slab.cslope * j - tol)) + ERODE
    x1 = int(np.floor(slab.cx1 + slab.cslope * j + tol)) - ERODE
    return max(0, x0), max(0, x1)


def build_plan(
    slabs: Sequence[SlabGeometry],
    offsets: Sequence[int],
    width: int,
    height: int,
) -> Plan:
    """
    Place the slabs on one Z axis and crop to the columns covered at every z.

    Parameters
    ----------
    slabs: Sequence[SlabGeometry]
        The geometry of each slab, in order.
    offsets: Sequence[int]
        The z offset between consecutive slabs.
    width: int
        Deskewed X size of a slab.
    height: int
        Rows per plane.

    Returns
    -------
    plan: Plan
        Where each slab sits and the crop.
    """
    z0 = [0]
    for o in offsets:
        z0.append(z0[-1] + o)
    zmin = min(z0[k] + s.lo for k, s in enumerate(slabs))
    zmax = max(z0[k] + s.hi for k, s in enumerate(slabs))
    ov = [
        (z0[k] + slabs[k].hi) - (z0[k + 1] + slabs[k + 1].lo) + 1
        for k in range(len(slabs) - 1)
    ]
    # a negative overlap means the microscope never imaged that depth, and
    # compositing would quietly emit blank planes that look like data
    gaps = [(k, -n) for k, n in enumerate(ov) if n < 0]
    if gaps:
        raise RuntimeError(
            "slabs do not meet at "
            + ", ".join(f"junction {k} ({n} planes missing)" for k, n in gaps)
            + f" with offsets {list(offsets)}; the acquisition has no data for "
            "those depths"
        )

    lefts, rights = [], []
    for t in range(zmin, zmax + 1):
        left, right = [], []
        for k, s in enumerate(slabs):
            j = t - z0[k]
            if s.lo <= j <= s.hi:
                a, b = cover(s, j)
                left.append(a)
                right.append(b)
        if left:
            lefts.append(min(left))
            rights.append(max(right))
    return Plan(
        slabs=tuple(slabs),
        offsets=tuple(int(o) for o in offsets),
        z0=tuple(z0),
        zmin=zmin,
        nz=zmax - zmin + 1,
        x0=int(max(lefts)),
        x1=int(min(rights)),
        ny=height,
        overlaps=tuple(ov),
    )


def shading_gain(r: float, offset: int, j: int) -> float:
    """
    Parameters
    ----------
    r: float
        The brightness ratio between consecutive slabs.
    offset: int
        Planes over which the ratio applies.
    j: int
        The slab plane.

    Returns
    -------
    gain: float
        Multiplier removing a log-linear per-slab brightness ramp of ratio ``r``
        over ``offset`` planes.
    """
    if r <= 0:
        return 1.0
    return float(r ** (j / float(offset)))


def _to_uint16(values: np.ndarray, rounding: str) -> np.ndarray:
    """Round (``rint``) or truncate (``trunc``) to uint16, clipping to its range."""
    if rounding == "rint":
        values = np.rint(values)
    return np.clip(values, 0, 65535).astype(np.uint16)


def blend_plane(
    read: Callable[[int, int], np.ndarray],
    items: Sequence[Tuple[int, int, float]],
    plan: Plan,
    r: float,
    rounding: str = "trunc",
) -> np.ndarray:
    """
    Blend one output plane from the slab planes that make it up.

    Parameters
    ----------
    read: Callable[[int, int], np.ndarray]
        Returns slab k's deskewed plane j (Y, X), cropped to the plan's columns.
    items: Sequence[Tuple[int, int, float]]
        The (slab, slab plane, feather weight) to blend.
    plan: Plan
        The stitch plan.
    r: float
        The brightness ratio between consecutive slabs.
    rounding: str
        How blended values become uint16, "trunc" or "rint". Default: "trunc"

    Returns
    -------
    plane: np.ndarray
        The shading-corrected, feather-weighted mean of the slab planes.
    """
    nx = plan.x1 - plan.x0
    offset = plan.offsets[0]
    live = [(k, j, w) for k, j, w in items if w > 0]
    if len(live) == 1 and live[0][2] == 1.0:
        # one slab at full weight: (1 * seg) / 1 is seg exactly in float32, so the
        # weighted sum and the division can be skipped
        k, j, _ = live[0]
        out = np.zeros((plan.ny, nx), np.uint16)
        cx0, cx1 = cover(plan.slabs[k], j)
        lo = max(0, cx0 - plan.x0)
        hi = min(nx, cx1 - plan.x0)
        if hi > lo:
            g = shading_gain(r, offset, j)
            if g == 1.0:  # uint16 survives the float round trip unchanged: copy
                out[:, lo:hi] = read(k, j)[:, lo:hi]
            else:
                seg = read(k, j)[:, lo:hi].astype(np.float32)
                seg -= CAMERA_OFFSET
                seg *= g
                seg += CAMERA_OFFSET
                out[:, lo:hi] = _to_uint16(seg, rounding)
        return out
    num = np.zeros((plan.ny, nx), np.float32)
    den = np.zeros((plan.ny, nx), np.float32)
    for k, j, w in live:
        cx0, cx1 = cover(plan.slabs[k], j)
        lo = max(0, cx0 - plan.x0)
        hi = min(nx, cx1 - plan.x0)
        if hi <= lo:
            continue
        seg = read(k, j)[:, lo:hi].astype(np.float32)
        g = shading_gain(r, offset, j)
        if g != 1.0:
            seg = CAMERA_OFFSET + (seg - CAMERA_OFFSET) * g
        num[:, lo:hi] += w * seg
        den[:, lo:hi] += w
    np.divide(num, den, out=num, where=den > 0)
    return _to_uint16(num, rounding)


def stitch(
    load_slab: Callable[[int], np.ndarray],
    plan: Plan,
    r: float,
    rounding: str = "trunc",
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Stitch the deskewed slabs of one timepoint-channel into one continuous Z stack.

    Parameters
    ----------
    load_slab: Callable[[int], np.ndarray]
        Returns deskewed slab k cropped to the plan's columns [x0, x1).
    plan: Plan
        Where each slab sits on the stitched Z axis, and the crop.
    r: float
        The brightness ratio between consecutive slabs.
    rounding: str
        How blended values become uint16, "trunc" or "rint". Default: "trunc"
    out: Optional[np.ndarray]
        Array to write the stack into. Default: a new one.

    Returns
    -------
    stitched: np.ndarray
        The stitched (Z, Y, X) uint16 stack.

    Notes
    -----
    The slabs are placed at the planned offsets, each slab's axial brightness ramp
    is flattened so the slabs agree where they overlap, and the overlaps are
    feather-blended honouring each slab's deskew coverage wedge. Each slab is
    loaded when its first output plane needs it and released after its last, so at
    most two are held at once.
    """
    # per output plane, the (slab, slab plane, feather weight) that make it up
    contrib = []
    for t in range(plan.nz):
        items = []
        for k, s in enumerate(plan.slabs):
            j = t + plan.zmin - plan.z0[k]
            if s.lo <= j <= s.hi:
                w = 1.0
                if k > 0 and plan.overlaps[k - 1] > 0:  # ramp up over the lower
                    w = min(w, (j - s.lo + 0.5) / (plan.overlaps[k - 1] + 1.0))
                if k < len(plan.slabs) - 1 and plan.overlaps[k] > 0:  # ramp down
                    w = min(w, (s.hi - j + 0.5) / (plan.overlaps[k] + 1.0))
                items.append((k, j, w))
        contrib.append(items)
    last: Dict[int, int] = {}
    for t, items in enumerate(contrib):
        for k, _j, w in items:
            if w > 0:
                last[k] = t
    if out is None:
        out = np.empty((plan.nz, plan.ny, plan.x1 - plan.x0), np.uint16)
    vols: Dict[int, np.ndarray] = {}
    for t in range(plan.nz):
        for k, _j, w in contrib[t]:
            if w > 0 and k not in vols:
                vols[k] = load_slab(k)
        out[t] = blend_plane(lambda k, j: vols[k][j], contrib[t], plan, r, rounding)
        for k in [k for k in vols if last[k] <= t]:
            del vols[k]
    return out


@dataclass
class Calibration:
    """
    Slab offsets and per-channel shading ratios, as calibration.json holds them.

    Parameters
    ----------
    offsets: Tuple[int, ...]
        The z offset between consecutive slabs, in deskewed planes.
    shading: Dict[int, float]
        The brightness ratio between consecutive slabs of each channel.
    """

    offsets: Tuple[int, ...]
    shading: Dict[int, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict) -> "Calibration":
        """Build a calibration from its dict (JSON) form."""
        try:
            offsets = tuple(int(o) for o in data["offsets"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError("calibration needs an 'offsets' list of integers") from e
        shading = {int(c): float(r) for c, r in (data.get("shading") or {}).items()}
        return cls(offsets=offsets, shading=shading)
