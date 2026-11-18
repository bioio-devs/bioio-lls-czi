#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Stitch the deskewed depth slabs of one LLS7 timepoint into one continuous Z stack.

Ported from LLS-Deskew-Stitch stitch_lls.py (deploy-lazy branch). The slabs are
placed on one Z axis at a *measured* inter-slab offset (the nominal one is about
1.5% off), each slab's axial brightness ramp is flattened so the slabs agree where
they overlap, the overlaps are feather-blended honouring each slab's deskew coverage
wedge, the blank plane(s) the deskew leaves at the ends are dropped, and the result
is cropped to the columns covered at every depth.

The geometry (blank planes, coverage wedge) is probed on a deskewed stack that is
non-zero everywhere, as real camera data is (baseline about 100), so planning a
timepoint reads no pixels.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import deskew as deskew_module

###############################################################################

CAMERA_OFFSET = 100.0  # sCMOS baseline; shading is multiplicative above this
ERODE = 3  # px trimmed off each deskew coverage edge
SCAN_BLANK = 12  # planes tested for blanks at each end of a slab
ROUNDINGS = ("trunc", "rint")

###############################################################################


@dataclass(frozen=True)
class SlabGeometry:
    """Where a deskewed slab of one geometry has data."""

    nz: int
    lo: int  # first non-blank plane
    hi: int  # last non-blank plane (inclusive)
    cx0: float  # deskew coverage: valid X = [cx0 + cslope*j, cx1 + cslope*j)
    cx1: float
    cslope: float


@dataclass(frozen=True)
class Plan:
    slabs: Tuple[SlabGeometry, ...]
    offsets: Tuple[int, ...]  # inter-slab z offsets, len = n-1
    z0: Tuple[int, ...]  # absolute z of each slab's plane 0
    zmin: int
    nz: int
    x0: int
    x1: int
    ny: int
    overlaps: Tuple[int, ...]


class _CoverageTemplate:
    """
    Planes of the deskew of a stack that is non-zero everywhere, computed on
    demand: ``plane(z)`` is True where a real slab of this geometry has data.
    """

    def __init__(
        self,
        raw_shape: Tuple[int, int, int],
        px: float,
        dz: float,
        angle: float,
        rows: deskew_module.RowWeights,
    ):
        self._raw = np.full(raw_shape, 100, np.uint16)
        self._px, self._dz, self._angle, self._rows = px, dz, angle, rows
        self.nz, self.ny, self.nx = deskew_module.deskewed_shape(
            raw_shape, px, dz, angle
        )
        self._planes: Dict[int, np.ndarray] = {}

    def plane(self, z: int) -> np.ndarray:
        if z not in self._planes:
            out = deskew_module.deskew(
                self._raw,
                self._px,
                self._dz,
                self._angle,
                self._rows,
                planes=[int(z)],
                workers=1,
            )
            self._planes[z] = out[int(z)] != 0
        return self._planes[z]


@lru_cache(maxsize=4)
def probe(
    raw_shape: Tuple[int, int, int],
    px: float,
    dz: float,
    angle: float,
    rows: deskew_module.RowWeights,
    scan: int = SCAN_BLANK,
    ncov: int = 5,
) -> SlabGeometry:
    """
    The non-blank plane range and the deskew coverage wedge of a slab of this
    geometry, from the coverage template (no pixel reads).
    """
    c = _CoverageTemplate(raw_shape, px, dz, angle, rows)
    nz, w = c.nz, c.nx

    def frac(z: int) -> float:
        # every 8th pixel each way: enough to tell a blank plane from a real one
        return float(c.plane(z)[::8, ::8].mean())

    lo = 0
    while lo < min(scan, nz) and frac(lo) < 0.01:
        lo += 1
    hi = nz - 1
    while hi > nz - 1 - scan and frac(hi) < 0.01:
        hi -= 1

    # coverage wedge: valid X is a contiguous column range that slides linearly
    # with z (the deskew shear).  Fit it from a few planes.
    zs = np.linspace(lo, hi, ncov).round().astype(int)
    left, right = [], []
    for z in zs:
        good = np.where(c.plane(z).mean(axis=0) > 0.5)[0]
        if not good.size:
            raise RuntimeError(f"deskewed plane {z} is empty")
        left.append(good[0])
        right.append(good[-1] + 1)
    pl = np.polyfit(zs, left, 1)
    pr = np.polyfit(zs, right, 1)
    # the wedge is the deskew shear, so its slope is cot(sheet angle) and its
    # width is fixed by the camera ROI; a fit far off either means the plane
    # sampling hit something unexpected and the crop cannot be trusted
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


def cover(slab: SlabGeometry, j: int, erode: int) -> Tuple[int, int]:
    """
    Valid column range of slab plane j, shrunk by ``erode`` px on each side.

    The tolerance keeps rounding noise out of the fitted edges: a wedge that really
    starts at column 0 can come back from the fit as 1e-13, and a bare ceil() would
    then throw away a column of real data.
    """
    tol = 1e-6
    x0 = int(np.ceil(slab.cx0 + slab.cslope * j - tol)) + erode
    x1 = int(np.floor(slab.cx1 + slab.cslope * j + tol)) - erode
    return max(0, x0), max(0, x1)


def build_plan(
    slabs: Sequence[SlabGeometry],
    offsets: Sequence[int],
    width: int,
    height: int,
    erode: int = ERODE,
) -> Plan:
    """Place the slabs on one Z axis and crop to the columns covered at every z."""
    z0 = [0]
    for o in offsets:
        z0.append(z0[-1] + o)
    zmin = min(z0[k] + s.lo for k, s in enumerate(slabs))
    zmax = max(z0[k] + s.hi for k, s in enumerate(slabs))
    ov = [
        (z0[k] + slabs[k].hi) - (z0[k + 1] + slabs[k + 1].lo) + 1
        for k in range(len(slabs) - 1)
    ]
    # a negative overlap means the slabs do not meet: the microscope never imaged
    # that depth, and compositing would quietly emit blank planes that look like data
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
                a, b = cover(s, j, erode)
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


def zweight(plan: Plan, k: int, j: int) -> float:
    """Feather weight of slab k at its local plane j (1 away from any overlap)."""
    s = plan.slabs[k]
    w = 1.0
    if k > 0 and plan.overlaps[k - 1] > 0:  # ramp up over the lower overlap
        n = plan.overlaps[k - 1]
        w = min(w, (j - s.lo + 0.5) / (n + 1.0))
    if k < len(plan.slabs) - 1 and plan.overlaps[k] > 0:  # ramp down over the upper
        n = plan.overlaps[k]
        w = min(w, (s.hi - j + 0.5) / (n + 1.0))
    return float(np.clip(w, 0.0, 1.0))


def contributions(plan: Plan) -> List[List[Tuple[int, int, float]]]:
    """Per output plane, the (slab, slab plane, feather weight) that make it up."""
    contrib = []
    for t in range(plan.nz):
        zabs = t + plan.zmin
        items = []
        for k, s in enumerate(plan.slabs):
            j = zabs - plan.z0[k]
            if s.lo <= j <= s.hi:
                items.append((k, j, zweight(plan, k, j)))
        contrib.append(items)
    return contrib


def shading_gain(r: float, offset: int, j: int) -> float:
    """Multiplier removing a log-linear per-slab brightness ramp of ratio r over
    ``offset`` planes."""
    if r <= 0:
        return 1.0
    return float(r ** (j / float(offset)))


def _to_uint16(values: np.ndarray, rounding: str) -> np.ndarray:
    if rounding == "rint":
        values = np.rint(values)
    return np.clip(values, 0, 65535).astype(np.uint16)


def blend_plane(
    read: Callable[[int, int], np.ndarray],
    items: Sequence[Tuple[int, int, float]],
    plan: Plan,
    r: float,
    rounding: str = "trunc",
    erode: int = ERODE,
) -> np.ndarray:
    """
    One output plane: the shading-corrected, feather-weighted mean of the slab
    planes in ``items``. read(k, j) returns slab k's deskewed plane j (Y, X),
    cropped to the plan's columns.
    """
    nx = plan.x1 - plan.x0
    offset = plan.offsets[0]
    live = [(k, j, w) for k, j, w in items if w > 0]
    if len(live) == 1 and live[0][2] == 1.0:
        # one slab at full weight (95% of planes): (1 * seg) / 1 is seg exactly in
        # float32, so skip the weighted sum and the division; bit-identical
        k, j, _ = live[0]
        out = np.zeros((plan.ny, nx), np.uint16)
        cx0, cx1 = cover(plan.slabs[k], j, erode)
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
        cx0, cx1 = cover(plan.slabs[k], j, erode)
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
    erode: int = ERODE,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    The stitched (Z, Y, X) stack of one timepoint-channel. ``load_slab(k)`` returns
    deskewed slab k cropped to the plan's columns [x0, x1); each slab is loaded
    when its first output plane needs it and released after its last, so at most
    two are held at once.
    """
    contrib = contributions(plan)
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
        out[t] = blend_plane(
            lambda k, j: vols[k][j], contrib[t], plan, r, rounding, erode
        )
        for k in [k for k in vols if last[k] <= t]:
            del vols[k]
    return out


@dataclass
class Calibration:
    """Slab offsets and per-channel shading ratios, as calibration.json holds them."""

    offsets: Tuple[int, ...]
    shading: Dict[int, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict) -> "Calibration":
        try:
            offsets = tuple(int(o) for o in data["offsets"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError("calibration needs an 'offsets' list of integers") from e
        shading = {int(c): float(r) for c, r in (data.get("shading") or {}).items()}
        return cls(offsets=offsets, shading=shading)
