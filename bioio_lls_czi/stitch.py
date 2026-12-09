from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Sequence, Tuple

import numpy as np

from . import deskew as deskew_module

###############################################################################

ERODE = 3  # px trimmed off each deskew coverage edge
SCAN_BLANK = 12  # planes tested for blanks at each end of a slab
WEDGE_PLANES = 5  # planes the coverage wedge is fitted from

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
    camera_offset: float
        The camera baseline in ADU; shading is multiplicative above it.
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
    camera_offset: float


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
    """
    raw = np.full(raw_shape, 100, np.uint16)
    nz, _, w = deskew_module.deskewed_shape(raw_shape, px, dz, angle)
    covered: Dict[int, np.ndarray] = {}

    def plane(z: int) -> np.ndarray:
        """True where a real slab has data in deskewed plane ``z``."""
        z = int(z)
        if z not in covered:
            out = deskew_module.deskew(raw, px, dz, angle, rows, planes=[z], workers=1)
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
    camera_offset: float,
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
    camera_offset: float
        The camera baseline in ADU.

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
        camera_offset=camera_offset,
    )
