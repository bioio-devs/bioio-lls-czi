from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Tuple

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
