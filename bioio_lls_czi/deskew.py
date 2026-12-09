from typing import Tuple

import numpy as np

###############################################################################

ANGLE = 30.0  # degrees; the LLS7 sheet angle, not recorded in the CZI metadata

# Sampling-grid convention, calibrated against ZEN's own output. These do not change
# the transform; they line the sampling grid up with ZEN's so that the residual
# against ZEN is interpolation rounding only.
YOFF = 1.0
XOFF = 0.15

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
