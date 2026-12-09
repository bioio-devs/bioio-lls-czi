from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

###############################################################################

# Offset: correlation peak above its surroundings
MIN_CONTRAST = 0.03
# Offset: estimates needed per junction, and in total
MIN_ESTIMATES = 3
# Offset: plane pairs compared per candidate step
PLANE_PAIRS = 8
# Offset: planes searched below the nominal step
SEARCH_BELOW = 20
# Offset: columns trimmed off each side of the overlap before correlating
MARGIN = 32
# Offset: extra slab planes read beyond the search window
PAD = 6
# Offset: fewest overlap columns left to correlate
MIN_COLUMNS = 200
# Offset: largest XY shift tried by phase correlation, in pixels
MAX_SHIFT = 12
# Offset: planes either side of the peak that set its surroundings
PEAK_HALFWIDTH = 5
# Fraction of a plane's rows that must have data for a column to count as valid
COLUMN_COVERAGE = 0.5

PlaneReader = Callable[[Sequence[int]], np.ndarray]

###############################################################################


def _bin2(v: np.ndarray) -> np.ndarray:
    """Average a (planes, Y, X) stack in 2 x 2 blocks of Y and X."""
    h, w = v.shape[1] // 2 * 2, v.shape[2] // 2 * 2
    v = v[:, :h, :w]
    return 0.25 * (
        v[:, 0::2, 0::2] + v[:, 1::2, 0::2] + v[:, 0::2, 1::2] + v[:, 1::2, 1::2]
    )


def _valid_cols(v: np.ndarray) -> List[Tuple[int, int]]:
    """The [start, stop) columns holding data in each plane, (0, 0) if none."""
    out = []
    for p in v:
        idx = np.where((p != 0).mean(axis=0) > COLUMN_COVERAGE)[0]
        out.append((int(idx[0]), int(idx[-1]) + 1) if idx.size else (0, 0))
    return out


def _dog(v: np.ndarray) -> np.ndarray:
    """Difference-of-Gaussians band-pass of a (planes, Y, X) stack."""
    return ndi.gaussian_filter(v, (1.0, 1.5, 1.5)) - ndi.gaussian_filter(
        v, (3.0, 5.0, 5.0)
    )


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised cross-correlation of two equally shaped arrays; 0 if flat."""
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def _phasecorr(
    a: np.ndarray, b: np.ndarray, maxshift: int = MAX_SHIFT
) -> Tuple[int, int]:
    """The (dy, dx) shift of ``b`` onto ``a`` by phase correlation, <= ``maxshift``."""
    A = np.fft.rfft2(a)
    B = np.fft.rfft2(b)
    R = A * np.conj(B)
    R /= np.maximum(np.abs(R), 1e-12)
    r = np.fft.fftshift(np.fft.irfft2(R, a.shape))
    cy, cx = a.shape[0] // 2, a.shape[1] // 2
    w = r[cy - maxshift : cy + maxshift + 1, cx - maxshift : cx + maxshift + 1]
    k = np.unravel_index(np.argmax(w), w.shape)
    return int(k[0] - maxshift), int(k[1] - maxshift)


def estimate_offset(
    planes_a: PlaneReader,
    planes_b: PlaneReader,
    nz: int,
    nominal: float,
) -> Dict[str, Any]:
    """
    Estimate the step between two consecutive deskewed slabs, in planes.

    Plane j of B shows what plane j + s of A shows; s is searched from
    ``SEARCH_BELOW`` planes under the nominal step up to where ``PLANE_PAIRS``
    plane pairs still overlap.

    Parameters
    ----------
    planes_a: PlaneReader
        Returns the deskewed planes ``zs`` of the lower slab as a (len(zs), Y, X)
        stack.
    planes_b: PlaneReader
        The same for the upper slab.
    nz: int
        Planes in a deskewed slab.
    nominal: float
        The nominal step in planes, from the slab depths.

    Returns
    -------
    estimate: Dict[str, Any]
        The best step ``s`` (and ``s_sub`` to a fraction of a plane), its
        correlation ``ncc`` and ``contrast``, the XY shift ``dy`` and ``dx``,
        whether it sits at the ``edge`` of the search, and the range ``searched``.
    """
    smin, smax = int(round(nominal)) - SEARCH_BELOW, nz - 1 - PLANE_PAIRS
    za = np.arange(max(1, smin + 1 - PAD), nz)
    A = _bin2(planes_a(za).astype(np.float32))
    B = _bin2(planes_b(np.arange(1, 1 + PLANE_PAIRS + PAD)).astype(np.float32))
    vA, vB = _valid_cols(A), _valid_cols(B)
    Af, Bf = _dog(A), _dog(B)

    def overlap(j: int, s: int) -> Optional[Tuple[int, int, int]]:
        """A's plane index and the shared columns of B's plane j and A's j + s."""
        ia = j + s - int(za[0])
        if not 0 <= ia < len(za):
            return None
        x0 = max(vA[ia][0], vB[j - 1][0]) + MARGIN
        x1 = min(vA[ia][1], vB[j - 1][1]) - MARGIN
        return (ia, x0, x1) if x1 - x0 >= MIN_COLUMNS else None

    def score(s: int, dy: int = 0, dx: int = 0) -> float:
        sc = []
        for j in range(1, PLANE_PAIRS + 1):
            found = overlap(j, s)
            if found:
                ia, x0, x1 = found
                b = np.roll(np.roll(Bf[j - 1][:, x0:x1], dy, 0), dx, 1)
                sc.append(_ncc(Af[ia][:, x0:x1], b))
        return float(np.mean(sc)) if sc else -1.0

    ss = list(range(smin, smax + 1))
    vals = np.array([score(s) for s in ss])
    k = int(np.argmax(vals))
    # one global XY shift at the best step, then rescore
    dy = dx = 0
    found = overlap(1, ss[k])
    if found:
        ia, x0, x1 = found
        dy, dx = _phasecorr(Af[ia][:, x0:x1], Bf[0][:, x0:x1])
    vals = np.array([score(s, dy, dx) for s in ss])
    k = int(np.argmax(vals))
    sub = float(ss[k])
    if 0 < k < len(ss) - 1:
        y0, y1, y2 = vals[k - 1], vals[k], vals[k + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            sub = ss[k] + 0.5 * (y0 - y2) / den
    lo = vals[max(0, k - PEAK_HALFWIDTH)]
    hi = vals[min(len(vals) - 1, k + PEAK_HALFWIDTH)]
    return dict(
        s=ss[k],
        s_sub=round(sub, 2),
        ncc=round(float(vals[k]), 4),
        contrast=round(float(vals[k] - 0.5 * (lo + hi)), 4),
        dy=dy,
        dx=dx,
        edge=bool(k == 0 or k == len(ss) - 1),
        searched=[smin, smax],
    )


def decide_offsets(
    est: List[Dict[str, Any]], nominal: Sequence[float]
) -> Tuple[List[int], List[str]]:
    """
    Decide each junction's offset from the estimates.

    Parameters
    ----------
    est: List[Dict[str, Any]]
        The ``estimate_offset`` results, each with its ``junction``.
    nominal: Sequence[float]
        The nominal step of each junction in planes.

    Returns
    -------
    decision: Tuple[List[int], List[str]]
        The offset of each junction and the reason for each.
    """
    ok = [e for e in est if e["contrast"] >= MIN_CONTRAST and not e["edge"]]
    pooled = [e["s_sub"] for e in ok]
    offsets, why = [], []
    for j, nom in enumerate(nominal):
        mine = [e["s_sub"] for e in ok if e["junction"] == j]
        if len(mine) >= MIN_ESTIMATES:
            offsets.append(int(round(float(np.median(mine)))))
            why.append(
                f"junction {j}: median of {len(mine)} estimates "
                f"({min(mine):.1f}-{max(mine):.1f})"
            )
        elif len(pooled) >= MIN_ESTIMATES:
            offsets.append(int(round(float(np.median(pooled)))))
            why.append(
                f"junction {j}: only {len(mine)} usable estimates; median of all "
                f"{len(pooled)} junction estimates"
            )
        else:
            offsets.append(int(round(nom)))
            why.append(
                f"junction {j}: too few usable estimates ({len(pooled)} in all); "
                f"nominal step {nom:.1f} from the slab depths"
            )
    return offsets, why
