#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
import logging
import time
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from bioio_base import types
from bioio_czi import Reader as CziReader
from scipy import ndimage as ndi

from . import deskew as deskew_module
from . import stitch
from .reader import Reader

###############################################################################

log = logging.getLogger(__name__)

# Offset: correlation peak above its surroundings
MIN_CONTRAST = 0.03
# Offset: estimates needed per junction, and in total
MIN_ESTIMATES = 3
# Shading: fraction of the overlap above background
MIN_SIGNAL = 0.03
# Shading: junction ratios needed per channel
MIN_JUNCTIONS = 3
# Shading: robust spread (1.4826 x MAD) of those ratios
MAX_SPREAD = 0.03
# Offset: plane pairs compared per candidate step, planes searched below the
# nominal step, columns trimmed off each side of the overlap, planes read around
# those compared
PLANE_PAIRS = 8
SEARCH_BELOW = 20
MARGIN = 32
PAD = 6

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
        idx = np.where((p != 0).mean(axis=0) > 0.5)[0]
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


def _phasecorr(a: np.ndarray, b: np.ndarray, maxshift: int = 12) -> Tuple[int, int]:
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
        return (ia, x0, x1) if x1 - x0 >= 200 else None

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
    lo = vals[max(0, k - 5)]
    hi = vals[min(len(vals) - 1, k + 5)]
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


def measure_shading(
    planes: Callable[[int, Sequence[int]], np.ndarray],
    plan: stitch.Plan,
) -> List[Dict[str, Any]]:
    """
    Measure the brightness ratio between consecutive slabs over their shared planes.

    Parameters
    ----------
    planes: Callable[[int, Sequence[int]], np.ndarray]
        Returns deskewed planes ``zs`` of slab k.
    plan: stitch.Plan
        Where each slab sits on the stitched Z axis.

    Returns
    -------
    info: List[Dict[str, Any]]
        Per junction, the ratio r such that slab k+1 reads r x slab k, and the
        fraction ``frac`` of the overlap with signal; ``ratio`` is None without
        enough signal.

    Notes
    -----
    Planes are smoothed with a 5 x 5 box. Pixels count when the mean of the two
    slabs is over 30 above the camera offset; they are selected on that mean, not
    on one slab, so the ratio is not attenuated by regression to the mean at this
    SNR.
    """
    info: List[Dict[str, Any]] = []
    for k in range(len(plan.slabs) - 1):
        n = plan.overlaps[k]
        if n <= 0:
            continue
        A, B = plan.slabs[k], plan.slabs[k + 1]
        ja = np.arange(A.hi - n + 1, A.hi + 1)
        jb = ja - plan.offsets[k]
        keep = (jb >= B.lo) & (jb <= B.hi)
        ja, jb = ja[keep], jb[keep]
        a, b = (
            ndi.uniform_filter(planes(i, zs).astype(np.float32), (1, 5, 5))[
                :, :, plan.x0 : plan.x1
            ]
            - stitch.CAMERA_OFFSET
            for i, zs in ((k, ja), (k + 1, jb))
        )
        m = 0.5 * (a + b) > 30.0
        if m.sum() < 5000:
            info.append(dict(junction=k, ratio=None, frac=None))
            continue
        r = float(b[m].sum() / a[m].sum())
        info.append(dict(junction=k, ratio=round(r, 5), frac=round(float(m.mean()), 4)))
    return info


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

    Notes
    -----
    An estimate counts if its correlation peak stands out (contrast >= 0.03) and is
    not at the edge of the search window. A junction with >= 3 such estimates takes
    their median; otherwise the median over all junctions; with fewer than 3 in
    total, the nominal step.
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


def decide_shading(ratios: List[Dict[str, Any]]) -> Tuple[float, str]:
    """
    Decide a channel's brightness ratio from its junction ratios.

    Parameters
    ----------
    ratios: List[Dict[str, Any]]
        The ``measure_shading`` results of the channel, each with ``ratio``
        and ``frac``.

    Returns
    -------
    decision: Tuple[float, str]
        The ratio and the reason for it.

    Notes
    -----
    The median ratio is applied when >= 3 junctions have signal in >= 3% of their
    overlap and they agree (robust spread <= 0.03); otherwise 1.0, i.e. no
    correction rather than a wrong one.
    """
    good = [r["ratio"] for r in ratios if r["ratio"] and (r["frac"] or 0) >= MIN_SIGNAL]
    if len(good) < MIN_JUNCTIONS:
        fr = [r["frac"] for r in ratios if r["frac"] is not None]
        return 1.0, (
            f"no correction: {len(good)} junctions with signal in >= "
            f"{MIN_SIGNAL:.0%} of the overlap (need {MIN_JUNCTIONS}); signal "
            f"fraction {min(fr, default=0):.3f}-{max(fr, default=0):.3f}"
        )
    med = float(np.median(good))
    spread = float(1.4826 * np.median(np.abs(np.array(good) - med)))
    if spread > MAX_SPREAD:
        return 1.0, (
            f"no correction: {len(good)} junction ratios disagree "
            f"(robust spread {spread:.3f} > {MAX_SPREAD})"
        )
    r = float(np.clip(med, 0.95, 1.05))
    return round(r, 4), (
        f"median of {len(good)} junction ratios "
        f"({min(good):.3f}-{max(good):.3f}, robust spread {spread:.3f})"
    )


def _planes_reader(
    paths: Sequence[str], channel: int, deskew: Dict[str, Any]
) -> Callable[[int, Sequence[int]], np.ndarray]:
    """
    Read the deskewed planes of one timepoint's slabs for one channel.

    Parameters
    ----------
    paths: Sequence[str]
        The timepoint's slab CZIs, in slab order. Each is read once.
    channel: int
        The channel to read.
    deskew: Dict[str, Any]
        Keyword arguments for ``deskew.deskew``.

    Returns
    -------
    planes: Callable[[int, Sequence[int]], np.ndarray]
        Returns the deskewed planes ``zs`` of slab ``k`` as a (len(zs), Y, X) stack.
    """
    raw: Dict[int, np.ndarray] = {}

    def planes(k: int, zs: Sequence[int]) -> np.ndarray:
        if k not in raw:
            raw[k] = (
                CziReader(paths[k]).get_image_dask_data("ZYX", C=channel).compute()
            )
        return deskew_module.deskew(raw[k], planes=zs, **deskew)[
            np.asarray(zs, dtype=int)
        ]

    return planes


def calibrate(
    image: types.PathLike,
    samples: int = 6,
    deskew_rows: str = "zen",
    angle: float = deskew_module.ANGLE,
    output: Optional[types.PathLike] = None,
    fs_kwargs: Dict[str, Any] = {},
) -> Dict[str, Any]:
    """
    Measure the slab offsets and per-channel shading of an acquisition.

    Parameters
    ----------
    image: types.PathLike
        Path to the folder holding the raw slab CZIs.
    samples: int
        Timepoints, spread over the run, to measure on. Default: 6
    deskew_rows: str
        The reader's ``deskew_rows``; use the same when stitching. Default: "zen"
    angle: float
        The reader's ``angle``; use the same when stitching. Default: 30
    output: Optional[types.PathLike]
        If given, the record is also written there as JSON. Default: None
    fs_kwargs: Dict[str, Any]
        Any specific keyword arguments to pass to the fsspec-created filesystem.
        Default: {}

    Returns
    -------
    record: Dict[str, Any]
        The calibration record. Pass it, or the file, to
        ``Reader(..., calibration=...)`` to stitch.

    Notes
    -----
    Two numbers change between acquisition protocols and cannot be read from the
    metadata: the step between slabs in deskewed planes (the nominal step can be
    1.5% off) and each channel's per-slab intensity ramp. Both are measured on a
    few timepoints and decided with fixed rules (see ``decide_offsets`` and
    ``decide_shading``), so no one has to look. Only the deskewed planes each
    measurement needs are computed, so a calibration costs a small fraction of
    deskewing the sample timepoints in full.
    """
    t0 = time.time()
    reader = Reader(
        image,
        deskew=True,
        deskew_rows=deskew_rows,
        angle=angle,
        fs_kwargs=fs_kwargs,
    )
    assert reader._deskew is not None
    files = reader._files  # the file index; reader.files would read every header
    channels = list(range(reader.dims.C))
    tps = sorted(files["timepoint"].unique().tolist())
    chosen = tps
    if len(tps) > samples:
        # spread evenly over the run, first and last included
        spread = np.round(np.linspace(0, len(tps) - 1, samples)).astype(int)
        chosen = [tps[i] for i in np.unique(spread)]
    px = reader.physical_pixel_sizes.X
    ums = files.loc[files["T"] == 0, "slab_um"].tolist()
    nominal = [(ums[k + 1] - ums[k]) / px for k in range(len(ums) - 1)]

    def slab_paths(tp: int) -> List[str]:
        return files.loc[files["timepoint"] == tp].sort_values("M")["path"].tolist()

    est: List[Dict[str, Any]] = []
    for tp in chosen:
        for ch in channels:
            planes = _planes_reader(slab_paths(tp), ch, reader._deskew)
            for j in range(len(ums) - 1):
                e = estimate_offset(
                    partial(planes, j),
                    partial(planes, j + 1),
                    reader.dims.Z,
                    nominal[j],
                )
                est.append(dict(tp=tp, junction=j, ch=ch, **e))
                log.info("tp%s junction %d ch%d: %s", tp, j, ch, e)
    offsets, off_why = decide_offsets(est, nominal)
    for w in off_why:
        log.info("offset %s", w)

    # shading at those offsets, measured the way the stitcher blends
    geom = stitch.probe(
        reader._raw_shape, px, reader._deskew["dz"], angle, reader._deskew["rows"]
    )
    plan = stitch.build_plan(
        [geom] * len(ums), offsets, width=reader.dims.X, height=reader.dims.Y
    )
    per: Dict[int, List[Dict[str, Any]]] = {ch: [] for ch in channels}
    for tp in chosen:
        for ch in channels:
            planes = _planes_reader(slab_paths(tp), ch, reader._deskew)
            per[ch] += [dict(tp=tp, **jj) for jj in measure_shading(planes, plan)]
    shading, sh_why = {}, {}
    for ch in channels:
        shading[ch], sh_why[ch] = decide_shading(per[ch])
        log.info("shading channel %d: %s (%s)", ch, shading[ch], sh_why[ch])

    record = dict(
        version=1,
        made=time.strftime("%Y-%m-%dT%H:%M:%S"),
        seconds=round(time.time() - t0, 1),
        source=str(image),
        deskew_rows=deskew_rows,
        angle=angle,
        sample_timepoints=chosen,
        channels=channels,
        voxel_um=px,
        nominal_offsets=[round(n, 2) for n in nominal],
        offsets=offsets,
        offsets_reason=off_why,
        shading={str(c): shading[c] for c in channels},
        shading_reason={str(c): sh_why[c] for c in channels},
        rules=dict(
            min_contrast=MIN_CONTRAST,
            min_estimates=MIN_ESTIMATES,
            min_signal=MIN_SIGNAL,
            min_junctions=MIN_JUNCTIONS,
            max_spread=MAX_SPREAD,
        ),
        offset_estimates=est,
        shading_estimates={str(c): per[c] for c in channels},
    )
    if output is not None:
        with open(output, "w") as f:
            json.dump(record, f, indent=1)
    return record
