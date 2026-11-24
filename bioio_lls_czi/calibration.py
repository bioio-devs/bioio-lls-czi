#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Measure an acquisition's stitching calibration from its own data.

Two numbers change between acquisition protocols and cannot be read from the
metadata: the step between slabs in deskewed planes (the metadata's nominal step
was 1.5% off on 3500008842) and each channel's per-slab intensity ramp. Ported
from LLS-Deskew-Stitch calibrate.py: both are measured on a few timepoints spread
over the run and decided with fixed rules, so no one has to look.

  offset   per junction, image correlation of the overlap on every channel of every
           sample timepoint. An estimate counts if its correlation peak stands out
           (contrast >= 0.03) and is not at the edge of the search window. A
           junction with >= 3 such estimates takes their median; otherwise the
           median over all junctions; with fewer than 3 in total, the nominal step
           from the slab depths.
  shading  per channel, the stitcher's overlap ratio at those offsets, from
           junctions where >= 3% of the overlap has signal. Applied when >= 3
           junctions qualify and they agree (robust spread <= 0.03); otherwise 1.0,
           i.e. no correction rather than a wrong one.

Only the deskewed planes each measurement needs are computed, so a calibration
costs a small fraction of deskewing the sample timepoints in full.
"""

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

MIN_CONTRAST = 0.03  # offset: correlation peak above its surroundings
MIN_ESTIMATES = 3  # offset: per junction, and in total
MIN_SIGNAL = 0.03  # shading: fraction of the overlap above background
MIN_JUNCTIONS = 3  # shading: junction ratios needed per channel
MAX_SPREAD = 0.03  # shading: robust spread (1.4826 x MAD) of those ratios

PlaneReader = Callable[[Sequence[int]], np.ndarray]

###############################################################################


def _bin2(v: np.ndarray) -> np.ndarray:
    h, w = v.shape[1] // 2 * 2, v.shape[2] // 2 * 2
    v = v[:, :h, :w]
    return 0.25 * (
        v[:, 0::2, 0::2] + v[:, 1::2, 0::2] + v[:, 0::2, 1::2] + v[:, 1::2, 1::2]
    )


def _valid_cols(v: np.ndarray) -> List[Tuple[int, int]]:
    out = []
    for p in v:
        idx = np.where((p != 0).mean(axis=0) > 0.5)[0]
        out.append((int(idx[0]), int(idx[-1]) + 1) if idx.size else (0, 0))
    return out


def _dog(
    v: np.ndarray,
    s1: Tuple[float, float, float] = (1.0, 1.5, 1.5),
    s2: Tuple[float, float, float] = (3.0, 5.0, 5.0),
) -> np.ndarray:
    return ndi.gaussian_filter(v, s1) - ndi.gaussian_filter(v, s2)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def _phasecorr(a: np.ndarray, b: np.ndarray, maxshift: int = 12) -> Tuple[int, int]:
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
    K: int = 8,
    below: int = 20,
    margin: int = 32,
    pad: int = 6,
) -> Dict[str, Any]:
    """
    Step between two consecutive deskewed slabs, in planes: plane j of B shows what
    plane j + s of A shows. Searched from ``below`` planes under the nominal step up
    to where K plane pairs still overlap. ``planes_a(zs)`` returns the deskewed
    planes ``zs`` of the lower slab as a (len(zs), Y, X) stack, ``planes_b`` those
    of the upper one.
    """
    smin, smax = int(round(nominal)) - below, nz - 1 - K
    zb = np.arange(1, 1 + K + pad)
    za = np.arange(max(1, smin + 1 - pad), nz)
    A = _bin2(planes_a(za).astype(np.float32))
    B = _bin2(planes_b(zb).astype(np.float32))
    vA, vB = _valid_cols(A), _valid_cols(B)
    Af, Bf = _dog(A), _dog(B)

    def window(ia_: int, ib_: int) -> Tuple[int, int]:
        x0 = max(vA[ia_][0], vB[ib_][0]) + margin
        x1 = min(vA[ia_][1], vB[ib_][1]) - margin
        return x0, x1

    def score(s: int, dy: int = 0, dx: int = 0) -> float:
        sc = []
        for j in range(1, K + 1):
            wa = np.where(za == j + s)[0]
            wb = np.where(zb == j)[0]
            if not (wa.size and wb.size):
                continue
            a_, b_ = int(wa[0]), int(wb[0])
            x0, x1 = window(a_, b_)
            if x1 - x0 < 200:
                continue
            a = Af[a_][:, x0:x1]
            b = Bf[b_][:, x0:x1]
            if dy or dx:
                b = np.roll(np.roll(b, dy, 0), dx, 1)
            sc.append(_ncc(a, b))
        return float(np.mean(sc)) if sc else -1.0

    ss = list(range(smin, smax + 1))
    vals = np.array([score(s) for s in ss])
    k = int(np.argmax(vals))
    # one global XY shift at the best step, then rescore
    wa = np.where(za == 1 + ss[k])[0]
    wb = np.where(zb == 1)[0]
    dy = dx = 0
    if wa.size and wb.size:
        x0, x1 = window(int(wa[0]), int(wb[0]))
        if x1 - x0 >= 200:
            dy, dx = _phasecorr(Af[int(wa[0])][:, x0:x1], Bf[int(wb[0])][:, x0:x1])
    if dy or dx:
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
    thr: float = 30.0,
    smooth: int = 5,
) -> List[Dict[str, Any]]:
    """
    Per junction, the ratio r such that slab k+1 reads r x slab k over their shared
    planes. ``planes(k, zs)`` returns deskewed planes ``zs`` of slab k. Pixels are
    selected on the mean of the two slabs, not on one of them, so the ratio is not
    attenuated by regression to the mean at this SNR.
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
        if not len(ja):
            continue
        a = ndi.uniform_filter(planes(k, ja).astype(np.float32), (1, smooth, smooth))
        b = ndi.uniform_filter(
            planes(k + 1, jb).astype(np.float32), (1, smooth, smooth)
        )
        a = a[:, :, plan.x0 : plan.x1] - stitch.CAMERA_OFFSET
        b = b[:, :, plan.x0 : plan.x1] - stitch.CAMERA_OFFSET
        m = 0.5 * (a + b) > thr
        if m.sum() < 5000:
            info.append(dict(junction=k, ratio=None, frac=None, reason="no signal"))
            continue
        r = float(b[m].sum() / a[m].sum())
        info.append(dict(junction=k, ratio=round(r, 5), frac=round(float(m.mean()), 4)))
    return info


def decide_offsets(
    est: List[Dict[str, Any]], nominal: Sequence[float]
) -> Tuple[List[int], List[str]]:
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


def sample(tps: Sequence[int], n: int) -> List[int]:
    """n timepoints spread evenly over the run, first and last included."""
    if len(tps) <= n:
        return list(tps)
    idx = np.unique(np.round(np.linspace(0, len(tps) - 1, n)).astype(int))
    return [tps[i] for i in idx]


class _DeskewedPlanes:
    """
    Deskewed planes of one timepoint's slabs, one channel, computed on demand from
    the raw slabs (read once each) with ``deskew(planes=...)``.
    """

    def __init__(self, paths: Sequence[str], channel: int, deskew: Dict[str, Any]):
        self._paths = list(paths)
        self._channel = channel
        self._deskew = dict(deskew, workers=None)
        self._raw: Dict[int, np.ndarray] = {}

    def __call__(self, k: int, zs: Sequence[int]) -> np.ndarray:
        if k not in self._raw:
            self._raw[k] = (
                CziReader(self._paths[k])
                .get_image_dask_data("ZYX", C=self._channel)
                .compute()
            )
        out = deskew_module.deskew(self._raw[k], planes=zs, **self._deskew)
        return out[np.asarray(zs, dtype=int)]


def calibrate(
    image: types.PathLike,
    samples: int = 6,
    deskew_rows: str = "zen",
    angle: float = deskew_module.ANGLE,
    backend: str = "numpy",
    output: Optional[types.PathLike] = None,
    fs_kwargs: Dict[str, Any] = {},
) -> Dict[str, Any]:
    """
    Measure the slab offsets and per-channel shading of the acquisition in folder
    ``image`` on ``samples`` timepoints spread over the run.

    Returns the calibration record and, when ``output`` is given, writes it there
    as JSON. Pass the record (or the file) to ``Reader(..., calibration=...)`` to
    stitch. ``deskew_rows``, ``angle`` and ``backend`` are the reader's deskew
    settings; use the same ones when stitching.
    """
    t0 = time.time()
    reader = Reader(
        image,
        deskew=True,
        deskew_rows=deskew_rows,
        angle=angle,
        backend=backend,
        fs_kwargs=fs_kwargs,
    )
    assert reader._deskew is not None
    files = reader._files  # the file index; reader.files would read every header
    channels = list(range(reader.dims.C))
    tps = sorted(files["timepoint"].unique().tolist())
    chosen = sample(tps, samples)
    px = reader.physical_pixel_sizes.X
    ums = files.loc[files["T"] == 0, "slab_um"].tolist()
    nominal = [(ums[k + 1] - ums[k]) / px for k in range(len(ums) - 1)]
    nz = reader.dims.Z

    def slab_paths(tp: int) -> List[str]:
        return files.loc[files["timepoint"] == tp].sort_values("M")["path"].tolist()

    est: List[Dict[str, Any]] = []
    for tp in chosen:
        for ch in channels:
            planes = _DeskewedPlanes(slab_paths(tp), ch, reader._deskew)
            for j in range(len(ums) - 1):
                e = estimate_offset(
                    partial(planes, j), partial(planes, j + 1), nz, nominal[j]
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
            planes = _DeskewedPlanes(slab_paths(tp), ch, reader._deskew)
            for jj in measure_shading(planes, plan):
                per[ch].append(
                    dict(
                        tp=tp,
                        junction=jj["junction"],
                        ratio=jj["ratio"],
                        frac=jj["frac"],
                    )
                )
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
