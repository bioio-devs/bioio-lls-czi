#!/usr/bin/env python
# -*- coding: utf-8 -*-

from typing import Tuple

import numpy as np
import pytest

from bioio_lls_czi import calibration as C
from bioio_lls_czi import deskew as D
from bioio_lls_czi import stitch as S

PX = 0.14499219272808386
DZ = 0.3


def test_probe_matches_production_geometry() -> None:
    # 3500008842: one blank plane at the start, 2295 columns wide
    g = S.probe((900, 500, 1400), PX, DZ, 30.0, D.ROWS["all"])
    assert g.nz == 250
    assert g.lo == 1
    assert g.hi == 249
    assert 0 <= g.cx0 < 5
    # the wedge slides by cos/sin = cot(30 deg) columns per deskewed plane
    assert g.cslope == pytest.approx(1 / np.tan(np.deg2rad(30.0)), abs=0.05)


@pytest.mark.parametrize(
    "raw_shape, offsets, expected",
    [
        ((900, 500, 1400), (234, 234, 234), (951, 1400, 1428)),  # 3500008842
        ((800, 500, 1200), (235, 237, 237), (958, 1200, 1221)),  # 3500009582
    ],
)
def test_plan_matches_production_shapes(
    raw_shape: Tuple[int, int, int], offsets: Tuple[int, ...], expected: Tuple[int, ...]
) -> None:
    g = S.probe(raw_shape, PX, DZ, 30.0, D.ROWS["all"])
    nz, ny, nx = D.deskewed_shape(raw_shape, PX, DZ)
    plan = S.build_plan([g] * 4, offsets, width=nx, height=ny)
    assert (plan.nz, plan.ny, plan.x1 - plan.x0) == expected
    assert all(o > 0 for o in plan.overlaps)


def test_plan_rejects_gaps() -> None:
    g = S.SlabGeometry(nz=10, lo=1, hi=9, cx0=0.0, cx1=20.0, cslope=0.0)
    with pytest.raises(RuntimeError, match="do not meet"):
        S.build_plan([g, g], [12], width=20, height=4)


def _small_plan() -> S.Plan:
    g = S.SlabGeometry(nz=10, lo=1, hi=9, cx0=2.0, cx1=18.0, cslope=0.5)
    return S.build_plan([g, g, g], [6, 6], width=20, height=4)


def test_contributions_cover_every_plane() -> None:
    plan = _small_plan()
    contrib = S.contributions(plan)
    assert len(contrib) == plan.nz
    for items in contrib:
        live = [w for _, _, w in items if w > 0]
        assert live and all(0 < w <= 1.0 for w in live)
    # the first and last planes come from the bottom and top slabs alone
    assert [k for k, _, _ in contrib[0]] == [0]
    assert [k for k, _, _ in contrib[-1]] == [len(plan.slabs) - 1]


def test_blend_constant_slabs_is_constant_and_rounding_modes_differ() -> None:
    plan = _small_plan()
    width = plan.x1 - plan.x0
    slabs = [np.full((10, plan.ny, width), 1000 + 10 * k, np.uint16) for k in range(3)]

    stitched = S.stitch(lambda k: slabs[k], plan, r=1.0)
    assert stitched.shape == (plan.nz, plan.ny, plan.x1 - plan.x0)
    assert stitched.min() >= 1000 and stitched.max() <= 1020

    # with a shading ramp the gain makes fractional values: trunc floors, rint rounds
    trunc = S.stitch(lambda k: slabs[k], plan, r=1.013, rounding="trunc")
    rint = S.stitch(lambda k: slabs[k], plan, r=1.013, rounding="rint")
    assert (rint.astype(int) - trunc.astype(int)).max() == 1
    assert (rint >= trunc).all()


def test_stitch_releases_slabs_after_their_last_plane() -> None:
    plan = _small_plan()
    loads = []

    def load(k: int) -> np.ndarray:
        loads.append(k)
        return np.full((10, plan.ny, plan.x1 - plan.x0), 500, np.uint16)

    S.stitch(load, plan, r=1.0)
    assert loads == [0, 1, 2]


def test_calibration_record_parsing() -> None:
    cal = S.Calibration.from_dict(
        {"offsets": [235, 237, 237], "shading": {"0": 1.0, "1": 0.9892}}
    )
    assert cal.offsets == (235, 237, 237)
    assert cal.shading == {0: 1.0, 1: 0.9892}
    with pytest.raises(ValueError):
        S.Calibration.from_dict({"shading": {}})


def test_estimate_offset_recovers_a_known_shift() -> None:
    rng = np.random.default_rng(0)
    nz, shift = 60, 37
    texture = rng.normal(0, 40, (nz + 20, 64, 600))
    texture = C.ndi.gaussian_filter(texture, (0.8, 1.5, 1.5))
    A = (100 + np.abs(texture[:nz]) * 8).astype(np.uint16)
    B = (100 + np.abs(texture[shift : shift + nz]) * 8).astype(np.uint16)

    e = C.estimate_offset(lambda zs: A[list(zs)], lambda zs: B[list(zs)], nz, 40.0)
    assert e["s"] == shift
    assert abs(e["s_sub"] - shift) < 0.5
    assert e["contrast"] >= C.MIN_CONTRAST
    assert not e["edge"]


def test_offset_rules() -> None:
    good = [dict(junction=0, s_sub=234.6, contrast=0.05, edge=False)] * 3
    bad = [dict(junction=1, s_sub=200.0, contrast=0.01, edge=False)] * 3
    offsets, why = C.decide_offsets(good + bad, [237.5, 237.5])
    assert offsets == [235, 235]
    assert "median of 3 estimates" in why[0]
    assert "median of all 3" in why[1]
    assert C.decide_offsets(bad, [237.5, 237.5])[0] == [238, 238]


def test_shading_rules() -> None:
    agree = [dict(ratio=0.99, frac=0.06)] * 3
    assert C.decide_shading(agree) == (0.99, C.decide_shading(agree)[1])
    assert C.decide_shading([dict(ratio=0.99, frac=0.01)] * 3)[0] == 1.0
    disagree = [
        dict(ratio=0.90, frac=0.06),
        dict(ratio=1.0, frac=0.06),
        dict(ratio=1.1, frac=0.06),
    ]
    assert C.decide_shading(disagree)[0] == 1.0
    assert C.sample(list(range(100, 638)), 6) == [100, 207, 315, 422, 530, 637]
