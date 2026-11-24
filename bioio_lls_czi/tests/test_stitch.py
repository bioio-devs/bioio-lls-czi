#!/usr/bin/env python
# -*- coding: utf-8 -*-

from typing import Tuple

import numpy as np
import pytest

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
    plan = S.build_plan([g] * 4, offsets, width=nx, height=ny, camera_offset=100.0)
    assert (plan.nz, plan.ny, plan.x1 - plan.x0) == expected
    assert all(o > 0 for o in plan.overlaps)


def test_plan_rejects_gaps() -> None:
    g = S.SlabGeometry(nz=10, lo=1, hi=9, cx0=0.0, cx1=20.0, cslope=0.0)
    with pytest.raises(RuntimeError, match="do not meet"):
        S.build_plan([g, g], [12], width=20, height=4, camera_offset=100.0)


def _small_plan() -> S.Plan:
    g = S.SlabGeometry(nz=10, lo=1, hi=9, cx0=2.0, cx1=18.0, cslope=0.5)
    return S.build_plan([g, g, g], [6, 6], width=20, height=4, camera_offset=100.0)


def test_stitch_covers_every_plane_from_the_slabs_that_reach_it() -> None:
    plan = _small_plan()
    width = plan.x1 - plan.x0
    slabs = [np.full((10, plan.ny, width), 1000 + 10 * k, np.uint16) for k in range(3)]

    stitched = S.stitch(lambda k: slabs[k], plan, r=1.0)
    assert (stitched > 0).all()
    # the first and last planes come from the bottom and top slabs alone
    assert (stitched[0] == 1000).all()
    assert (stitched[-1] == 1020).all()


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
