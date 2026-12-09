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
