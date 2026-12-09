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
