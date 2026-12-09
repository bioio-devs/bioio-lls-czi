from typing import Tuple

import pytest

from bioio_lls_czi import deskew as D

PX = 0.14499219272808386
DZ = 0.3


@pytest.mark.parametrize(
    "raw_shape, expected",
    [
        ((900, 500, 1400), (250, 1400, 2295)),  # 3500008842
        ((800, 500, 1200), (250, 1200, 2088)),  # 3500009582
    ],
)
def test_deskewed_shape_matches_zen(
    raw_shape: Tuple[int, int, int], expected: Tuple[int, int, int]
) -> None:
    assert D.deskewed_shape(raw_shape, PX, DZ) == expected
