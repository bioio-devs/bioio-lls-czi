#!/usr/bin/env python
# -*- coding: utf-8 -*-

from typing import Tuple

import numpy as np
import pytest

from bioio_lls_czi import deskew as D

PX = 0.14499219272808386
DZ = 0.3


def opencl_available() -> bool:
    try:
        D.deskew(np.full((4, 4, 4), 100, np.uint16), 1.0, 1.0, backend="opencl")
        return True
    except Exception:
        return False


needs_opencl = pytest.mark.skipif(
    not opencl_available(), reason="no OpenCL device able to build the kernel"
)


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


def test_single_voxel_lands_where_the_transform_says() -> None:
    nz, ny, nx = 20, 16, 6
    z_r, y_r, x_r = 7, 4, 2
    raw = np.full((nz, ny, nx), 100, np.uint16)
    raw[z_r, y_r, x_r] = 5000

    out = D.deskew(raw, px=1.0, dz=1.0, angle=30.0, workers=1)

    a, b, s, out_nz, out_nx = D.geometry(nz, ny, 1.0, 1.0, 30.0)
    assert out.shape == (out_nz, nx, out_nx)
    Zd, Yd, Xd = np.unravel_index(out.argmax(), out.shape)
    assert Yd == x_r
    assert Zd == round(((ny - 1) + D.YOFF - y_r) * s)
    assert abs(Xd - (nz * a + ny * b - a * z_r - b * y_r - D.XOFF)) <= 1


def test_coverage_is_a_wedge_and_blank_outside() -> None:
    raw = np.full((20, 16, 6), 100, np.uint16)
    out = D.deskew(raw, px=1.0, dz=1.0, workers=1)

    covered = out != 0
    assert covered.any() and not covered.all()
    assert (out[covered] == 100).all()
    # Within a plane the covered columns are one contiguous range, and that range
    # slides monotonically with z (the shear)
    starts = []
    for plane in covered[:, 0, :]:
        cols = np.flatnonzero(plane)
        if cols.size:
            assert np.array_equal(cols, np.arange(cols[0], cols[-1] + 1))
            starts.append(cols[0])
    assert len(starts) > 2
    assert starts == sorted(starts) or starts == sorted(starts, reverse=True)


def test_row_modes_differ_only_by_smoothing() -> None:
    rng = np.random.default_rng(0)
    raw = rng.integers(90, 400, (20, 16, 6)).astype(np.uint16)

    zen = D.deskew(raw, 1.0, 1.0, rows=D.ROWS["zen"], workers=1)
    all_rows = D.deskew(raw, 1.0, 1.0, rows=D.ROWS["all"], workers=1)

    assert zen.shape == all_rows.shape
    both = (zen != 0) & (all_rows != 0)
    assert both.sum() > 0.9 * (zen != 0).sum()
    assert all_rows[both].std() < zen[both].std()


def test_threaded_equals_serial() -> None:
    rng = np.random.default_rng(1)
    raw = rng.integers(90, 400, (20, 16, 6)).astype(np.uint16)
    np.testing.assert_array_equal(
        D.deskew(raw, 1.0, 1.0, workers=1), D.deskew(raw, 1.0, 1.0, workers=4)
    )


def test_columns_match_the_full_deskew() -> None:
    rng = np.random.default_rng(3)
    raw = rng.integers(90, 400, (20, 16, 6)).astype(np.uint16)
    raw[3, 5, 2] = 0  # a no-data sample exercises the mask path
    full = D.deskew(raw, 1.0, 1.0, rows=D.ROWS["all"], workers=1)
    part = D.deskew(raw, 1.0, 1.0, rows=D.ROWS["all"], workers=1, columns=(4, 21))
    np.testing.assert_array_equal(part, full[..., 4:21])


def test_unknown_backend() -> None:
    with pytest.raises(ValueError):
        D.deskew(np.zeros((4, 4, 4), np.uint16), 1.0, 1.0, backend="cuda")


@needs_opencl
@pytest.mark.parametrize("rows", ["zen", "all"])
def test_opencl_matches_numpy(rows: str) -> None:
    rng = np.random.default_rng(2)
    raw = rng.integers(90, 4000, (30, 24, 10)).astype(np.uint16)
    raw[3, 5, 2] = 0  # a no-data sample exercises the mask path

    cpu = D.deskew(raw, PX, DZ, rows=D.ROWS[rows], backend="numpy")
    gpu = D.deskew(raw, PX, DZ, rows=D.ROWS[rows], backend="opencl")
    gpu_columns = D.deskew(
        raw, PX, DZ, rows=D.ROWS[rows], backend="opencl", columns=(5, 40)
    )
    np.testing.assert_array_equal(gpu_columns, gpu[..., 5:40])

    diff = np.abs(cpu.astype(int) - gpu.astype(int))
    # Exact .5 ties may round differently; everything else is bit-identical
    assert diff.max() <= 1
    assert (diff != 0).mean() < 1e-3
