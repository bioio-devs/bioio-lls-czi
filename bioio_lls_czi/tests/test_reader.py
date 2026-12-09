import pathlib
from typing import Any, Dict, Tuple

import numpy as np
import pytest
from bioio import BioImage
from bioio_base import exceptions
from bioio_czi import Reader as CziReader
from fsspec.implementations.local import LocalFileSystem

from bioio_lls_czi import Reader
from bioio_lls_czi import deskew as deskew_module
from bioio_lls_czi import reader as lls_reader

from .conftest import (
    CHANNEL_NAMES,
    DZ_UM,
    N_CHANNELS,
    PX_UM,
    SLAB_SHAPE,
    SLAB_UMS,
    TIMEPOINTS,
)


def test_dims_and_metadata(raw_folder: pathlib.Path) -> None:
    reader = Reader(raw_folder, deskew=False)

    assert reader.scenes == ("Image:0",)
    assert reader.dims.order == "TCMZYX"
    assert reader.shape == (len(TIMEPOINTS), N_CHANNELS, len(SLAB_UMS)) + SLAB_SHAPE
    assert reader.dtype == np.uint16
    assert reader.channel_names == list(CHANNEL_NAMES)
    assert reader.physical_pixel_sizes.Z == pytest.approx(DZ_UM)
    assert reader.physical_pixel_sizes.Y == pytest.approx(PX_UM)
    assert reader.physical_pixel_sizes.X == pytest.approx(PX_UM)
    assert reader.metadata.tag == "ImageDocument"
    assert reader.xarray_dask_data.dims == ("T", "C", "M", "Z", "Y", "X")
    assert list(reader.xarray_dask_data.coords["C"].values) == list(CHANNEL_NAMES)


def test_discover_skips_incomplete_timepoints(
    raw_folder: pathlib.Path, slab_paths: Dict[Tuple[int, int], pathlib.Path]
) -> None:
    files = lls_reader._discover(LocalFileSystem(), str(raw_folder))

    assert list(files.columns) == ["T", "M", "timepoint", "slab_um", "path"]
    assert len(files) == len(slab_paths)
    assert files["timepoint"].tolist() == [tp for tp in TIMEPOINTS for _ in SLAB_UMS]
    assert files["slab_um"].tolist() == list(SLAB_UMS) * len(TIMEPOINTS)
    for (t, m), path in slab_paths.items():
        row = files[(files["T"] == t) & (files["M"] == m)].iloc[0]
        assert pathlib.Path(row["path"]) == path


def test_pixels_match_bioio_czi(
    raw_folder: pathlib.Path, slab_paths: Dict[Tuple[int, int], pathlib.Path]
) -> None:
    reader = Reader(raw_folder, deskew=False)
    for (t, m), path in slab_paths.items():
        for c in range(N_CHANNELS):
            expected = CziReader(path).get_image_dask_data("ZYX", C=c).compute()
            np.testing.assert_array_equal(
                reader.get_image_data("ZYX", T=t, C=c, M=m), expected
            )
            np.testing.assert_array_equal(reader.dask_data[t, c, m].compute(), expected)


def test_indexed_read_selections(
    raw_folder: pathlib.Path, slab_paths: Dict[Tuple[int, int], pathlib.Path]
) -> None:
    reader = Reader(raw_folder, deskew=False)
    full = reader.dask_data.compute()

    np.testing.assert_array_equal(
        reader.get_image_data("MZYX", T=1, C=0, Z=slice(1, 3), X=[0, 5]),
        full[1, 0, :, 1:3][..., [0, 5]],
    )
    np.testing.assert_array_equal(
        reader.get_image_data("TCMZYX", T=[1, 0], M=(0, 2)),
        full[[1, 0]][:, :, [0, 2]],
    )
    assert (
        reader.get_image_data("TZYX", T=slice(0, 0), C=1, M=1).shape
        == (0,) + SLAB_SHAPE
    )


def test_construction_and_indexed_read_touch_only_needed_slabs(
    raw_folder: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads = []
    real_read = lls_reader._read_slab_channel

    def counting_read(path: str, channel: int, deskew: Any) -> np.ndarray:
        reads.append((pathlib.Path(path).name, channel))
        return real_read(path, channel, deskew)

    monkeypatch.setattr(lls_reader, "_read_slab_channel", counting_read)

    reader = Reader(raw_folder)
    reader.dims, reader.shape, reader.physical_pixel_sizes
    reader.xarray_dask_data
    assert reads == []

    reader.get_image_data("ZYX", T=1, C=1, M=2)
    assert len(reads) == 1

    reads.clear()
    reader.get_image_dask_data("MZYX", T=0, C=0).compute()
    assert len(reads) == len(SLAB_UMS)
    assert {c for _, c in reads} == {0}


def test_unsupported_inputs(raw_folder: pathlib.Path, tmp_path: pathlib.Path) -> None:
    with pytest.raises(exceptions.UnsupportedFileFormatError):
        Reader(tmp_path)
    with pytest.raises(exceptions.UnsupportedFileFormatError):
        Reader(raw_folder / "notes.txt")
    with pytest.raises(FileNotFoundError):
        Reader(tmp_path / "missing")


def test_bioimage_detects_folder(raw_folder: pathlib.Path) -> None:
    img = BioImage(raw_folder, deskew=False)

    assert isinstance(img.reader, Reader)
    # No stitching in raw mode, so BioImage falls back to the unstitched tiles in
    # its own standard order
    assert img.dims.order == "MTCZYX"
    assert img.dims.shape == (len(SLAB_UMS), len(TIMEPOINTS), N_CHANNELS) + SLAB_SHAPE
    np.testing.assert_array_equal(
        img.get_image_dask_data("ZYX", T=0, C=1, M=0).compute(),
        img.reader.get_image_data("ZYX", T=0, C=1, M=0),
    )


def test_deskew_mode_geometry(raw_folder: pathlib.Path) -> None:
    reader = Reader(raw_folder, deskew=True)

    expected_slab = deskew_module.deskewed_shape(SLAB_SHAPE, PX_UM, DZ_UM)
    assert expected_slab != SLAB_SHAPE
    assert reader.dims.order == "TCMZYX"
    assert reader.shape == (len(TIMEPOINTS), N_CHANNELS, len(SLAB_UMS)) + expected_slab
    assert reader.physical_pixel_sizes == pytest.approx((PX_UM, PX_UM, PX_UM))
    assert reader.xarray_dask_data.shape == reader.shape
    assert reader.channel_names == list(CHANNEL_NAMES)


@pytest.mark.parametrize("deskew_rows", ["zen", "all"])
def test_deskew_mode_pixels(
    raw_folder: pathlib.Path,
    slab_paths: Dict[Tuple[int, int], pathlib.Path],
    deskew_rows: str,
) -> None:
    reader = Reader(raw_folder, deskew=True, deskew_rows=deskew_rows)
    t, m, c = 1, 2, 1
    raw = CziReader(slab_paths[(t, m)]).get_image_dask_data("ZYX", C=c).compute()
    expected = deskew_module.deskew(
        raw, PX_UM, DZ_UM, rows=deskew_module.ROWS[deskew_rows]
    )

    np.testing.assert_array_equal(reader.get_image_data("ZYX", T=t, C=c, M=m), expected)
    np.testing.assert_array_equal(reader.dask_data[t, c, m].compute(), expected)
    np.testing.assert_array_equal(
        reader.get_image_data("YX", T=t, C=c, M=m, Z=1), expected[1]
    )


def test_bad_deskew_kwargs(raw_folder: pathlib.Path) -> None:
    with pytest.raises(ValueError):
        Reader(raw_folder, deskew=True, deskew_rows="some")
