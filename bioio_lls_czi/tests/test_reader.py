import pathlib
from datetime import datetime, timedelta, timezone
from typing import Dict, Tuple

import numpy as np
import pytest
from bioio_base import exceptions
from bioio_czi import Reader as CziReader

from bioio_lls_czi import Reader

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
    reader = Reader(raw_folder)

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


def test_files_table_skips_incomplete_timepoints(
    raw_folder: pathlib.Path, slab_paths: Dict[Tuple[int, int], pathlib.Path]
) -> None:
    files = Reader(raw_folder).files

    assert list(files.columns) == [
        "T",
        "M",
        "timepoint",
        "slab_um",
        "path",
        "acquisition_time",
        "stage_x",
        "stage_y",
        "stage_z",
    ]
    # pylibCZIrw writes no acquisition time or hardware setting
    assert files["acquisition_time"].isna().all()
    assert len(files) == len(slab_paths)
    assert files["timepoint"].tolist() == [tp for tp in TIMEPOINTS for _ in SLAB_UMS]
    assert files["slab_um"].tolist() == list(SLAB_UMS) * len(TIMEPOINTS)
    for (t, m), path in slab_paths.items():
        row = files[(files["T"] == t) & (files["M"] == m)].iloc[0]
        assert pathlib.Path(row["path"]) == path


def test_pixels_match_bioio_czi(
    raw_folder: pathlib.Path, slab_paths: Dict[Tuple[int, int], pathlib.Path]
) -> None:
    reader = Reader(raw_folder)
    for (t, m), path in slab_paths.items():
        for c in range(N_CHANNELS):
            expected = CziReader(path).get_image_dask_data("ZYX", C=c).compute()
            np.testing.assert_array_equal(
                reader.get_image_data("ZYX", T=t, C=c, M=m), expected
            )
            np.testing.assert_array_equal(reader.dask_data[t, c, m].compute(), expected)


def test_unsupported_inputs(raw_folder: pathlib.Path, tmp_path: pathlib.Path) -> None:
    with pytest.raises(exceptions.UnsupportedFileFormatError):
        Reader(tmp_path)
    with pytest.raises(exceptions.UnsupportedFileFormatError):
        Reader(raw_folder / "notes.txt")
    with pytest.raises(FileNotFoundError):
        Reader(tmp_path / "missing")


def test_timepoint_intervals_divide_by_index_gap(
    raw_folder: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    times = {100: t0, 101: t0 + timedelta(seconds=10), 103: t0 + timedelta(seconds=30)}
    monkeypatch.setattr(Reader, "_times", property(lambda self: times))
    reader = Reader(raw_folder)

    assert reader._intervals == [10.0, 10.0]
    assert reader.time_interval == timedelta(seconds=10)
    assert reader.total_time_duration == timedelta(seconds=30)
