import json
import pathlib
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Tuple

import fsspec
import numpy as np
import pytest
from bioio import BioImage
from bioio_base import exceptions
from bioio_base import reader as base_reader
from bioio_czi import Reader as CziReader

from bioio_lls_czi import Reader
from bioio_lls_czi import deskew as deskew_module
from bioio_lls_czi import reader as lls_reader
from bioio_lls_czi import stitch as stitch_module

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
    reader.dims, reader.shape, reader.files, reader.physical_pixel_sizes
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


def test_s3_https_url_is_read_as_s3(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = {}

    def fake_pathlike_to_fs(image: Any, **kwargs: Any) -> Any:
        seen["image"] = image
        seen["fs_kwargs"] = kwargs["fs_kwargs"]
        raise RuntimeError("stop")

    monkeypatch.setattr(lls_reader.io_utils, "pathlike_to_fs", fake_pathlike_to_fs)

    with pytest.raises(RuntimeError, match="stop"):
        Reader("https://s3.us-west-2.amazonaws.com/some-bucket/some/key")

    assert seen["image"] == "s3://some-bucket/some/key"
    assert seen["fs_kwargs"] == {"anon": True}


def test_s3_https_folder_reads_slabs_over_https(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fs = fsspec.filesystem("memory")
    for slab, um in enumerate(SLAB_UMS):
        fs.touch(f"/lls/sample_TP100{slab}_{um:.3f}um.czi")
    monkeypatch.setattr(
        lls_reader.io_utils, "pathlike_to_fs", lambda *args, **kwargs: (fs, "/lls")
    )

    def stop(path: str) -> None:
        raise RuntimeError(path)

    monkeypatch.setattr(lls_reader, "CziReader", stop)

    with pytest.raises(RuntimeError) as first_slab:
        Reader("https://s3.us-west-2.amazonaws.com/some-bucket/lls/")

    assert str(first_slab.value) == (
        "https://s3.us-west-2.amazonaws.com/some-bucket/lls/sample_TP1000_0.000um.czi"
    )


def test_is_supported_image_reads_s3_https_url_as_s3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = {}

    def fake_pathlike_to_fs(image: Any, **kwargs: Any) -> Any:
        seen["image"] = image
        seen["fs_kwargs"] = kwargs["fs_kwargs"]
        raise RuntimeError("stop")

    monkeypatch.setattr(base_reader, "pathlike_to_fs", fake_pathlike_to_fs)

    with pytest.raises(RuntimeError, match="stop"):
        Reader.is_supported_image("https://s3.us-west-2.amazonaws.com/b/some/key")

    assert seen["image"] == "s3://b/some/key"
    assert seen["fs_kwargs"] == {"anon": True}


@pytest.mark.parametrize("url", ["https://example.com/some/folder", "http://host/x"])
def test_non_s3_http_url_is_unsupported(url: str) -> None:
    with pytest.raises(exceptions.UnsupportedFileFormatError):
        Reader(url)
    with pytest.raises(exceptions.UnsupportedFileFormatError):
        Reader.is_supported_image(url)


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
    with pytest.raises(ValueError):
        Reader(raw_folder, deskew=True, backend="cuda")


def _calibration(offsets: list) -> dict:
    return {"offsets": offsets, "shading": {"0": 1.0, "1": 0.99}}


def _stitch_offsets() -> list:
    geometry = stitch_module.probe(
        SLAB_SHAPE, PX_UM, DZ_UM, deskew_module.ANGLE, deskew_module.ROWS["zen"]
    )
    return [geometry.hi - geometry.lo] * (len(SLAB_UMS) - 1)


def test_stitched_mosaic_matches_manual_stitch(raw_folder: pathlib.Path) -> None:
    reader = Reader(
        raw_folder, deskew=True, calibration=_calibration(_stitch_offsets())
    )
    plan = reader.plan
    mosaic = reader.mosaic_xarray_dask_data

    assert mosaic.dims == ("T", "C", "Z", "Y", "X")
    assert mosaic.shape == (
        len(TIMEPOINTS),
        N_CHANNELS,
        plan.nz,
        plan.ny,
        plan.x1 - plan.x0,
    )
    assert mosaic.data.chunksize == (1, 1) + mosaic.shape[2:]
    assert list(mosaic.coords["C"].values) == list(CHANNEL_NAMES)

    t, c = 1, 1
    slabs = [reader.get_image_data("ZYX", T=t, C=c, M=m) for m in range(len(SLAB_UMS))]
    expected = stitch_module.stitch(
        lambda k: slabs[k][..., plan.x0 : plan.x1], plan, r=0.99
    )
    np.testing.assert_array_equal(mosaic.data[t, c].compute(), expected)
    assert expected.any()


def test_stitching_through_bioimage(
    raw_folder: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    calibration_file = tmp_path / "calibration.json"
    calibration_file.write_text(json.dumps(_calibration(_stitch_offsets())))
    img = BioImage(raw_folder, deskew=True, calibration=calibration_file)

    assert img.dims.order == "TCZYX"
    assert img.reader.plan.nz == img.dims.Z
    np.testing.assert_array_equal(
        img.get_image_data("ZYX", T=0, C=1),
        img.reader.mosaic_dask_data[0, 1].compute(),
    )
    assert img.physical_pixel_sizes == pytest.approx((PX_UM, PX_UM, PX_UM))


def test_stitching_without_calibration_uses_nominal_offsets(
    raw_folder: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    offsets = _stitch_offsets()
    reader = Reader(raw_folder, deskew=True)
    # The synthetic slabs are far thinner than their file-name depths imply
    reader._files["slab_um"] = reader._files["M"] * offsets[0] * PX_UM

    assert list(reader.plan.offsets) == offsets
    assert "No calibration" in caplog.text
    np.testing.assert_array_equal(
        reader.mosaic_dask_data[0, 0].compute(),
        Reader(raw_folder, deskew=True, calibration={"offsets": offsets})
        .mosaic_dask_data[0, 0]
        .compute(),
    )
    assert reader._processing()["Stitch.OffsetSource"].startswith("nominal")


def test_mosaic_tile_positions(raw_folder: pathlib.Path) -> None:
    reader = Reader(raw_folder)

    assert reader.get_mosaic_tile_positions() == [(0, 0)] * len(SLAB_UMS)
    assert reader.get_mosaic_tile_position(1) == (0, 0)
    with pytest.raises(IndexError):
        reader.get_mosaic_tile_position(len(SLAB_UMS))


def test_stitching_requires_deskew(raw_folder: pathlib.Path) -> None:
    with pytest.raises(NotImplementedError):
        Reader(
            raw_folder, deskew=False, calibration=_calibration(_stitch_offsets())
        ).plan
    with pytest.raises(ValueError, match="offsets"):
        Reader(raw_folder, deskew=True, calibration=_calibration([1]))
    with pytest.raises(ValueError):
        Reader(raw_folder, rounding="floor")
    # Raw mode plus reconstruct_mosaic falls back to the unstitched tiles in bioio
    assert BioImage(raw_folder, deskew=False).dims.order == "MTCZYX"


def test_timepoint_intervals_divide_by_index_gap(
    raw_folder: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    times = {100: t0, 101: t0 + timedelta(seconds=10), 103: t0 + timedelta(seconds=30)}
    monkeypatch.setattr(Reader, "_times", property(lambda self: times))
    reader = Reader(raw_folder, deskew=False)

    assert reader._intervals == [10.0, 10.0]
    assert reader.time_interval == timedelta(seconds=10)
    assert reader.total_time_duration == timedelta(seconds=30)
    assert reader.standard_metadata.imaging_datetime == t0
    keys = {
        m.k: m.value
        for m in reader.ome_metadata.structured_annotations.map_annotations[0].value.ms
    }
    assert keys["MeasuredIntervalMeanSeconds"] == "10.0000"
    assert keys["MeasuredIntervalN"] == "2"
    assert keys["TimeOrigin"] == t0.isoformat()


def test_metadata_surfaces_unstitched(raw_folder: pathlib.Path) -> None:
    reader = Reader(raw_folder, deskew=False)

    assert reader.file_metadata(T=1, M=2).tag == "ImageDocument"
    assert reader.time_interval is None and reader.total_time_duration is None

    ome = reader.ome_metadata
    assert [im.id for im in ome.images] == [f"Image:{k}" for k in range(len(SLAB_UMS))]
    px = ome.images[0].pixels
    assert (px.size_t, px.size_c, px.size_z, px.size_y, px.size_x) == reader.shape[
        :2
    ] + reader.shape[3:]
    assert px.physical_size_z == pytest.approx(DZ_UM)
    assert [c.name for c in px.channels] == list(CHANNEL_NAMES)
    assert len(px.planes) == len(TIMEPOINTS)
    keys = {
        m.k: m.value for m in ome.structured_annotations.map_annotations[0].value.ms
    }
    assert keys["Deskew"].startswith("none") and "Stitch.Offsets" not in keys
    assert keys["Source.TP101.Slab2"].endswith(".czi")

    std = reader.standard_metadata
    assert std.dimensions_present == "TCMZYX" and std.image_size_z == reader.dims.Z
    assert std.timelapse_interval is None


def test_metadata_surfaces_stitched(raw_folder: pathlib.Path) -> None:
    reader = Reader(
        raw_folder, deskew=True, calibration=_calibration(_stitch_offsets())
    )
    plan = reader.plan

    ome = reader.ome_metadata
    assert len(ome.images) == 1
    px = ome.images[0].pixels
    assert (px.size_z, px.size_y, px.size_x) == (plan.nz, plan.ny, plan.x1 - plan.x0)
    assert len(px.planes) == len(TIMEPOINTS) * len(SLAB_UMS)
    firsts = [plan.z0[k] + plan.slabs[k].lo - plan.zmin for k in range(len(SLAB_UMS))]
    assert sorted({p.the_z for p in px.planes}) == sorted(set(firsts))
    keys = {
        m.k: m.value for m in ome.structured_annotations.map_annotations[0].value.ms
    }
    assert keys["Stitch.Offsets"] == ",".join(str(o) for o in plan.offsets)
    assert keys["Stitch.OffsetSource"] == "calibration"
    assert keys["Stitch.Rounding"] == "trunc"

    assert keys["Stitch.Shading"] == "C0=1.0000,C1=0.9900"

    std = reader.standard_metadata
    assert std.dimensions_present == "TCZYX"
    assert (std.image_size_z, std.image_size_y, std.image_size_x) == (
        plan.nz,
        plan.ny,
        plan.x1 - plan.x0,
    )
