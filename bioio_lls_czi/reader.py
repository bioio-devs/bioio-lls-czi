#!/usr/bin/env python
# -*- coding: utf-8 -*-

import itertools
import json
import logging
import os
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union, cast

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
from bioio_base import constants, exceptions
from bioio_base import io as io_utils
from bioio_base import types
from bioio_base.dimensions import DimensionNames, Dimensions
from bioio_base.reader import Reader as BaseReader
from bioio_base.standard_metadata import StandardMetadata
from bioio_czi import Reader as CziReader
from dask import delayed
from fsspec.spec import AbstractFileSystem
from ome_types import OME

from . import deskew as deskew_module
from . import metadata as metadata_module
from . import stitch as stitch_module

###############################################################################

log = logging.getLogger(__name__)

try:
    __version__ = version("bioio-lls-czi")
except PackageNotFoundError:
    __version__ = "uninstalled"

###############################################################################

# One raw slab per file: <prefix>_TP<timepoint><slab>_<depth>um.czi, where the
# trailing two digits of the TP number identify the slab within the timepoint.
RAW_RE = re.compile(r"^(?P<prefix>.*)_TP(?P<all>\d+)_(?P<um>[0-9.]+)um\.czi$", re.I)

DIMS = (
    DimensionNames.Time,
    DimensionNames.Channel,
    DimensionNames.MosaicTile,
    DimensionNames.SpatialZ,
    DimensionNames.SpatialY,
    DimensionNames.SpatialX,
)

###############################################################################


def _read_slab_channel(
    path: str, channel: int, deskew: Optional[Dict[str, Any]]
) -> np.ndarray:
    """
    Read one (Z, Y, X) channel of a raw slab file in whole through bioio-czi and,
    when ``deskew`` holds the keyword arguments for ``deskew.deskew``, deskew it.

    A raw CZI stores one compressed plane per (Z, C), so any read of a slab decodes
    whole planes; bioio-czi's dask path reads the whole slab-channel in one
    libCZI call, which is several times faster than plane by plane.
    """
    raw = CziReader(path).get_image_dask_data("ZYX", C=channel).compute()
    if deskew is None:
        return raw
    return deskew_module.deskew(raw, **deskew)


def _stitch_block(
    paths: List[str],
    channel: int,
    deskew: Dict[str, Any],
    plan: stitch_module.Plan,
    shading_ratio: float,
    rounding: str,
) -> np.ndarray:
    """One stitched (Z, Y, X) timepoint-channel from its raw slab files."""
    # Reading a slab is mostly waiting on storage, so all are read at once; the
    # deskews stay on this thread, one slab at a time
    with ThreadPoolExecutor(len(paths)) as pool:
        raws: List[Any] = [
            pool.submit(_read_slab_channel, path, channel, None) for path in paths
        ]

        def load_slab(k: int) -> np.ndarray:
            raw = raws[k].result()
            raws[k] = None
            return deskew_module.deskew(raw, columns=(plan.x0, plan.x1), **deskew)

        return stitch_module.stitch(load_slab, plan, shading_ratio, rounding)


def _discover(fs: AbstractFileSystem, path: str) -> pd.DataFrame:
    """
    One row per raw slab file under ``path``: T and M array indices, the timepoint
    label and nominal slab depth from the file name, and the file path. Only the
    timepoints with the usual number of slabs are kept.
    """
    rows = []
    for file_path in fs.ls(path, detail=False):
        match = RAW_RE.match(os.path.basename(file_path))
        if match is None:
            continue
        rows.append(
            {
                "timepoint": int(match.group("all")[:-2]),
                "slab_um": float(match.group("um")),
                "path": file_path,
            }
        )
    if not rows:
        return pd.DataFrame(columns=["T", "M", "timepoint", "slab_um", "path"])

    files = pd.DataFrame(rows).sort_values(["timepoint", "slab_um"])
    slab_counts = files.groupby("timepoint").size()
    usual = int(slab_counts.mode().iloc[0])
    incomplete = slab_counts.index[slab_counts != usual].tolist()
    if incomplete:
        log.warning("Skipping timepoints without %d slabs: %s", usual, incomplete)
        files = files[~files["timepoint"].isin(incomplete)]

    files = files.reset_index(drop=True)
    files.insert(0, "M", files.groupby("timepoint").cumcount())
    files.insert(0, "T", files.groupby("timepoint").ngroup())
    return files


class Reader(BaseReader):
    """
    Read a folder of raw Zeiss Lattice Lightsheet 7 (LLS7) slab CZIs as one image.

    Each timepoint of an LLS7 acquisition is stored as several raw CZI files, one
    per depth slab, named ``<prefix>_TP<timepoint><slab>_<depth>um.czi``. The slabs
    are exposed on the ``M`` (mosaic tile) axis, giving ``T C M Z Y X`` dimensions.

    Parameters
    ----------
    image: types.PathLike
        Path to the folder holding the raw slab CZIs.
    deskew: bool
        Deskew each slab onto ZEN's isotropic grid. Default: False, the pixels
        exactly as recorded (skewed, Z = scan step).
    deskew_rows: str
        Raw rows blended into each deskewed plane: "zen" reads every other raw row
        as ZEN does; "all" uses every row with a 0.25/0.5/0.25 filter, which only
        averages noise down. Default: "zen"
    angle: float
        Light-sheet angle to the coverslip in degrees; not in the CZI metadata.
        Default: 30
    backend: str
        Where the deskew runs: "numpy" or "opencl" (needs pyopencl,
        ``pip install bioio-lls-czi[gpu]``). Speed only. Default: "numpy"
    calibration: Optional[Union[types.PathLike, Dict[str, Any]]]
        Slab offsets and per-channel brightness ratios, as ``calibrate()`` writes
        them (a calibration.json path or the record itself). Used to stitch the
        slabs (``BioImage(..., reconstruct_mosaic=True)``, which needs
        ``deskew=True``); without it they are stitched, with a warning, at the
        nominal offsets from the file names, which can be a few planes off at each
        seam. Default: None
    shading: bool
        Flatten each slab's axial brightness ramp with the calibration's ratios
        when stitching. Default: True
    rounding: str
        How blended values become uint16 when stitching: "trunc" reproduces the
        delivered 3500008842 files, "rint" is unbiased. Default: "trunc"
    fs_kwargs: Dict[str, Any]
        Any specific keyword arguments to pass to the fsspec-created filesystem.
        Default: {}

    Notes
    -----
    Construction reads no pixels: the T x M index comes from the file names and
    the geometry from the headers of the first timepoint's slabs. Every timepoint
    is assumed to share that geometry. Stitched, the image is ``T C Z Y X`` with one
    dask chunk per timepoint-channel, computed from that timepoint's slab files.

    Metadata: ``metadata`` is the native XML of one representative file (first
    timepoint, first slab); ``files`` lists every file with its acquisition time and
    stage position (headers read on first access); ``file_metadata(T=, M=)`` is one
    file's full XML; ``ome_metadata`` describes the image the selected mode returns
    with one Plane per (timepoint, slab); ``zarr_attributes`` is the per-slab record
    a converter writes into an OME-Zarr's root attributes.
    """

    _xarray_dask_data: Optional["xr.DataArray"] = None
    _xarray_data: Optional["xr.DataArray"] = None
    _mosaic_xarray_dask_data: Optional["xr.DataArray"] = None
    _mosaic_xarray_data: Optional["xr.DataArray"] = None
    _dims: Optional[Dimensions] = None
    _metadata: Optional[Any] = None
    _scenes: Optional[Tuple[str, ...]] = None
    _current_scene_index: int = 0
    _fs: "AbstractFileSystem"
    _path: str

    @staticmethod
    def _is_supported_image(fs: AbstractFileSystem, path: str, **kwargs: Any) -> bool:
        try:
            if not fs.isdir(path):
                return False
            return any(
                RAW_RE.match(os.path.basename(p)) for p in fs.ls(path, detail=False)
            )
        except Exception:
            return False

    def __init__(
        self,
        image: types.PathLike,
        deskew: bool = False,
        deskew_rows: str = "zen",
        angle: float = deskew_module.ANGLE,
        backend: str = "numpy",
        calibration: Optional[Union[types.PathLike, Dict[str, Any]]] = None,
        shading: bool = True,
        rounding: str = "trunc",
        fs_kwargs: Dict[str, Any] = {},
    ):
        if rounding not in stitch_module.ROUNDINGS:
            raise ValueError(
                f"rounding must be one of {stitch_module.ROUNDINGS}, got {rounding!r}"
            )
        if deskew_rows not in deskew_module.ROWS:
            raise ValueError(
                f"deskew_rows must be one of {tuple(deskew_module.ROWS)}, "
                f"got {deskew_rows!r}"
            )
        if backend not in deskew_module.BACKENDS:
            raise ValueError(
                f"backend must be one of {deskew_module.BACKENDS}, got {backend!r}"
            )

        self._fs, self._path = io_utils.pathlike_to_fs(
            image, enforce_exists=True, fs_kwargs=fs_kwargs
        )
        if not self._is_supported_image(self._fs, self._path):
            raise exceptions.UnsupportedFileFormatError(
                self.__class__.__name__,
                self._path,
                msg_extra="Expected a folder of raw LLS7 slab CZIs named "
                "<prefix>_TP<timepoint><slab>_<depth>um.czi",
            )

        self._files = _discover(self._fs, self._path)
        if self._files.empty:
            raise exceptions.UnsupportedFileFormatError(
                self.__class__.__name__, self._path
            )

        # Geometry from the first timepoint's slabs (headers only, no pixels)
        first_slabs = [
            CziReader(p) for p in self._files.loc[self._files["T"] == 0, "path"]
        ]
        slab_dims = first_slabs[0].dims
        for slab in first_slabs[1:]:
            if slab.dims.shape != slab_dims.shape:
                raise exceptions.UnsupportedFileFormatError(
                    self.__class__.__name__,
                    self._path,
                    msg_extra=f"Slab shapes differ within a timepoint: "
                    f"{slab_dims.shape} vs {slab.dims.shape}",
                )

        raw_shape = (slab_dims.Z, slab_dims.Y, slab_dims.X)
        self._raw_shape = raw_shape
        raw_px_sizes = first_slabs[0].physical_pixel_sizes
        self._n_channels = slab_dims.C if "C" in slab_dims.order else 1
        self._dtype = first_slabs[0].dtype
        self._channel_names = first_slabs[0].channel_names
        self._metadata = first_slabs[0].metadata

        self._deskew: Optional[Dict[str, Any]] = None
        if deskew:
            if not raw_px_sizes.X or not raw_px_sizes.Z:
                raise exceptions.UnsupportedFileFormatError(
                    self.__class__.__name__,
                    self._path,
                    msg_extra="Deskew needs the pixel size and scan step, which the "
                    "slab metadata does not give",
                )
            self._deskew = dict(
                px=raw_px_sizes.X,
                dz=raw_px_sizes.Z,
                angle=angle,
                rows=deskew_module.ROWS[deskew_rows],
                backend=backend,
            )
            self._slab_shape = deskew_module.deskewed_shape(
                raw_shape, raw_px_sizes.X, raw_px_sizes.Z, angle
            )
            self._px_sizes = types.PhysicalPixelSizes(
                raw_px_sizes.X, raw_px_sizes.X, raw_px_sizes.X
            )
        else:
            self._slab_shape = raw_shape
            self._px_sizes = raw_px_sizes

        self._calibration: Optional[stitch_module.Calibration] = None
        if calibration is not None:
            if isinstance(calibration, (str, Path)):
                with open(calibration) as f:
                    calibration = json.load(f)
            self._calibration = stitch_module.Calibration.from_dict(calibration)
            n_slabs = int(self._files["M"].max()) + 1
            if len(self._calibration.offsets) != n_slabs - 1:
                raise ValueError(
                    f"calibration has {len(self._calibration.offsets)} offsets for "
                    f"{n_slabs} slabs per timepoint; expected {n_slabs - 1}"
                )
        self._shading = shading
        self._rounding = rounding
        self._plan: Optional[stitch_module.Plan] = None
        self._deskew_rows = deskew_rows
        self._headers: Optional[Dict[str, metadata_module.Header]] = None
        self._file_xml: Dict[str, ET.Element] = {}
        self._ome: Optional[OME] = None

    @property
    def scenes(self) -> Tuple[str, ...]:
        if self._scenes is None:
            self._scenes = ("Image:0",)
        return self._scenes

    @property
    def files(self) -> pd.DataFrame:
        """
        One row per raw slab file: ``T`` and ``M`` array indices, ``timepoint`` and
        ``slab_um`` from the file name, ``path``, and from the file's header
        ``acquisition_time`` (UTC) and the stage and focus-drive positions
        ``stage_x``, ``stage_y``, ``stage_z`` in um. The headers are read on the
        first access and cached.
        """
        headers = self._read_headers()
        files = self._files.copy()
        for column, attr in (
            ("acquisition_time", "time"),
            ("stage_x", "stage_x"),
            ("stage_y", "stage_y"),
            ("stage_z", "focus"),
        ):
            files[column] = [getattr(headers[p], attr) for p in files["path"]]
        return files

    def _read_headers(self) -> Dict[str, metadata_module.Header]:
        if self._headers is None:
            self._headers = metadata_module.read_headers(
                self._fs, self._files["path"].tolist()
            )
        return self._headers

    def file_metadata(self, T: int, M: int) -> ET.Element:
        """The full native XML of the slab file at ``T``, ``M``, read on demand."""
        path = self._slab_path(T, M)
        if path not in self._file_xml:
            self._file_xml[path] = ET.fromstring(
                metadata_module.read_czi_xml(self._fs, path)
            )
        return self._file_xml[path]

    @property
    def _timing(self) -> metadata_module.Timing:
        headers = self._read_headers()
        first = self._files[self._files["M"] == 0]
        return metadata_module.build_timing(
            {
                int(tp): headers[p].time
                for tp, p in zip(first["timepoint"], first["path"])
            }
        )

    @property
    def time_interval(self) -> Optional[timedelta]:
        """Mean measured interval between consecutive timepoints."""
        stats = self._timing.stats()
        return timedelta(seconds=stats["mean"]) if stats else None

    @property
    def total_time_duration(self) -> Optional[timedelta]:
        """From the first timepoint's first slab to the last timepoint's first slab."""
        times = self._timing.times
        if len(times) < 2:
            return None
        return times[max(times)] - times[min(times)]

    @property
    def _stitching(self) -> bool:
        """Whether the selected mode stitches: only deskewed slabs are stitched."""
        return self._deskew is not None

    def _processing(self) -> Dict[str, str]:
        """How the returned pixels were made, for the OME annotation and the zarr."""
        out = {"Reader": f"bioio-lls-czi {__version__}", "SourceFolder": self._path}
        if self._deskew is None:
            out["Deskew"] = "none (raw, skewed slabs; Z is the scan step)"
            return out
        out["Deskew"] = "linear interpolation along the scan onto ZEN's isotropic grid"
        out["Deskew.Rows"] = self._deskew_rows
        out["Deskew.AngleDeg"] = f"{self._deskew['angle']:g} (assumed; not in the CZI)"
        out["Deskew.Backend"] = self._deskew["backend"]
        if not self._stitching:
            return out
        plan = self.plan
        out["Stitch.Offsets"] = ",".join(str(o) for o in plan.offsets)
        out["Stitch.OffsetSource"] = (
            "nominal (file names; uncalibrated)"
            if self._calibration is None
            else "calibration"
        )
        out["Stitch.Overlaps"] = ",".join(str(o) for o in plan.overlaps)
        out["Stitch.CropX"] = f"{plan.x0}-{plan.x1}"
        out["Stitch.BlankPlanes"] = ";".join(
            f"{g.lo},{g.nz - 1 - g.hi}" for g in plan.slabs
        )
        out["Stitch.Erode"] = str(stitch_module.ERODE)
        out["Stitch.Shading"] = ",".join(
            f"C{c}={self._shading_ratio(c):.4f}" for c in range(self.dims.C)
        )
        out["Stitch.Rounding"] = self._rounding
        return out

    def _slab_first_planes(self) -> List[Optional[int]]:
        """The stitched output plane where each slab starts (None when unstitched)."""
        n_slabs = int(self._files["M"].max()) + 1
        if not self._stitching:
            return [None] * n_slabs
        plan = self.plan
        return [plan.z0[k] + plan.slabs[k].lo - plan.zmin for k in range(n_slabs)]

    @property
    def ome_metadata(self) -> OME:
        """
        One OME document for the image the selected mode returns: stitched, one
        Image of ``T C Z Y X``; otherwise one Image per slab position. Each Image
        carries one Plane per (timepoint, slab) with the slab's start time as
        DeltaT (seconds since the first slab of the acquisition), stage X/Y and the
        focus drive as PositionZ, plus a MapAnnotation with the processing settings
        and the source files.
        """
        if self._ome is None:
            headers = self._read_headers()
            timing = self._timing
            source = metadata_module.parse_source(cast(ET.Element, self._metadata))
            exposure = [c.exposure_ms for c in source.channels]
            names = self._channel_names or [f"C{c}" for c in range(self.dims.C)]
            n_slabs = int(self._files["M"].max()) + 1
            firsts = self._slab_first_planes()

            def planes_for(slabs: List[int], the_z: List[int]) -> List[Any]:
                out = []
                for t in range(self.dims.T):
                    for k, z in zip(slabs, the_z):
                        h = headers[self._slab_path(t, k)]
                        out.append(
                            metadata_module.plane(
                                z,
                                t,
                                timing.since(h.time),
                                h,
                                exposure[0] if exposure else None,
                            )
                        )
                return out

            if self._stitching:
                plan = self.plan
                shape = (self.dims.T, self.dims.C, plan.nz, plan.ny, plan.x1 - plan.x0)
                images = [
                    metadata_module.ImageSpec(
                        "Image:0",
                        os.path.basename(self._path.rstrip("/\\")) or "stitched",
                        shape,
                        planes_for(
                            list(range(n_slabs)),
                            [int(f) for f in firsts if f is not None],
                        ),
                    )
                ]
            else:
                ums = self._files.loc[self._files["T"] == 0, "slab_um"].tolist()
                images = [
                    metadata_module.ImageSpec(
                        f"Image:{k}",
                        f"slab {k} ({ums[k]:g} um)",
                        (self.dims.T, self.dims.C) + self._slab_shape,
                        planes_for([k], [0]),
                    )
                    for k in range(n_slabs)
                ]
            annotation = self._processing()
            for k, v in timing.stats().items():
                annotation[
                    f"MeasuredInterval{k.capitalize()}"
                    + ("" if k == "n" else "Seconds")
                ] = (str(v) if k == "n" else f"{v:.4f}")
            if timing.origin is not None:
                annotation["TimeOrigin"] = timing.origin.isoformat()
                annotation["DeltaTReference"] = "seconds since TimeOrigin"
            if source.zen_version:
                annotation["ZenVersion"] = source.zen_version
            for c, z in enumerate(source.channels):
                if z.acquisition_mode:
                    annotation[f"Channel{c}.ZenAcquisitionMode"] = z.acquisition_mode
            for row in self._files.itertuples():
                annotation[f"Source.TP{row.timepoint}.Slab{row.M}"] = os.path.basename(
                    row.path
                )
            px = self._px_sizes
            stats = timing.stats()
            self._ome = metadata_module.build_ome(
                images,
                source,
                [str(n) for n in names],
                self._dtype,
                (px.Z, px.Y, px.X),
                stats["mean"] if stats else None,
                timing.origin,
                annotation,
            )
        return self._ome

    def _slab_record(
        self, header: metadata_module.Header, path: str, first_plane: Optional[int]
    ) -> Dict[str, Any]:
        return dict(
            file=os.path.basename(path),
            first_plane=first_plane,
            acquired=header.time.isoformat() if header.time else None,
            delta_t_s=self._timing.since(header.time),
            stage_x_y_focus_um=[header.stage_x, header.stage_y, header.focus],
        )

    @property
    def zarr_attributes(self) -> Dict[str, Any]:
        """
        The ``lls`` record for an OME-Zarr's root attributes: every timepoint's
        slabs with their file, first stitched plane, start time, seconds since the
        acquisition's first slab, and stage X, Y and focus position, plus the
        processing settings and measured interval. Readable by any zarr tool.
        """
        headers = self._read_headers()
        timing = self._timing
        firsts = self._slab_first_planes()
        per_timepoint = []
        for t, group in self._files.groupby("T"):
            group = group.sort_values("M")
            tp = int(group["timepoint"].iloc[0])
            first_time = headers[group["path"].iloc[0]].time
            per_timepoint.append(
                dict(
                    index=int(t),
                    timepoint=tp,
                    acquired=first_time.isoformat() if first_time else None,
                    delta_t_s=timing.since(first_time),
                    slabs=[
                        self._slab_record(headers[row.path], row.path, firsts[row.M])
                        for row in group.itertuples()
                    ],
                )
            )
        return {
            "lls": {
                "namespace": metadata_module.NAMESPACE,
                "writer": f"bioio-lls-czi {__version__}",
                "source_folder": self._path,
                "time_origin": timing.origin.isoformat() if timing.origin else None,
                "measured_interval_s": timing.stats(),
                "processing": self._processing(),
                "channels": [str(n) for n in (self._channel_names or [])],
                "per_timepoint": per_timepoint,
            }
        }

    @property
    def standard_metadata(self) -> StandardMetadata:
        metadata = super().standard_metadata
        if self._stitching:
            plan = self.plan
            metadata.dimensions_present = "TCZYX"
            metadata.image_size_z = plan.nz
            metadata.image_size_y = plan.ny
            metadata.image_size_x = plan.x1 - plan.x0
        timing = self._timing
        metadata.imaging_datetime = timing.origin
        metadata.timelapse_interval = self.time_interval
        metadata.total_time_duration = self.total_time_duration
        first = self._read_headers()[self._slab_path(0, 0)]
        metadata.stage_position_x = first.stage_x
        metadata.stage_position_y = first.stage_y
        return metadata

    def _slab_path(self, t: int, m: int) -> str:
        files = self._files
        return str(files.loc[(files["T"] == t) & (files["M"] == m), "path"].iloc[0])

    @property
    def dims(self) -> Dimensions:
        if self._dims is None:
            n_t = int(self._files["T"].max()) + 1
            n_m = int(self._files["M"].max()) + 1
            self._dims = Dimensions(
                dims="".join(DIMS),
                shape=(n_t, self._n_channels, n_m) + self._slab_shape,
            )
        return self._dims

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def physical_pixel_sizes(self) -> types.PhysicalPixelSizes:
        return self._px_sizes

    def _coords(self) -> Dict[str, Any]:
        coords: Dict[str, Any] = {}
        if self._channel_names is not None:
            coords[DimensionNames.Channel] = self._channel_names
        for dim, scale in self._px_sizes._asdict().items():
            if scale is not None:
                coords[dim] = Reader._generate_coord_array(
                    0, getattr(self.dims, dim), scale
                )
        return coords

    def _read_delayed(self) -> xr.DataArray:
        n_t, n_c, n_m = self.dims.shape[:3]
        # One chunk per slab-channel, the smallest unit a raw CZI can be read in
        data = da.stack(
            [
                da.stack(
                    [
                        da.stack(
                            [
                                da.from_delayed(
                                    delayed(_read_slab_channel)(
                                        self._slab_path(t, m), c, self._deskew
                                    ),
                                    shape=self._slab_shape,
                                    dtype=self._dtype,
                                )
                                for m in range(n_m)
                            ]
                        )
                        for c in range(n_c)
                    ]
                )
                for t in range(n_t)
            ]
        )
        return xr.DataArray(
            data,
            dims=list(DIMS),
            coords=self._coords(),
            attrs={constants.METADATA_UNPROCESSED: self._metadata},
        )

    def _read_immediate(self) -> xr.DataArray:
        delayed_array = self._read_delayed()
        return delayed_array.copy(data=delayed_array.data.compute())

    @property
    def plan(self) -> stitch_module.Plan:
        """
        Where each deskewed slab sits on the stitched Z axis and the crop, from the
        slab geometry and the calibration offsets (no pixel reads). Without a
        calibration the offsets are the nominal ones from the file-name depths.
        """
        if self._deskew is None:
            raise NotImplementedError(
                "Stitching raw (skewed) slabs is analysis-only; pass deskew=True"
            )
        if self._plan is None:
            if self._calibration is None:
                ums = self._files.loc[self._files["T"] == 0, "slab_um"].tolist()
                offsets: Tuple[int, ...] = tuple(
                    round((b - a) / self._deskew["px"]) for a, b in zip(ums, ums[1:])
                )
                log.warning(
                    "No calibration: stitching at the nominal slab offsets %s from "
                    "the file names, which can be a few planes off at each seam. "
                    "Measure them with bioio_lls_czi.calibrate()",
                    list(offsets),
                )
            else:
                offsets = self._calibration.offsets
            geometry = stitch_module.probe(
                self._raw_shape,
                self._deskew["px"],
                self._deskew["dz"],
                self._deskew["angle"],
                self._deskew["rows"],
            )
            self._plan = stitch_module.build_plan(
                [geometry] * (int(self._files["M"].max()) + 1),
                offsets,
                width=self.dims.X,
                height=self.dims.Y,
            )
        return self._plan

    def get_mosaic_tile_position(
        self, mosaic_tile_index: int, **kwargs: int
    ) -> Tuple[int, int]:
        """
        The (Y, X) of a slab, always (0, 0): slabs are offset only in depth, which
        ``plan.z0`` gives in stitched planes.
        """
        if not 0 <= mosaic_tile_index < self.dims.M:
            raise IndexError(
                f"No mosaic tile {mosaic_tile_index}; there are {self.dims.M} slabs"
            )
        return (0, 0)

    def get_mosaic_tile_positions(self, **kwargs: int) -> List[Tuple[int, int]]:
        """The (Y, X) of every slab, all (0, 0); see ``get_mosaic_tile_position``."""
        return [(0, 0)] * self.dims.M

    def _shading_ratio(self, channel: int) -> float:
        if not self._shading or self._calibration is None:
            return 1.0
        return self._calibration.shading.get(channel, 1.0)

    def _get_stitched_dask_mosaic(self) -> xr.DataArray:
        plan = self.plan
        assert self._deskew is not None
        n_t, n_c = self.dims.T, self.dims.C
        shape = (plan.nz, plan.ny, plan.x1 - plan.x0)
        # One chunk per timepoint-channel: one shard's worth for the converter,
        # computed from that timepoint's slab files alone
        data = da.stack(
            [
                da.stack(
                    [
                        da.from_delayed(
                            delayed(_stitch_block)(
                                [self._slab_path(t, m) for m in range(len(plan.slabs))],
                                c,
                                self._deskew,
                                plan,
                                self._shading_ratio(c),
                                self._rounding,
                            ),
                            shape=shape,
                            dtype=self._dtype,
                        )
                        for c in range(n_c)
                    ]
                )
                for t in range(n_t)
            ]
        )
        dims = [d for d in DIMS if d != DimensionNames.MosaicTile]
        coords: Dict[str, Any] = {}
        if self._channel_names is not None:
            coords[DimensionNames.Channel] = self._channel_names
        for dim, size in zip(dims[2:], shape):
            coords[dim] = Reader._generate_coord_array(0, size, self._px_sizes.X)
        return xr.DataArray(
            data,
            dims=dims,
            coords=coords,
            attrs={constants.METADATA_UNPROCESSED: self._metadata},
        )

    def _get_stitched_mosaic(self) -> xr.DataArray:
        delayed_array = self._get_stitched_dask_mosaic()
        return delayed_array.copy(data=delayed_array.data.compute())

    def _read_indexed(self, given_dims: str, dim_specs: list) -> np.ndarray:
        """
        Return the native-order array with ``dim_specs`` applied, reading only the
        slab-channels the T, C and M selections touch.
        """
        specs = dict(zip(given_dims, dim_specs))

        # Resolve T, C and M to [(output position | None, index), ...] each
        enumerated: List[List[Tuple[Optional[int], int]]] = []
        kept_lengths: List[int] = []
        for dim in DIMS[:3]:
            spec, size = specs[dim], getattr(self.dims, dim)
            if isinstance(spec, slice):
                idxs = list(range(*spec.indices(size)))
            elif isinstance(spec, list):
                idxs = [i % size for i in spec]
            else:
                enumerated.append([(None, int(spec) % size)])
                continue
            enumerated.append(list(enumerate(idxs)))
            kept_lengths.append(len(idxs))

        plane_specs = tuple(specs[dim] for dim in DIMS[3:])
        out: Optional[np.ndarray] = None
        for combo in itertools.product(*enumerated):
            out_pos = tuple(p for p, _ in combo if p is not None)
            t, c, m = (i for _, i in combo)
            block = _read_slab_channel(self._slab_path(t, m), c, self._deskew)
            block = block[plane_specs]
            if out is None:
                out = np.empty(tuple(kept_lengths) + block.shape, dtype=block.dtype)
            out[out_pos] = block

        if out is None:
            # A dim selected nothing, e.g. T=slice(0, 0); shape the empty result
            # without allocating a slab
            spatial_shape = np.broadcast_to(
                np.empty((), self._dtype), self._slab_shape
            )[plane_specs].shape
            out = np.empty(tuple(kept_lengths) + spatial_shape, dtype=self._dtype)
        return out
