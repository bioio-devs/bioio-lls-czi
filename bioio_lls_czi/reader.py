import itertools
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
from bioio_base import constants, exceptions
from bioio_base import io as io_utils
from bioio_base import types
from bioio_base.dimensions import DimensionNames, Dimensions
from bioio_base.reader import Reader as BaseReader
from bioio_czi import Reader as CziReader
from dask import delayed
from fsspec.spec import AbstractFileSystem

from . import deskew as deskew_module

###############################################################################

log = logging.getLogger(__name__)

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
    Read one channel of a raw slab file, optionally deskewed.

    Parameters
    ----------
    path: str
        Path to the slab CZI.
    channel: int
        The channel to read.
    deskew: Optional[Dict[str, Any]]
        Keyword arguments for ``deskew.deskew``. If None, the raw (skewed) stack
        is returned.

    Returns
    -------
    data: np.ndarray
        The (Z, Y, X) slab-channel.
    """
    raw = CziReader(path).get_image_dask_data("ZYX", C=channel).compute()
    if deskew is None:
        return raw
    return deskew_module.deskew(raw, **deskew)


def _discover(fs: AbstractFileSystem, path: str) -> pd.DataFrame:
    """
    List the raw slab files in a folder.

    Parameters
    ----------
    fs: AbstractFileSystem
        The filesystem holding the folder.
    path: str
        Path to the folder of raw slab CZIs.

    Returns
    -------
    files: pd.DataFrame
        One row per slab file with ``T`` and ``M`` array indices, the
        ``timepoint`` and nominal ``slab_um`` from the file name, and ``path``.
        Only timepoints with the usual number of slabs are kept.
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
        Deskew each slab onto ZEN's isotropic grid. False gives the pixels exactly
        as recorded (skewed, Z = scan step). Default: True
    deskew_rows: str
        Raw rows blended into each deskewed plane: "zen" reads every other raw row
        as ZEN does; "all" uses every row with a 0.25/0.5/0.25 filter, which only
        averages noise down. Default: "zen"
    angle: float
        Light-sheet angle to the coverslip in degrees; not in the CZI metadata.
        Default: 30
    fs_kwargs: Dict[str, Any]
        Any specific keyword arguments to pass to the fsspec-created filesystem.
        Default: {}

    """

    _xarray_dask_data: Optional["xr.DataArray"] = None
    _xarray_data: Optional["xr.DataArray"] = None
    _dims: Optional[Dimensions] = None
    _metadata: Optional[Any] = None
    _scenes: Optional[Tuple[str, ...]] = None
    _current_scene_index: int = 0
    _fs: "AbstractFileSystem"
    _path: str

    @staticmethod
    def _is_supported_image(fs: AbstractFileSystem, path: str, **kwargs: Any) -> bool:
        """Whether ``path`` is a folder holding at least one raw slab CZI."""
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
        deskew: bool = True,
        deskew_rows: str = "zen",
        angle: float = deskew_module.ANGLE,
        fs_kwargs: Dict[str, Any] = {},
    ):
        if deskew_rows not in deskew_module.ROWS:
            raise ValueError(
                f"deskew_rows must be one of {tuple(deskew_module.ROWS)}, "
                f"got {deskew_rows!r}"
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
        first_slab = CziReader(self._files["path"].iloc[0])
        slab_dims = first_slab.dims
        raw_shape = (slab_dims.Z, slab_dims.Y, slab_dims.X)
        raw_px_sizes = first_slab.physical_pixel_sizes
        self._n_channels = slab_dims.C if "C" in slab_dims.order else 1
        self._dtype = first_slab.dtype
        self._channel_names = first_slab.channel_names
        self._metadata = first_slab.metadata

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

        self._deskew_rows = deskew_rows

    @property
    def scenes(self) -> Tuple[str, ...]:
        """
        Returns
        -------
        scenes: Tuple[str, ...]
            A tuple of valid scene ids in the file. An acquisition is one scene.
        """
        if self._scenes is None:
            self._scenes = ("Image:0",)
        return self._scenes

    def _slab_path(self, t: int, m: int) -> str:
        """Path of the slab file at timepoint ``t``, slab ``m``."""
        files = self._files
        return str(files.loc[(files["T"] == t) & (files["M"] == m), "path"].iloc[0])

    @property
    def dims(self) -> Dimensions:
        """
        Returns
        -------
        dims: Dimensions
            ``T C M Z Y X`` for the raw or deskewed image; with ``M`` merged by
            stitching (``reconstruct_mosaic``), ``T C Z Y X``.
        """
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
        """
        Returns
        -------
        dtype: np.dtype
            The pixel data type of the slabs.
        """
        return self._dtype

    @property
    def physical_pixel_sizes(self) -> types.PhysicalPixelSizes:
        """
        Returns
        -------
        sizes: PhysicalPixelSizes
            Physical pixel sizes for Z, Y and X. Z is the scan step unless deskewed.
        """
        return self._px_sizes

    def _coords(self, spatial_shape: Tuple[int, int, int]) -> Dict[str, Any]:
        """Channel names and spatial coordinates for a (Z, Y, X) ``spatial_shape``."""
        coords: Dict[str, Any] = {}
        if self._channel_names is not None:
            coords[DimensionNames.Channel] = self._channel_names
        for (dim, scale), size in zip(self._px_sizes._asdict().items(), spatial_shape):
            if scale is not None:
                coords[dim] = Reader._generate_coord_array(0, size, scale)
        return coords

    def _read_delayed(self) -> xr.DataArray:
        """The raw or deskewed image as a lazily loaded ``xr.DataArray``."""
        n_t, n_c, n_m = self.dims.shape[:3]
        # One chunk per slab-channel: the smallest unit a raw CZI can be read in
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
            coords=self._coords(self._slab_shape),
            attrs={constants.METADATA_UNPROCESSED: self._metadata},
        )

    def _read_immediate(self) -> xr.DataArray:
        """The raw or deskewed image loaded into memory."""
        delayed_array = self._read_delayed()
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
        # Shaped from the specs, so a dim that selects nothing (T=slice(0, 0))
        # needs no slab read
        spatial_shape = np.broadcast_to(np.empty((), self._dtype), self._slab_shape)[
            plane_specs
        ].shape
        out = np.empty(tuple(kept_lengths) + spatial_shape, dtype=self._dtype)
        for combo in itertools.product(*enumerated):
            out_pos = tuple(p for p, _ in combo if p is not None)
            t, c, m = (i for _, i in combo)
            slab = _read_slab_channel(self._slab_path(t, m), c, self._deskew)
            out[out_pos] = slab[plane_specs]
        return out
