# bioio-lls-czi

[![Build Status](https://github.com/bioio-devs/bioio-lls-czi/actions/workflows/ci.yml/badge.svg)](https://github.com/bioio-devs/bioio-lls-czi/actions)

A BioIO reader plugin for multi-file Zeiss Lattice Lightsheet 7 (LLS7) CZI acquisitions.

This plugin is intended to be used in conjunction with [bioio](https://github.com/bioio-devs/bioio)

---

## What it reads

An LLS7 acquisition stores each timepoint as several raw CZI files, one per depth
slab, named `<prefix>_TP<timepoint><slab>_<depth>um.czi` (the trailing two digits
of the TP number are the slab index). Point the reader at the folder and the whole
acquisition is one image with dimensions `T C M Z Y X`: slabs sit on the `M`
(mosaic tile) axis and the pixels are exactly as recorded, skewed, with `Z` the
scan step.

With `deskew=True` each slab is deskewed onto ZEN's isotropic grid (linear
interpolation along the scan; `deskew_rows="zen"` reproduces ZEN, `"all"` also uses
the raw rows ZEN skips, which only averages noise down). The light-sheet `angle`
(default 30°) is not in the CZI metadata. `backend="opencl"` runs the same arithmetic
on a GPU with fp64 support; install with `pip install bioio-lls-czi[gpu]`.

With `deskew=True`, `BioImage`'s `reconstruct_mosaic` (on by default) stitches each timepoint's slabs into one continuous Z stack, `T C Z Y X`:
slabs are placed at the measured offsets, each slab's brightness ramp is flattened
(`shading=True`), the overlaps are feather-blended and the stack is cropped to the
columns covered at every depth. `rounding="trunc"` reproduces the delivered files;
`"rint"` is unbiased. One dask chunk is one timepoint-channel.

The calibration (slab offsets in planes and per-channel brightness ratios) is
measured once per acquisition with `bioio_lls_czi.calibrate(folder, output=
"calibration.json")`, on six timepoints spread over the run. Without it the slabs
are stitched at the nominal offsets from the file names, with a warning: that
spacing is wrong by about 3.5 planes per seam. Each slab's `(Y, X)` tile position
is `(0, 0)`; `reader.plan.z0` holds the slab depths in stitched planes.

Timepoints that do not have the usual number of slabs are skipped with a warning.
Construction reads no pixels: in raw and deskew mode one dask chunk is one
slab-channel, which is the smallest unit a raw CZI can be read in.

## Metadata

- `img.metadata`: the native XML of one representative file (first timepoint, first slab).
- `img.reader.files`: one row per file with `T`, `M`, `timepoint`, `slab_um`, `path`,
  and from each file's header `acquisition_time` (UTC) and the stage and focus-drive
  positions `stage_x`, `stage_y`, `stage_z` in µm. Headers are read on first access.
- `img.reader.file_metadata(T=, M=)`: one file's full native XML, read on demand.
- `img.ome_metadata`: an OME document for the image the selected mode returns, with
  one Plane per (timepoint, slab) carrying DeltaT (seconds since the acquisition's
  first slab), stage X/Y and focus, and a MapAnnotation with the processing settings
  and the source file list. Channels and instrument come from the ZEN header; ZEN
  words outside OME's vocabularies (such as `AcquisitionMode=LatticeLightsheet`)
  become `Other`.
- `img.standard_metadata`: sizes and pixel sizes of the selected mode, the mean
  measured interval between timepoints and the total duration.
- `img.reader.zarr_attributes`: the `lls` record for an OME-Zarr's root attributes,
  with every timepoint's slabs (file, first stitched plane, start time, stage and
  focus) so a converted store keeps the per-slab timing.

## Installation

**Stable Release:** `pip install bioio-lls-czi`<br>
**Development Head:** `pip install git+https://github.com/bioio-devs/bioio-lls-czi.git`

## Quickstart

```python
from bioio import BioImage

img = BioImage("path/to/acquisition/")   # the folder of raw slab CZIs
img.dims                                 # T C M Z Y X
img.reader.files                         # one row per file: T, M, timepoint, slab_um, path
img.get_image_dask_data("ZYX", T=0, C=1, M=2)

deskewed = BioImage("path/to/acquisition/", deskew=True, reconstruct_mosaic=False)
deskewed.physical_pixel_sizes            # isotropic, dims T C M Z Y X

from bioio_lls_czi import calibrate
calibrate("path/to/acquisition/", output="calibration.json")   # once per acquisition
stitched = BioImage("path/to/acquisition/", deskew=True, calibration="calibration.json")
stitched.dims                            # T C Z Y X
stitched.get_image_dask_data("ZYX", T=0, C=1)
```

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for information related to developing the code.

**MIT License**
