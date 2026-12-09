# bioio-lls-czi

[![Build Status](https://github.com/bioio-devs/bioio-lls-czi/actions/workflows/ci.yml/badge.svg)](https://github.com/bioio-devs/bioio-lls-czi/actions)
[![PyPI version](https://badge.fury.io/py/bioio-lls-czi.svg)](https://badge.fury.io/py/bioio-lls-czi)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10--3.13-blue.svg)](https://www.python.org/downloads/)

A BioIO reader plugin for reading multi-file Zeiss Lattice Lightsheet 7 (LLS7) CZI acquisitions using `bioio-czi`

---


## Documentation

[See the full documentation on our GitHub pages site](https://bioio-devs.github.io/bioio/OVERVIEW.html) - the generic use and installation instructions there will work for this package.

Information about the base reader this package relies on can be found in the `bioio-base` repository [here](https://github.com/bioio-devs/bioio-base)

## Installation

**Stable Release:** `pip install bioio-lls-czi`<br>
**Development Head:** `pip install git+https://github.com/bioio-devs/bioio-lls-czi.git`

## Example Usage (see full documentation for more examples)

Install bioio-lls-czi alongside bioio:

`pip install bioio bioio-lls-czi`


An LLS7 acquisition stores each timepoint as several raw CZI files, one per depth
slab, named `<prefix>_TP<timepoint><slab>_<depth>um.czi` (the trailing two digits
of the TP number are the slab index). Point the reader at the folder and the whole
acquisition is one image with dimensions `T C M Z Y X`: slabs sit on the `M`
(mosaic tile) axis and the pixels are exactly as recorded, skewed, with `Z` the
scan step.

This example shows a simple use case for just accessing the pixel data of the image
by explicitly passing this `Reader` into the `BioImage`. Passing the `Reader` into
the `BioImage` instance is optional as `bioio` will automatically detect installed
plug-ins and auto-select the most recently installed plug-in that supports the file
passed in.
```python
from bioio import BioImage
import bioio_lls_czi

img = BioImage("path/to/acquisition/", reader=bioio_lls_czi.Reader, deskew=False)
img.dims                                 # T C M Z Y X, the slabs as recorded
img.get_image_dask_data("ZYX", T=0, C=1, M=2)
```

### Deskewing
`deskew=True` is the default. Each slab is deskewed onto ZEN's isotropic grid (linear
interpolation along the scan). `deskew_rows="zen"` reproduces ZEN; `"all"` also uses
the raw rows ZEN skips, which only averages noise down. The light-sheet `angle`
(default 30°) is not in the CZI metadata. `backend="opencl"` runs the same arithmetic
on a GPU with fp64 support; install with `pip install bioio-lls-czi[gpu]`.
```python
from bioio import BioImage

img = BioImage("path/to/acquisition/", deskew=True, reconstruct_mosaic=False)
img.physical_pixel_sizes                 # isotropic, dims T C M Z Y X
```

### Stitching
With the default `deskew=True`, `BioImage`'s `reconstruct_mosaic` (on by default) stitches each
timepoint's slabs into one continuous Z stack, `T C Z Y X`. Slabs are placed at the
measured offsets, each slab's brightness ramp is flattened (`shading=True`), the
overlaps are feather-blended and the stack is cropped to the columns covered at every
depth. `rounding="trunc"` reproduces the delivered files; `"rint"` is unbiased. One
dask chunk is one timepoint-channel.

The calibration (slab offsets in planes and per-channel brightness ratios) is measured
once per acquisition with `calibrate`, on six timepoints spread over the run. Without
it the slabs are stitched at the nominal offsets from the file names, with a warning:
that spacing is wrong by about 3.5 planes per seam.
```python
from bioio import BioImage
from bioio_lls_czi import calibrate

calibrate("path/to/acquisition/", output="calibration.json")   # once per acquisition
img = BioImage("path/to/acquisition/", deskew=True, calibration="calibration.json")
img.dims                                 # T C Z Y X
img.get_image_dask_data("ZYX", T=0, C=1)
```

### Metadata
- `img.metadata`: the native XML of one representative file (first timepoint, first slab).
- `img.reader.files`: one row per file with `T`, `M`, `timepoint`, `slab_um`, `path`,
  and from each file's header `acquisition_time` (UTC) and the stage and focus-drive
  positions `stage_x`, `stage_y`, `stage_z` in µm. Headers are read on first access.
- `img.reader.file_metadata(T=, M=)`: one file's full native XML, read on demand.
- `img.ome_metadata`: an OME document for the image the selected mode returns, with
  one Plane per (timepoint, slab) carrying DeltaT (seconds since the acquisition's
  first slab), stage X/Y and focus, and a MapAnnotation with the processing settings
  and the source file list.
- `img.standard_metadata`: sizes and pixel sizes of the selected mode, the mean
  measured interval between timepoints and the total duration.

## Notes
* Construction reads no pixels. In raw and deskew mode one dask chunk is one
  slab-channel, which is the smallest unit a raw CZI can be read in.
* Timepoints that do not have the usual number of slabs are skipped with a warning.
* Each slab's `(Y, X)` tile position is `(0, 0)`; `reader.plan.z0` holds the slab
  depths in stitched planes.

---


## Issues
[_Click here to view all open issues in bioio-devs organization at once_](https://github.com/search?q=user%3Abioio-devs+is%3Aissue+is%3Aopen&type=issues&ref=advsearch) or check this repository's issue tab.


## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for information related to developing the code.
