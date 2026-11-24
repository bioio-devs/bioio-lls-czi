from bioio_conversion.converters import OmeZarrConverter

from bioio_lls_czi import Reader, calibrate

path = "/Users/brian.whitney/allen/aics/users/brian.whitney/lls/subset_tp100-199"

# CPU deskew (numpy backend)
OmeZarrConverter(
    source=path,
    destination="/Users/brian.whitney/allen/aics/users/brian.whitney/lls/out_cpu",
    name="stitched",
    n_workers=8,
    reader_kwargs=dict(
        deskew=True,
        deskew_rows="all",
        backend="numpy",
        calibration=calibrate(path, deskew_rows="all", backend="numpy"),
    ),
).convert()

# GPU deskew (opencl backend). Needs an fp64 GPU, so run it on the HPC (aics_gpu),
# not on the Mac.
OmeZarrConverter(
    source=path,
    destination="/Users/brian.whitney/allen/aics/users/brian.whitney/lls/out_gpu",
    name="stitched",
    n_workers=8,
    reader_kwargs=dict(
        deskew=True,
        deskew_rows="all",
        backend="opencl",
        calibration=calibrate(path, deskew_rows="all", backend="opencl"),
    ),
).convert()


img = Reader(path)
