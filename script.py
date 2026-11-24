from bioio_conversion.converters import OmeZarrConverter

from bioio_lls_czi import Reader, calibrate

path = "/Users/brian.whitney/allen/aics/users/brian.whitney/lls/subset_tp100-199"

OmeZarrConverter(
    source=path,
    destination="/Users/brian.whitney/allen/aics/users/brian.whitney/lls/out_cpu",
    name="stitched",
    n_workers=8,
    reader_kwargs=dict(
        deskew=True,
        deskew_rows="all",
        calibration=calibrate(path, deskew_rows="all"),
    ),
).convert()

img = Reader(path)
