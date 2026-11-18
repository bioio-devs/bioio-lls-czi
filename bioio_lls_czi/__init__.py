# -*- coding: utf-8 -*-

"""Top-level package for bioio_lls_czi."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("bioio-lls-czi")
except PackageNotFoundError:
    __version__ = "uninstalled"

__author__ = "bioio-devs"
__email__ = "brian.whitney@alleninstitute.org"

from .calibration import calibrate
from .reader import Reader
from .reader_metadata import ReaderMetadata

__all__ = ["Reader", "ReaderMetadata", "calibrate"]
