import pathlib
from typing import Dict, Tuple

from fsspec.implementations.local import LocalFileSystem

from bioio_lls_czi import reader as lls_reader

from .conftest import SLAB_UMS, TIMEPOINTS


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
