import logging
import os
import re

import pandas as pd
from fsspec.spec import AbstractFileSystem

###############################################################################

log = logging.getLogger(__name__)

###############################################################################

# One raw slab per file: <prefix>_TP<timepoint><slab>_<depth>um.czi, where the
# trailing two digits of the TP number identify the slab within the timepoint.
RAW_RE = re.compile(r"^(?P<prefix>.*)_TP(?P<all>\d+)_(?P<um>[0-9.]+)um\.czi$", re.I)

###############################################################################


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
