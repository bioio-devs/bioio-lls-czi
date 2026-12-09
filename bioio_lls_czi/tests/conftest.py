import pathlib
from typing import Dict, Tuple

import numpy as np
import pytest
from pylibCZIrw import czi as pyczi

# Synthetic acquisition: 2 complete timepoints x 3 slabs, each C=2, Z=4, Y=8, X=10
TIMEPOINTS = (100, 101)
SLAB_UMS = (0.0, 34.436, 68.871)
N_CHANNELS = 2
SLAB_SHAPE = (12, 16, 24)  # Z, Y, X
CHANNEL_NAMES = ("TL", "EGFP")
PX_UM = 0.145
DZ_UM = 0.3


def slab_pixels(timepoint: int, slab: int, channel: int) -> np.ndarray:
    """Distinct, deterministic content per slab-channel, with gradients in Z and X."""
    z = np.arange(SLAB_SHAPE[0])[:, None, None]
    x = np.arange(SLAB_SHAPE[2])[None, None, :]
    base = 10000 * (timepoint - TIMEPOINTS[0] + 1) + 1000 * slab + 100 * channel
    return (base + 10 * z + x + np.zeros(SLAB_SHAPE, int)).astype(np.uint16)


def write_slab(path: pathlib.Path, timepoint: int, slab: int) -> None:
    with pyczi.create_czi(str(path), exist_ok=True) as doc:
        for c in range(N_CHANNELS):
            pixels = slab_pixels(timepoint, slab, c)
            for z in range(SLAB_SHAPE[0]):
                doc.write(
                    np.ascontiguousarray(pixels[z])[..., np.newaxis],
                    plane={"C": c, "Z": z, "T": 0},
                )
        doc.write_metadata(
            document_name=path.name,
            channel_names=dict(enumerate(CHANNEL_NAMES)),
            scale_x=PX_UM * 1e-6,
            scale_y=PX_UM * 1e-6,
            scale_z=DZ_UM * 1e-6,
        )


def slab_name(timepoint: int, slab: int) -> str:
    return f"synthetic_TP{timepoint}{slab:02d}_{SLAB_UMS[slab]:.3f}um.czi"


@pytest.fixture(scope="session")
def raw_folder(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """
    A folder of synthetic raw slabs: the complete timepoints in TIMEPOINTS, one
    incomplete timepoint (a single slab) that the reader must skip, and a stray
    non-CZI file.
    """
    folder = tmp_path_factory.mktemp("raw")
    for tp in TIMEPOINTS:
        for slab in range(len(SLAB_UMS)):
            write_slab(folder / slab_name(tp, slab), tp, slab)
    write_slab(folder / slab_name(102, 0), 102, 0)
    (folder / "notes.txt").write_text("not a slab")
    return folder


@pytest.fixture(scope="session")
def slab_paths(raw_folder: pathlib.Path) -> Dict[Tuple[int, int], pathlib.Path]:
    """(T index, M index) -> path of the complete timepoints' slabs."""
    return {
        (t, m): raw_folder / slab_name(tp, m)
        for t, tp in enumerate(TIMEPOINTS)
        for m in range(len(SLAB_UMS))
    }
