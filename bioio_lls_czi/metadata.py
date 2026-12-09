import struct
from typing import Any

from fsspec.spec import AbstractFileSystem

###############################################################################

# id, allocated size, used size
_SEGMENT = struct.Struct("<16sqq")
# [8] is the metadata segment position
_FILE_HEADER = struct.Struct("<iiii16s16siqqiq")

###############################################################################


def _segment(f: Any, position: int, want: bytes) -> int:
    """
    Find the data of a ZISRAW segment, checking its id.

    Parameters
    ----------
    f: Any
        The open binary file.
    position: int
        Byte offset of the segment.
    want: bytes
        The segment id expected there.

    Returns
    -------
    offset: int
        Byte offset of the segment's data.
    """
    f.seek(position)
    got = _SEGMENT.unpack(f.read(_SEGMENT.size))[0].rstrip(b"\0")
    if got != want:
        raise ValueError(
            f"no {want.decode()} segment at byte {position} (found {got!r}); "
            "not a CZI"
        )
    return position + _SEGMENT.size


def read_czi_xml(fs: AbstractFileSystem, path: str) -> str:
    """
    Read a CZI's file-level XML from its header alone.

    Parameters
    ----------
    fs: AbstractFileSystem
        The filesystem holding the file.
    path: str
        Path to the CZI.

    Returns
    -------
    xml: str
        The file-level XML.
    """
    with fs.open(path, "rb") as f:
        try:
            f.seek(_segment(f, 0, b"ZISRAWFILE"))
            meta_pos = _FILE_HEADER.unpack(f.read(_FILE_HEADER.size))[8]
            off = _segment(f, meta_pos, b"ZISRAWMETADATA")
            f.seek(off)
            size = struct.unpack("<i", f.read(4))[0]
            f.seek(off + 256)
            return f.read(size).decode("utf-8", "replace")
        except struct.error as e:
            raise ValueError(f"{path}: truncated CZI header ({e})") from e
