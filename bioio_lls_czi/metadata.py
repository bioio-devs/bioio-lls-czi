import re
import struct
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional, Sequence, Tuple
from xml.etree import ElementTree as ET

from fsspec.spec import AbstractFileSystem

###############################################################################

# Camera baseline in ADU, used when the header has no ConversionFactorOffset
DEFAULT_CAMERA_OFFSET = 100.0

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


def parse_time(text: Optional[str]) -> Optional[datetime]:
    """
    Parse ZEN's ISO-8601 timestamp.

    Parameters
    ----------
    text: Optional[str]
        The timestamp. ZEN writes 7 fractional digits and a trailing Z; Python
        takes 6, so both are normalised here.

    Returns
    -------
    time: Optional[datetime]
        The time, or None if there is none or it does not parse.
    """
    value = (text or "").strip()
    if value.endswith(("Z", "z")):
        value = value[:-1] + "+00:00"
    value = re.sub(r"\.(\d{6})\d+", r".\1", value)
    try:
        return datetime.fromisoformat(value) if value else None
    except ValueError:
        return None


def _local(root: ET.Element) -> ET.Element:
    """Copy an XML tree with namespaces dropped, so one set of paths reads any ZEN."""
    root = deepcopy(root)
    for el in root.iter():
        el.tag = el.tag.rpartition("}")[2]
    return root


def _text(node: Optional[ET.Element], path: str) -> Optional[str]:
    """The stripped text at ``path`` under ``node``, or None if empty or missing."""
    found = node.find(path) if node is not None else None
    value = (found.text or "").strip() if found is not None else ""
    return value or None


def _num(node: Optional[ET.Element], path: str) -> Optional[float]:
    """The number at ``path`` under ``node``, or None if missing or not a number."""
    try:
        return float(_text(node, path))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


@dataclass
class Header:
    """
    What differs from one slab CZI to the next.

    Parameters
    ----------
    time: Optional[datetime]
        When the slab was acquired.
    stage_x: Optional[float]
        Stage X position in um.
    stage_y: Optional[float]
        Stage Y position in um.
    focus: Optional[float]
        Focus drive position in um.

    Notes
    -----
    Stage and focus live in HardwareSetting, ZEN's snapshot of the hardware when the
    file started.
    """

    time: Optional[datetime] = None
    stage_x: Optional[float] = None
    stage_y: Optional[float] = None
    focus: Optional[float] = None


def parse_header(root: ET.Element) -> Header:
    """
    Parameters
    ----------
    root: ET.Element
        A slab CZI's file-level XML.

    Returns
    -------
    header: Header
        The slab's acquisition time and stage and focus positions.
    """
    root = _local(root)
    hw = {
        pc.get("Id"): pc
        for pc in root.iterfind(".//HardwareSetting/ParameterCollection")
    }
    when = root.find(".//Information/Image/AcquisitionDateAndTime")
    return Header(
        time=parse_time(when.text if when is not None else None),
        stage_x=_num(hw.get("MTBStageAxisX"), "Position"),
        stage_y=_num(hw.get("MTBStageAxisY"), "Position"),
        focus=_num(hw.get("MTBFocus"), "Position"),
    )


def parse_camera_offset(root: ET.Element) -> float:
    """
    Parameters
    ----------
    root: ET.Element
        A slab CZI's file-level XML.

    Returns
    -------
    offset: float
        The camera baseline in ADU, ZEN's ConversionFactorOffset, or
        ``DEFAULT_CAMERA_OFFSET`` when the header does not have it.
    """
    node = _local(root).find(".//ConversionFactorOffset")
    try:
        return float(node.text)  # type: ignore[union-attr, arg-type]
    except (AttributeError, TypeError, ValueError):
        return DEFAULT_CAMERA_OFFSET


def read_headers(fs: AbstractFileSystem, paths: Sequence[str]) -> Dict[str, Header]:
    """
    Read the headers of slab CZIs concurrently.

    Parameters
    ----------
    fs: AbstractFileSystem
        The filesystem holding the files.
    paths: Sequence[str]
        Paths to the CZIs.

    Returns
    -------
    headers: Dict[str, Header]
        The header of each path. An unreadable file gets an empty Header.
    """

    def one(path: str) -> Tuple[str, Header]:
        try:
            return path, parse_header(ET.fromstring(read_czi_xml(fs, path)))
        except (OSError, ValueError, ET.ParseError):
            return path, Header()

    with ThreadPoolExecutor(16) as ex:
        return dict(ex.map(one, paths))
