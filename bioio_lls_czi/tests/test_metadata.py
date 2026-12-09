import pathlib
from xml.etree import ElementTree as ET

from fsspec.implementations.local import LocalFileSystem

from bioio_lls_czi import metadata as M

from .conftest import CHANNEL_NAMES


def test_read_czi_xml_from_a_file(raw_folder: pathlib.Path) -> None:
    path = sorted(raw_folder.glob("*.czi"))[0]
    root = ET.fromstring(M.read_czi_xml(LocalFileSystem(), str(path)))
    assert root.tag == "ImageDocument"
    names = [c.get("Name") for c in root.iter("Channel") if c.get("Name")]
    assert names[: len(CHANNEL_NAMES)] == list(CHANNEL_NAMES)
