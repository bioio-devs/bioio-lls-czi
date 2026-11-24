#!/usr/bin/env python
# -*- coding: utf-8 -*-

import enum
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type
from xml.etree import ElementTree as ET

import numpy as np
from fsspec.spec import AbstractFileSystem
from ome_types import OME
from ome_types import model as ome

###############################################################################

NAMESPACE = "https://github.com/bioio-devs/bioio-lls-czi/lls"

# Camera baseline in ADU, used when the header has no ConversionFactorOffset
DEFAULT_CAMERA_OFFSET = 100.0

# What parse_source reads: instrument, objective settings, channels, ZEN-only values
Source = Tuple[
    ome.Instrument, Optional[ome.ObjectiveSettings], List[ome.Channel], Dict[str, Any]
]
# What build_ome takes per Image: id, name, T C Z Y X shape, planes
ImageParts = Tuple[str, str, Tuple[int, int, int, int, int], List[ome.Plane]]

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
        return float(node.text)  # type: ignore[union-attr]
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


def parse_source(root: ET.Element) -> Source:
    """
    Parameters
    ----------
    root: ET.Element
        A slab CZI's file-level XML.

    Returns
    -------
    source: Source
        What is the same for every timepoint: the instrument with its detection
        objective, detectors and lasers, the objective settings, one Channel per
        ZEN channel, and the ZEN-only values OME has no field for: ``zen_version``,
        ``bits``, and per channel ``exposure_ms`` and ``acquisition_modes``.
    """
    root = _local(root)
    um = ome.UnitsLength.MICROMETER
    nm = ome.UnitsLength.NANOMETER
    instrument = ome.Instrument(id="Instrument:0")
    microscope = root.find(".//Instrument/Microscopes/Microscope")
    if microscope is not None and microscope.get("Name"):
        instrument.microscope = ome.Microscope(model=microscope.get("Name"))

    objective_settings = None
    nodes = [n for n in root.iterfind(".//Instrument/Objectives/Objective") if len(n)]
    if nodes:
        ref = root.find(".//Information/Image/ObjectiveSettings/ObjectiveRef")
        chosen = next(
            (n for n in nodes if ref is not None and n.get("Id") == ref.get("Id")),
            None,
        )
        if chosen is None:
            chosen = max(nodes, key=lambda n: _num(n, "LensNA") or -1.0)
        immersion = _text(chosen, "Immersion") or _text(chosen, "ImmersionType")
        instrument.objectives = [
            ome.Objective(
                id="Objective:0",
                model=_text(chosen, "Manufacturer/Model") or chosen.get("Name"),
                nominal_magnification=_num(chosen, "NominalMagnification"),
                lens_na=_num(chosen, "LensNA"),
                immersion=_enum(ome.Objective_Immersion, immersion),
                working_distance=_num(chosen, "WorkingDistance"),
                working_distance_unit=um,
            )
        ]
        objective_settings = ome.ObjectiveSettings(
            id="Objective:0",
            refractive_index=_num(chosen, "ImmersionRefractiveIndex"),
            medium=_enum(ome.ObjectiveSettings_Medium, immersion),
        )

    detector_names = {
        str(d.get("Id")): str(d.get("Name") or d.get("Id"))
        for d in root.iterfind(".//Instrument/Detectors/Detector")
        if d.get("Id")
    }
    channels = []
    exposure_ms = []
    acquisition_modes = []
    for i, node in enumerate(
        root.iterfind(".//Information/Image/Dimensions/Channels/Channel")
    ):
        acquisition_mode = _text(node, "AcquisitionMode")
        ch = ome.Channel(
            id=f"Channel:0:{i}",
            name=node.get("Name") or node.get("Id"),
            samples_per_pixel=1,
            fluor=_text(node, "Fluor"),
            acquisition_mode=_enum(ome.Channel_AcquisitionMode, acquisition_mode),
            contrast_method=_enum(
                ome.Channel_ContrastMethod, _text(node, "ContrastMethod")
            ),
            illumination_type=_enum(
                ome.Channel_IlluminationType, _text(node, "IlluminationType")
            ),
        )
        excitation = _num(node, "ExcitationWavelength")
        if excitation is not None:
            ch.excitation_wavelength = excitation
            ch.excitation_wavelength_unit = nm
        emission = _num(node, "EmissionWavelength")
        if emission is not None:
            ch.emission_wavelength = emission
            ch.emission_wavelength_unit = nm
        color = _color(_text(node, "Color"))
        if color:
            ch.color = color

        detector = node.find("DetectorSettings/Detector")
        if detector is not None and detector.get("Id"):
            binning = (_text(node, "DetectorSettings/Binning") or "").replace(",", "x")
            instrument.detectors.append(
                ome.Detector(
                    id=f"Detector:{i}",
                    model=detector_names.get(detector.get("Id")) or detector.get("Id"),
                )
            )
            ch.detector_settings = ome.DetectorSettings(
                id=f"Detector:{i}",
                binning=_enum(ome.Binning, binning),
            )

        # A channel lists every laser line that was on, with identical settings;
        # the one exciting this channel is the one at its excitation wavelength
        lasers = node.findall("LightSourcesSettings/LightSourceSettings")
        laser = next(
            (ls for ls in lasers if _num(ls, "Wavelength") == excitation),
            lasers[0] if lasers else None,
        )
        laser_nm = _num(laser, "Wavelength")
        if laser_nm is not None:
            instrument.lasers.append(
                ome.Laser(
                    id=f"LightSource:{i}", wavelength=laser_nm, wavelength_unit=nm
                )
            )
            ch.light_source_settings = ome.LightSourceSettings(
                id=f"LightSource:{i}", wavelength=laser_nm, wavelength_unit=nm
            )

        channels.append(ch)
        # ZEN writes nanoseconds: 10000000 is 10 ms
        exposure_ns = _num(node, "ExposureTime")
        exposure_ms.append(exposure_ns / 1e6 if exposure_ns is not None else None)
        acquisition_modes.append(acquisition_mode)

    bits = _num(root, ".//Information/Image/ComponentBitCount")
    zen = dict(
        zen_version=_text(root, ".//Information/Application/Version"),
        bits=int(bits) if bits else None,
        exposure_ms=exposure_ms,
        acquisition_modes=acquisition_modes,
    )
    return instrument, objective_settings, channels, zen


def _enum(kind: Type[enum.Enum], value: Optional[str]) -> Any:
    """
    Map ZEN's word onto an OME enum.

    Parameters
    ----------
    kind: Type[enum.Enum]
        The OME enum the field takes.
    value: Optional[str]
        ZEN's word.

    Returns
    -------
    member: Any
        The enum member the field takes, Other when OME's closed vocabulary lacks
        the word (LatticeLightsheet is no OME AcquisitionMode), or None.
    """
    if not value:
        return None
    norm = value.lower().replace(" ", "")
    for member in kind:
        if str(member.value).lower().replace(" ", "") == norm:
            return member
    return getattr(kind, "OTHER", None)


def _color(zen: Optional[str]) -> Optional[ome.Color]:
    """ZEN's #AARRGGBB as an OME color, or None if it does not parse."""
    v = (zen or "").lstrip("#")
    v = v[2:] if len(v) == 8 else v  # ZEN leads with alpha; OME's is RGBA
    try:
        return ome.Color(f"#{v}") if len(v) == 6 else None
    except ValueError:
        return None


def build_ome(
    images: Sequence[ImageParts],
    source: Source,
    channel_names: Sequence[str],
    dtype: np.dtype,
    physical_sizes_zyx: Tuple[float, float, float],
    time_increment_s: Optional[float],
    acquisition_date: Optional[datetime],
    annotation: Dict[str, str],
) -> OME:
    """
    Build the OME document for the image the reader returns.

    Parameters
    ----------
    images: Sequence[ImageParts]
        The Images to describe, each as its id, name, T C Z Y X shape and Planes.
    source: Source
        What ``parse_source`` read from the ZEN header.
    channel_names: Sequence[str]
        The name of each channel.
    dtype: np.dtype
        The pixel data type.
    physical_sizes_zyx: Tuple[float, float, float]
        Physical pixel sizes for Z, Y and X in um.
    time_increment_s: Optional[float]
        Seconds between timepoints.
    acquisition_date: Optional[datetime]
        When the acquisition started.
    annotation: Dict[str, str]
        Key-value pairs for the MapAnnotation.

    Returns
    -------
    ome: OME
        The OME document. Every Image shares the channels, instrument and
        annotation.
    """
    instrument, objective_settings, parsed_channels, zen = source
    um = ome.UnitsLength.MICROMETER
    map_annotation = ome.MapAnnotation(
        id="Annotation:LLS",
        namespace=NAMESPACE,
        value=ome.Map(ms=[ome.Map.M(k=k, value=v) for k, v in annotation.items()]),
    )
    pz, py, px = physical_sizes_zyx
    ome_images = []
    for index, (image_id, name, shape, planes) in enumerate(images):
        t, c, z, y, x = shape
        channels = []
        for i, channel_name in enumerate(channel_names):
            ch = (
                deepcopy(parsed_channels[i])
                if i < len(parsed_channels)
                else ome.Channel(id="", samples_per_pixel=1)
            )
            ch.id, ch.name = f"Channel:{index}:{i}", channel_name
            channels.append(ch)
        pixels = ome.Pixels(
            id=f"Pixels:{index}",
            dimension_order=ome.Pixels_DimensionOrder.XYZCT,
            type=ome.PixelType(np.dtype(dtype).name),
            size_t=t,
            size_c=c,
            size_z=z,
            size_y=y,
            size_x=x,
            physical_size_x=px,
            physical_size_x_unit=um,
            physical_size_y=py,
            physical_size_y_unit=um,
            physical_size_z=pz,
            physical_size_z_unit=um,
            significant_bits=zen["bits"],
            channels=channels,
            planes=planes,
        )
        if time_increment_s is not None:
            pixels.time_increment = time_increment_s
            pixels.time_increment_unit = ome.UnitsTime.SECOND
        ome_images.append(
            ome.Image(
                id=image_id,
                name=name,
                pixels=pixels,
                acquisition_date=acquisition_date,
                instrument_ref=ome.InstrumentRef(id=instrument.id),
                objective_settings=objective_settings,
                annotation_refs=[ome.AnnotationRef(id=map_annotation.id)],
            )
        )
    return OME(
        images=ome_images,
        instruments=[instrument],
        structured_annotations=ome.StructuredAnnotations(
            map_annotations=[map_annotation]
        ),
    )


def plane(
    the_z: int,
    the_t: int,
    delta_t_s: Optional[float],
    header: Header,
    exposure_ms: Optional[float],
) -> ome.Plane:
    """
    Build the Plane of one slab.

    Parameters
    ----------
    the_z: int
        The Plane's Z index.
    the_t: int
        The Plane's T index.
    delta_t_s: Optional[float]
        The slab's start time in seconds since the origin.
    header: Header
        The slab's header, for its stage and focus positions.
    exposure_ms: Optional[float]
        Exposure time in ms.

    Returns
    -------
    plane: ome.Plane
        A Plane carrying the start time, stage and focus.
    """
    p = ome.Plane(the_z=the_z, the_c=0, the_t=the_t)
    if delta_t_s is not None:
        p.delta_t, p.delta_t_unit = delta_t_s, ome.UnitsTime.SECOND
    um = ome.UnitsLength.MICROMETER
    if header.stage_x is not None:
        p.position_x, p.position_x_unit = header.stage_x, um
    if header.stage_y is not None:
        p.position_y, p.position_y_unit = header.stage_y, um
    if header.focus is not None:
        p.position_z, p.position_z_unit = header.focus, um
    if exposure_ms is not None:
        p.exposure_time, p.exposure_time_unit = exposure_ms, ome.UnitsTime.MILLISECOND
    return p
