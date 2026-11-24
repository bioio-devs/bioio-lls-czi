#!/usr/bin/env python
# -*- coding: utf-8 -*-

import enum
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type
from xml.etree import ElementTree as ET

import numpy as np
from fsspec.spec import AbstractFileSystem
from ome_types import OME
from ome_types import model as ome

###############################################################################

NAMESPACE = "https://github.com/bioio-devs/bioio-lls-czi/lls"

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

    Notes
    -----
    The ZISRAWFILE segment at byte 0 points at the ZISRAWMETADATA segment, whose XML
    follows 256 bytes of sizes and padding. Nothing else of the file is read, so a
    file costs the same whatever its size.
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

    Notes
    -----
    Reads on a share are latency-bound, not bandwidth-bound, so 16 threads read at
    once.
    """

    def one(path: str) -> Tuple[str, Header]:
        try:
            return path, parse_header(ET.fromstring(read_czi_xml(fs, path)))
        except (OSError, ValueError, ET.ParseError):
            return path, Header()

    with ThreadPoolExecutor(16) as ex:
        return dict(ex.map(one, paths))


@dataclass
class ChannelInfo:
    """
    One channel's settings as ZEN records them.

    Parameters
    ----------
    name: Optional[str]
        Channel name.
    fluor: Optional[str]
        Fluorophore.
    excitation_nm: Optional[float]
        Excitation wavelength in nm.
    emission_nm: Optional[float]
        Emission wavelength in nm.
    exposure_ms: Optional[float]
        Exposure time in ms.
    color: Optional[str]
        Display color, ZEN's #AARRGGBB.
    acquisition_mode: Optional[str]
        Acquisition mode, such as LatticeLightsheet (not an OME value).
    contrast_method: Optional[str]
        Contrast method.
    illumination_type: Optional[str]
        Illumination type.
    detector: Optional[str]
        ZEN's Detector Id.
    binning: Optional[str]
        Binning, ZEN's "1,1".
    laser_nm: Optional[float]
        Wavelength of the laser exciting the channel in nm.
    """

    name: Optional[str] = None
    fluor: Optional[str] = None
    excitation_nm: Optional[float] = None
    emission_nm: Optional[float] = None
    exposure_ms: Optional[float] = None
    color: Optional[str] = None
    acquisition_mode: Optional[str] = None
    contrast_method: Optional[str] = None
    illumination_type: Optional[str] = None
    detector: Optional[str] = None
    binning: Optional[str] = None
    laser_nm: Optional[float] = None


@dataclass
class Objective:
    """
    The objective the image was detected through.

    Parameters
    ----------
    model: Optional[str]
        Manufacturer model, or the objective's name.
    magnification: Optional[float]
        Nominal magnification.
    na: Optional[float]
        Numerical aperture.
    immersion: Optional[str]
        Immersion medium.
    refractive_index: Optional[float]
        Refractive index of the immersion medium.
    working_distance_um: Optional[float]
        Working distance in um.
    """

    model: Optional[str] = None
    magnification: Optional[float] = None
    na: Optional[float] = None
    immersion: Optional[str] = None
    refractive_index: Optional[float] = None
    working_distance_um: Optional[float] = None


@dataclass
class Source:
    """
    What is the same for every timepoint, read once from one slab CZI.

    Parameters
    ----------
    microscope: Optional[str]
        Microscope name.
    objective: Optional[Objective]
        The detection objective.
    channels: List[ChannelInfo]
        Per-channel settings.
    zen_version: Optional[str]
        ZEN application version.
    detectors: Dict[str, str]
        ZEN Detector Id to detector name.
    bits: Optional[int]
        Bits per pixel component.
    """

    microscope: Optional[str] = None
    objective: Optional[Objective] = None
    channels: List[ChannelInfo] = field(default_factory=list)
    zen_version: Optional[str] = None
    detectors: Dict[str, str] = field(default_factory=dict)
    bits: Optional[int] = None


def _detection_objective(root: ET.Element) -> Optional[Objective]:
    """
    Find the objective the image was detected through.

    Parameters
    ----------
    root: ET.Element
        A slab CZI's namespace-free XML.

    Returns
    -------
    objective: Optional[Objective]
        The detection objective, or None if the XML declares none.

    Notes
    -----
    The first objective listed is not the one: a lattice CZI declares the
    illumination objective before the detection one. ZEN names the imaging one in
    Information/Image/ObjectiveSettings/ObjectiveRef; without the reference, the
    highest NA is taken.
    """
    nodes = [n for n in root.iterfind(".//Instrument/Objectives/Objective") if len(n)]
    if not nodes:
        return None
    ref = root.find(".//Information/Image/ObjectiveSettings/ObjectiveRef")
    chosen = next(
        (n for n in nodes if ref is not None and n.get("Id") == ref.get("Id")), None
    )
    if chosen is None:
        chosen = max(nodes, key=lambda n: _num(n, "LensNA") or -1.0)
    return Objective(
        model=_text(chosen, "Manufacturer/Model") or chosen.get("Name"),
        magnification=_num(chosen, "NominalMagnification"),
        na=_num(chosen, "LensNA"),
        immersion=_text(chosen, "Immersion") or _text(chosen, "ImmersionType"),
        refractive_index=_num(chosen, "ImmersionRefractiveIndex"),
        working_distance_um=_num(chosen, "WorkingDistance"),
    )


def parse_source(root: ET.Element) -> Source:
    """
    Parameters
    ----------
    root: ET.Element
        A slab CZI's file-level XML.

    Returns
    -------
    source: Source
        What is the same for every timepoint: instrument, objective and channels.
    """
    root = _local(root)
    channels = []
    for node in root.iterfind(".//Information/Image/Dimensions/Channels/Channel"):
        # A channel lists every laser line that was on, with identical settings;
        # the one exciting this channel is the one at its excitation wavelength
        excitation = _num(node, "ExcitationWavelength")
        lasers = node.findall("LightSourcesSettings/LightSourceSettings")
        laser = next(
            (ls for ls in lasers if _num(ls, "Wavelength") == excitation),
            lasers[0] if lasers else None,
        )
        detector = node.find("DetectorSettings/Detector")
        exposure_ns = _num(node, "ExposureTime")
        channels.append(
            ChannelInfo(
                name=node.get("Name") or node.get("Id"),
                fluor=_text(node, "Fluor"),
                excitation_nm=excitation,
                emission_nm=_num(node, "EmissionWavelength"),
                # ZEN writes nanoseconds: 10000000 is 10 ms
                exposure_ms=exposure_ns / 1e6 if exposure_ns is not None else None,
                color=_text(node, "Color"),
                acquisition_mode=_text(node, "AcquisitionMode"),
                contrast_method=_text(node, "ContrastMethod"),
                illumination_type=_text(node, "IlluminationType"),
                detector=detector.get("Id") if detector is not None else None,
                binning=_text(node, "DetectorSettings/Binning"),
                laser_nm=_num(laser, "Wavelength"),
            )
        )
    microscope = root.find(".//Instrument/Microscopes/Microscope")
    bits = _num(root, ".//Information/Image/ComponentBitCount")
    return Source(
        microscope=microscope.get("Name") if microscope is not None else None,
        objective=_detection_objective(root),
        channels=channels,
        zen_version=_text(root, ".//Information/Application/Version"),
        detectors={
            str(d.get("Id")): str(d.get("Name") or d.get("Id"))
            for d in root.iterfind(".//Instrument/Detectors/Detector")
            if d.get("Id")
        },
        bits=int(bits) if bits else None,
    )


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


@dataclass
class Timing:
    """
    Acquisition times of the timepoints (their first slab) and what they imply.

    Parameters
    ----------
    times: Dict[int, datetime]
        Timepoint to the time its first slab started.
    origin: Optional[datetime]
        The earliest time, which DeltaT counts from.
    """

    times: Dict[int, datetime]
    origin: Optional[datetime]

    def since(self, t: Optional[datetime]) -> Optional[float]:
        """Seconds from the origin to ``t``, or None if either is unknown."""
        return (t - self.origin).total_seconds() if t and self.origin else None

    def intervals(self) -> List[float]:
        """
        Returns
        -------
        intervals: List[float]
            Seconds between consecutive timepoints that have a clock, divided by
            their index gap so a skipped timepoint does not report a double-length
            interval.
        """
        order = sorted(self.times)
        return [
            (self.times[b] - self.times[a]).total_seconds() / (b - a)
            for a, b in zip(order, order[1:])
        ]

    def stats(self) -> Dict[str, float]:
        """
        Returns
        -------
        stats: Dict[str, float]
            The mean, median, min, max, stdev and count of the intervals; empty
            when there are none.
        """
        iv = self.intervals()
        if not iv:
            return {}
        return dict(
            mean=float(np.mean(iv)),
            median=float(np.median(iv)),
            min=min(iv),
            max=max(iv),
            stdev=float(np.std(iv)),
            n=len(iv),
        )


def build_timing(times: Dict[int, Optional[datetime]]) -> Timing:
    """
    Parameters
    ----------
    times: Dict[int, Optional[datetime]]
        Timepoint to the time its first slab started; None where unknown.

    Returns
    -------
    timing: Timing
        The known times, with the earliest as origin.
    """
    known = {tp: t for tp, t in times.items() if t is not None}
    return Timing(known, min(known.values()) if known else None)


@dataclass
class ImageSpec:
    """
    One OME Image.

    Parameters
    ----------
    id: str
        The Image id.
    name: str
        The Image name.
    shape: Tuple[int, int, int, int, int]
        The T C Z Y X shape.
    planes: List[ome.Plane]
        The Planes to attach.
    """

    id: str
    name: str
    shape: Tuple[int, int, int, int, int]
    planes: List[ome.Plane]


def build_ome(
    images: Sequence[ImageSpec],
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
    images: Sequence[ImageSpec]
        The Images to describe.
    source: Source
        Instrument, objective and channel settings from the ZEN header.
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

    Notes
    -----
    ZEN's words are mapped onto OME's closed vocabularies; those OME lacks, such as
    AcquisitionMode "LatticeLightsheet", become Other and the original word goes to
    the annotation.
    """
    um = ome.UnitsLength.MICROMETER
    instrument = ome.Instrument(id="Instrument:0")
    if source.microscope:
        instrument.microscope = ome.Microscope(model=source.microscope)
    o = source.objective
    objective_settings = None
    if o is not None:
        instrument.objectives = [
            ome.Objective(
                id="Objective:0",
                model=o.model,
                nominal_magnification=o.magnification,
                lens_na=o.na,
                immersion=_enum(ome.Objective_Immersion, o.immersion),
                working_distance=o.working_distance_um,
                working_distance_unit=um,
            )
        ]
        objective_settings = ome.ObjectiveSettings(
            id="Objective:0",
            refractive_index=o.refractive_index,
            medium=_enum(ome.ObjectiveSettings_Medium, o.immersion),
        )

    def channels(image_index: int) -> List[ome.Channel]:
        out = []
        for i, name in enumerate(channel_names):
            ch = ome.Channel(
                id=f"Channel:{image_index}:{i}", name=name, samples_per_pixel=1
            )
            z = source.channels[i] if i < len(source.channels) else None
            if z is None:
                out.append(ch)
                continue
            ch.fluor = z.fluor
            if z.excitation_nm is not None:
                ch.excitation_wavelength = z.excitation_nm
                ch.excitation_wavelength_unit = ome.UnitsLength.NANOMETER
            if z.emission_nm is not None:
                ch.emission_wavelength = z.emission_nm
                ch.emission_wavelength_unit = ome.UnitsLength.NANOMETER
            ch.color = _color(z.color) or ch.color
            ch.acquisition_mode = _enum(
                ome.Channel_AcquisitionMode, z.acquisition_mode
            )
            ch.contrast_method = _enum(ome.Channel_ContrastMethod, z.contrast_method)
            ch.illumination_type = _enum(
                ome.Channel_IlluminationType, z.illumination_type
            )
            if z.detector:
                detector_id = f"Detector:{i}"
                if image_index == 0:
                    instrument.detectors.append(
                        ome.Detector(
                            id=detector_id,
                            model=source.detectors.get(z.detector) or z.detector,
                        )
                    )
                ch.detector_settings = ome.DetectorSettings(
                    id=detector_id,
                    binning=_enum(
                        ome.Binning, z.binning.replace(",", "x") if z.binning else None
                    ),
                )
            if z.laser_nm is not None:
                laser_id = f"LightSource:{i}"
                if image_index == 0:
                    instrument.lasers.append(
                        ome.Laser(
                            id=laser_id,
                            wavelength=z.laser_nm,
                            wavelength_unit=ome.UnitsLength.NANOMETER,
                        )
                    )
                ch.light_source_settings = ome.LightSourceSettings(
                    id=laser_id,
                    wavelength=z.laser_nm,
                    wavelength_unit=ome.UnitsLength.NANOMETER,
                )
            out.append(ch)
        return out

    map_annotation = ome.MapAnnotation(
        id="Annotation:LLS",
        namespace=NAMESPACE,
        value=ome.Map(ms=[ome.Map.M(k=k, value=v) for k, v in annotation.items()]),
    )
    pz, py, px = physical_sizes_zyx
    ome_images = []
    for index, spec in enumerate(images):
        t, c, z, y, x = spec.shape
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
            significant_bits=source.bits,
            channels=channels(index),
            planes=spec.planes,
        )
        if time_increment_s is not None:
            pixels.time_increment = time_increment_s
            pixels.time_increment_unit = ome.UnitsTime.SECOND
        image = ome.Image(
            id=spec.id,
            name=spec.name,
            pixels=pixels,
            acquisition_date=acquisition_date,
            instrument_ref=ome.InstrumentRef(id=instrument.id),
            objective_settings=objective_settings,
            annotation_refs=[ome.AnnotationRef(id=map_annotation.id)],
        )
        ome_images.append(image)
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
