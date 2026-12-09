import pathlib
from datetime import datetime, timezone
from xml.etree import ElementTree as ET

import pytest
from fsspec.implementations.local import LocalFileSystem
from ome_types import model as ome

from bioio_lls_czi import metadata as M

from .conftest import CHANNEL_NAMES

HEADER_XML = """
<ImageDocument>
 <Metadata>
  <Information>
   <Application><Version>3.12.0.00000</Version></Application>
   <Image>
    <AcquisitionDateAndTime>2026-06-29T10:02:14.0261453Z</AcquisitionDateAndTime>
    <ComponentBitCount>16</ComponentBitCount>
    <ObjectiveSettings><ObjectiveRef Id="Objective:2"/></ObjectiveSettings>
    <Dimensions><Channels>
     <Channel Id="Channel:0" Name="EGFP">
      <ExposureTime>12430132.352941</ExposureTime>
      <ExcitationWavelength>488</ExcitationWavelength>
      <EmissionWavelength>509</EmissionWavelength>
      <AcquisitionMode>LatticeLightsheet</AcquisitionMode>
      <Color>#FF00FF00</Color>
      <DetectorSettings>
       <Detector Id="Detector:LLS1"/><Binning>1,1</Binning>
      </DetectorSettings>
      <LightSourcesSettings>
       <LightSourceSettings><Wavelength>640</Wavelength></LightSourceSettings>
       <LightSourceSettings><Wavelength>488</Wavelength></LightSourceSettings>
      </LightSourcesSettings>
     </Channel>
    </Channels></Dimensions>
   </Image>
   <Instrument>
    <Microscopes>
     <Microscope Id="Microscope:1" Name="Lattice Lightsheet"/>
    </Microscopes>
    <Detectors>
     <Detector Id="Detector:LLS1" Name="LLS1 (Hamamatsu Camera #1)"/>
    </Detectors>
    <Objectives>
     <Objective Id="Objective:1">
      <LensNA>0.44</LensNA><NominalMagnification>13.3</NominalMagnification>
     </Objective>
     <Objective Id="Objective:2">
      <Manufacturer><Model>Detection 44.83x</Model></Manufacturer>
      <LensNA>1.0</LensNA><NominalMagnification>44.83</NominalMagnification>
      <Immersion>Water</Immersion>
     </Objective>
    </Objectives>
   </Instrument>
  </Information>
  <HardwareSetting>
   <ParameterCollection Id="MTBStageAxisX">
    <Position Unit="µm">16292.391</Position>
   </ParameterCollection>
   <ParameterCollection Id="MTBStageAxisY">
    <Position Unit="µm">7167.696</Position>
   </ParameterCollection>
   <ParameterCollection Id="MTBFocus">
    <Position Unit="µm">-705.998</Position>
   </ParameterCollection>
  </HardwareSetting>
 </Metadata>
</ImageDocument>
"""


def test_parse_time_handles_zen_precision() -> None:
    t = M.parse_time("2026-06-29T10:02:14.0261453Z")
    assert t == datetime(2026, 6, 29, 10, 2, 14, 26145, tzinfo=timezone.utc)
    assert M.parse_time(None) is None
    assert M.parse_time("not a time") is None


def test_parse_header_reads_time_stage_and_focus() -> None:
    h = M.parse_header(ET.fromstring(HEADER_XML))
    assert h.time == M.parse_time("2026-06-29T10:02:14.0261453Z")
    assert (h.stage_x, h.stage_y, h.focus) == (16292.391, 7167.696, -705.998)


def test_parse_camera_offset_reads_the_header_or_falls_back() -> None:
    zen = ET.fromstring(
        '<ImageDocument><ConversionFactorOffset Status="Valid">'
        "110</ConversionFactorOffset></ImageDocument>"
    )
    assert M.parse_camera_offset(zen) == 110.0
    assert (
        M.parse_camera_offset(ET.fromstring("<ImageDocument/>"))
        == M.DEFAULT_CAMERA_OFFSET
    )


def test_parse_source_reads_channels_and_detection_objective() -> None:
    instrument, objective_settings, channels, zen = M.parse_source(
        ET.fromstring(HEADER_XML)
    )
    assert instrument.microscope.model == "Lattice Lightsheet"
    assert zen["zen_version"] == "3.12.0.00000"
    assert zen["bits"] == 16
    assert objective_settings is not None
    assert instrument.objectives[0].model == "Detection 44.83x"
    assert instrument.objectives[0].lens_na == 1.0
    (ch,) = channels
    assert ch.name == "EGFP"
    assert zen["exposure_ms"] == [pytest.approx(12.430132352941)]
    assert zen["acquisition_modes"] == ["LatticeLightsheet"]
    # both laser lines are listed; the one at the excitation wavelength is the channel's
    assert ch.light_source_settings.wavelength == 488
    assert [laser.wavelength for laser in instrument.lasers] == [488]
    assert instrument.detectors[0].model == "LLS1 (Hamamatsu Camera #1)"


def test_unknown_zen_words_map_to_other() -> None:
    assert (
        M._enum(ome.Channel_AcquisitionMode, "LatticeLightsheet")
        is ome.Channel_AcquisitionMode.OTHER
    )
    assert (
        M._enum(ome.Channel_AcquisitionMode, "WideField")
        is ome.Channel_AcquisitionMode.WIDE_FIELD
    )
    assert M._enum(ome.Channel_AcquisitionMode, None) is None
    assert M._color("#FF00FF00") == ome.Color("#00FF00")


def test_read_czi_xml_from_a_file(raw_folder: pathlib.Path) -> None:
    path = sorted(raw_folder.glob("*.czi"))[0]
    root = ET.fromstring(M.read_czi_xml(LocalFileSystem(), str(path)))
    assert root.tag == "ImageDocument"
    names = [c.get("Name") for c in root.iter("Channel") if c.get("Name")]
    assert names[: len(CHANNEL_NAMES)] == list(CHANNEL_NAMES)
