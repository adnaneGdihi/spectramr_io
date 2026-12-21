"""`ismrmrd_header(text)` against `xml.etree`, the parser the spectraMR call sites replace."""

import xml.etree.ElementTree as ET

import pytest

sio = pytest.importorskip("spectramr_io", reason="build it first: make develop")
if not hasattr(sio, "ismrmrd_header"):
    pytest.skip("spectramr_io predates ismrmrd_header", allow_module_level=True)

NS = "{http://www.ismrm.org/ISMRMRD}"


def _xml(prefix: str, extra: str = "") -> str:
    """An M4Raw-shaped header; `prefix` is `ns0:` for a prefixed namespace or empty for the default."""
    decl = f"xmlns:{prefix[:-1]}" if prefix else "xmlns"

    def t(name: str, body: str) -> str:
        return f"<{prefix}{name}>{body}</{prefix}{name}>"

    def xyz(name: str, x: str, y: str, z: str) -> str:
        return t(name, t("x", x) + t("y", y) + t("z", z))

    def limit(name: str, lo: int, hi: int, c: int) -> str:
        return t(name, t("minimum", str(lo)) + t("maximum", str(hi)) + t("center", str(c)))

    enc = (
        t("encodedSpace", xyz("matrixSize", "640", "320", "1") + xyz("fieldOfView_mm", "440", "220", "5.5"))
        + t("reconSpace", xyz("matrixSize", "320", "320", "1") + xyz("fieldOfView_mm", "220", "220", "5.5"))
        + t("sliceThickness", "5.0")
        + t("spacingBetweenSlices", "6.0")
        + t("trajectory", "cartesian")
        + t("encodingLimits", limit("kspace_encoding_step_1", 0, 195, 97))
    )
    seq = "".join(
        t(n, v)
        for n, v in [("TR", "500.0"), ("TR", "600"), ("TE", "18.4"), ("TI", "0.0"), ("flipAngle_deg", "180.0"),
                     ("echo_train_length", "2"), ("sequence_type", "SpinEcho_TRA"), ("echo_spacing", "16.3ms")]
    )  # fmt: skip
    asi = t("systemVendor", " XinGaoYi Co.,Ltd.") + t("systemFieldStrength_T", "0.3") + t("receiverChannels", "4")
    user = t("userParameters", "".join(
        t("userParameterDouble", t("name", n) + t("value", v))
        for n, v in [("Other", "1"), ("PixelBandwidth", "260.5")]
    ))  # fmt: skip
    return (
        f'<{prefix}ismrmrdHeader {decl}="http://www.ismrm.org/ISMRMRD">'
        + t("measurementInformation", t("patientPosition", "HFS") + t("protocolName", "T1_SE"))
        + t("acquisitionSystemInformation", asi)
        + t("encoding", enc)
        + t("sequenceParameters", seq)
        + user
        + extra
        + f"</{prefix}ismrmrdHeader>"
    )


def _etree(text: str) -> dict:
    """The fields as the five `xml.etree` call sites read them (first encoding)."""
    root = ET.fromstring(text)
    enc = root.find(f"{NS}encoding")
    asi = root.find(f"{NS}acquisitionSystemInformation")
    seq = root.find(f"{NS}sequenceParameters")

    def triple(node, conv):
        return tuple(conv(node.findtext(f"{NS}{a}")) for a in "xyz")

    lim = enc.find(f"{NS}encodingLimits/{NS}kspace_encoding_step_1")
    bandwidth = None
    for node in root.findall(f"{NS}userParameters/{NS}userParameterDouble"):
        if node.findtext(f"{NS}name").strip().lower() == "pixelbandwidth":
            bandwidth = float(node.findtext(f"{NS}value"))
    return {
        "system_vendor": asi.findtext(f"{NS}systemVendor").strip(),
        "system_field_strength_T": float(asi.findtext(f"{NS}systemFieldStrength_T")),
        "receiver_channels": int(asi.findtext(f"{NS}receiverChannels")),
        "trajectory": enc.findtext(f"{NS}trajectory"),
        "encoded_matrix": triple(enc.find(f"{NS}encodedSpace/{NS}matrixSize"), int),
        "encoded_fov_mm": triple(enc.find(f"{NS}encodedSpace/{NS}fieldOfView_mm"), float),
        "recon_matrix": triple(enc.find(f"{NS}reconSpace/{NS}matrixSize"), int),
        "TR": [float(e.text) for e in seq.findall(f"{NS}TR")],
        "TE": [float(e.text) for e in seq.findall(f"{NS}TE")],
        "TI": [float(e.text) for e in seq.findall(f"{NS}TI")],
        "flip_angle_deg": [float(e.text) for e in seq.findall(f"{NS}flipAngle_deg")],
        "sequence_type": seq.findtext(f"{NS}sequence_type"),
        "echo_spacing": seq.findtext(f"{NS}echo_spacing"),
        "echo_train_length": float(seq.findtext(f"{NS}echo_train_length")),
        "slice_thickness_mm": float(enc.findtext(f"{NS}sliceThickness")),
        "slice_spacing_mm": float(enc.findtext(f"{NS}spacingBetweenSlices")),
        "protocol_name": root.findtext(f"{NS}measurementInformation/{NS}protocolName"),
        "bandwidth_hz_px": bandwidth,
        "step1": tuple(int(lim.findtext(f"{NS}{k}")) for k in ("minimum", "maximum", "center")),
    }


@pytest.mark.parametrize("prefix", ["", "ns0:"])
def test_fields_equal_xml_etree(prefix):
    text = _xml(prefix)
    got = sio.ismrmrd_header(text)
    want = _etree(text)
    step1 = got.pop("encoding_limits")["kspace_encoding_step_1"]
    assert step1 == want.pop("step1")
    for key, value in want.items():
        assert got[key] == value, key
    assert got["n_encodings"] == 1
    assert got["patient_position"] == "HFS"
    assert got["averages"] is None


def test_an_absent_element_is_none_and_a_bare_header_reads():
    got = sio.ismrmrd_header("<ismrmrdHeader><sequenceParameters><TE>2</TE></sequenceParameters></ismrmrdHeader>")
    assert got["TE"] == [2.0]
    assert got["encoded_matrix"] is None
    assert got["system_vendor"] is None
    assert got["bandwidth_hz_px"] is None


@pytest.mark.parametrize(
    "text",
    [
        "<ismrmrdHeader>",
        "<ismrmrdHeader><a></b></ismrmrdHeader>",
        "<other><x>1</x></other>",
        "",
        "<ismrmrdHeader><sequenceParameters><TR>fast</TR></sequenceParameters></ismrmrdHeader>",
    ],
)
def test_a_malformed_header_raises(text):
    with pytest.raises(ValueError):
        sio.ismrmrd_header(text)


def test_an_encoding_past_the_last_raises():
    with pytest.raises(ValueError):
        sio.ismrmrd_header(_xml(""), 1)
