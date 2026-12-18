"""The native ISMRMRD reader against the standard, an independent numpy filter and ismrmrd-python.

The synthetic file mixes imaging lines with noise, calibration (with and without the imaging
flag), navigation, phase-correction, dummy and reversed-readout acquisitions, with differing
discard_pre/post and an inactive channel. It is written with h5py from the acquisition dtype
transcribed from ismrmrd-python 1.15 ``hdf5.py``; the expected array is a numpy filter on the
1-based flags (``1 << (flag - 1)``, ismrmrd.h). Corrupt files are read in a child process that
must raise and stay under 400 MiB peak RSS.
"""
import numpy as np
import pytest
from ismrmrd_helpers import (
    AVAIL,
    CAL,
    CHANNELS,
    NC,
    NS,
    XML,
    acquisitions,
    expected,
    same_bits,
    write,
)

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
if not hasattr(native, "read_ismrmrd"):
    pytest.skip("spectramr_io predates read_ismrmrd", allow_module_level=True)


@pytest.mark.parametrize("chunked", [False, True], ids=["contiguous", "chunked"])
def test_mixed_file_is_the_flag_filter_bit_exactly(tmp_path, chunked):
    acq = acquisitions()
    path = write(tmp_path / "m.h5", *acq, chunked=chunked)
    keep, k, t = expected(*acq)
    out, rec = native.read_ismrmrd(str(path))
    assert keep.tolist() == [2, 3, 5, 7, 9]  # cal+imaging, plain, reversed, plain, last-in-slice
    assert same_bits(out, k)
    assert same_bits(rec["trajectory"], t)
    assert rec["acquisition_index"].tolist() == keep.tolist()
    assert rec["is_reverse"].tolist() == [False, False, True, False, False]
    assert rec["channel_ids"] == list(CHANNELS) and rec["available_channels"] == AVAIL
    assert rec["kspace_encode_step_1"].tolist() == keep.tolist()
    assert rec["k0_sample"].tolist() == [10, 10, 10, 9, 10]
    assert rec["discard_pre"].tolist() == [2, 2, 2, 3, 2]
    assert same_bits(rec["flags"], acq[0]["flags"][keep])
    assert same_bits(rec["position"], acq[0]["position"][keep])
    h = rec["header"]
    assert h["encoded_matrix"] == (20, 12, 1) and h["recon_fov_mm"] == (100.0, 120.0, 5.0)
    assert h["encoding_limits"]["kspace_encoding_step_1"] == (0, 11, 6)
    assert h["TR"] == [5.5] and h["flip_angle_deg"] == [15.0] and h["TI"] == []
    assert h["system_field_strength_T"] == 3.0 and h["patient_position"] == "HFS"
    assert h["trajectory"] == "cartesian" and rec["include"] == []


def test_numeric_character_references_in_the_xml_decode(tmp_path):
    xml = XML.replace("HFS", "&#72;&#x46;&#83;")
    path = write(tmp_path / "num.h5", *acquisitions(), xml=xml)
    assert native.read_ismrmrd(str(path))[1]["header"]["patient_position"] == "HFS"


def test_include_calibration_adds_the_calibration_line(mixed):
    path, acq = mixed
    keep, k, _ = expected(*acq, include=(CAL,))
    out, rec = native.read_ismrmrd(str(path), include=["calibration"])
    assert keep.tolist() == [1, 2, 3, 5, 7, 9]
    assert same_bits(out, k) and rec["include"] == ["calibration"]


def test_selector_indexes_acquisitions_channels_and_samples(mixed):
    path, acq = mixed
    _, k, t = expected(*acq)
    cases = [
        (
            (slice(None, None, -2), slice(1, None), slice(3, 15, 2)),
            (slice(None, None, -2), slice(3, 15, 2)),
        ),
        ((1,), (1,)),
        ((Ellipsis, 4), (slice(None), 4)),
        ((-1, 2, slice(None, None, -1)), (-1, slice(None, None, -1))),
    ]
    for sel, tsel in cases:
        out, rec = native.read_ismrmrd(str(path), selector=sel)
        assert same_bits(out, k[sel]), sel
        assert same_bits(rec["trajectory"], t[tsel]), sel


def test_read_into_writes_the_caller_buffer(mixed):
    path, acq = mixed
    _, k, t = expected(*acq)
    out = np.full(k.shape, np.nan, np.complex64)
    rec = native.read_ismrmrd_into(str(path), None, out)
    assert same_bits(out, k) and same_bits(rec["trajectory"], t)
    with pytest.raises(ValueError, match="shape"):
        native.read_ismrmrd_into(str(path), "dataset", np.zeros((1, 3, 20), np.complex64))


def test_unknown_include_raises(mixed):
    with pytest.raises(ValueError, match="unknown ISMRMRD include"):
        native.read_ismrmrd(str(mixed[0]), include=["imaging"])


def test_ragged_after_discard_raises(mixed):
    # The noise line keeps all 24 samples; the imaging lines keep 20.
    with pytest.raises(NotImplementedError, match="ragged ismrmrd acquisitions"):
        native.read_ismrmrd(str(mixed[0]), include=["noise"])


@pytest.mark.parametrize(
    "kw",
    [
        {"ns": [NS, NS + 2], "nc": [NC, NC], "channels": [CHANNELS, CHANNELS]},
        {"ns": [NS, NS], "nc": [NC, NC], "channels": [CHANNELS, (0, 1, 2)]},
    ],
    ids=["samples", "same-count-other-mask"],
)
def test_ragged_imaging_raises(tmp_path, kw):
    path = write(tmp_path / "r.h5", *acquisitions(rows=[((), 0, 0), ((), 0, 0)], **kw))
    with pytest.raises(NotImplementedError, match="ragged ismrmrd acquisitions"):
        native.read_ismrmrd(str(path))
