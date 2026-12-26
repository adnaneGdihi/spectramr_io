"""Byte layout against ``ismrmrd.h``, and truncated, oversized, hostile and stalled input."""

import io
import socket
import struct
import time

import numpy as np
import pytest
import spectramr_io.mrd_stream as mrd
from spectramr_io._native import ismrmrd_flags
from spectramr_io.mrd_stream import grid, layout


def _samples():
    wave = np.zeros((), layout.WAVEFORM_DT)
    wave["version"], wave["channels"], wave["number_of_samples"], wave["waveform_id"] = 1, 2, 3, 5
    k = (np.arange(6).reshape(2, 3) * (1 + 2j)).astype(np.complex64)
    traj = np.arange(6, dtype=np.float32).reshape(3, 2)
    return [
        mrd.ConfigFile("simplefft"),
        mrd.ConfigText("<a/>"),
        mrd.Header("<ismrmrdHeader/>"),
        mrd.Text("héllo"),
        mrd.acquisition(k, traj, scan_counter=4, slice=1),
        mrd.image(np.arange(12, dtype=np.int16).reshape(3, 4), "<m/>", image_index=2),
        mrd.Waveform(wave, np.arange(6, dtype=np.uint32).reshape(2, 3)),
        mrd.Close(),
    ]


def _bytes(msg):
    return b"".join(mrd.encode(msg))


def _decoder(raw, **limits):
    return mrd.Decoder(io.BytesIO(raw).read, mrd.Limits(**limits))


def test_header_sizes_and_framing_of_the_standard():
    assert [t.itemsize for t in (layout.ACQUISITION_DT, layout.IMAGE_DT, layout.WAVEFORM_DT)] == [
        340, 198, 40,
    ]  # fmt: skip
    f = {
        n: layout.ACQUISITION_DT.fields[n][1]
        for n in ("flags", "channel_mask", "idx", "user_float")
    }
    assert f == {"flags": 2, "channel_mask": 40, "idx": 242, "user_float": 308}
    assert layout.IMAGE_DT.fields["average"][1] == 96
    cfg, _, head, text, acq, img, wave, close = map(_bytes, _samples())
    assert cfg == b"\x01\x00simplefft".ljust(1026, b"\0")
    assert head[:6] == struct.pack("<HI", 3, 17) and head[-1:] == b"\0"
    assert close == b"\x04\x00" and text[:2] == b"\x05\x00"
    assert acq[:2] == struct.pack("<H", 1008) and len(acq) == 2 + 340 + 24 + 48
    assert img[:2] == struct.pack("<H", 1022) and len(img) == 2 + 198 + 8 + 4 + 24
    assert img[2 + 198 : 2 + 198 + 8] == struct.pack("<Q", 4)
    assert wave[:2] == struct.pack("<H", 1026) and len(wave) == 2 + 40 + 24


def test_round_trip_of_every_message():
    stream = b"".join(map(_bytes, _samples()))
    decoder = _decoder(stream)
    for want in _samples():
        got = decoder.read()
        assert type(got) is type(want) and _bytes(got) == _bytes(want)
    assert decoder.read() is None and decoder.received == len(stream)


@pytest.mark.parametrize("msg", _samples()[:-1], ids=lambda m: type(m).__name__)
def test_every_truncation_raises(msg):
    raw = _bytes(msg)
    for n in {1, 2, 3, 7, len(raw) // 2, len(raw) - 1}:
        with pytest.raises(mrd.ProtocolError):
            _decoder(raw[:n]).read()


def _huge():
    acq = np.zeros((), layout.ACQUISITION_DT)
    acq["number_of_samples"], acq["active_channels"] = 65535, 65535
    traj = acq.copy()
    traj["trajectory_dimensions"] = 65535
    wave = np.zeros((), layout.WAVEFORM_DT)
    wave["number_of_samples"], wave["channels"] = 65535, 65535
    img = np.zeros((), layout.IMAGE_DT)
    img["data_type"], img["channels"], img["matrix_size"] = 8, 65535, (65535, 65535, 65535)
    return [
        struct.pack("<HI", 3, 0xFFFFFFFF),
        struct.pack("<H", 1008) + acq.tobytes(),
        struct.pack("<H", 1008) + traj.tobytes(),
        struct.pack("<H", 1026) + wave.tobytes(),
        struct.pack("<H", 1022) + img.tobytes() + struct.pack("<Q", 2**64 - 1),
        struct.pack("<H", 1022) + img.tobytes() + struct.pack("<Q", 0),
    ]


@pytest.mark.parametrize("raw", _huge())
def test_a_hostile_length_is_refused_before_it_is_read(raw):
    with pytest.raises(mrd.ProtocolError, match="exceed"):
        _decoder(raw).read()


def test_hostile_content_raises():
    img = np.zeros((), layout.IMAGE_DT)
    for raw, match in [
        (struct.pack("<H", 999), "identifier"),
        (b"GET / HTTP/1.1\r\n", "identifier"),
        (struct.pack("<HI", 5, 2) + b"\xff\0", "UTF-8"),
        (struct.pack("<H", 1022) + img.tobytes(), "data type"),
    ]:
        with pytest.raises(mrd.ProtocolError, match=match):
            _decoder(raw).read()
    with pytest.raises(mrd.ProtocolError, match="session exceeds"):
        d = _decoder(_bytes(mrd.Text("x" * 50)) * 4, max_session_bytes=100)
        for _ in range(4):
            d.read()


def test_encode_refuses_data_that_contradicts_its_header():
    acq = mrd.acquisition(np.zeros((2, 3), "c8"))
    acq.head["number_of_samples"] = 4
    with pytest.raises(ValueError, match="differs"):
        mrd.encode(acq)
    with pytest.raises(ValueError, match="unknown"):
        mrd.acquisition(np.zeros((1, 2), "c8"), colour=1)
    with pytest.raises(ValueError, match="data type"):
        mrd.image(np.zeros((2, 2), bool))
    with pytest.raises(ValueError, match="positive"):
        mrd.Limits(idle_timeout_s=0)


@pytest.mark.parametrize("limit", ["idle_timeout_s", "message_timeout_s", "session_timeout_s"])
def test_a_stalled_peer_times_out(limit):
    a, b = socket.socketpair()
    with a, b:
        channel = mrd.Channel(a, mrd.Limits(**{limit: 0.2}))
        b.sendall(struct.pack("<HI", 5, 100))
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            channel.receive()
        assert time.monotonic() - start < 2


def test_a_stream_without_close_raises():
    a, b = socket.socketpair()
    with a:
        channel = mrd.Channel(a)
        b.sendall(_bytes(mrd.Text("x")))
        b.close()
        with pytest.raises(mrd.ProtocolError, match="without a close"):
            list(channel.data())


def test_every_flag_bit():
    skipped = {19, 20, 23, 24, 26, 27, 28, 29, 30, 31}
    head = np.zeros((), layout.ACQUISITION_DT)
    for flag in range(1, 65):
        head["flags"] = 1 << (flag - 1)
        assert grid.is_imaging(head) == (flag not in skipped), flag
        assert ismrmrd_flags(int(head["flags"]))[1] == (flag in {22, 53, 54, 55, 56}), flag
        head["flags"] |= 1 << 20  # parallel calibration and imaging keeps flag 20 only
        assert grid.is_imaging(head) == (flag == 20 or flag not in skipped), flag
