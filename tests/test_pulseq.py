"""The ``.seq`` reader, timeline and writer against closed forms, pypulseq and crafted bad files."""

import hashlib

import numpy as np
import pytest
from _twin_helpers import GAMMA, pair_seq, protocol, sequence
from spectramr_io.pulseq import read_pulseq, write_spin_echo


def _b_formula(g_hz_m):
    """The trapezoid pair: e rise, d rise + flat, D separation."""
    e, d, sep = 0.5e-3, 20e-3, 35e-3
    s = d**2 * (sep - d / 3) + e**3 / 30 - d * e**2 / 6
    return (2 * np.pi * g_hz_m) ** 2 * s / 1e6


@pytest.mark.parametrize("version", [14, 15])
def test_b_of_a_trapezoid_pair_is_the_closed_form(version):
    g = 40e-3 * GAMMA
    seq = read_pulseq(pair_seq(g, version=version))
    assert seq.signature == "absent" and seq.version[1] == version % 10
    (ev,) = seq.timeline()
    assert _b_formula(g) == pytest.approx(1297.67, rel=1e-4)
    assert ev.b == pytest.approx(_b_formula(g), rel=1e-3)
    assert ev.te_s == pytest.approx(60e-3, abs=1e-9)
    assert ev.flip_excitation_deg == pytest.approx(90) and ev.flip_refocusing_deg == pytest.approx(
        180
    )
    b = ev.b_tensor
    assert b[0, 0] == pytest.approx(ev.b) and np.allclose(b - np.diag([ev.b, 0, 0]), 0)


def test_the_writer_puts_k_zero_on_te_and_phase_encode_on_the_grid():
    seq = sequence(ny=8, nx=16, lines=[1, 4, 6], fov_mm=(200.0, 240.0), te_ms=30.0, tr_ms=500.0)
    assert seq.signature == "verified" and seq.version == (1, 5, 0)
    events = seq.timeline()
    assert [round(e.k[8, 1] * 0.2) for e in events] == [-3, 0, 2]
    for e in events:
        np.testing.assert_allclose(e.k[:, 0] * 0.24, np.arange(16) - 8, atol=1e-4)
        assert e.te_s == pytest.approx(30e-3, abs=1e-9)
        assert e.sample_times_s[8] - e.t_excitation_s == pytest.approx(30e-3, abs=1e-9)
        assert e.tr_s == pytest.approx(0.5, abs=1e-9)
        assert 0 < e.b < 5
    dummies = read_pulseq(write_spin_echo(protocol(ny=4, nx=4, dummies=2)).encode())
    assert dummies.timeline()[0].repetition == 2


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_the_requested_b_is_the_computed_b_on_the_named_axis(axis):
    ev = sequence(b_value=1000.0, b_axis=axis).timeline()
    i = "xyz".index(axis)
    for e in ev:
        assert e.b == pytest.approx(1000, rel=5e-3)
        assert e.b_tensor[i, i] > 0.98 * e.b
    assert sequence(b_value=500.0).timeline()[0].b == pytest.approx(500, rel=5e-3)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"b_value": 1000.0, "te_ms": 20.0}, "at most|no room"),
        ({"b_value": 1000.0, "max_grad_mt_m": 10.0}, "at most"),
        ({"te_ms": 4.0}, "too short"),
        ({"tr_ms": 50.0}, "shorter than one repetition"),
        ({"b_axis": "q"}, "b_axis"),
        ({"lines": [8]}, "outside"),
        ({"lines": []}, "empty"),
        ({"nx": 7}, "even"),
        ({"dwell_us": 5.0}, "whole number"),
    ],
)
def test_the_writer_refuses_by_name(kw, match):
    with pytest.raises(ValueError, match=match):
        write_spin_echo(protocol(**kw))


def _unsigned():
    text = write_spin_echo(protocol(ny=4, nx=4, dummies=0, lines=[2]))
    return text[: text.index("\n[SIGNATURE]")]


@pytest.mark.parametrize(
    ("old", "new", "error", "match"),
    [
        ("minor 5", "minor 3", NotImplementedError, "version 1.3"),
        ("GradientRasterTime 1e-05\n", "", ValueError, "GradientRasterTime"),
        ("[SHAPES]", "[ROTATIONS]", ValueError, r"line \d+: unknown section"),
        ("Name spin_echo", "RequiredExtensions ROTATIONS", NotImplementedError, "ROTATIONS"),
        ("[SHAPES]", "[EXTENSIONS]\n1 1 1 0\nextension TRIGGERS 1\n[SHAPES]", NotImplementedError,
         "TRIGGERS"),
        ("[SHAPES]", "[EXTENSIONS]\nextension DELAYS 1\n[SHAPES]", NotImplementedError, "DELAYS"),
        ("num_samples 3000", "num_samples 2999", ValueError, "decompress"),
        ("[BLOCKS]\n1 ", "[BLOCKS]\n1 x", ValueError, "line"),
        ("\n[ADC]\n1 4 20000", "\n[ADC]\n1 4000 20000", ValueError, "longer than the block"),
        ("\n[ADC]\n1 ", "\n[ADC]\n7 ", ValueError, "ADC event 1, which is not defined"),
    ],
)  # fmt: skip
def test_the_reader_refuses_a_file_it_cannot_honour(old, new, error, match):
    text = _unsigned()
    assert old in text, old
    with pytest.raises(error, match=match):
        read_pulseq(text.replace(old, new, 1).encode())


def test_binary_and_signature_mismatch_are_refused():
    with pytest.raises(NotImplementedError, match="binary"):
        read_pulseq(b"\x01pulseq\x02\x00\x00")
    signed = write_spin_echo(protocol(ny=4, nx=4))
    body = signed[: signed.index("\n[SIGNATURE]")]
    assert f"Hash {hashlib.md5(body.encode()).hexdigest()}" in signed
    assert read_pulseq(signed.encode()).md5 == hashlib.md5(body.encode()).hexdigest()
    with pytest.raises(ValueError, match="signature does not match"):
        read_pulseq(signed.replace("Name spin_echo", "Name spin_echO").encode())


def test_a_stated_b_value_is_ignored():
    text = _unsigned().replace("Name spin_echo", "Name spin_echo\nb_value 5000")
    seq = read_pulseq(text.encode())
    assert seq.definitions["b_value"] == "5000" and seq.timeline()[0].b < 5


def test_pypulseq_loads_the_file_with_the_same_k_and_timing(tmp_path):
    pp = pytest.importorskip("pypulseq", reason="pypulseq (test tool only) is not installed")
    text = write_spin_echo(protocol(ny=8, nx=16, b_value=1000.0, dummies=1))
    path = tmp_path / "se.seq"
    path.write_text(text)
    other = pp.Sequence()
    other.read(str(path))
    k_adc, _, t_exc, t_ref, t_adc = other.calculate_kspace()
    events = read_pulseq(path).timeline()
    ours_t = np.concatenate([e.sample_times_s for e in events])
    ours_k = np.concatenate([e.k for e in events]).T
    np.testing.assert_allclose(t_adc, ours_t, rtol=1e-6, atol=0)
    np.testing.assert_allclose(k_adc, ours_k, rtol=0, atol=1e-6 * np.abs(k_adc).max())
    np.testing.assert_allclose(t_exc[1:], [e.t_excitation_s for e in events], rtol=1e-6)
    np.testing.assert_allclose(t_ref[1:], [e.t_refocusing_s for e in events], rtol=1e-6)
    assert other.duration()[0] == pytest.approx(read_pulseq(path).duration_s, rel=1e-9)
