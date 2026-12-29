"""The written sequence families: loaded, on the grid, and their played signal against closed forms.
SIMULATED data."""

import hashlib
import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch
from _twin_helpers import image, uniform_maps
from spectramr_io import _native
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_blocks import Geometry, Writer
from spectramr_io.sequence_encoding import encode, is_cartesian, played_kspace
from spectramr_io.sequence_events import pulse_row
from spectramr_io.sequence_library import families, family_options, parsed_sequence, write_sequence

N, FOV = 32, (224.0, 224.0)
GEOMETRY: dict[str, Any] = {"matrix": (N, N), "fov_mm": FOV, "slice_mm": 5.0}
OPTIONS: dict[str, dict[str, Any]] = {
    "balanced_ssfp": {"tr_ms": 6.0, "flip_deg": 40.0},
    "diffusion_echo_planar": {"te_ms": 60.0, "dwell_us": 8.0, "b_value": 300.0},
    "echo_planar": {"te_ms": 30.0, "dwell_us": 10.0},
    "fast_spin_echo": {"tr_ms": 3000.0, "te_ms": 40.0, "echo_train": 8, "echo_spacing_ms": 10.0},
    "gradient_echo": {"tr_ms": 20.0, "te_ms": 5.0, "flip_deg": 25.0},
    "inversion_recovery": {"tr_ms": 2000.0, "te_ms": 15.0, "ti_ms": 500.0},
    "late_gadolinium": {
        "rr_ms": 800.0, "trigger_delay_ms": 600.0, "ti_ms": 300.0, "segments": 8, "te_ms": 4.0,
        "echo_spacing_ms": 9.0, "flip_deg": 15.0, "dummies": 1,
    },
    "mprage": {
        "tr_ms": 2000.0, "ti_ms": 600.0, "te_ms": 4.0, "echo_spacing_ms": 9.0, "flip_deg": 8.0,
    },
    "multislice_echo_planar": {"tr_ms": 100.0, "te_ms": 30.0, "slices": 1, "dwell_us": 10.0},
    "multislice_gradient_echo": {"tr_ms": 20.0, "te_ms": 5.0, "flip_deg": 25.0, "slices": 1},
    "multislice_spin_echo": {"tr_ms": 500.0, "te_ms": 15.0, "slices": 1},
    "phase_contrast": {"tr_ms": 25.0, "te_ms": 8.0, "flip_deg": 25.0, "venc_cm_s": 100.0},
    "pseudo_continuous_labelling": {
        "te_ms": 30.0, "dwell_us": 10.0, "condition": "label", "label_ms": 20.0, "delay_ms": 50.0,
    },
    "spin_echo": {"tr_ms": 500.0, "te_ms": 15.0, "dwell_us": 20.0},
    "spin_echo_planar": {"te_ms": 40.0, "dwell_us": 10.0},
    "steam": {"tr_ms": 800.0, "te_ms": 30.0, "tm_ms": 50.0},
    "velocity_selective_labelling": {
        "te_ms": 30.0, "dwell_us": 10.0, "condition": "label", "delay_ms": 50.0,
    },
    "vessel_encoded_labelling": {
        "te_ms": 30.0, "dwell_us": 10.0, "labelled_mm": (0.0, 0.0), "control_mm": (40.0, 0.0),
        "label_ms": 20.0, "delay_ms": 50.0,
    },
}  # fmt: skip
TE = {name: o.get("te_ms", 3.0) for name, o in OPTIONS.items()}
#: From the first of its three pulses.
TE["steam"] = 80.0
#: The readouts of these follow each other within a shot: ``tr_ms`` is not the time between excitations.
SHOTS = {"mprage", "late_gadolinium", "multislice_echo_planar"}
#: A frequency offset, which needs full pulses.
OFFSET = {"pseudo_continuous_labelling", "vessel_encoded_labelling"}
#: Tested where their images are told apart or gridded: test_sequence_noncartesian and the files of their modules.
ELSEWHERE = {
    "dixon", "fingerprinting", "molli", "mp2rage", "radial", "spiral", "ultrashort_echo", "zero_echo",
}  # fmt: skip
#: MD5 of the files that the families of 0.1.1 wrote before phase encodes could be left out.
BYTES = {
    "balanced_ssfp": "3310796c3e1a52e9420298bad7133def",
    "echo_planar": "b11d92a686506f28d099fcedb9ae8899",
    "fast_spin_echo": "24420514b56b612d58be0783cad710cf",
    "gradient_echo": "77730f708d25d8d07993de13c266fa81",
    "inversion_recovery": "0a9655d1dd04f5c19acaec81d30f794a",
    "multislice_gradient_echo": "319aeba3841ff5eb4fc45a0bc39e323c",
    "multislice_spin_echo": "90189c7cd1af127e276fb4874d726e85",
    "phase_contrast": "717fcdfbecf5be765d1b80c77db6824c",
    "spin_echo": "9342cfcc8cb73381fbc49b138358923b",
    "spin_echo_planar": "b0d221e57b9371ad456c1a5fd2bc3b0c",
}


def written(family, **options):
    return write_sequence(family, **{**GEOMETRY, **OPTIONS[family], **options})


def kspace(family, maps, scanner=None, **options):
    code = encode(written(family, **options))
    scanner = scanner or ScannerCondition(3.0, 1, coil_seed=None)
    out = play(code.sequence, maps, scanner, matrix=(N, N), noise_seed=None, min_amplitude=1e-3)
    return played_kspace(out.signal, code, (N, N), FOV)[0][0]


def centre(family, maps, **options):
    """The mean magnitude of the object per pixel, from the k = 0 sample of a uniform object."""
    return abs(complex(kspace(family, maps, **options)[N // 2, N // 2])) / N


def test_every_family_covers_the_grid_once_with_its_stated_timing():
    assert set(OPTIONS) == set(families()) - ELSEWHERE
    for family in sorted(OPTIONS):
        code = encode(written(family))
        assert code.sequence.signature == "verified", family
        samples = torch.arange(len(code.k), dtype=torch.float32)[None].to(torch.complex64)
        assert played_kspace(samples, code, (N, N), FOV)[1].all(), family
        assert code.te_ms == pytest.approx(TE[family], abs=0.02), family
        if "tr_ms" in OPTIONS[family] and family not in SHOTS:
            assert code.tr_ms == pytest.approx(OPTIONS[family]["tr_ms"], abs=1e-6), family
        if family not in SHOTS:
            assert code.ti_ms == pytest.approx(OPTIONS[family].get("ti_ms", 0.0), abs=1e-6), family
        planar = family.endswith(("planar", "labelling"))
        assert code.echo_train == (N if planar else 8 if family == "fast_spin_echo" else 1), family


@pytest.mark.parametrize("family", sorted(BYTES))
def test_the_families_without_new_options_keep_their_bytes(family):
    # The rows of this table are the options those files were written with.
    assert hashlib.md5(written(family).encode()).hexdigest() == BYTES[family]


@pytest.mark.parametrize("family", sorted(set(OPTIONS) - {"spin_echo"}))
def test_pypulseq_reads_the_same_trajectory(family, tmp_path):
    pp = pytest.importorskip("pypulseq", reason="pypulseq (test tool only) is not installed")
    path = tmp_path / "x.seq"
    path.write_text(written(family))
    other = pp.Sequence()
    other.read(str(path))
    want = other.calculate_kspace()[0]
    np.testing.assert_allclose(encode(written(family)).k.T[:2], want[:2], atol=1e-3)


@pytest.mark.parametrize("family", sorted(set(OPTIONS) - OFFSET))
def test_each_family_images_the_object_where_it_is(family):
    maps = uniform_maps(N, N, t1=600.0, t2=300.0, pd=1.0, adc=0.0)
    maps.pd[:] = 0.0
    maps.pd[12:24, 30:52] = 1.0  # rows 6 to 11, columns 15 to 25
    got = abs(image(kspace(family, maps).numpy()))
    want = np.zeros((N, N))
    want[6:12, 15:26] = 1.0
    assert np.corrcoef(got.ravel(), want.ravel())[0, 1] > 0.93


def test_the_signals_follow_their_closed_forms():
    t1, t2 = 700.0, 90.0
    maps = uniform_maps(N, N, t1=t1, t2=t2, pd=1.0, adc=0.0)
    e = lambda t, tau: math.exp(-t / tau)  # noqa: E731
    # An inversion recovery spin echo in the steady state, whose 180 comes at TE / 2.
    for ti in (100.0, 485.0, 1500.0):
        want = 1 - 2 * e(ti, t1) + 2 * e(2000.0 - 7.5, t1) - e(2000.0, t1)
        got = centre("inversion_recovery", maps, ti_ms=ti)
        assert got == pytest.approx(abs(want) * e(15.0, t2), abs=5e-3), ti
    # 180 degree trains: T2 decay to the effective echo, recovery from the last refocusing pulse.
    for te in (10.0, 40.0, 80.0):
        want = e(te, t2) * (1 - e(3000.0 - 80.0, t1))
        assert centre("fast_spin_echo", maps, te_ms=te) == pytest.approx(want, rel=0.02), te
    assert centre("echo_planar", maps) == pytest.approx(e(30.0, t2), rel=2e-3)
    assert centre("spin_echo_planar", maps) == pytest.approx(e(40.0, t2), rel=2e-3)
    a = math.radians(25.0)
    ernst = math.sin(a) * (1 - e(20, t1)) / (1 - math.cos(a) * e(20, t1)) * e(5, t2)
    assert centre("gradient_echo", maps) == pytest.approx(ernst, rel=0.05)
    a = math.radians(40.0)
    bssfp = math.sin(a) * (1 - e(6, t1)) / (
        1 - (e(6, t1) - e(6, t2)) * math.cos(a) - e(6, t1) * e(6, t2)
    ) * e(3, t2)  # fmt: skip
    assert centre("balanced_ssfp", maps) == pytest.approx(bssfp, rel=0.02)


def test_what_a_family_cannot_play_is_refused_by_name():
    with pytest.raises(ValueError, match=r"unknown sequence family 'rosette'"):
        write_sequence("rosette")
    with pytest.raises(ValueError, match=r"gradient_echo has no option \['ti_ms'\]"):
        written("gradient_echo", ti_ms=100.0)
    assert "ti_ms" in family_options("inversion_recovery")
    for family, options, match in (
        ("gradient_echo", {"te_ms": 1.5}, "te_ms"),
        ("gradient_echo", {"tr_ms": 6.0}, "tr_ms"),
        ("gradient_echo", {"flip_deg": 0.0}, "flip_deg"),
        ("gradient_echo", {"dwell_us": 1.0}, "max_grad_mt_m"),
        ("gradient_echo", {"dummies": -1}, "dummies"),
        ("gradient_echo", {"matrix": (31, 32)}, "even"),
        ("fast_spin_echo", {"te_ms": 45.0}, "multiples"),
        ("fast_spin_echo", {"echo_train": 5}, "divide"),
        ("fast_spin_echo", {"echo_spacing_ms": 5.0, "te_ms": 40.0}, "echo_spacing_ms"),
        ("balanced_ssfp", {"tr_ms": 3.0}, "too short"),
        ("echo_planar", {"te_ms": 5.0}, "te_ms"),
        ("spin_echo_planar", {"te_ms": 20.0}, "te_ms"),
        ("inversion_recovery", {"ti_ms": 2.0}, "ti_ms"),
    ):
        with pytest.raises(ValueError, match=match):
            written(family, **options)


def test_a_pulse_of_an_unknown_use_is_refused():
    w = Writer(Geometry(**GEOMETRY))
    with pytest.raises(ValueError, match="unknown use 'x' of a pulse"):
        w.pulse(90.0, 0.0, "x")
    with pytest.raises(ValueError, match="unknown use 'x' of a pulse"):
        pulse_row(w, np.ones(10), "x")
    # Every letter of the format is one the reader takes back.
    for use in "erispou":
        w.pulse(20.0, 0.0, use)
        w.read()
        w.spoiler(1)
    pulses = _native.sequence_pulse_events(read_pulseq(w.text("uses").encode()).native)
    assert "".join(pulses["use"]) == "erispou"


def test_a_trajectory_off_the_grid_or_read_twice_is_refused():
    code = encode(written("gradient_echo"))
    signal = torch.zeros((1, len(code.k)), dtype=torch.complex64)
    assert is_cartesian(code, FOV) and not is_cartesian(code, (224.0, 300.0))
    assert np.array_equal(code.readout, np.repeat(np.arange(N), N))
    with pytest.raises(ValueError, match="not Cartesian"):
        played_kspace(signal, code, (N, N), (224.0, 300.0))
    with pytest.raises(ValueError, match="beyond"):
        played_kspace(signal, code, (N, 16), FOV)
    code.k[0] = code.k[1]
    with pytest.raises(ValueError, match="twice"):
        played_kspace(signal, code, (N, N), FOV)


def test_the_spoiler_of_a_thin_slice_takes_longer_and_that_of_a_thick_one_does_not():
    for slice_mm, grows in ((5.0, False), (3.0, True), (2.0, True)):
        w = Writer(Geometry(matrix=(16, 16), fov_mm=(224.0, 224.0), slice_mm=slice_mm))
        w.spoiler(5)
        assert (w.time > 3000) is grows
        _, amp = w._trapezoid(w.time, 5 * w.spoil)
        assert abs(amp) <= w.grad


def test_a_kept_placement_is_not_changed_by_its_caller():
    code = encode(written("gradient_echo"))
    signal = torch.ones((1, len(code.k)), dtype=torch.complex64)
    first, mask = played_kspace(signal, code, (N, N), FOV)
    mask.zero_()
    again, kept = played_kspace(signal, code, (N, N), FOV)
    assert torch.equal(first, again) and kept.all()


@pytest.mark.parametrize("family", sorted(OPTIONS))
def test_the_pulse_roles_are_those_of_the_sampled_pulses(family):
    native = read_pulseq(written(family).encode()).native
    pulses = _native.sequence_pulses(native)
    roles = _native.sequence_pulse_roles(native)
    assert roles == [(p["excitation"], p["refocusing"]) for p in pulses]
    refocused = {
        "multislice_spin_echo",
        "spin_echo",
        "spin_echo_planar",
        "fast_spin_echo",
        "inversion_recovery",
        "diffusion_echo_planar",
    }
    assert any(e for e, _ in roles) and any(r for _, r in roles) == (family in refocused)


def test_a_parsed_sequence_is_kept_per_option_and_not_changed_by_its_caller():
    options = GEOMETRY | OPTIONS["gradient_echo"]
    first = parsed_sequence("gradient_echo", dummies=1, **options)
    again = parsed_sequence("gradient_echo", dummies=1, **options)
    assert again.native is first.native
    assert first == read_pulseq(written("gradient_echo", dummies=1).encode())
    first.definitions["FOV"] = "changed"
    assert parsed_sequence("gradient_echo", dummies=1, **options) == again
    other = parsed_sequence("gradient_echo", dummies=2, **options)
    assert other.native is not again.native and other.md5 != again.md5
    # Equal to 1 as a key, and refused by the family.
    with pytest.raises(ValueError, match="dummies"):
        parsed_sequence("gradient_echo", dummies=True, **options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("family", sorted(set(OPTIONS) - OFFSET))
def test_cuda_plays_every_family_as_the_cpu_does(family):
    maps = uniform_maps(N, N, t1=600.0, t2=80.0, pd=1.0)
    maps.pd[:20] = 0.3
    want = kspace(family, maps)
    moved = {n: getattr(maps, n).cuda() for n in ("t1_ms", "t2_ms", "pd", "adc", "ppm")}
    got = kspace(family, replace(maps, **moved))
    assert got.device.type == "cuda"
    torch.testing.assert_close(got.cpu(), want, atol=1e-4 * want.abs().max().item(), rtol=0.0)
