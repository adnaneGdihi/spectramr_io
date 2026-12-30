"""Slices and pixels below 1 mm: the gradients between pulse and readout last as long as their moments need."""

from typing import Any

import numpy as np
import pytest
from spectramr_io.pulseq import PulseqSequence, read_pulseq
from spectramr_io.sequence_blocks import Geometry, Writer
from spectramr_io.sequence_library import write_sequence
from spectramr_io.sequence_planar import refocused_planar

#: Pixels and a slice of 0.5 mm within the default 40 mT/m. The field of view is small to keep the files short: the
#: moments follow the pixel alone.
FINE: dict[str, Any] = {
    "matrix": (64, 64),
    "fov_mm": (32.0, 32.0),
    "slice_mm": 0.5,
    "dwell_us": 40.0,
    "dummies": 0,
}
SLICES = {
    "gradient_echo": {"tr_ms": 60.0, "te_ms": 15.0, "flip_deg": 15.0, "pulse_ms": 6.0},
    "spin_echo": {"tr_ms": 600.0, "te_ms": 60.0, "pulse_ms": 6.0},
    "multislice_spin_echo": {"tr_ms": 600.0, "te_ms": 60.0, "pulse_ms": 6.0, "slices": 2},
    "dixon": {"tr_ms": 80.0, "te_ms": (15.0, 30.0), "flip_deg": 15.0, "pulse_ms": 6.0},
    "radial": {"tr_ms": 80.0, "te_ms": 15.0, "flip_deg": 15.0, "pulse_ms": 6.0, "spokes": 2},
    "steam": {"tr_ms": 900.0, "te_ms": 80.0, "tm_ms": 60.0, "pulse_ms": 6.0},
}


def _file(family: str, **options: Any) -> PulseqSequence:
    more: dict[str, Any] = {"lines": range(64)} if family == "spin_echo" else {}
    return read_pulseq(write_sequence(family, **{**FINE, **more, **options}).encode())


@pytest.mark.parametrize("family", SLICES)
def test_a_half_millimetre_slice_is_written_within_the_limits(family):
    seq = _file(family, **SLICES[family])
    g = seq.gradients(1e-5, duration_s=min(seq.duration_s, 0.5))
    assert np.abs(g).max() <= 0.040 * (1 + 1e-4)
    assert np.abs(np.diff(g, axis=0)).max() / 1e-5 <= 150 * (1 + 1e-3)
    reach = max(np.abs(e.k[:, :2]).max() for e in seq.timeline())
    assert reach == pytest.approx(1000.0, rel=0.02)  # 1 / (2 * 0.5 mm)


def test_pixels_of_a_fifth_of_a_millimetre_are_encoded_at_the_echo_time_asked_for():
    small = {"fov_mm": (12.8, 12.8), "dwell_us": 80.0, "slice_mm": 3.0}
    lines = _file("gradient_echo", tr_ms=60.0, te_ms=12.0, flip_deg=15.0, **small).timeline()
    assert lines[0].k[0, :2] == pytest.approx([-2500.0, -2500.0], rel=1e-4)
    assert abs(lines[32].k[32, :2]).max() < 1e-2
    late = [e.sample_times_s[32] - e.t_excitation_s for e in lines]
    assert np.ptp(late) < 1e-9 and late[0] == pytest.approx(12e-3, abs=1.1e-5)


def test_a_longer_pulse_selects_the_same_slice_of_a_spin_echo_with_less_gradient():
    def most(pulse_ms: float) -> float:
        seq = _file("spin_echo", tr_ms=600.0, te_ms=60.0, slice_mm=2.0, pulse_ms=pulse_ms)
        return float(np.abs(seq.gradients(1e-5, duration_s=pulse_ms * 0.5e-3)[:, 2]).max())

    assert most(6.0) == pytest.approx(most(3.0) / 2, rel=1e-4)
    with pytest.raises(ValueError, match="slice-select gradient.*lengthen pulse_ms or the slice"):
        _file("spin_echo", tr_ms=600.0, te_ms=60.0)
    for wrong in (0.0, 3.01, 500.0):
        with pytest.raises(ValueError, match="pulse_ms"):
            _file("spin_echo", tr_ms=600.0, te_ms=60.0, pulse_ms=wrong)


def test_the_blips_of_an_echo_planar_train_last_as_long_as_small_fields_of_view_need():
    small: dict[str, Any] = {
        "dwell_us": 80.0,
        "fov_mm": (12.8, 12.8),
        "matrix": (32, 32),
        "slice_mm": 3.0,
        "acceleration": 2,
    }
    seq = _file("spin_echo_planar", te_ms=300.0, **small)
    echo = min(seq.timeline(), key=lambda e: abs(e.k[16, 1]))
    assert echo.k[16, :2] == pytest.approx([0.0, 0.0], abs=1e-2)
    assert echo.sample_times_s[16] - echo.t_excitation_s == pytest.approx(0.3, abs=1.1e-5)
    assert np.abs(seq.gradients(1e-5)).max() <= 0.040 * (1 + 1e-4)


def test_a_negative_first_partition_shortens_what_follows_the_refocusing_pulse():
    w = Writer(Geometry(matrix=(32, 32), fov_mm=(224.0, 224.0), slice_mm=1.8, dwell_us=5.0))
    kz = [(-1.0) ** (i + 1) * 60.0 for i in range(32)]  # cycles/m, as the blips of two bands
    lasted: list[int] = []
    refocused_planar(w, 100_000, 90.0, sampled=True, kz=kz, lobe=lambda: lasted.append(w.time))
    # A pulse, its ramp and the lobe: with kz both ramps keep the 1500 us of thicker slices.
    assert w.lasting(1500, w.crush - 60.0) == 1500 < w.lasting(1500, w.crush)
    assert lasted[0] == 2 * w.after_pulse + 1500
    assert lasted[1] == w.after_pulse + 50_000 + w.after_pulse + 1500
