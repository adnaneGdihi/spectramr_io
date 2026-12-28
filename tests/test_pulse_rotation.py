"""The spinors of RF pulses against a stepped Bloch solution written in the helpers."""

from typing import Any

import numpy as np
import pytest
import torch
from _pulse_helpers import samples_of, stepped_bloch
from spectramr_io.pulse_rotation import Rotation, _matrix, relaxation_error, stepped
from spectramr_io.rf_design import (
    RFPulse,
    adiabatic_pulse,
    caipi_phases,
    multiband,
    schroeder_phases,
    slr_pulse,
)

HS: dict[str, Any] = {"samples": 500, "duration_ms": 10.0, "bandwidth_hz": 1200.0}


def slr(kind, **kw):
    return slr_pulse(kind, samples=128, duration_ms=4.0, tbw=4.0, **kw)


def cells(*values) -> Any:
    return [torch.tensor(np.broadcast_to(v, np.broadcast_shapes(*map(np.shape, values))).copy())
            for v in values]  # fmt: skip


@pytest.mark.parametrize(
    "kind", ["excitation", "refocusing", "adiabatic", "two bands", "two bands 180"]
)
def test_a_spinor_is_the_stepped_bloch_solution(kind):
    pulse = {
        "adiabatic": lambda: adiabatic_pulse("inversion", peak_hz=900.0, **HS),
        "two bands": lambda: multiband(slr("excitation"), [-2000.0, 2000.0]),
        "two bands 180": lambda: multiband(
            slr("refocusing"), [-2000.0, 2000.0], caipi_phases(2, 2, 1)
        ),
    }.get(kind, lambda: slr(kind))()
    p = samples_of(pulse, gz=2e5, offset_hz=130.0)
    for f, b1, z in ((0.0, 1.0, 0.0), (210.0, 0.8, 1e-3), (-90.0, 1.2, -9.5e-3)):
        at = torch.tensor([[0.0], [0.0], [z]], dtype=torch.float64)
        a, b = stepped(p, *cells([f], [b1]), at)[:, 0].tolist()
        for start in np.eye(3):
            got = _matrix(a, b) @ start
            np.testing.assert_allclose(got, stepped_bloch(p, f, b1, z, start), atol=1e-10)


def test_a_gradient_that_changes_under_the_pulse():
    pulse = slr("excitation")
    grad = np.zeros((128, 3))
    grad[:, 2] = 3e5 * np.sin(np.linspace(0.0, 3.0, 128))
    p = samples_of(pulse, grad=grad)
    at = torch.tensor([[0.0], [0.0], [2e-3]])
    f, b1 = cells([40.0], [1.1])
    a, b = Rotation(p, tolerance=1e-3).of(f, b1, at)[:, 0].tolist()
    got = _matrix(a, b) @ np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(got, stepped_bloch(p, 40.0, 1.1, 2e-3), atol=1e-4)


@pytest.mark.parametrize("tolerance", [1e-2, 1e-3])
def test_the_table_keeps_its_bound(tolerance):
    p = samples_of(adiabatic_pulse("inversion", peak_hz=900.0, **HS))
    draw = np.random.default_rng(0)
    f, b1 = cells(draw.uniform(-2000, 2000, 20000), draw.uniform(0.6, 1.4, 20000))
    r = Rotation(p, tolerance=tolerance)
    got = r.of(f, b1, torch.zeros(3, 20000))
    assert r.table is not None and 0 < r.error <= tolerance
    # The bound is measured on points between the nodes, not proven for all.
    assert float((got - stepped(p, f, b1)).abs().max()) <= 1.5 * tolerance


def test_the_phase_of_the_transmit_field_turns_the_axis():
    p = samples_of(slr("excitation"))
    f, b1 = cells([10.0, 200.0], [0.9 + 0.2j, 0.3 - 1.0j])
    got = Rotation(p, tolerance=1e-3).of(f, b1, torch.zeros(3, 2))
    torch.testing.assert_close(got, stepped(p, f, b1).to(torch.complex64), atol=1e-5, rtol=0.0)


def test_bands_add_at_a_small_flip_angle_and_not_at_a_large_one():
    offsets, f = [-3000.0, 0.0, 3000.0], np.linspace(-4000, 4000, 161)
    phases = schroeder_phases(3) + caipi_phases(3, 3, 1)

    def across(pulse):
        a, b = stepped(samples_of(pulse), *cells(f, 1.0))
        return 2 * a.conj() * b

    def summed(one):
        t = (np.arange(128) + 0.5) * one.dt_s - one.duration_s / 2
        tones = [np.exp(1j * (2 * np.pi * o * t + p)) for o, p in zip(offsets, phases, strict=True)]
        rows = (RFPulse(one.rf_hz * w, one.dt_s, one.flip_deg, 0.0, 0.0) for w in tones)
        return sum(across(p) for p in rows)

    small, large = slr("small_tip", flip_deg=3.0), slr("excitation")
    apart = [
        float((across(multiband(p, offsets, phases)) - summed(p)).abs().max()) / np.sin(np.radians(p.flip_deg))
        for p in (small, large)
    ]  # fmt: skip
    assert apart[0] < 2e-3 < 5 * apart[0] + apart[1]
    assert apart[1] > 5 * apart[0]


def test_caipi_phases_move_the_bands_by_shares_of_the_field_of_view():
    np.testing.assert_allclose(caipi_phases(3, 3, 1), 2 * np.pi * np.arange(3) / 3)
    np.testing.assert_allclose(caipi_phases(3, 3, 3), 0.0)
    with pytest.raises(ValueError, match="shift"):
        caipi_phases(2, 0, 1)
    with pytest.raises(ValueError, match="per band"):
        multiband(slr("excitation"), [-3000.0, 3000.0], [0.0])


def test_an_adiabatic_inversion_does_not_follow_b1_above_its_threshold():
    p = samples_of(adiabatic_pulse("inversion", peak_hz=1200.0, **HS))
    b1 = np.array([0.1, 0.25, 0.5, 0.7, 1.0, 1.4])
    a, b = stepped(p, *cells(np.zeros(6), b1)).abs() ** 2
    mz = (a - b).numpy()
    np.testing.assert_allclose(mz, [stepped_bloch(p, 0.0, v)[2] for v in b1], atol=1e-10)
    assert (mz[3:] < -0.98).all() and mz[0] > 0.0
    sides = stepped(p, *cells([-250.0, 250.0, 2000.0], 1.0)).abs() ** 2
    assert (sides[0] - sides[1])[:2].max() < -0.95 and (sides[0] - sides[1])[2] > 0.99


def test_the_designer_refuses_by_name():
    with pytest.raises(ValueError, match="not adiabatic"):
        adiabatic_pulse("inversion", peak_hz=50.0, **HS)
    with pytest.raises(ValueError, match="kind 'excitation'"):
        adiabatic_pulse("excitation", peak_hz=900.0, **HS)
    with pytest.raises(ValueError, match="raise samples"):
        adiabatic_pulse("inversion", peak_hz=9e3, **{**HS, "samples": 16})


def test_the_error_of_leaving_out_the_relaxation_grows_with_the_pulse():
    short = samples_of(slr("excitation"))
    long = samples_of(adiabatic_pulse("inversion", peak_hz=900.0, **HS))
    few = [relaxation_error(p, [1.0, 1.0, 1e9], [0.08, 0.005, 1e9]) for p in (short, long)]
    assert few[0][2] < 1e-6 and few[1][2] < 1e-6
    assert few[0][0] < 0.02 < few[1][0] < few[1][1]
