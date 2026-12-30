"""An echo beside the centre of k-space and the phase of a scan and of its repeats. SIMULATED data."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch
from _twin_helpers import image, sequence, uniform_maps
from spectramr_io.echo_error import EchoError
from spectramr_io.readout_clock import read_clock
from spectramr_io.scanner_closed import scan_flows, scan_volume
from spectramr_io.scanner_twin import ScannerCondition, play, scan
from spectramr_io.scanner_volume import play_volume
from test_scanner_closed import NZ, SLICE, N, layers, volume_gre

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
BASE = ScannerCondition(3.0, 2, coil_seed=2)
FOV = 224.0


def _slope(img, axis):
    """Phase from a pixel to the next along ``axis``, over the bright pixels."""
    step = (
        np.take(img, range(1, img.shape[axis]), axis)
        * np.take(img, range(img.shape[axis] - 1), axis).conj()
    )
    return np.angle(step.sum())


@pytest.mark.parametrize("device", DEVICES)
def test_the_phase_of_the_image_rises_by_two_pi_shift_over_the_field_of_view(device):
    n = 32
    maps = uniform_maps(n, n, t2=1e6)
    for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
        setattr(maps, name, getattr(maps, name).to(device))
    maps.pd[: n // 2], maps.pd[-n // 2 :] = 0, 0
    maps.pd[:, : n // 2], maps.pd[:, -n // 2 :] = 0, 0
    scanner = replace(
        BASE,
        n_coils=1,
        coil_maps=torch.ones(1, 2 * n, 2 * n, dtype=torch.complex64, device=device),
        coil_seed=None,
    )
    seq = sequence(ny=n, nx=n)
    plain = image(scan(seq, maps, scanner, noise_seed=None).kspace[0].cpu())
    got = scan(seq, maps, replace(scanner, echo=EchoError(shift=(3.0, -2.0, 0.0))), noise_seed=None)
    shifted = image(got.kspace[0].cpu())
    assert _slope(shifted, 1) - _slope(plain, 1) == pytest.approx(2 * np.pi * 3 / n, abs=0.01)
    assert _slope(shifted, 0) - _slope(plain, 0) == pytest.approx(-2 * np.pi * 2 / n, abs=0.01)
    # The echo itself lies that many samples late.
    size = got.kspace[0].abs().cpu().numpy()
    assert np.unravel_index(size.argmax(), size.shape) == (n // 2 - 2, n // 2 + 3)
    torch.testing.assert_close(got.coil_maps, scan(seq, maps, scanner, noise_seed=None).coil_maps)


def test_every_engine_moves_the_echo_alike():
    """Whole samples along x, y and z: the samples are those of the plain scan, moved."""
    grid = {"matrix": (NZ, N, N), "slab_mm": NZ * SLICE, "noise_seed": None}
    scanner = replace(BASE, echo=EchoError(shift=(2.0, 1.0, 1.0)))
    stack = layers()
    for m in stack:
        m.ppm = torch.zeros_like(m.ppm)
    for run in (scan_volume, play_volume):
        plain, got = (
            run(volume_gre(), stack, s, **grid).signal.unflatten(1, (NZ, N, N))
            for s in (BASE, scanner)
        )
        # The moment is not in the dephasing across a layer, which stays that of the partition.
        across = torch.sinc((torch.arange(NZ) - NZ // 2) / NZ).float()[:, None, None]
        moved = plain / across
        left = (got[:, 1:, 1:, 2:] - (moved[:, :-1, :-1, :-2] * across[1:])).abs().max()
        # The readouts differ by the decay over two samples and the relaxation between lines alone.
        assert float(left) < 0.02 * float(plain.abs().max())
        assert float((got - plain).abs().max()) > 0.2 * float(plain.abs().max())
    seq, maps = sequence(ny=16, nx=16), uniform_maps(16, 16)
    maps.pd[3:9, 5:20] = 0.3
    late = replace(BASE, echo=EchoError(shift=(1.5, 0.5, 0.0)))
    a = scan(seq, maps, late, noise_seed=None).kspace
    b = play(seq, maps, late, matrix=(16, 16), noise_seed=None).signal.reshape(a.shape)
    a0 = scan(seq, maps, BASE, noise_seed=None).kspace
    b0 = play(seq, maps, BASE, matrix=(16, 16), noise_seed=None).signal.reshape(a.shape)
    near = float((a0 - b0).abs().max())
    assert float((a - b).abs().max()) < 2 * near + 1e-4 * float(a.abs().max())


def test_the_phase_of_a_scan_and_of_its_repeats():
    seq, maps = sequence(), uniform_maps(8, 8)
    plain = scan(seq, maps, BASE, noise_seed=None).kspace
    one = scan(seq, maps, replace(BASE, echo=EchoError(phase_seed=3)), noise_seed=None)
    turn = np.exp(1j * one.reception["echo_phase_rad"][0])
    torch.testing.assert_close(one.kspace, plain * complex(turn), rtol=1e-5, atol=1e-7)
    drawn = [EchoError(phase_seed=s).phases(np.zeros(1, int))[0] for s in range(400)]
    assert abs(np.exp(1j * np.array(drawn)).mean()) < 0.15
    repeat = np.array([0, 0, 1, 1, 2, 0])
    same = EchoError(phase_seed=5).phases(repeat)
    own = EchoError(phase_seed=5, per_repeat=True).phases(repeat)
    assert np.ptp(same) == 0 and len(np.unique(own)) == 3
    assert own[0] == own[1] == own[5] == same[0]
    assert set(read_clock(seq, 3.0).repeat) == {0}
    twice = sequence(lines=[2, 4, 2, 4])
    np.testing.assert_array_equal(read_clock(twice, 3.0).repeat, [0, 0, 1, 1])
    out = scan(
        twice, maps, replace(BASE, echo=EchoError(phase_seed=3, per_repeat=True)), noise_seed=None
    )
    apart = torch.angle((out.kspace[:, 2] * out.kspace[:, 0].conj()).sum())
    want = EchoError(phase_seed=3, per_repeat=True).phases(np.array([0, 1]))
    assert np.exp(1j * float(apart)) == pytest.approx(np.exp(1j * (want[1] - want[0])), abs=1e-4)


def test_what_is_no_echo_error_is_refused():
    cases: Any = (
        ({"shift": (1.0, 2.0)}, "three finite"),
        ({"shift": (1.0, float("nan"), 0.0)}, "three finite"),
        ({"phase_seed": -1}, "phase_seed"),
        ({"per_repeat": True}, "needs a phase_seed"),
    )
    for kw, words in cases:
        with pytest.raises(ValueError, match=words):
            EchoError(**kw)
    late = replace(BASE, echo=EchoError(shift=(0.0, 0.0, 1.0)))
    with pytest.raises(ValueError, match="use scan_volume or play_volume"):
        scan(sequence(), uniform_maps(8, 8), late, noise_seed=None)
    with pytest.raises(ValueError, match="echo"):
        scan_flows(
            volume_gre(), layers(), late, [None], [None], matrix=(NZ, N, N), slab_mm=NZ * SLICE
        )
