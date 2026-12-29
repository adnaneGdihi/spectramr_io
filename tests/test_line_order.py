"""The branches place samples by the k-space of the caller's file, whatever order its lines are played in."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import ablation as ab
from spectramr_io import elastic_wave as ew
from spectramr_io import fluorine as fl
from spectramr_io import sequence_library as sl
from spectramr_io import tissue_heating as th
from spectramr_io.many_fields import play_factors
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.sequence_encoding import cartesian
from test_spectroscopy import DEVICES, uniform

N, FOV = 32, (224.0, 224.0)
SCANNER = ScannerCondition(3.0, 2, coil_seed=1)


def gradient_echo(order=None):
    """A spoiled gradient echo without dummies, its repetitions played in ``order``."""
    text = sl.write_sequence("gradient_echo", matrix=(N, N), fov_mm=FOV, slice_mm=5.0, tr_ms=60.0, te_ms=22.0,
                             flip_deg=5.0, dwell_us=20.0, dummies=0, max_grad_mt_m=37.0, max_slew_t_m_s=140.0)  # fmt: skip
    if order is not None:
        head, rest = text.split("[BLOCKS]\n", 1)
        body, tail = rest.split("\n\n", 1)
        rows = [r.split() for r in body.splitlines()]
        each = len(rows) // N
        assert each * N == len(rows)
        moved = [rows[each * line + i] for line in order for i in range(each)]
        body = "\n".join(" ".join([str(i + 1), *r[1:]]) for i, r in enumerate(moved))
        # The signature is that of the file as it was written.
        text = f"{head}[BLOCKS]\n{body}\n\n{tail}".split("[SIGNATURE]")[0]
    return read_pulseq(text.encode(), ideal_spoiling=True)


ORDERS = {
    "reversed": list(range(N))[::-1],
    "interleaved": [*range(0, N, 2), *range(1, N, 2)],
}


def still():
    """Tissue whose signal is the same in every repetition, so that the order alone could change the image."""
    maps = uniform("white_matter")
    y, x = torch.meshgrid(torch.arange(2 * N), torch.arange(2 * N), indexing="ij")
    return replace(
        maps,
        fov_mm=FOV,
        t1_ms=torch.full_like(maps.pd, 1e9),
        pd=maps.pd * (1 + (y > 40) + 0.5 * (x < 20)),
    )


def thermometry(seq):
    maps = still()
    heating = th.heat(maps, [], [0.0, 1.0], z_mm=[0.0])
    return ab.acquire_thermometry(
        seq, maps, SCANNER, heating, matrix=(N, N), noise_seed=None
    ).kspace


def elastography(seq):
    maps = still()
    wave = ew.shear_wave(maps, frequency=50.0)
    return ew.acquire_elastography(seq, maps, SCANNER, wave, matrix=(N, N), noise_seed=None).kspace


def fluorine(seq):
    maps = still()
    air = torch.zeros_like(maps.pd)
    air[:, : N // 2] = 1
    maps = replace(maps, pd=torch.where(air > 0, 0.0, maps.pd))
    tube = fl.ReferenceTube((-90.0, 10.0), 12.0, 300.0)
    cells = [fl.CellDepot((30.0, 20.0), 14.0, 1e7)]
    return fl.acquire_fluorine(seq, maps, SCANNER, cells, tube, matrix=(N, N), noise_seed=None, t1_ms=1e9).kspace  # fmt: skip


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("run", [thermometry, elastography, fluorine])
def test_the_order_of_the_lines_leaves_the_image(run, order):
    want, got = run(gradient_echo()), run(gradient_echo(ORDERS[order]))
    # Without relaxation back, the pulse of 5 degrees takes 0.4 percent a line, which goes with the order.
    share = torch.cos(torch.deg2rad(torch.tensor(5.0))) ** torch.arange(N)
    line = torch.empty(N)
    line[torch.tensor(ORDERS[order])] = share
    torch.testing.assert_close(got / line[:, None], want / share[:, None], rtol=1e-3, atol=1e-4 * float(want.abs().amax()))  # fmt: skip


@pytest.mark.parametrize("device", DEVICES)
def test_samples_go_to_their_place(device):
    seq = gradient_echo(ORDERS["interleaved"])
    factors = torch.ones((3, 2 * N, 2 * N), device=device)
    signal, played = play_factors(seq, uniform("white_matter", device), SCANNER, factors, matrix=(N, N), noise_seed=None)  # fmt: skip
    grid = cartesian(signal, played.k, (N, N), FOV)
    assert grid.shape == (3, 2, N, N) and grid.device == signal.device
    assert torch.equal(grid[:, :, 1], signal[:, :, N * (N // 2) : N * (N // 2 + 1)])


def test_what_does_not_fill_the_grid_is_refused():
    k = np.concatenate([e.k for e in gradient_echo().timeline()])
    signal = torch.ones((1, len(k)), dtype=torch.complex64)
    for own, at, matrix, match in (
        (signal[:, :-N], k[:-N], (N, N), "do not fill"),
        (signal, k, (N, N // 2), "beyond the k-space"),
        (signal, k * 1.01, (N, N), "not Cartesian"),
        (signal[:, 1:], k, (N, N), "samples and"),
    ):
        with pytest.raises(ValueError, match=match):
            cartesian(own, at, matrix, FOV)
