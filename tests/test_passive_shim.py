"""The passive shim of a Halbach magnet and the presets of ``snr0``. SIMULATED data."""

from typing import Any

import numpy as np
import pytest
import torch
from spectramr_io.halbach_magnet import (
    SHIMMED_HEAD,
    HalbachMagnet,
    _dipoles,
    dipole_field,
    halbach_b0,
)
from spectramr_io.nuclei import GAMMA_HZ_PER_T
from spectramr_io.passive_shim import PassiveShim, shim_dipoles
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.snr_presets import SNR_PRESETS, snr_preset

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
FIELD = 0.049


def _ball(radius, n=15):
    a = torch.linspace(-radius, radius, n, dtype=torch.float64)
    p = torch.stack(torch.meshgrid(a, a, a, indexing="ij")).flatten(1)
    return p[:, p.square().sum(0) <= radius**2]


def _left(magnet, radius, device="cpu"):
    """Standard deviation in ppm over a ball, without a linear shim."""
    p = _ball(radius).to(device)
    ppm = (
        halbach_b0(p, magnet, field_t=FIELD).double().cpu().numpy() / (GAMMA_HZ_PER_T * FIELD) * 1e6
    )
    q = np.concatenate([np.ones((1, p.shape[1])), p.cpu().numpy() / radius]).T
    return (ppm - q @ np.linalg.lstsq(q, ppm, rcond=None)[0]).std()


@pytest.mark.parametrize("device", DEVICES)
def test_the_shimmed_head_magnet_leaves_what_a_built_one_does(device):
    bare = HalbachMagnet(strength_spread=0.01, seed=1)
    assert _left(bare, 80, device) > 4000
    assert _left(SHIMMED_HEAD, 80, device) == pytest.approx(172, rel=0.05)
    # The orders that the tray does not reach grow fast outwards.
    assert _left(SHIMMED_HEAD, 100, device) > 3 * _left(SHIMMED_HEAD, 80, device)


def test_the_field_stays_that_of_dipoles():
    """No divergence and no curl, which a map scaled down would not have by itself."""
    p, h = _ball(70, 5), 0.5
    rows = []
    for axis in range(3):
        step = torch.zeros(3, 1, dtype=torch.float64)
        step[axis] = h
        rows.append(
            (dipole_field(p + step, SHIMMED_HEAD, "x") - dipole_field(p - step, SHIMMED_HEAD, "x"))
            / (2 * h)
        )
    d = torch.stack(rows)
    size = d.abs().max()
    assert float((d[0, 0] + d[1, 1] + d[2, 2]).abs().max()) < 1e-3 * float(size)
    assert float((d - d.transpose(0, 1)).abs().max()) < 1e-3 * float(size)


def test_the_moments_are_bounded_graded_and_fitted_to_the_magnet():
    shim = PassiveShim(rings=5, magnets=12, largest=0.2, step=0.05)
    magnets = [HalbachMagnet(strength_spread=0.01, seed=s, shim=shim) for s in (1, 2)]
    found = []
    for m in magnets:
        array = _dipoles(m, "x")
        places, moments = (np.ascontiguousarray(v).tobytes() for v in array)
        tray, got = shim_dipoles(shim, (places, moments))
        assert tray.shape == got.shape == (60, 3)
        np.testing.assert_allclose(np.hypot(tray[:, 0], tray[:, 1]), shim.radius_mm)
        assert np.abs(got).max() <= 0.2 + 1e-9 and np.abs(got[:, 2]).max() == 0
        np.testing.assert_allclose(got / 0.05, np.rint(got / 0.05), atol=1e-9)
        found.append(got)
    assert np.abs(found[0] - found[1]).max() > 0
    assert _left(magnets[0], 80) < 0.7 * _left(HalbachMagnet(strength_spread=0.01, seed=1), 80)


def test_what_is_no_shim_is_refused():
    cases: Any = (
        ({"radius_mm": -1.0}, "radius_mm"), ({"sphere_mm": 130.0}, "0.85"), ({"magnets": 2}, "4 magnets"),
        ({"step": 0.9}, "step"),
    )  # fmt: skip
    for kw, words in cases:
        with pytest.raises(ValueError, match=words):
            PassiveShim(**kw)
    with pytest.raises(TypeError, match="PassiveShim"):
        HalbachMagnet(shim=3)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="within 0.95"):
        HalbachMagnet(shim=PassiveShim(radius_mm=160.0))


def test_every_preset_of_snr0_has_a_status_and_fits_a_scanner():
    assert {row.status for row in SNR_PRESETS.values()} == {"assumption", "derived"}
    for name, row in SNR_PRESETS.items():
        s = ScannerCondition(row.field_t, 1, coil_seed=0, snr0=row.snr0, snr0_field_t=row.field_t)
        assert snr_preset(name) == {"snr0": s.snr0, "snr0_field_t": s.snr0_field_t}
    plain = ScannerCondition(3.0, 1, coil_seed=0)
    assert snr_preset("default") == {"snr0": plain.snr0, "snr0_field_t": plain.snr0_field_t}
    with pytest.raises(ValueError, match="halbach_47mt_head"):
        snr_preset("mine")
