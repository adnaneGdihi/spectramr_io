"""``PhaseResidualTransform``: a smooth phase goes, a sharp one stays."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")

from _sampling_stages import image


def test_the_background_phase_is_removed():
    ramp = torch.linspace(0, 1, 32)[:, None].expand(32, 32).clone()
    ramp[16, 16] += 1.0
    x = torch.polar(torch.ones(32, 32), ramp)[None, :, :, None]
    out = sio.PhaseResidualTransform(5)(sio.Subject(input=sio.ScalarImage(tensor=x)))
    residual = out["phase_residual"].data[0, :, :, 0]
    assert residual[4:12, 4:28].abs().max() < 1e-3 and residual[16, 16] > 0.8
    assert torch.equal(out["input"].data, x)


def test_several_keys_name_their_residuals():
    stage = sio.PhaseResidualTransform(3, keys=("a", "b"), output_key="r")
    assert set(stage(sio.Subject(a=image(), b=image()))) == {"a", "b", "r_a", "r_b"}


def test_refusals():
    with pytest.raises(ValueError, match="positive odd integer"):
        sio.PhaseResidualTransform(4)
    with pytest.raises(TypeError, match="complex or float32/float64"):
        whole = sio.ScalarImage(tensor=image().data.to(torch.int16))
        sio.PhaseResidualTransform(3)(sio.Subject(input=whole))
