"""``NonCartesianSimulationTransform``: every trajectory, and noise from the sample's stream."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")

from _sampling_stages import image, run


@pytest.mark.parametrize("pattern", ["radial", "golden_angle", "spiral", "epi"])
def test_every_trajectory_stores_its_samples(pattern):
    x = image((2, 24, 24, 2))
    out = run(sio.NonCartesianSimulationTransform(pattern), sio.Subject(input=x))
    samples = out["trajectory"].shape[-1]
    assert out["measured_kspace"].shape == (2, 2, samples) and out["dcf"].shape == (samples,)
    assert torch.equal(out["target"].data, x.data)
    assert out["input"].shape == x.shape


def test_the_noise_follows_the_seed():
    stage = sio.NonCartesianSimulationTransform("radial", enable_noise=True, noise_level=0.1)
    a, b, c = (run(stage, sio.Subject(input=image()), seed)["input"].data for seed in (1, 1, 2))
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_refusals():
    with pytest.raises(ValueError, match="Unknown pattern: x"):
        sio.NonCartesianSimulationTransform("x")
    with pytest.raises(ValueError, match=r"no extra keywords; got \['turns'\]"):
        sio.NonCartesianSimulationTransform(turns=2)
