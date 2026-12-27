"""Trains of many shaped pulses: their accuracy, what lies between two pulses, and what a train cannot be."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import _native, dispatch
from spectramr_io.saturation_entries import PREPARE
from spectramr_io.saturation_scan import SaturationTrain
from test_saturation_prepare import DEVICES, SOLUTES, cells, reference


def train_of(**change):
    given = {
        "field_t": 7.0, "solutes": [list(s) for s in SOLUTES], "bound_t1_s": 1.0,
        "lineshape": "super_lorentzian", "pulse": [0.2, 0.7, 1.5, 0.7, 0.2], "step_s": 0.004,
        "pulses": 80, "gap_s": 0.02, "delay_s": 0.002, "tr_s": 5.0, "flip_deg": 60.0,
        "steady": False, "images": [[3.5, 0.8]],
    }  # fmt: skip
    return given | change


def errors(device, given, against=None, n=4):
    """The largest difference from the float64 reference in each of the ``n - 1`` cells with tissue."""
    maps = cells(n, device)
    got = dispatch.op(PREPARE, *maps, spec=_native.SaturationSpec(**given)).cpu().double()
    host = [m.cpu() for m in maps]
    want = [reference(host, i, against or given) for i in range(1, n)]
    return (got[:, 1:] - torch.tensor(want, dtype=torch.float64).T).abs().amax(0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("steady", [True, False])
def test_eighty_pulses_at_7_t_build_up_no_error(device, steady):
    """On resonance, near it, at the solutes and far off; a power of one pulse has six squarings."""
    images = [[o, a] for a in (0.8, 4.0) for o in (0.0, 0.3, 3.5, -3.5, 100.0)]
    assert float(errors(device, train_of(images=images, steady=steady)).max()) < 2e-7


@pytest.mark.parametrize("device", DEVICES)
def test_the_transverse_magnetisation_goes_on_between_pulses(device):
    """In one phase and through the gap: a train spoiled after every pulse is another one."""
    given = train_of(pulses=5, gap_s=0.003, images=[[0.1, 0.5], [0.4, 0.5]])
    assert float(errors(device, given).max()) < 2e-7
    assert float(errors(device, given, given | {"spoiled": True}).min()) > 1e-3


@pytest.mark.parametrize("device", DEVICES)
def test_every_image_has_the_power_of_its_own(device):
    images = [[3.5, a] for a in (0.0, 0.5, 3.0, 1.0)]
    maps = cells(40, device)
    run = lambda im: dispatch.op(  # noqa: E731
        PREPARE, *maps, spec=_native.SaturationSpec(**train_of(images=im, steady=True, pulses=6))
    )
    together = run(images)
    assert all(torch.equal(together[e], run([im])[0]) for e, im in enumerate(images))


@pytest.mark.parametrize("name", ["b1_ut", "pulse_ms", "gap_ms", "phase_deg", "spoiled"])
def test_the_pulses_of_a_train_cannot_differ(name):
    """A train is the power of one pulse: a value per pulse, a phase or a spoiler is refused."""
    given = {"b1_ut": 1.0, "pulse_ms": 20.0, "pulses": 2, "gap_ms": 5.0, "shape": "gaussian"}
    with pytest.raises((TypeError, ValueError)):
        SaturationTrain(**(given | {name: [1.0, 2.0]}))
