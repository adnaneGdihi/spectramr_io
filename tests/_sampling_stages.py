"""One subject per sampling stage, built through the public names alone."""

from __future__ import annotations

import spectramr_io as sio
import torch


def image(shape=(2, 16, 12, 2), dtype=torch.float32, seed=0):
    x = torch.randn(shape, dtype=dtype, generator=torch.Generator().manual_seed(seed))
    return sio.ScalarImage(tensor=x)


def kspace(shape=(4, 16, 12, 2), acquired=slice(None)):
    """Complex k-space that is zero outside the ``acquired`` columns."""
    data = image(shape, torch.complex64).data
    keep = torch.zeros(shape[2], dtype=torch.bool)
    keep[acquired] = True
    return sio.ScalarImage(tensor=data * keep[None, None, :, None])


def kept(shape=(4, 16, 12, 2)):
    return sio.Subject(
        measured_kspace=kspace(shape),
        sensitivity_complex=image(shape, torch.complex64, seed=1),
        mask=sio.ScalarImage(tensor=torch.ones(shape)),
        measurement_grid=torch.tensor(shape[1:3]),
        coil_maps_calibration="kernel=6;acs_size=4;thresh=0.02",
    )


def _spiral():
    return sio.MRFSpiralTrajectorySimulation(
        schedule="random", n_timepoints=20, seed=3, frames_per_input=6
    )


#: name -> (stage, subject)
CASES = {
    "AcquiredMeasurement": (
        lambda: sio.AcquiredMeasurement(-1),
        lambda: sio.Subject(kspace=kspace(acquired=slice(0, None, 2))),
    ),
    "KeptMeasurementCheck": (lambda: sio.KeptMeasurementCheck(), kept),
    "ComplementaryRepMasking": (
        lambda: sio.ComplementaryRepMasking(seed=3),
        lambda: sio.Subject(input=kspace((2, 8, 40, 2)), file_id="a"),
    ),
    "RetrospectiveImageUndersampling": (
        lambda: sio.RetrospectiveImageUndersampling(),
        lambda: sio.Subject(input=image()),
    ),
    "MetaTaskUndersample": (
        lambda: sio.MetaTaskUndersample(4.0),
        lambda: sio.Subject(hr=image((1, 16, 12, 1))),
    ),
    "NonCartesianSimulationTransform": (
        lambda: sio.NonCartesianSimulationTransform("radial", enable_noise=True, noise_level=0.01),
        lambda: sio.Subject(input=image()),
    ),
    "MRFSpiralTrajectorySimulation": (_spiral, lambda: sio.Subject(input=image((1, 16, 16, 1)))),
    "PhysicsInformedMasking": (
        lambda: sio.PhysicsInformedMasking(line_axis="x"),
        lambda: sio.Subject(kspace=image((4, 16, 32, 1))),
    ),
    "PhysicsSynchronization": (
        lambda: sio.PhysicsSynchronization(source_key="input"),
        lambda: sio.Subject(input=image()),
    ),
    "ScoutAcquisitionTransform": (
        lambda: sio.ScoutAcquisitionTransform((8, 6), domain="image"),
        lambda: sio.Subject(input=image()),
    ),
    "PhaseResidualTransform": (
        lambda: sio.PhaseResidualTransform(3),
        lambda: sio.Subject(input=image()),
    ),
}


def run(stage, subject, seed=5):
    with sio.draw_scope("s", seed=seed):
        return stage(subject)


def tensors(subject):
    """Every array of ``subject`` by key."""
    out = {}
    for key, value in subject.items():
        value = value.data if isinstance(value, sio.Image) else value
        if isinstance(value, torch.Tensor):
            out[key] = value
    return out


def assert_equal(got, want):
    a, b = tensors(got), tensors(want)
    assert a.keys() == b.keys() and a
    for key, value in a.items():
        assert torch.equal(value, b[key]), key
