"""What every sampling stage shares: no spectramr, the same result alone, in a ``Compose``, after a
pickle and in a loader, and on CUDA what the CPU computes."""

from __future__ import annotations

import gc
import pickle
import sys

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _device_parity import assert_bitwise, assert_close
from _sampling_stages import CASES, assert_equal, run, tensors
from spectramr_io import gpu

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
#: Relative bound of the stages that run an FFT or a NUFFT; the others are bitwise.
BOUNDS = {
    "RetrospectiveImageUndersampling": 2e-6,
    "MetaTaskUndersample": 2e-6,
    "PhysicsSynchronization": 2e-6,
    "ScoutAcquisitionTransform": 2e-6,
    "PhaseResidualTransform": 2e-6,
    "NonCartesianSimulationTransform": 5e-5,
    "MRFSpiralTrajectorySimulation": 5e-5,
}


def _check(name, key, got, want):
    if name in BOUNDS:
        assert_close(got.cpu(), want, BOUNDS[name], key, fft_specials=True)
    else:
        assert_bitwise(got.cpu(), want, key)


@pytest.fixture(autouse=True)
def _no_spectramr(monkeypatch):
    monkeypatch.setitem(sys.modules, "spectramr", None)  # an import of it raises


@pytest.mark.parametrize("name", CASES)
def test_a_stage_gives_one_result_however_it_is_called(name):
    make, subject = CASES[name]
    stage = make()
    want = run(stage, subject())
    assert type(stage) is getattr(sio, name)
    assert_equal(run(sio.Compose([stage]), subject()), want)
    assert_equal(run(pickle.loads(pickle.dumps(stage)), subject()), want)
    assert_equal(run(make(), subject()), want)


@pytest.mark.parametrize("name", CASES)
def test_the_input_subject_is_left_alone(name):
    make, subject = CASES[name]
    given = subject()
    run(make(), given)
    assert_equal(given, subject())


def test_the_history_replays_a_host_subclass_of_the_same_name():
    """A host may keep a stage's name and take its own arguments."""

    def adapter():
        class PhysicsInformedMasking(sio.PhysicsInformedMasking):
            _plane_stage = "PhysicsInformedMasking"

            def __init__(self, direction, **kwargs):
                super().__init__(line_axis=direction, **kwargs)
                self.direction, self.args_names = direction, ["direction"]

        return PhysicsInformedMasking

    host = adapter()
    _, subject = CASES["PhysicsInformedMasking"]
    (replayed,) = host("x")(subject()).history
    assert type(replayed) is host and replayed.direction == "x"
    del host, replayed
    gc.collect()  # the class would stay the name's owner in later tests


def _batch(name, **kw):
    make, subject = CASES[name]
    dataset = sio.SubjectsDataset([subject() for _ in range(2)], transform=sio.Compose([make()]))
    sio.seed(5)
    try:
        return next(iter(sio.SubjectsLoader(dataset, batch_size=2, **kw)))
    finally:
        sio.seed(None)


def _settled(subjects):
    """A ``collate_fn`` that gets each subject as the chain left it."""
    return sio._native.plane_collate(subjects)


@pytest.mark.parametrize("name", CASES)
def test_a_loader_serves_every_key_to_a_collate_fn(name):
    make, subject = CASES[name]
    assert set(_batch(name, collate_fn=_settled)) == set(run(make(), subject()))


@pytest.mark.xfail(
    strict=True, reason="the default collate of an all-Rust chain takes its keys from before it"
)
def test_the_default_collate_keeps_a_key_the_stage_adds():
    assert "phase_residual" in _batch("PhaseResidualTransform")


@GPU
@pytest.mark.parametrize("name", CASES)
def test_cuda_computes_what_the_cpu_does(name):
    make, subject = CASES[name]
    want, got = tensors(run(make(), subject())), tensors(run(make(), subject().to("cuda")))
    assert got.keys() == want.keys()
    for key, value in want.items():
        _check(name, key, got[key], value)
    assert any(value.is_cuda for value in got.values())


@GPU
@pytest.mark.parametrize("name", CASES)
def test_a_cuda_loader_serves_the_stage(name):
    host, device = _batch(name, collate_fn=_settled), _batch(name, device="cuda")
    assert set(device) == set(host)
    for key, entry in host.items():
        if isinstance(entry, dict) and "data" in entry:
            assert device[key]["data"].is_cuda
            _check(name, key, device[key]["data"], entry["data"])
