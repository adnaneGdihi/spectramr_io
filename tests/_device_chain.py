"""A stage on CUDA against the host: on a subject, in a ``Compose`` and a gated tree, and for
several samples in a loader, whose draws differ by their index."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _device_parity import assert_bitwise, assert_close
from spectramr_io import gpu

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
SEED = 5


def assert_entries(got, want, tol=0.0):
    """Every entry of ``want``, a subject or a batch; images within ``tol`` of their peak (0: to the
    bit) and on the device."""
    assert list(got) == list(want)
    for key, w in want.items():
        g = got[key]
        if isinstance(w, dict):
            assert list(g["type"]) == list(w["type"]), key
            assert (g["affine"] == w["affine"]).all(), key
            g, w = g["data"], w["data"]
            assert g.is_cuda and (g.shape, g.dtype) == (w.shape, w.dtype), key
            compare = assert_bitwise if tol == 0 else assert_close
            compare(g, w, *(() if tol == 0 else (tol,)), key)
        elif torch.is_tensor(w) or torch.is_tensor(g):
            assert torch.equal(torch.as_tensor(g).cpu(), torch.as_tensor(w)), key
        else:
            assert g == w, key


def _outcome(run):
    """What ``run`` returns, or that it raised: the two collates word a missing entry their way."""
    try:
        return run()
    except (KeyError, RuntimeError) as e:
        return type(e)


def assert_batches(transform, subjects, tol=0.0, seed=SEED):
    """The loader's batch of ``subjects`` on CUDA against the CPU's; returns the CPU's."""
    data = sio.SubjectsDataset(subjects, transform=transform)

    def load(device):
        sio.seed(seed)
        try:
            [batch] = sio.SubjectsLoader(data, batch_size=len(subjects), device=device)
        finally:
            sio.seed(None)
        return batch

    want, got = _outcome(lambda: load(None)), _outcome(lambda: load("cuda"))
    if isinstance(want, type):
        assert isinstance(got, type), f"the host raises {want}, the device serves a batch"
    else:
        assert not isinstance(got, type), f"the device raises {got}, the host serves a batch"
        assert_entries(got, want, tol)
    return want


def assert_same_on_device(transform, subjects, tol=0.0):
    """Every way in: each subject alone and in a ``Compose``, then all of them in a loader, behind
    a gate of one half and as a choice of a ``OneOf``."""
    for step in (transform, sio.Compose([transform])):
        for k, s in enumerate(subjects):
            outs = []
            for given in (s, s.to("cuda")):
                with sio.draw_scope(f"s{k}", seed=SEED):
                    outs.append(step(given))
            assert outs[1]._plane_draws == outs[0]._plane_draws
            assert_entries(outs[1], outs[0], tol)
    assert_batches(transform, subjects, tol)
    for tree in (sio.Compose([transform], p=0.5), sio.OneOf([transform, sio.Flip(0)])):
        for seed in range(3):
            assert_batches(tree, subjects, tol, seed)
