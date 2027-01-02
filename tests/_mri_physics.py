"""Subjects and host/CUDA comparison for the tests of the MRI physics stages."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _device_parity import assert_close
from spectramr_io import gpu

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)


def rand(*shape, seed=0, dtype=torch.float32):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def subject(**entries):
    """4-D tensors become images; ``file_id`` and ``slice_index`` key the draws."""
    images = {
        k: sio.ScalarImage(tensor=v) if torch.is_tensor(v) and v.dim() == 4 else v
        for k, v in entries.items()
    }
    return sio.Subject(**{"file_id": "f", "slice_index": 2, **images})


def drawn(transform, data, seed=3):
    with sio.draw_scope("s", seed=seed):
        return transform(data)


def served(out) -> dict:
    """The entries with each image as its tensor."""
    return {k: v.data if isinstance(v, sio.Image) else v for k, v in out.items()}


def assert_same(got, want, tol=0.0):
    got, want = served(got), served(want)
    assert set(got) == set(want)
    for key, w in want.items():
        g = got[key]
        if not torch.is_tensor(w):
            assert g == w, key
        elif torch.is_tensor(g) and tol:
            assert g.shape == w.shape and g.dtype == w.dtype, key
            assert_close(g, w, tol, key)
        else:
            assert torch.equal(torch.as_tensor(g).cpu(), w), key


def alone_and_in_compose(transform, make):
    """What ``transform`` serves, which a ``Compose`` of it and a second call serve too."""
    out = drawn(transform, make())
    assert_same(drawn(transform, make()), out)
    assert_same(drawn(sio.Compose([transform]), make()), out)
    return out


def loaded(transform, make, device=None):
    """The one batch of two samples ``SubjectsLoader`` serves."""
    sio.seed(5)
    data = sio.SubjectsDataset([make(), make()], transform=transform)
    (batch,) = sio.SubjectsLoader(data, batch_size=2, device=device)
    sio.seed(None)
    return batch


def assert_device_matches(transform, make, tol, images):
    """CUDA's ``images`` stay there and match the host's, by a call, in a ``Compose`` and, for the
    images a sample starts with, from the loader."""
    want = drawn(transform, make())
    for step in (transform, sio.Compose([transform])):
        got = drawn(step, make().to("cuda"))
        assert all(got[k].data.is_cuda for k in images)
        assert_same(got, want, tol)
    host, cuda = loaded(transform, make), loaded(transform, make, "cuda")
    for k in set(images) & set(make()):
        assert cuda[k]["data"].is_cuda
        assert_close(cuda[k]["data"], host[k]["data"], tol, k)


def assert_refused_on_device(transform, make):
    """A step without a device plan raises by name; its data does not go to the host."""
    with pytest.raises(NotImplementedError, match=type(transform).__name__):
        drawn(transform, make().to("cuda"))
