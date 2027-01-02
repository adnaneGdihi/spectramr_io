"""Subjects and host/CUDA comparison for the tests of the one-file MRI stages."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _device_parity import assert_bitwise, assert_close
from spectramr_io import _native, gpu

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)


def subject(shape=(2, 12, 10, 6), dtype=torch.float32):
    g = torch.Generator().manual_seed(0)
    x = torch.rand(shape, generator=g, dtype=torch.float64) + 0.05
    x = torch.complex(x, x.flip(0)) if dtype.is_complex else x
    return sio.Subject(
        input=sio.ScalarImage(tensor=x.to(dtype)),
        target=sio.ScalarImage(tensor=(2 * x).to(dtype)),
    )


def drawn(transform, data, sample="s", seed=3):
    with sio.draw_scope(sample, seed=seed):
        return transform(data)


def assert_deterministic(transform, **kw):
    """The same scope gives the same bits, alone and in a ``Compose``; another seed does not."""
    a, b = drawn(transform, subject(**kw)), drawn(transform, subject(**kw))
    assert torch.equal(a["input"].data, b["input"].data)
    chained = drawn(sio.Compose([transform]), subject(**kw))
    assert torch.equal(a["input"].data, chained["input"].data)
    others = [drawn(transform, subject(**kw), seed=s)["input"].data for s in range(10, 14)]
    assert any(not torch.equal(a["input"].data, o) for o in others)
    return a


def assert_device_matches(transform, data, tol=0.0):
    """``transform`` on CUDA, by a call and by the loader, against the host's outputs."""
    want = drawn(transform, data)
    got = drawn(transform, data.to("cuda"))
    assert set(got) == set(want)
    _same(dict(got), dict(want), tol)
    loaded = sio.SubjectsDataset([data, data], transform=transform)
    # The default host collate drops the entries a stage adds (test_subjects_mri_acquired_extent).
    on_host = sio.SubjectsLoader(loaded, batch_size=2, collate_fn=_native.plane_collate)
    sio.seed(5)
    try:
        (host,), (moved,) = on_host, sio.SubjectsLoader(loaded, batch_size=2, device="cuda")
    finally:
        sio.seed(None)
    assert set(moved) == set(host)
    _same(moved, host, tol)


def _same(got, want, tol):
    for key, w in want.items():
        g = got[key]
        if isinstance(w, dict):
            assert (g["affine"] == w["affine"]).all(), key
            g, w = g["data"], w["data"]
            assert g.is_cuda and g.shape == w.shape and g.dtype == w.dtype, key
            if tol:
                assert_close(g, w, tol, key, fft_specials=True)
            else:
                assert_bitwise(g, w, key)
        elif torch.is_tensor(w):
            assert torch.equal(torch.as_tensor(g).cpu(), w), key
        else:
            assert g == w, key


def assert_refused_on_device(transform, data):
    """A stage without a device plan raises by name; its data does not go to the host."""
    with pytest.raises(NotImplementedError, match=transform.name):
        drawn(transform, data.to("cuda"))
