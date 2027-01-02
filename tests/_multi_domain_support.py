"""Shared pieces of the multi-domain loader tests: loaders that behave like plane loaders, the
owner oracles, the bitwise comparator and the runner that records every call a loader sees."""

from __future__ import annotations

import importlib

import _balancer_oracle as oracle
import numpy as np
import pytest
import spectramr_io as native
import torch

DEVICES = ["cpu"]


class _Stream:
    """One pass of a FakeLoader: logs every `next`, the exhausted one included."""

    def __init__(self, loader, pass_index):
        self.loader, self.p = loader, pass_index
        n = loader.actual
        g = torch.Generator().manual_seed(1000 * loader.index + pass_index)
        self.order = torch.randperm(n, generator=g).tolist() if loader.shuffle else list(range(n))
        self.at = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.loader.log.append(("next", self.loader.name))
        if self.at >= len(self.order):
            raise StopIteration
        i = self.order[self.at]
        self.at += 1
        return self.loader.batch(self.p, i)


class FakeLoader:
    """The plane loader's contract: `iter` starts a counted pass, `len` is `n`, batches are
    collated dicts. `actual` batches are served per pass (a loader may disagree with its len)."""

    def __init__(
        self,
        name,
        index,
        n,
        log,
        bs=2,
        shuffle=False,
        actual=None,
        extra=None,
        device="cpu",
        dataset_size=None,
    ):
        self.name, self.index, self.n, self.log = name, index, n, log
        self.bs, self.shuffle, self.extra, self.device = bs, shuffle, extra, device
        self.actual = n if actual is None else actual
        self.passes = 0
        self.dataset = range(dataset_size if dataset_size is not None else n * bs)

    def __len__(self):
        self.log.append(("len", self.name))
        return self.n

    def __iter__(self):
        p = self.passes
        self.passes += 1
        self.log.append(("iter", self.name, p))
        return _Stream(self, p)

    def batch(self, p, i):
        code = float(self.index * 100 + p * 10 + i)
        dev = {"device": self.device}
        out = {
            "input": torch.full((self.bs, 1, 2, 2), code, **dev),
            "kspace": torch.complex(
                torch.full((self.bs, 2), code, **dev), torch.full((self.bs, 2), -code, **dev)
            ),
            "meta": {
                "step": torch.arange(self.bs, device=self.device) + int(code),
                "path": [f"{self.name}/{p}/{i}/{k}" for k in range(self.bs)],
            },
            "tags": (self.name, p),
        }
        if self.extra:
            out[self.extra] = torch.zeros(self.bs, device=self.device)
        return out


def loaders(spec, log, **kw):
    """`spec` maps a name to its length (or to `(length, kwargs)`), in domain order."""
    out = {}
    for k, (name, v) in enumerate(spec.items()):
        n, own = v if isinstance(v, tuple) else (v, {})
        out[name] = FakeLoader(name, k, n, log, **{**kw, **own})
    return out


class Owners:
    """A source of the Python balancers: the oracle copy, or the live spectraMR modules."""

    def __init__(self, module):
        self.build_balancer = module.build_balancer
        self.Chained = module.ChainedDomainLoader


def owner_params():
    return [
        pytest.param("oracle", id="oracle"),
        pytest.param("live", id="live"),
    ]


def get_owner(which):
    if which == "oracle":
        return Owners(oracle)
    site = pytest.importorskip("spectramr.data.builders.site_balancer")
    fed = importlib.import_module("spectramr.data.builders.federated_balancer")
    return Owners(
        type(
            "M",
            (),
            {"build_balancer": site.build_balancer, "ChainedDomainLoader": fed.ChainedDomainLoader},
        )
    )


def native_build(loaders_, strategy="round_robin", weights=None, local_epochs=None):
    return native.MultiDomainLoader(loaders_, strategy, weights, local_epochs)


def same(a, b, path="batch"):
    """Equal in type, key order and every bit; raises AssertionError at the first difference."""
    assert type(a) is type(b), f"{path}: {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, dict):
        assert list(a) == list(b), f"{path}: keys {list(a)} vs {list(b)}"
        for k in a:
            same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape and a.device == b.device, path
        ba = a.contiguous().reshape(-1).view(torch.uint8)
        bb = b.contiguous().reshape(-1).view(torch.uint8)
        assert torch.equal(ba, bb), f"{path}: values differ"
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"{path}: length {len(a)} vs {len(b)}"
        for k, (x, y) in enumerate(zip(a, b, strict=True)):
            same(x, y, f"{path}[{k}]")
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype, path
        np.testing.assert_array_equal(a, b, err_msg=path)
    else:
        assert a == b, f"{path}: {a!r} vs {b!r}"


def epochs(build, spec, n_epochs=3, loader_kw=None, hook=None):
    """Run `n_epochs` passes over a balancer built by `build(loaders)`; returns what it served,
    the exception that ended it (if any) and the log of every call the loaders saw."""
    log = []
    bal = build(loaders(spec, log, **(loader_kw or {})))
    served, err = [], None
    try:
        for _ in range(n_epochs):
            served.append([])
            for step in bal:
                served[-1].append(step)
                if hook:
                    hook(log, step)
    except Exception as e:
        err = e
    return served, err, log, bal


def assert_parity(
    owner_build, native_build_, spec, n_epochs=3, loader_kw=None, hook=None, same_message=True
):
    want, werr, wlog, _ = epochs(owner_build, spec, n_epochs, loader_kw, hook)
    got, gerr, glog, _ = epochs(native_build_, spec, n_epochs, loader_kw, hook)
    assert type(werr) is type(gerr), f"{werr!r} vs {gerr!r}"
    if same_message and werr is not None:
        assert str(werr) == str(gerr)
    assert len(want) == len(got)
    for k, (w, g) in enumerate(zip(want, got, strict=True)):
        assert len(w) == len(g), f"epoch {k}: {len(w)} vs {len(g)} steps"
        for j, (x, y) in enumerate(zip(w, g, strict=True)):
            same(x, y, f"epoch{k}.step{j}")
    assert wlog == glog, "the loaders saw different calls"
    return want, werr


def outcome_of(fn):
    """("ok", value) or ("err", type, message): what a call returned or raised."""
    try:
        return ("ok", fn())
    except Exception as e:
        return ("err", type(e), str(e))
