"""`ZNormalization` with `zero_std: add_eps`: float32 bitwise `normalize_zscore` (`std + eps` on
every input), zeros for a constant image; the default still refuses."""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
math = pytest.importorskip("spectramr.data.normalization.image_math")
GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage

SHAPE = (3, 2, 33, 17, 9)
EPS = [None, 0.25]  # the default, and one large enough to move bits on non-constant input


def _batch():
    x = torch.randn(SHAPE, generator=torch.Generator().manual_seed(188)) * 3 + 1
    x[1] = 0.0
    x[2] = 0.3
    return x


class AddEps(T.ZNormalization):
    def __init__(self, eps=None, **kw):
        super().__init__(**kw)
        self.eps = eps

    def _plane_options(self):
        eps = {} if self.eps is None else {"eps": self.eps}
        return {**super()._plane_options(), "zero_std": "add_eps", **eps}


def _host(stage, x):
    return stage(T.Subject(input=T.ScalarImage(tensor=x.clone())))["input"].data.numpy()


def _oracle(x, eps):
    return math.normalize_zscore(x, eps=1e-8 if eps is None else eps)[0].numpy()


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint32)


@pytest.mark.parametrize("eps", EPS)
def test_host_add_eps_is_bitwise_the_reference(eps) -> None:
    for x in _batch():
        np.testing.assert_array_equal(_bits(_host(AddEps(eps), x)), _bits(_oracle(x, eps)))
    assert not _host(AddEps(eps), _batch()[2]).any()


def test_host_default_still_refuses_a_constant_image() -> None:
    with pytest.raises(RuntimeError, match="Standard deviation is 0"):
        _host(T.ZNormalization(), _batch()[1])


@GPU
@pytest.mark.parametrize("eps", EPS)
def test_device_add_eps_is_bitwise_the_reference(eps) -> None:
    x = _batch()
    opts = AddEps(eps)._plane_options()
    res = gpu_stage.stage("ZNormalization", {"input": x.cuda()}, opts, image="input")
    assert res.status.cpu().tolist() == [0, 0, 0]
    want = np.stack([_oracle(item, eps) for item in x])
    np.testing.assert_array_equal(_bits(res.check()["input"].cpu().numpy()), _bits(want))


@GPU
def test_device_masked_add_eps_is_bitwise_the_host() -> None:
    x = _batch()
    m = torch.rand(SHAPE, generator=torch.Generator().manual_seed(1)) > 0.4
    stage = AddEps(masking_method="brain")
    host = []
    for item, mask in zip(x, m, strict=True):
        s = T.Subject(input=T.ScalarImage(tensor=item.clone()),
                      brain=T.LabelMap(tensor=mask.to(torch.int16)))  # fmt: skip
        host.append(stage(s)["input"].data.numpy())
    batch = {"input": x.cuda(), "input.mask": m.cuda()}
    res = gpu_stage.stage("ZNormalization", batch, stage._plane_options(), image="input")
    dev = res.check()["input"].cpu().numpy()
    np.testing.assert_array_equal(_bits(dev), _bits(np.stack(host)))
