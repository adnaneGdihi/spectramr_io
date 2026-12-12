"""The device Gamma's fast path against the host's pow_row over float32 bit patterns.

The device evaluates powpos.rs's tables with fused multiply-adds, so its accepted lanes are held
to the host here rather than by sharing an operation order. Every 2^24-pattern chunk of the
positive float32 range is compared when SPECTRAMR_POW_EXHAUSTIVE=1; otherwise every eighth.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
from _device_parity import assert_bitwise  # noqa: E402

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
CHUNK = 1 << 24
STEP = 1 if os.environ.get("SPECTRAMR_POW_EXHAUSTIVE") == "1" else 8


def _host(stage, v):
    s = T.Subject(input=T.ScalarImage(tensor=v.clone()), file_id="p0", slice_index=0)
    with T.draw_scope("p0", pass_index=0, seed=13):
        return stage(s)["input"].data.numpy()


@GPU
@pytest.mark.parametrize("gamma", [0.7, 1.6, -1.3, 2.4, 0.37])
def test_device_gamma_is_the_hosts_on_every_positive_float(gamma) -> None:
    from spectramr.data.plane import intensity

    stage = intensity.Gamma(gamma)
    opts = [stage._plane_options()]
    top = 0x7F800000  # +inf, exclusive: the positive finite floats and the zero below them
    for start in range(0, top, CHUNK * STEP):
        n = min(CHUNK, top - start)
        bits = np.arange(start, start + n, dtype=np.uint32)
        v = torch.from_numpy(bits.view(np.float32)).view(1, n // 4096 or 1, -1, 1)
        host = _host(stage, v)
        dev = gpu.transform("Gamma", v.cuda()[None], opts)[0].cpu().numpy()
        assert_bitwise(dev, host, f"Gamma {gamma} from {start:#x}")
