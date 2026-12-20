"""An option that sizes an allocation past what the process can hold raises ``MemoryError``
naming the op, the option and the bytes, on the host and before the device workspace is
allocated, instead of aborting the process (``kernels::alloc``)."""

from __future__ import annotations

import numpy as np
import pytest
from _degrade_inputs import with_voxel

nat = pytest.importorskip("spectramr_io")

REG, SEED, HUGE = "physics_registry", 20261211, 2**40
# (op, the option that sizes the allocation)
PLANTED = [
    ("sar_limited_flip", "etl"),
    ("geometric_warp", "n_modes"),
    ("gfactor_noise", "n_coils"),
]


def _x() -> np.ndarray:
    rng = np.random.default_rng(3)
    return (rng.standard_normal((1, 2, 24, 20)) + 1j * rng.standard_normal((1, 2, 24, 20))).astype(
        np.complex64
    )


@pytest.mark.parametrize(("axis", "option"), PLANTED)
def test_an_option_past_memory_is_a_memory_error_on_the_host(axis, option) -> None:
    x = _x()
    kw = with_voxel(axis, {"options": {option: HUGE}})
    with pytest.raises(MemoryError, match=rf"^{axis}: {option} asks for \d+ bytes"):
        nat.degrade_into(REG, axis, x, np.empty_like(x), 0.6, SEED, **kw)


def test_the_device_workspace_past_memory_is_a_memory_error_before_it_is_allocated() -> None:
    torch = pytest.importorskip("torch")
    from spectramr_io import gpu

    if not gpu.available() or not torch.cuda.is_available():
        pytest.skip("no device stage or no CUDA device")
    x = torch.from_numpy(_x()).cuda()
    kw = with_voxel("gfactor_noise", {"options": {"n_coils": HUGE}})
    with pytest.raises(MemoryError, match=r"^gfactor_noise: n_coils "):
        gpu.degrade(REG, "gfactor_noise", x, 0.6, SEED, **kw)
