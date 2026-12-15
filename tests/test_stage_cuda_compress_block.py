"""The block-per-matrix CUDA basis of SVDCoilCompressionOnInput: bitwise the host stage on
shapes the small cases of `test_stage_cuda_coil_stages.py` do not reach."""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io")
from test_stage_cuda_coil_stages import GPU, B, _assert_bitwise, _c, _host_and_device


@GPU
@pytest.mark.parametrize("c", [8, 33])
@pytest.mark.parametrize("solver", ["svd", "eigh"])
def test_svd_compression_block_basis_is_bitwise_the_host(c, solver) -> None:
    """2.25 Gram leaves per slice, a zero coil 0 (the reduction's scale == 0 step), a second
    zero coil on one item, and 33 coils, one more than the block keeps in shared memory."""
    from spectramr.data.plane.project.svd_coil_compression import SVDCoilCompressionOnInput

    x = _c((B, c, 72, 64, 2), 3)
    x[:, 0] = 0
    x[1, c - 1] = 0
    stage = SVDCoilCompressionOnInput(num_virtual_coils=5, calibration_lines=None,
                                      basis_solver=solver)  # fmt: skip
    _assert_bitwise(*_host_and_device("SVDCoilCompressionOnInput", stage, {"input": x}))
