"""The CUDA coil stages (lane L9e): bitwise the host stage on each item, non-finite and
subnormal inputs included.

`AcquiredNoisePower` reads k-space-domain images only, which a Python subject cannot carry, so
its reference is the host stage's own math (`noise_power_ref`, the `parity` build).
"""

from __future__ import annotations

import pytest
from _stage_cuda_coil_support import (
    GPU,
    IDS,
    B,
    C,
    _assert_bitwise,
    _bits,
    _c,
    _host_and_device,
    _kspace,
    _poison,
    _shell,
    _spd,
    gpu_stage,
    nat,
    torch,
)


@GPU
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_acquired_noise_power_is_bitwise_the_host(dtype) -> None:
    e = {"_a": _kspace(2, dtype, 1, 3), "_b": _kspace(5, dtype, 2, 2)}
    opts = {"keys": ["_a", "_b"], "into": "noise_power"}
    batch = {k: v.cuda() for k, v in e.items()} | {"file_id": list(IDS)}
    dev = gpu_stage.stage("AcquiredNoisePower", batch, opts).check()
    want = torch.tensor(
        [[nat.noise_power_ref(e[k][i].numpy()) for k in opts["keys"]] for i in range(B)],
        dtype=torch.float32,
    )
    got = dev["noise_power"].cpu()
    assert got.shape == (B, 2) and got.dtype == torch.float32
    assert torch.equal(_bits(got), _bits(want)), (got, want)
    for k in e:
        assert dev[k] is batch[k]


@GPU
def test_acquired_noise_power_refuses_as_the_host() -> None:
    x = _c((B, 2, 4, 4, 1), 0, torch.complex64).cuda()
    with pytest.raises(ValueError, match="already holds"):
        gpu_stage.stage("AcquiredNoisePower", {"_a": x, "noise_power": x},
                        {"keys": ["_a"], "into": "noise_power"})  # fmt: skip
    with pytest.raises(ValueError, match="must be complex k-space"):
        gpu_stage.stage("AcquiredNoisePower", {"_a": x.real.contiguous()},
                        {"keys": ["_a"], "into": "noise_power"})  # fmt: skip


@GPU
@pytest.mark.parametrize("cov_dtype", [torch.complex64, torch.complex128, torch.float64])
@pytest.mark.parametrize("data", ["c64", "c128", "pairs32"])
@pytest.mark.parametrize("keep", [False, True])
def test_coil_whitening_scan_is_bitwise_the_host(cov_dtype, data, keep) -> None:
    from spectramr.data.plane.project.coil_whitening import CoilWhitening

    if data == "pairs32":
        x = _poison(torch.randn((B, 2 * C, 7, 6, 2), generator=torch.Generator().manual_seed(4)))
    else:
        x = _poison(_c((B, C, 7, 6, 2), 4, torch.complex64 if data == "c64" else torch.complex128))
    maps = _c((B, C, 7, 6, 2), 5)
    e = {"input": x, "sensitivity_complex": maps, "sensitivity": maps.abs(),
         "noise_covariance": _spd(C, 6, cov_dtype)}  # fmt: skip
    arrays = ["noise_covariance"]
    if keep:
        e["coil_keep"] = torch.tensor([[True, False, True, True]] * B)
        arrays.append("coil_keep")
    stage = CoilWhitening(source="scan")
    _assert_bitwise(*_host_and_device("CoilWhitening", stage, e, arrays))


@GPU
def test_coil_whitening_committed_is_bitwise_the_host() -> None:
    cov = _spd(C, 7, torch.complex128)[0]
    opts = {"source": "committed", "non_coil": ["target"],
            "committed_cov": torch.view_as_real(cov).reshape(-1).numpy()}  # fmt: skip
    e = {"input": _poison(_c((B, C, 5, 6, 1), 8)), "target": _c((B, C, 5, 6, 1), 9),
         "sensitivity_complex": _c((B, C, 5, 6, 1), 10, torch.complex128)}  # fmt: skip
    _assert_bitwise(*_host_and_device("CoilWhitening", _shell("CoilWhitening", opts), e, (), opts))


@GPU
def test_coil_whitening_data_checks_raise_the_host_reason() -> None:
    bad = _spd(C, 6, torch.complex64)
    bad[1] = -bad[1]  # negative definite
    batch = {"input": _c((B, C, 5, 6, 1), 1).cuda(), "noise_covariance": bad.cuda(),
             "file_id": list(IDS)}  # fmt: skip
    opts = {"source": "scan", "committed_cov": None, "non_coil": []}
    T = pytest.importorskip("spectramr.data.plane")
    item = {"input": T.ScalarImage(tensor=batch["input"][1].cpu()), "noise_covariance": bad[1]}
    with pytest.raises(ValueError) as host:
        _shell("CoilWhitening", opts)(T.Subject(**item, file_id=IDS[1]))
    want = str(host.value)[str(host.value).index("cov is") :]
    with pytest.raises(ValueError) as dev:
        gpu_stage.stage("CoilWhitening", batch, opts).check()
    assert str(dev.value).startswith("s1: ") and want in str(dev.value)  # the eigenvalue via aux


@GPU
@pytest.mark.parametrize("solver", ["svd", "eigh"])
@pytest.mark.parametrize("data", ["c64", "c128", "pairs32"])
@pytest.mark.parametrize("lines", [None, 4])
def test_svd_compression_is_bitwise_the_host(solver, data, lines) -> None:
    from spectramr.data.plane.project.svd_coil_compression import SVDCoilCompressionOnInput

    c = 6
    if data == "pairs32":
        x = torch.randn((B, 2 * c, 12, 10, 2), generator=torch.Generator().manual_seed(1))
        tgt = torch.randn((B, 1, 12, 10, 2))
    else:
        dt = torch.complex64 if data == "c64" else torch.complex128
        x, tgt = _c((B, c, 12, 10, 2), 1, dt), _c((B, 1, 12, 10, 2), 2, dt)
    x.view(-1)[5] = complex(1e-45, -3e-39) if x.is_complex() else 1e-45
    stage = SVDCoilCompressionOnInput(num_virtual_coils=3, calibration_lines=lines,
                                      basis_solver=solver)  # fmt: skip
    e = {"input": x, "target": tgt, "kspace": x.clone()}
    _assert_bitwise(*_host_and_device("SVDCoilCompressionOnInput", stage, e))


@GPU
def test_svd_compression_with_k_above_the_coils_only_stamps() -> None:
    from spectramr.data.plane.project.svd_coil_compression import SVDCoilCompressionOnInput

    stage = SVDCoilCompressionOnInput(num_virtual_coils=8)
    e = {"input": _c((B, 4, 6, 5, 1), 1)}
    _assert_bitwise(*_host_and_device("SVDCoilCompressionOnInput", stage, e))


@GPU
def test_svd_compression_non_finite_gram_raises() -> None:
    x = _c((B, 4, 6, 5), 1)
    x[2, 1, 3, 3] = complex(float("nan"), 0.0)
    opts = {"num_virtual_coils": 2, "calibration_lines": None, "basis_solver": "svd",
            "non_coil": []}  # fmt: skip
    with pytest.raises(ValueError, match="s2: eigh: the matrix holds a non-finite value"):
        gpu_stage.stage("SVDCoilCompressionOnInput",
                        {"input": x.cuda(), "file_id": list(IDS)}, opts).check()  # fmt: skip
