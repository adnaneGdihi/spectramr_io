"""The CUDA coil-combine and ESPIRiT stages (lane L9e) against the host stage: FFT-tolerance and ulp-level."""

from __future__ import annotations

import pytest
from _stage_cuda_coil_cases import (
    GPU,
    IDS,
    B,
    _assert_close,
    _c,
    _host_and_device,
    gpu_stage,
    torch,
)


def _combine(method, data, d, **kw):
    from spectramr.data.plane.project.kspace_coil_transforms import CoilCombineTransform

    c = 5
    if data == "pairs32":
        x = torch.randn((B, 2 * c, 10, 9, d), generator=torch.Generator().manual_seed(2))
    else:
        x = _c((B, c, 10, 9, d), 2, torch.complex64 if data == "c64" else torch.complex128)
    x.view(-1)[7] = complex(1e-45, -3e-39) if x.is_complex() else 1e-45
    e = {"input": x, "target": x.clone() if method == "sense" else x[:, :1].clone()}
    if method == "sense":
        e["sensitivity_complex"] = _c((B, c, 10, 9, d), 3)
    stage = CoilCombineTransform(method=method, keys=["input", "target"], **kw)
    return _host_and_device("CoilCombineTransform", stage, e)


@GPU
@pytest.mark.parametrize("method", ["rss", "rss_image", "rss_per_channel", "sense"])
@pytest.mark.parametrize("data", ["c64", "c128", "pairs32"])
@pytest.mark.parametrize("d", [1, 2, 3])
def test_coil_combine_chain_matches_the_host_within_the_fft_tolerance(method, data, d) -> None:
    _assert_close(*_combine(method, data, d))


@GPU
def test_coil_combine_rss_image_groups() -> None:
    from spectramr.data.plane.project.kspace_coil_transforms import CoilCombineTransform

    e = {"input": _c((B, 6, 8, 7, 2), 4)}
    stage = CoilCombineTransform(method="rss_image", keys=["input"], channel_groups=3)
    _assert_close(*_host_and_device("CoilCombineTransform", stage, e))


@GPU
def test_coil_combine_nan_spreads_as_the_host() -> None:
    from spectramr.data.plane.project.kspace_coil_transforms import CoilCombineTransform

    x = _c((B, 4, 8, 6, 1), 5)
    x[1, 2, 3, 3, 0] = complex(float("nan"), 0.0)
    stage = CoilCombineTransform(method="rss", keys=["input"])
    _assert_close(*_host_and_device("CoilCombineTransform", stage, {"input": x}))


@GPU
def test_coil_combine_refusals() -> None:
    opts = {"method": "sense", "keys": ["input"], "sensitivity_key": "sensitivity_complex",
            "channel_groups": 1, "real_input": "even_channels_are_pairs",
            "pairing": "slice_interleave", "mount": "chain", "precision": "single"}  # fmt: skip
    batch = {"input": _c((B, 4, 6, 5), 1).cuda(), "file_id": list(IDS)}
    with pytest.raises(ValueError, match="requires sensitivity maps"):
        gpu_stage.stage("CoilCombineTransform", batch, opts)
    odd = {"input": torch.randn((B, 3, 6, 5)).cuda(), "file_id": list(IDS)}
    with pytest.raises(ValueError, match="odd channel count"):
        gpu_stage.stage("CoilCombineTransform", odd, opts | {"method": "rss"})


def _espirit_input(c, data, d, seed=6):
    # One image times a smooth coil profile plus faint noise: a full-rank random k-space leaves
    # every pixel's top eigenvector undefined, so rounding alone would pick it.
    img = _c((B, 1, 16, 14, d), seed + 1, torch.complex128)
    prof = torch.exp(1j * torch.linspace(0, 3, c, dtype=torch.float64))[None, :, None, None, None]
    z = prof * img + 1e-3 * _c((B, c, 16, 14, d), seed, torch.complex128)
    if data == "pairs32":
        x = torch.stack([z.real, z.imag], 2).reshape(B, 2 * c, 16, 14, d).float()
    else:
        x = z.to(torch.complex64 if data == "c64" else torch.complex128)
    x[:, :, 7] = 0  # an unsampled ACS line: the sampled fraction below 1
    x.view(-1)[(4 * 14 + 5) * d] = complex(1e-45, -3e-39) if x.is_complex() else 1e-45
    x[:, :, 0, 0] = float("nan")  # outside the ACS: no map reads it
    return x


# The parity reference is the host's default Rust backend (the wheel has no `mkl` feature);
# the MKL backend moves ESPIRiT by design. The device folds the Gram-Schmidt projections in a
# different order (owner ruling 2026-12-14), so the maps agree to ulps, not bitwise.
@GPU
@pytest.mark.parametrize("c", [3, 4, 6])
@pytest.mark.parametrize("data", ["c64", "c128", "pairs32"])
@pytest.mark.parametrize("d", [1, 2])
def test_espirit_matches_the_host_to_ulps(c, data, d) -> None:
    from spectramr.data.plane.project.espirit_sensitivity import ESPIRiTSensitivityTransform

    stage = ESPIRiTSensitivityTransform(acs_size=10, kernel_size=3, eigen_threshold=0.9,
                                        keys=("kspace",))  # fmt: skip
    e = {"kspace": _espirit_input(c, data, d)}
    _assert_close(*_host_and_device("ESPIRiTSensitivityTransform", stage, e), rel=3e-5)


@GPU
def test_espirit_non_finite_acs_raises_per_item() -> None:
    from spectramr.data.plane.project.espirit_sensitivity import ESPIRiTSensitivityTransform

    x = _c((B, 3, 16, 14, 1), 7)
    x[2, 1, 8, 7, 0] = complex(float("inf"), 0.0)
    stage = ESPIRiTSensitivityTransform(acs_size=10, kernel_size=3, keys=("kspace",))
    batch = {"kspace": x.cuda(), "file_id": list(IDS)}
    with pytest.raises(ValueError, match="s2: eigh: the matrix holds a non-finite value"):
        gpu_stage.stage("ESPIRiTSensitivityTransform", batch, stage._plane_options()).check()


@GPU
def test_espirit_refusals_are_the_hosts() -> None:
    from spectramr.data.plane.project.espirit_sensitivity import ESPIRiTSensitivityTransform

    stage = ESPIRiTSensitivityTransform(acs_size=6, kernel_size=3, keys=("kspace",))
    batch = {"kspace": _c((B, 8, 16, 14, 1), 1).cuda(), "file_id": list(IDS)}
    with pytest.raises(ValueError, match="rank-deficient"):
        gpu_stage.stage("ESPIRiTSensitivityTransform", batch, stage._plane_options())
    odd = {"kspace": torch.randn((B, 3, 16, 14, 1)).cuda(), "file_id": list(IDS)}
    with pytest.raises(ValueError, match="odd count"):
        gpu_stage.stage("ESPIRiTSensitivityTransform", odd, stage._plane_options())
    with pytest.raises(ValueError, match="found no k-space"):
        gpu_stage.stage("ESPIRiTSensitivityTransform", {"input": odd["kspace"]},
                        stage._plane_options())  # fmt: skip


@GPU
def test_espirit_published_maps_are_checked_not_estimated() -> None:
    from spectramr.data.plane.project.espirit_sensitivity import ESPIRiTSensitivityTransform

    stage = ESPIRiTSensitivityTransform(acs_size=10, kernel_size=3, keys=("kspace",))
    x, maps = _c((B, 3, 16, 14, 1), 1).cuda(), _c((B, 3, 16, 14, 1), 2).cuda()
    ok = "acs_size=10;kernel_size=3;eigen_threshold=0.95"
    batch = {"kspace": x, "sensitivity_complex": maps, "file_id": list(IDS),
             "coil_maps_source": ["store"] * B, "coil_maps_calibration": [ok] * B}  # fmt: skip
    out = gpu_stage.stage("ESPIRiTSensitivityTransform", batch, stage._plane_options()).check()
    assert out["sensitivity_complex"] is maps
    bad = batch | {"coil_maps_calibration": ["acs_size=24"] * B}
    with pytest.raises(ValueError, match="were estimated with"):
        gpu_stage.stage("ESPIRiTSensitivityTransform", bad, stage._plane_options())
    gone = {k: v for k, v in batch.items() if k != "coil_maps_source"}
    with pytest.raises(ValueError, match="no coil_maps_source"):
        gpu_stage.stage("ESPIRiTSensitivityTransform", gone, stage._plane_options())
