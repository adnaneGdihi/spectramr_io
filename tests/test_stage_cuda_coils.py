"""The CUDA `CoilSubset` / `CoilDropout` stages: bitwise the host stage on each item.

Coil data is multiplied by keep as torch does (a complex by `w + 0i`, so a kept `inf + 1i`
becomes `inf + NaN i`); the maps are renormalised to unit RSS, the noise covariance masked and
`coil_keep` written. Dropout draws its keep set from the item's stream key on the host.
"""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage
B, C = 3, 6
IDS = [f"s{k}" for k in range(B)]


def _shell(name, options):
    from spectramr.data.plane.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = name

        def _plane_options(self):
            return dict(options)

    return Shell()


def _c(shape, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g))


def _entries(mag_complex):
    x = _c((B, C, 8, 7, 3), 1)
    x.view(-1)[4] = complex(float("inf"), 1.0)
    x.view(-1)[30] = complex(float("nan"), 0.0)
    x.view(-1)[31] = complex(1e-45, -3e-39)  # subnormals: no FTZ on either side
    maps = _c((B, C, 8, 7, 3), 2)
    mag = maps if mag_complex else maps.abs()
    cov = _c((B, C, C), 3)
    return {"input": x, "target": _c((B, C, 8, 7, 3), 4), "sensitivity_complex": maps,
            "sensitivity": mag, "noise_covariance": cov}  # fmt: skip


def _bits(t):
    t = t.contiguous()
    if t.is_complex():
        t = torch.view_as_real(t).contiguous()
    return t.view({1: torch.uint8, 4: torch.int32, 8: torch.int64}[t.element_size()])


CASES = [
    ("CoilSubset", {"keep": [0, 2, 3], "reference": "full", "non_coil_keys": []}),
    ("CoilSubset", {"keep": [5, 1], "reference": "subset", "non_coil_keys": ["target"]}),
    ("CoilSubset", {"keep": list(range(C)), "reference": "full", "non_coil_keys": []}),
    ("CoilDropout", {"probability": 0.9, "min_coils": 2, "non_coil_keys": []}),
]


@GPU
@pytest.mark.parametrize("mag_complex", [False, True])
@pytest.mark.parametrize("name,opts", CASES)
def test_coil_keep_is_bitwise_the_host(name, opts, mag_complex) -> None:
    e = _entries(mag_complex)
    stage = _shell(name, opts)
    host = []
    for k in range(B):
        fields = {key: (v[k].clone() if key == "noise_covariance" else
                        T.ScalarImage(tensor=v[k].clone())) for key, v in e.items()}  # fmt: skip
        with T.draw_scope(IDS[k], pass_index=0, seed=13):
            host.append(stage(T.Subject(**fields, file_id=IDS[k])))
    seeds = [nat.plane_draw_seed(13, 0, f, "CoilDropout", "0") for f in IDS]
    batch = {k: v.cuda() for k, v in e.items()} | {"file_id": list(IDS)}
    dev = gpu_stage.stage(name, batch, opts, seeds=seeds).check()
    keys = {k for k in host[0].keys() if hasattr(host[0][k], "data") or torch.is_tensor(host[0][k])}
    for key in keys:
        want = torch.stack([h[key].data if hasattr(h[key], "data") else torch.as_tensor(h[key])
                            for h in host])  # fmt: skip
        got = dev[key].cpu()
        assert (got.shape, got.dtype) == (want.shape, want.dtype), key
        # NaN positions are compared; the payload is the ISA's (x86 keeps it, CUDA canonicalises).
        if got.is_complex():
            got, want = torch.view_as_real(got), torch.view_as_real(want)
        if got.is_floating_point():
            assert torch.equal(torch.isnan(got), torch.isnan(want)), f"{key}: NaN positions"
            got, want = got.nan_to_num(0.0), want.nan_to_num(0.0)
        assert torch.equal(_bits(got), _bits(want)), f"{key}: {(_bits(got) != _bits(want)).sum()} differ"


@GPU
def test_a_second_subset_and_a_whitened_batch_raise_the_hosts_errors() -> None:
    e = _entries(False)
    opts = CASES[0][1]
    batch = {k: v.cuda() for k, v in e.items()}
    with pytest.raises(Exception, match="already set"):
        gpu_stage.stage("CoilSubset", batch | {"coil_keep": torch.ones(B, C, dtype=torch.bool,
                                                                      device="cuda")}, opts)
    with pytest.raises(Exception, match="ran after coil_whitening"):
        gpu_stage.stage("CoilSubset", batch | {"coil_unwhitener": torch.ones(B, C, C,
                                                                            device="cuda")}, opts)


@GPU
@pytest.mark.parametrize("name,opts", [CASES[0], CASES[3]])
def test_complex128_maps_take_the_correctly_rounded_float64_magnitude(name, opts) -> None:
    """Planted voxels reach both halves of the host's float64 hypot: subnormal unit maps (the
    exact 256-bit path), a 2^27 exponent gap, Pythagorean triples and huge equal parts."""
    e = _entries(False)
    g = torch.Generator().manual_seed(9)
    maps = torch.complex(torch.randn((B, C, 8, 7, 3), generator=g, dtype=torch.float64),
                         torch.randn((B, C, 8, 7, 3), generator=g, dtype=torch.float64))
    flat = maps.view(B, C, -1)
    flat[:, :, 0] = complex(1e-320, -3e-321)  # unit maps ~1e-316: subnormal magnitudes
    flat[:, :, 1] = complex(1.0, 2.0**-27)
    flat[:, :, 2] = complex(3e-160, 4e-160)
    flat[:, :, 3] = complex(1e150, 1e150)
    flat[:, :, 4] = complex(5e-324, 0.0)
    e["sensitivity_complex"], e["sensitivity"] = maps, maps.abs()
    stage = _shell(name, opts)
    host = []
    for k in range(B):
        fields = {key: (v[k].clone() if key == "noise_covariance" else
                        T.ScalarImage(tensor=v[k].clone())) for key, v in e.items()}  # fmt: skip
        with T.draw_scope(IDS[k], pass_index=0, seed=13):
            host.append(stage(T.Subject(**fields, file_id=IDS[k])))
    seeds = [nat.plane_draw_seed(13, 0, f, "CoilDropout", "0") for f in IDS]
    dev = gpu_stage.stage(name, {k: v.cuda() for k, v in e.items()}, opts, seeds=seeds).check()
    for key in ("sensitivity_complex", "sensitivity"):
        want = torch.stack([h[key].data for h in host])
        got = dev[key].cpu()
        assert got.dtype == want.dtype, key
        if got.is_complex():
            got, want = torch.view_as_real(got), torch.view_as_real(want)
        assert torch.equal(torch.isnan(got), torch.isnan(want)), key
        assert torch.equal(_bits(got.nan_to_num(0.0)), _bits(want.nan_to_num(0.0))), key
