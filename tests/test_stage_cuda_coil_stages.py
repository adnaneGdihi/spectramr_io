"""The CUDA coil stages (lane L9e): bitwise the host stage on each item, non-finite and
subnormal inputs included.

`AcquiredNoisePower` reads k-space-domain images only, which a Python subject cannot carry, so
its reference is the host stage's own math (`noise_power_ref`, the `parity` build).
"""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage
B = 3
IDS = [f"s{k}" for k in range(B)]


def _c(shape, seed, dtype=torch.complex64):
    g = torch.Generator().manual_seed(seed)
    x = torch.complex(torch.randn(shape, generator=g, dtype=torch.float64),
                      torch.randn(shape, generator=g, dtype=torch.float64))  # fmt: skip
    return x.to(dtype)


def _data(v):
    """An image dict's data (the device returns a created image as one), else `v`."""
    return v["data"] if isinstance(v, dict) and "data" in v else v


def _bits(t):
    t = t.contiguous()
    if t.is_complex():
        t = torch.view_as_real(t).contiguous()
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def _kspace(c, dtype, seed, gap):
    x = _c((B, c, 9, 8, 1), seed, dtype)
    x[:, :, :, ::gap] = 0
    x[0, 0, 0, 1] = complex(float("nan"), 0.0)  # NaN sums are not > 0
    x[1, 1, 2, 1] = complex(float("inf"), 1.0)
    x[1, 0, 3, 3] = complex(float("-inf"), 0.0)
    x[2, :, 4, 1] = 0
    x[2, 0, 4, 1] = complex(1e-45 if dtype == torch.complex64 else 5e-324, 0.0)  # subnormal
    x[2, :, 5, 1] = 0
    x[2, 1, 5, 1] = complex(-0.0, -0.0)
    return x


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


def _shell(name, options):
    from spectramr.data.plane.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = name

        def _plane_options(self):
            return dict(options)

    return Shell()


def _host_and_device(name, stage, entries, arrays=(), opts=None, host=None):
    """The host stage per item, collated, and the device stage on the batch (`host`: per-item
    non-tensor entries, one list per key)."""
    T = pytest.importorskip("spectramr.data.plane")
    out = []
    for k in range(B):
        fields = {key: v[k].clone() if key in arrays else T.ScalarImage(tensor=v[k].clone())
                  for key, v in entries.items()}  # fmt: skip
        with T.draw_scope(IDS[k], pass_index=0, seed=13):
            extra = {key: v[k] for key, v in (host or {}).items()}
            out.append(stage(T.Subject(**fields, **extra, file_id=IDS[k])))
    want = nat.plane_collate(out)
    batch = {k: v.cuda() for k, v in entries.items()} | {"file_id": list(IDS)} | (host or {})
    opts = stage._plane_options() if opts is None else opts
    dev = dict(gpu_stage.stage(name, batch, opts).check())
    return want, dev


def _assert_bitwise(want, dev):
    assert set(dev) == set(want), (sorted(dev), sorted(want))
    for key, w in want.items():
        d = _data(dev[key])
        if isinstance(w, dict) and "data" in w:
            w = w["data"]
        if torch.is_tensor(w):
            d = d.cpu()
            assert (tuple(d.shape), d.dtype) == (tuple(w.shape), w.dtype), key
            assert torch.equal(_bits(d), _bits(w)), (key, (_bits(d) != _bits(w)).sum())
        else:
            assert type(d) is type(w) and d == w, (key, d, w)


def _spd(c, seed, dtype):
    a = _c((B, c, c), seed, torch.complex128)
    cov = a @ a.mH / c + 0.5 * torch.eye(c, dtype=torch.complex128)
    return cov.to(dtype) if dtype.is_complex else cov.real.to(dtype)


def _poison(x):
    x.view(-1)[3] = complex(float("inf"), 1.0) if x.is_complex() else float("inf")
    x.view(-1)[17] = complex(float("nan"), 0.0) if x.is_complex() else float("nan")
    x.view(-1)[18] = complex(1e-45, -3e-39) if x.is_complex() else 1e-45
    return x


C = 4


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
    want = str(host.value)[str(host.value).index("cov is"):]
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


def _assert_close(want, dev, rel=2e-6):
    """cuFFT against the host FFT: equal shapes, dtypes and NaN positions; within `rel` of the
    output's peak (the lanes/REPIN.md L9e CoilCombine row)."""
    assert set(dev) == set(want), (sorted(dev), sorted(want))
    for key, w in want.items():
        if isinstance(w, dict) and "data" in w:
            w = w["data"]
        if not torch.is_tensor(w):
            continue
        d = _data(dev[key]).cpu()
        assert (tuple(d.shape), d.dtype) == (tuple(w.shape), w.dtype), key
        assert torch.equal(d.isnan(), w.isnan()), key
        ok = ~w.isnan()
        peak = w[ok].abs().max().item() if ok.any() else 0.0
        err = (d[ok].double() - w[ok].double()).abs().max().item() if ok.any() else 0.0
        assert err <= rel * peak, (key, err, peak)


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


def _head(method, **kw):
    return {"method": method, "keys": ["input", "target"], "real_input": "odd_channels_are_magnitudes",
            "pairing": "slice_interleave", "mount": "head", "precision": "plan",
            "served": kw.pop("served", "kspace"), "precision_mode": kw.pop("mode", "single")} | kw  # fmt: skip


HEAD_FFT = {"rss", "rss_image"}


@GPU
@pytest.mark.parametrize("method", ["flatten", "svd", "rss", "rss_image", "magnitude"])
@pytest.mark.parametrize("served", ["kspace", "image"])
@pytest.mark.parametrize("data", ["c64", "c128", "pairs32", "odd64"])
@pytest.mark.parametrize("mode", ["single", "double", "half"])
def test_coil_head_modes_match_the_host(method, served, data, mode) -> None:
    c = 4
    if data == "pairs32":
        x = torch.randn((B, 2 * c, 8, 6, 2), generator=torch.Generator().manual_seed(3))
    elif data == "odd64":
        x = torch.randn((B, 3, 8, 6, 2), dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    else:
        x = _c((B, c, 8, 6, 2), 3, torch.complex64 if data == "c64" else torch.complex128)
    x.view(-1)[5] = complex(1e-45, -3e-39) if x.is_complex() else 1e-45
    fft = served == "kspace" and (method in HEAD_FFT) and data != "odd64"
    if not fft:
        x = _poison(x)  # bitwise cases carry NaN and inf too: their bytes must be the host's
    o = _head(method, served=served, mode=mode)
    r = _host_and_device("CoilCombineTransform", _shell("CoilCombineTransform", o),
                         {"input": x, "target": x.clone()}, opts=o)  # fmt: skip
    if fft:
        _assert_close(*r, rel=2**-10 if mode == "half" else 2e-6)
    else:
        _assert_bitwise(*r)


@GPU
@pytest.mark.parametrize("combine,domain", [("none", "source"), ("rss", "source"),
                                            ("rss", "image"), ("rss", "kspace")])
@pytest.mark.parametrize("channels", ["complex", "real_interleaved", "magnitude"])
def test_coil_head_composable_axes_match_the_host(combine, domain, channels) -> None:
    o = _head("composable", combine=combine, domain=domain, channels=channels)
    e = {"input": _c((B, 4, 8, 6, 2), 4), "target": _c((B, 4, 8, 6, 2), 5)}
    try:
        r = _host_and_device("CoilCombineTransform", _shell("CoilCombineTransform", o), e, opts=o)
    except ValueError as err:
        with pytest.raises(ValueError, match=str(err)[:40].replace("(", ".").replace(")", ".")):
            gpu_stage.stage("CoilCombineTransform", {k: v.cuda() for k, v in e.items()}, o)
        return
    fft = domain in ("image", "kspace") and combine == "rss"
    (_assert_close if fft else _assert_bitwise)(*r)


@GPU
def test_coil_head_divisors_divide_the_hosts_rss_in_the_held_precision() -> None:
    # The host's own subject cannot carry a float-array stamp from Python, so the reference is the
    # device rss_image (bitwise the host above) divided in float32, as the host divides.
    np = pytest.importorskip("numpy")
    x = {"input": _c((B, 4, 8, 6, 1), 6).cuda(), "target": _c((B, 4, 8, 6, 1), 7).cuda()}
    plain = gpu_stage.stage("CoilCombineTransform", x | {"file_id": list(IDS)},
                            _head("rss_image", served="image")).check()  # fmt: skip
    by = [np.array([2.0 + k, 0.5]) for k in range(B)]
    o = _head("rss_image", served="image", divisors=["_by"])
    got = gpu_stage.stage("CoilCombineTransform", x | {"file_id": list(IDS), "_by": by}, o).check()
    assert "_by" not in got
    for j, key in enumerate(["input", "target"]):
        div = torch.tensor([float(b[j]) for b in by], dtype=torch.float32).view(B, 1, 1, 1, 1)
        want = plain[key]["data"] if isinstance(plain[key], dict) else plain[key]
        d = got[key]["data"] if isinstance(got[key], dict) else got[key]
        assert torch.equal(_bits(d.cpu()), _bits(want.cpu() / div)), key


@GPU
def test_coil_head_layout_groups_are_the_rss_of_their_coils() -> None:
    x = _c((B, 6, 8, 6, 1), 8)  # channels (coil, group) coil-major: 3 coils x 2 groups
    o = _head("rss_image", served="image", layout_key="_layout") | {"keys": ["input"]}
    got = gpu_stage.stage("CoilCombineTransform", {"input": x.cuda(), "file_id": list(IDS),
                          "_layout": [[3, 2]] * B}, o).check()  # fmt: skip
    assert "_layout" not in got
    d = got["input"]["data"] if isinstance(got["input"], dict) else got["input"]
    plain = _head("rss_image", served="image") | {"keys": ["input"]}
    for g in range(2):
        one = gpu_stage.stage("CoilCombineTransform", {"input": x[:, g::2].contiguous().cuda(),
                              "file_id": list(IDS)}, plain).check()["input"]  # fmt: skip
        one = one["data"] if isinstance(one, dict) else one
        assert torch.equal(_bits(d[:, g:g + 1].cpu()), _bits(one.cpu())), g


@GPU
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("split", [None, 2])
@pytest.mark.parametrize("pe", [None, -2, -1])
@pytest.mark.parametrize("mode", ["single", "half"])
def test_coil_head_phase_reference_rss_matches_the_host(dtype, split, pe, mode) -> None:
    o = _head("phase_reference_rss", reference="ref", self_referenced=["own"],
              phase_encode_axis=pe, mode=mode) | {"keys": ["input"]}  # fmt: skip
    ref = _c((B, 2, 5, 8, 6), 9, dtype)
    ref[:, :, :, 3] = 0  # an unacquired phase-encode row
    e = {"ref": ref, "input": _c((B, 4, 5, 8, 6), 10, dtype), "own": _c((B, 3, 5, 8, 6), 11, dtype)}
    host = None
    if split is not None:
        o = o | {"split_key": "_split"}
        host = {"_split": [split] * B}
    # A half output rounds the f32 FFT's last-bit difference to one float16 ulp of the peak.
    rel = 2**-10 if mode == "half" else 2e-6
    _assert_close(*_host_and_device("CoilCombineTransform", _shell("CoilCombineTransform", o), e,
                                    opts=o, host=host), rel=rel)  # fmt: skip


@GPU
def test_coil_head_float16_coil_data_is_refused_by_name() -> None:
    o = _head("rss_image", served="image")
    x = torch.randn((B, 4, 8, 6, 1), dtype=torch.float16)
    batch = {"input": x.cuda(), "file_id": list(IDS)}
    with pytest.raises(NotImplementedError, match="float16 coil data"):
        gpu_stage.stage("CoilCombineTransform", batch, o)


@GPU
def test_a_stamp_left_out_of_given_meta_raises_by_stage_and_key() -> None:
    o = _head("phase_reference_rss", reference="ref", split_key="_split") | {"keys": ["input"]}
    e = {"ref": _c((B, 2, 4, 8, 6), 9).cuda(), "input": _c((B, 2, 4, 8, 6), 10).cuda()}
    batch = e | {"file_id": list(IDS), "_split": [2] * B}
    meta = [{"file_id": i} for i in IDS]
    with pytest.raises(ValueError, match="CoilCombineTransform: the batch carries the stamp '_split'"):
        gpu_stage.stage("CoilCombineTransform", batch, o, meta=meta)
