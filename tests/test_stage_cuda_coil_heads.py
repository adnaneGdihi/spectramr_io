"""The CUDA coil-head stages (lane L9e): bitwise the host head on each item.
"""

from __future__ import annotations

import pytest
from _stage_cuda_coil_cases import (
    GPU,
    IDS,
    B,
    _assert_bitwise,
    _assert_close,
    _bits,
    _c,
    _host_and_device,
    _poison,
    _shell,
    gpu_stage,
    torch,
)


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
