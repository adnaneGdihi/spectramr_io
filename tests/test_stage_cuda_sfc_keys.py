"""The CUDA `SfcConformalFmriKeys`: each item of the device batch gets the keys the host stage
(`SfcKeysCore`, itself bitwise the owner's wrapper) gives it, stacked on the batch axis. The grid,
the regressor and the Jacobian are device kernels over the host's own float32 / float64 operations,
so they are compared byte for byte; the ids and field strength are host tables uploaded as is.
The planted references (a wrong placement, a swapped map, a one-ulp shift) must NOT match."""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
from _device_parity import assert_bitwise  # noqa: E402

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage
NAME = "SfcConformalFmriKeys"
B, C = 3, 2
KEYS = ("conformal_jacobian", "cortex_flatten_grid", "design_matrix", "scanner_id", "site_id",
        "field_strength")  # fmt: skip
FLAGS = {"conformal_jacobian": True, "cortex_flatten_grid": True, "glm_design_matrix": True,
         "scanner_id": True, "site_id": True, "field_strength": True}  # fmt: skip
RADIAL = {**FLAGS, "conformal_map": "radial", "dc_alpha": 0.5, "conformal_radius": 1.3}
MOBIUS = {**FLAGS, "conformal_map": "mobius", "dc_alpha": 0.4, "conformal_mobius_alpha_re": 0.3,
          "conformal_mobius_alpha_im": -0.4, "conformal_mobius_theta": 0.7}  # fmt: skip
DTYPES = [torch.float32, torch.float64, torch.complex64, torch.complex128]


def _x(shape, dtype):
    g = torch.Generator().manual_seed(1)
    x = torch.randn((B, *shape), generator=g, dtype=torch.float64)
    return (torch.complex(x, -x) if dtype.is_complex else x).to(dtype)


def _meta(k):
    return {"scanner": [["Siemens", "GE"], ["Philips", "GE"], ["GE", "GE"]][k][:C],
            "site": ("a", "b" * (k + 1)), "field_strength": [1.5 + k, 3.0]}  # fmt: skip


def _host(opts, x, extra=None):
    """The host stage on each item, stacked: only the keys it attaches."""
    rows = []
    for k in range(B):
        item = {
            "input": x[k].clone(),
            **_meta(k),
            **{n: v[k].clone() for n, v in (extra or {}).items()},
        }
        out = nat.SfcKeysCore(**opts)(item)
        # A label the stage does not attach (a field_strength list of another length) stays a list.
        attached = {n: v for n, v in out.items() if n in KEYS and torch.is_tensor(v)}
        rows.append({n: v for n, v in attached.items() if n not in (extra or {})})
    return {n: torch.stack([r[n] for r in rows]) for n in rows[0]}


def _device(opts, x, extra=None):
    batch = {"input": x.cuda(), **{n: v.cuda() for n, v in (extra or {}).items()}}
    meta = [_meta(k) for k in range(B)]
    return dict(gpu_stage.stage(NAME, batch, opts, image="input", meta=meta).check())


def _same(opts, x, extra=None):
    want, got = _host(opts, x, extra), _device(opts, x, extra)
    assert set(got) - {"input", *(extra or {})} == set(want), (sorted(got), sorted(want))
    for key, w in want.items():
        assert got[key].dtype == w.dtype and got[key].shape == w.shape, key
        assert_bitwise(got[key].cpu(), w, key)
    return got


@GPU
def test_the_stage_runs_on_the_device() -> None:
    assert NAME in gpu_stage.stage_ops()


@GPU
@pytest.mark.parametrize("opts", [RADIAL, MOBIUS], ids=["radial", "mobius"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_every_key_is_the_hosts_bit_for_bit(opts, dtype) -> None:
    _same(opts, _x((C, 9, 7), dtype))


@GPU
@pytest.mark.parametrize("shape", [(C, 1, 5), (1, 6, 1), (C, 33, 40), (3, 8, 8)])
def test_degenerate_and_odd_planes(shape) -> None:
    _same(MOBIUS, _x(shape, torch.float32))
    _same(MOBIUS, _x(shape, torch.float64))


@GPU
def test_the_regressor_length_and_the_unflagged_keys() -> None:
    _same({**MOBIUS, "glm_design_n_timepoints": 41}, _x((C, 5, 5), torch.complex64))
    got = _device({"cortex_flatten_grid": True}, _x((C, 5, 5), torch.float32))
    assert set(got) - {"input"} == {"cortex_flatten_grid"}


@GPU
def test_an_override_is_copied_as_is() -> None:
    j = torch.rand(B, C, 1, 9, 7)
    opts = {"conformal_jacobian": True}
    got = _device(opts, _x((C, 9, 7), torch.float32), {"_conformal_jacobian_override": j})
    assert_bitwise(got["conformal_jacobian"].cpu(), j)


def _wrong(opts, x, **change):
    """The same device call under options that are deliberately not the host's."""
    return _device({**opts, **change}, x)["conformal_jacobian"].cpu()


@GPU
def test_planted_a_swapped_map_is_caught() -> None:
    x = _x((C, 9, 7), torch.float32)
    want = _host(MOBIUS, x)["conformal_jacobian"]
    radial = {**RADIAL, "dc_alpha": 0.4}
    assert not torch.equal(_device(radial, x)["conformal_jacobian"].cpu(), want)
    other = _wrong(MOBIUS, x, conformal_mobius_alpha_re=0.4, conformal_mobius_alpha_im=-0.3)
    assert not torch.equal(other, want)


@GPU
def test_planted_a_wrong_placement_is_caught() -> None:
    """z = x + iy (no 1 / sqrt 2) and z = (x + iy) sqrt 2 give other values than the device's."""
    import math

    x = _x((C, 9, 7), torch.float32)
    got = _device(MOBIUS, x)["conformal_jacobian"].cpu()[0, 0, 0]
    ys, xs = (torch.linspace(-1, 1, n, dtype=torch.float32).double() for n in (9, 7))
    re, im = 0.3, -0.4
    for scale in (1.0, math.sqrt(2.0)):
        zx, zy = xs[None, :] * scale, ys[:, None] * scale
        p, q = 1 - (re * zx + im * zy), re * zy - im * zx
        wrong = ((1 - re * re - im * im) / (p * p + q * q)).float()
        assert not torch.equal(got, wrong), scale
    zx, zy = xs[None, :] / math.sqrt(2.0), ys[:, None] / math.sqrt(2.0)
    p, q = 1 - (re * zx + im * zy), re * zy - im * zx
    assert torch.allclose(got, ((1 - re * re - im * im) / (p * p + q * q)).float(), rtol=1e-6)


@GPU
def test_planted_one_ulp_is_caught() -> None:
    x = _x((C, 9, 7), torch.float64)
    want = _host(MOBIUS, x)["conformal_jacobian"].clone()
    want.view(-1)[5] = torch.nextafter(want.view(-1)[5], torch.tensor(2.0, dtype=torch.float64))
    with pytest.raises(AssertionError):
        assert_bitwise(_device(MOBIUS, x)["conformal_jacobian"].cpu(), want)


@GPU
def test_a_jacobian_below_the_bound_raises_the_hosts_text() -> None:
    opts = {**RADIAL, "conformal_radius": 10.0}
    x = _x((C, 9, 7), torch.float32)
    with pytest.raises(ValueError) as host:
        _host(opts, x)
    with pytest.raises(ValueError) as dev:
        _device(opts, x)
    assert str(host.value) in str(dev.value)
    assert "below dc_alpha / 2" in str(dev.value)


@GPU
def test_a_missing_map_and_a_bad_reference_raise_as_the_host() -> None:
    bare = {"conformal_jacobian": True}
    x = _x((C, 9, 7), torch.float32)
    with pytest.raises(ValueError, match="no real Jacobian"):
        _device(bare, x)
    with pytest.raises((TypeError, ValueError, NotImplementedError), match="not served"):
        _device({"cortex_flatten_grid": True}, _x((C, 4, 4), torch.float16))
