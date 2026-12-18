"""Family (i), noise and signal level, against the owners (``goldens/degrade_signal_golden.npz``).

Parity is given the owners' recorded draws at θ in {0, 0.37, 1}, on complex and real inputs and,
where no FFT spreads it, on non-finite ones (NaN and inf positions must agree). Levels, measured
on the golden and bounded here by name:

- bitwise: core ``gaussian_noise``, ``bias_field``; ``rician_noise`` on a complex input.
- ``SLEEF_ULP``: torch's float32 ``sqrt``, ``cos``, ``exp``, ``pow`` (SLEEF, not correctly
  rounded) against libm; rician real, ``rician_noise`` real, ``bias``, ``gamma`` real (1-2 ulp).
- ``POLAR_ULP``: the complex ``gamma`` (torch's scaled complex division) (3 ulp measured), and a
  magnitude op's phase re-attached as a complex distance in ulps of ``|want|`` (2.2 measured): the
  native re-attaches ``x / |x|`` in float64, torch through float32 ``atan2``/``cos``/``sin``, whose
  rounded angle puts ~140 ulp on a part near an axis. Each native part is also held within
  ``PHASOR_ULP`` of the exact re-attach of its own magnitude (1.9 measured).
- ``SUM_RTOL`` (of the output's max): ``contrast``'s mean, float64 here, a float32 cascade in torch.
- ``FFT_RTOL`` (of the output's max): every op through ``fft2c``/``ifft2c`` (2.2e-7 measured).

Native draws come from ``rng::Stream`` (``stream_fill_*`` with the call's seed at the layout of
``degrade/draws.rs``): the tests rebuild each op's output from them, so the realisation is the
same at every θ (nested), and check the normals' moments.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from _degrade_inputs import with_voxel

native = pytest.importorskip("spectramr_io")
Z = np.load(Path(__file__).parent / "goldens" / "degrade_signal_golden.npz")
MASTER = int(Z["meta__master"])
SLEEF_ULP, POLAR_ULP, PHASOR_ULP = 2, 4, 2
SUM_RTOL, FFT_RTOL = 5e-7, 1e-6
FFT_OPS = {"complex_gaussian", "receiver_gain_drift", "adc_clipping", "adc_quantization"}
BITWISE = {"gaussian_noise", "bias_field"}


def cases():
    for key in Z.files:
        if key.startswith("out__"):
            _, source, axis, kind, theta = key.split("__")
            yield source, axis, kind, float(theta)


def golden(source, axis, kind, theta):
    case = f"{source}__{axis}__{kind}__{theta}"
    draws = {k.rsplit("__", 1)[1]: Z[k] for k in Z.files if k.startswith(f"draw__{case}__")}
    return Z[f"x__{kind}"], draws, Z[f"out__{case}"]


#: Core ops that pool a statistic: parity runs them as the owner pools, over the whole call.
POOLED = {"gaussian_noise", "rician_noise", "contrast"}


def degrade(source, axis, x, theta, master=MASTER, **kw):
    out = np.empty_like(x)
    if axis in POOLED:
        kw.setdefault("pool", "call")
    native.degrade_into(source, axis, x, out, theta, master, **with_voxel(axis, kw))
    return out


def ulps(a, b):
    f = np.isfinite(b)
    return (np.abs(a[f] - b[f]) / np.spacing(np.abs(b[f]))).max(initial=0)


def polar_ulps(got, want, x):
    """``(|got - want|`` in ulps of ``|want|``, the largest part's ulps from ``|got| x / |x|``
    in float64) over finite lanes, the second where ``x`` is finite and non-zero."""
    f = np.isfinite(want)
    g, w = got[f].astype(np.complex128), want[f].astype(np.complex128)
    dist = (np.abs(g - w) / np.spacing(np.abs(w).astype(np.float32))).max(initial=0)
    k = np.isfinite(x[f]) & (x[f] != 0)
    exact = np.abs(g[k]) * (x[f][k] / np.abs(x[f][k].astype(np.complex128)))
    parts = got[f][k].view(np.float32).astype(np.float64)
    ref = exact.view(np.float64)
    phasor = (np.abs(parts - ref) / np.spacing(np.abs(ref).astype(np.float32))).max(initial=0)
    return dist, phasor


@pytest.mark.parametrize("source, axis, kind, theta", sorted(cases()))
def test_parity_given_the_owner_draws(source, axis, kind, theta, torch213_rank_rule):
    x, draws, want = golden(source, axis, kind, theta)
    got = degrade(source, axis, x, theta, draws=draws or None)
    assert got.dtype == want.dtype and got.shape == want.shape
    a, b = got.view(got.real.dtype), want.view(want.real.dtype)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.array_equal(a[np.isinf(b)], b[np.isinf(b)])
    f = np.isfinite(b)
    if (
        axis in BITWISE
        or (axis == "rician_noise" and np.iscomplexobj(x))
        or (theta == 0 and axis in FFT_OPS - {"complex_gaussian"})
    ):
        assert np.array_equal(a[f], b[f])
    elif axis in FFT_OPS:
        assert np.abs(a[f] - b[f]).max() <= FFT_RTOL * np.abs(b[f]).max()
    elif axis == "contrast":
        assert np.abs(a[f] - b[f]).max() <= SUM_RTOL * np.abs(b[f]).max()
    elif np.iscomplexobj(x) and axis == "rician":
        dist, phasor = polar_ulps(got, want, x)
        assert dist <= POLAR_ULP and phasor <= PHASOR_ULP, (dist, phasor)
    elif np.iscomplexobj(x) and axis == "gamma":
        assert ulps(a, b) <= POLAR_ULP
    else:
        assert ulps(a, b) <= SLEEF_ULP


def stream(source, axis, kind, n, start=0, master=MASTER):
    scope = axis if source == "physics_registry" else f"{source}/{axis}"
    out = np.empty(n, np.float32)
    fill = native.stream_fill_normal if kind == "normal" else native.stream_fill_uniform
    fill(master, "degradation_axis", [scope], out, start)
    return out


def pair(source, axis, b, n):
    """The two normal fields of a native call, laid out per sample (draws.rs)."""
    flat = stream(source, axis, "normal", 2 * n * b).reshape(b, 2, n)
    return flat[:, 0].ravel(), flat[:, 1].ravel()


RNG = np.random.default_rng(3)
X = (RNG.standard_normal((2, 3, 10, 8)) + 1j * RNG.standard_normal((2, 3, 10, 8))).astype(
    np.complex64
)
XR = np.abs(X)
NAMES = {
    "complex_gaussian": ("re", "im"),
    "rician": ("eta1", "eta2"),
    "gaussian_noise": ("re", "im"),
    "rician_noise": ("re", "im"),
}


@pytest.mark.parametrize(
    "source, axis",
    [
        ("physics_registry", "rician"),
        ("core_library", "gaussian_noise"),
        ("core_library", "rician_noise"),
    ],
)
@pytest.mark.parametrize("theta", [0.2, 0.37, 1.0])
def test_native_normals_are_the_stream_at_every_theta(source, axis, theta):
    b, n = X.shape[0], X[0].size
    a, c = pair(source, axis, b, n)
    for x in (X, XR):
        draws = dict(zip(NAMES[axis], (a, c), strict=True))
        if axis == "gaussian_noise" and not np.iscomplexobj(x):
            draws = {"re": stream(source, axis, "normal", b * n)}
        np.testing.assert_array_equal(
            degrade(source, axis, x, theta), degrade(source, axis, x, theta, draws=draws)
        )


def test_complex_gaussian_native_noise_is_nested_and_white():
    big = (RNG.standard_normal((2, 4, 64, 64)) + 1j * RNG.standard_normal((2, 4, 64, 64))).astype(
        np.complex64
    )
    rms = np.sqrt((np.abs(big.astype(np.complex128)) ** 2).mean(axis=(1, 2, 3)))
    unit = []
    for theta in (0.0, 0.37, 1.0):
        snr = 40.0 + (2.0 - 40.0) * theta
        sigma = rms / 10 ** (snr / 20) / np.sqrt(2)
        unit.append(
            (degrade("physics_registry", "complex_gaussian", big, theta) - big)
            / sigma[:, None, None, None]
        )
    for u in unit[1:]:
        np.testing.assert_allclose(u, unit[-1], atol=2e-3 * np.abs(unit[-1]).max())
    w = unit[-1].ravel()
    for part in (w.real, w.imag):
        assert abs(part.mean()) < 5 / np.sqrt(w.size) and abs(part.var() - 1) < 0.03
    assert abs(np.mean(w.real * w.imag)) < 5 / np.sqrt(w.size)


def test_native_uniform_ops_read_the_stream_at_their_layout():
    b = X.shape[0]
    for source, axis, n in [
        ("physics_registry", "bias", 4 * b),
        ("physics_registry", "receiver_gain_drift", 2 * b),
        ("core_library", "bias_field", 2),
        ("core_library", "gamma", 1),
        ("core_library", "contrast", 1),
    ]:
        rand = stream(source, axis, "uniform", n)
        for x in (X, XR):
            np.testing.assert_array_equal(
                degrade(source, axis, x, 0.6), degrade(source, axis, x, 0.6, draws={"rand": rand})
            )


def test_scaled_parameters_are_nested_in_theta():
    thetas = (0.2, 0.5, 1.0)
    log_bias = [
        np.log(np.abs(degrade("physics_registry", "bias", X, t)) / np.abs(X)) / t for t in thetas
    ]
    for v in log_bias[:-1]:
        np.testing.assert_allclose(v, log_bias[-1], atol=1e-5)
    x = XR + 0.5
    scale = [
        (degrade("core_library", "contrast", x, t) - x.mean()) / (x - x.mean()) for t in thetas
    ]
    slope = [(np.median(s) - 1) / t for s, t in zip(scale, thetas, strict=True)]
    np.testing.assert_allclose(slope, slope[-1], rtol=1e-4)
    field = [(degrade("core_library", "bias_field", x, t) / x - 1) / t for t in thetas]
    for f in field[:-1]:
        np.testing.assert_allclose(f, field[-1], atol=1e-5)
    gam = [np.median(np.log(degrade("core_library", "gamma", x, t)) / np.log(x)) for t in thetas]
    np.testing.assert_allclose(
        [(g - 1) / t for g, t in zip(gam, thetas, strict=True)], (gam[-1] - 1), rtol=1e-3
    )


def test_clipped_and_stepped_lines_are_nested_in_theta():
    k = np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(X, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    )

    def kspace(y):
        return np.fft.fftshift(
            np.fft.fft2(np.fft.ifftshift(y, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
        )

    clipped = [
        np.abs(kspace(degrade("physics_registry", "adc_clipping", X, t)) - k) > 1e-4
        for t in (0.2, 0.5, 1.0)
    ]
    assert clipped[0].any() and all((a <= b).all() for a, b in pairwise(clipped))
    stepped = []
    for t in (0.3, 0.6, 1.0):
        ratio = np.abs(
            kspace(degrade("physics_registry", "receiver_gain_drift", X, t))[:, 0, :, 0]
            / k[:, 0, :, 0]
        )
        stepped.append(np.abs(np.log2(ratio)) > 0.25 * t)
    assert all(np.array_equal(s, stepped[0]) for s in stepped) and stepped[0].any()


def test_zero_theta_is_identity_where_the_owner_is():
    for axis in ("rician", "receiver_gain_drift", "adc_clipping", "adc_quantization"):
        for x in (X, XR - 1.0):
            np.testing.assert_array_equal(degrade("physics_registry", axis, x, 0.0), x)
    assert not np.array_equal(degrade("physics_registry", "complex_gaussian", X, 0.0), X)
    signed = XR - 1.0  # bias returns |x b|, so a negative real entry is not returned as it is
    assert np.array_equal(degrade("physics_registry", "bias", signed, 0.0), np.abs(signed))


def test_pool_is_explicit_for_the_pooled_core_ops():
    x = np.stack([XR[0] * 0.01, XR[1] * 10.0])
    for axis in sorted(POOLED):
        with pytest.raises(ValueError, match="pools a statistic"):
            native.degrade_into("core_library", axis, x, np.empty_like(x), 0.6, MASTER)
        call, sample = (degrade("core_library", axis, x, 0.6, pool=p) for p in ("call", "sample"))
        assert not np.array_equal(call, sample)
        one = degrade("core_library", axis, x[1:], 0.6, pool="call")
        if axis == "contrast":  # one draw per call, so a lone sample is the per-sample result
            np.testing.assert_array_equal(sample[1:], one)
    with pytest.raises(ValueError, match="pool must be"):
        degrade("core_library", "contrast", x, 0.6, pool="batch")
    with pytest.raises(ValueError, match="pools no statistic"):
        degrade("core_library", "gamma", x, 0.6, pool="call")


def test_core_rician_at_zero_theta_keeps_torchs_signed_zeros():
    # Ruling: torch's x + 0 sigma n turns a -0.0 part into +0.0 where the draw is positive.
    x, draws, want = golden("core_library", "rician_noise", "complex", 0.0)
    got = degrade("core_library", "rician_noise", x, 0.0, draws=draws)
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    flipped = got.view(np.uint32) != x.view(np.uint32)
    assert flipped.sum() == 1 and not np.signbit(got.view(np.float32)[flipped]).any()
