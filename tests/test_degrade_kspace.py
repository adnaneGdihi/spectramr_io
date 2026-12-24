"""The k-space families against the owners (``goldens/degrade_*_golden.npz``, one per family).

Parity is given the owners' recorded draws at θ in {0, 0.37, 0.7, 1}, on complex and real inputs
and on non-finite ones (NaN and inf positions must agree, or where the owner's arithmetic spreads
them and native's does not, native's positions are pinned). Levels:

- bitwise: D50 ``coil_dropout`` ``full`` (a select); at θ = 0 every op whose owner returns ``x``
  (``IDENTITY_AT_ZERO``).
- ``FFT_RTOL`` (of the output's max): every op through ``fft2c``/``ifft2c``, including the line
  ops at θ = 0, whose owners return ``ifft2c(fft2c(x))`` where native returns ``x``.

Native draws: D50 reads ``coils/dropout.rs``'s per-sample stream (``d50_dead_into`` with the
call's seed reproduces the dead set); the tests check it is nested in θ.
"""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from _degrade_inputs import with_voxel

native = pytest.importorskip("spectramr_io")
GOLDENS = Path(__file__).parent / "goldens"
Z = np.load(GOLDENS / "degrade_kspace_golden.npz")
FILES = {"kspace": Z} | {
    f: np.load(GOLDENS / f"degrade_{f}_golden.npz")
    for f in (
        "windows",
        "sampling",
        "blur",
        "motion",
        "phase",
        "fields",
        "emi",
        "receive",
        "fold",
        "large",
        "warp",
        "radial",
        "flow",
        "fieldmaps",
    )
}
MASTER = int(Z["meta__master"])
FFT_RTOL = 1e-6
BITWISE = {("coil_dropout", "full")}
#: Variants whose owner still runs the FFT pair at θ = 0 (noise of fixed sigma), so not bitwise.
FFT_AT_ZERO = {("antialias_rolloff", "noise")}
#: Owners that round-trip a multiplier of one through the FFT pair at θ = 0, smearing a NaN over
#: the plane; native returns ``x`` there (finding 4), which the test pins.
NATIVE_SKIPS_FFT_AT_ZERO = {
    "gibbs",
    "emi",
    "nyquist_ghost",
    "partial_fourier",
    "spike",
    "rigid_motion",
    "b0",
}
#: Ops native applies in image space where the owner rounds through the FFT pair (finding 4).
IMAGE_DOMAIN = {"b0"}
IDENTITY_AT_ZERO = {
    "coil_dropout",
    "cartesian_undersamp",
    "t2star_blur",
    "antialias_rolloff",
    "correlated_coil_noise",
}


def cases():
    for file, z in FILES.items():
        for key in z.files:
            if key.startswith("out__"):
                _, source, axis, variant, kind, theta = key.split("__")
                yield file, source, axis, variant, kind, float(theta)


def degrade(source, axis, x, theta, master=MASTER, **kw):
    out = np.empty_like(x)
    native.degrade_into(source, axis, x, out, theta, master, **with_voxel(axis, kw))
    return out


@pytest.mark.parametrize("file, source, axis, variant, kind, theta", sorted(cases()))
def test_parity_given_the_owner_draws(file, source, axis, variant, kind, theta):
    z = FILES[file]
    case = f"{source}__{axis}__{variant}__{kind}__{theta}"
    draws = {k.rsplit("__", 1)[1]: z[k] for k in z.files if k.startswith(f"draw__{case}__")}
    opts = json.loads(str(z[f"opts__{axis}__{variant}"]))
    x, want = z[f"x__{kind}"], z[f"out__{case}"]
    got = degrade(source, axis, x, theta, options=opts, draws=draws or None)
    assert got.dtype == want.dtype and got.shape == want.shape
    a, b = got.view(got.real.dtype), want.view(want.real.dtype)
    if "nonfinite" in kind and theta == 0 and axis in NATIVE_SKIPS_FFT_AT_ZERO:
        # A real input comes back as |y|, as through the loader.
        np.testing.assert_array_equal(got, x if np.iscomplexobj(x) else np.abs(x))
        return
    if "nonfinite" in kind and axis in IMAGE_DOMAIN:
        # The owner rounds through the FFT pair and smears a NaN over the plane; native
        # multiplies in place, so exactly the input's non-finite pixels stay non-finite.
        assert np.array_equal(bad_pixels(got), bad_pixels(x))
        return
    if "nonfinite" in kind and axis == "gaussian_blur":
        # torch's depthwise conv spreads an inf further as NaN; native's non-finite set is the
        # input's, dilated by the kernel through the reflect padding, inside the owner's.
        r = max(int(np.ceil(3 * (4 * theta + 1e-3))), 1)
        assert np.array_equal(~np.isfinite(a), spread(~np.isfinite(x.view(a.dtype)), r, got))
        assert not (~np.isfinite(a) & np.isfinite(b)).any()
        f = np.isfinite(a) & np.isfinite(b)
        assert np.abs(a[f] - b[f]).max() <= FFT_RTOL * np.abs(b[f]).max()
        return
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.array_equal(a[np.isinf(b)], b[np.isinf(b)])
    f = np.isfinite(b)
    zero_id = theta == 0 and axis in IDENTITY_AT_ZERO and (axis, variant) not in FFT_AT_ZERO
    if (axis, variant) in BITWISE or zero_id:
        assert np.array_equal(a[f], b[f])
    else:
        assert np.abs(a[f] - b[f]).max() <= FFT_RTOL * np.abs(b[f]).max()


def bad_pixels(v):
    """Pixels with a non-finite part."""
    return ~np.isfinite(v.view(v.real.dtype).reshape((*v.shape, -1))).all(-1)


def spread(bad, r, got):
    """``bad`` (the float view) dilated by ``r`` along W then H through reflect padding."""
    m = bad.reshape(got.shape + ((2,) if np.iscomplexobj(got) else ()))
    if m.ndim == 5:
        m = np.moveaxis(m, -1, 0)
    for ax in (-1, -2):
        n = m.shape[ax]
        idx = np.abs(np.arange(-r, n + r))
        idx = np.where(idx >= n, 2 * (n - 1) - idx, idx)
        p = np.take(m, idx, axis=ax)
        m = np.any([np.take(p, range(k, k + n), axis=ax) for k in range(2 * r + 1)], axis=0)
    if np.iscomplexobj(got):
        m = np.moveaxis(m, 0, -1)
    return m.reshape(bad.shape)


RNG = np.random.default_rng(4)
X = (RNG.standard_normal((3, 8, 10, 6)) + 1j * RNG.standard_normal((3, 8, 10, 6))).astype(
    np.complex64
)


def dead_planes(y):
    return np.all(y == 0, axis=(-2, -1))


@pytest.mark.parametrize("theta", [0.2, 0.37, 0.7, 1.0])
def test_native_dead_coils_are_the_stream_dead_set(theta):
    seed = native.degrade_seed("physics_registry", "coil_dropout", MASTER)
    want = np.zeros((X.shape[0], X.shape[1]), bool)
    for b in range(X.shape[0]):
        native.d50_dead_into(want[b], theta, lines=X.shape[2], seed=seed, index=b)
    got = degrade("physics_registry", "coil_dropout", X, theta, options={"mode": "full"})
    np.testing.assert_array_equal(dead_planes(got), want)
    np.testing.assert_array_equal(got[~want], X[~want])


def test_native_dead_coils_and_lines_are_nested_in_theta():
    full = [dead_planes(degrade("physics_registry", "coil_dropout", X, t)) for t in (0.2, 0.5, 1.0)]
    assert full[0].any() and all((a <= b).all() for a, b in pairwise(full))
    k = np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(X, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    )
    zeroed = []
    for t in (0.2, 0.5, 1.0):
        y = degrade("physics_registry", "coil_dropout", X, t, options={"mode": "partial"})
        ky = np.fft.fftshift(
            np.fft.fft2(np.fft.ifftshift(y, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
        )
        zeroed.append((np.abs(ky) < 1e-6 * np.abs(k).max()).all(axis=-1))
    assert zeroed[0].any() and all((a <= b).all() for a, b in pairwise(zeroed))


def test_zero_theta_is_identity_and_options_are_the_owners():
    for mode in ("full", "partial"):
        for x in (X, np.abs(X) - 1.0):
            y = degrade("physics_registry", "coil_dropout", x, 0.0, options={"mode": mode})
            np.testing.assert_array_equal(y, x)
    for opts, match in [
        ({"mode": "half"}, "mode must be one of"),
        ({"n_coils": 3}, "declares n_coils=3"),
        ({"max_fraction": 0.6}, "<= 0.5"),
    ]:
        with pytest.raises(ValueError, match=match):
            degrade("physics_registry", "coil_dropout", X, 0.5, options=opts)
    degrade("physics_registry", "coil_dropout", X, 0.5, options={"n_coils": None})


def test_line_ops_are_nested_in_theta():
    k = np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(X, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    )

    phase = [
        np.angle(
            kspace(degrade("physics_registry", "nyquist_ghost", X, t))[:, :, 1::2] / k[:, :, 1::2]
        )
        / t
        for t in (0.2, 0.5, 0.9)
    ]
    for p in phase:
        np.testing.assert_allclose(p, np.pi, atol=1e-3)
    for axis in ("partial_fourier", "cartesian_undersamp"):
        kept = [
            (np.abs(kspace(degrade("physics_registry", axis, X, t))) > 1e-6 * np.abs(k).max()).any(
                axis=(0, 1, 3)
            )
            for t in (0.3, 0.6, 1.0)
        ]
        assert (~kept[-1]).any() and all((a >= b).all() for a, b in pairwise(kept)), axis


@pytest.mark.parametrize("theta", [0.0, 0.37, 1.0])
@pytest.mark.parametrize("dim", [("ky", -2), ("kx", -1)], ids=["ky", "kx"])
def test_partial_fourier_axis_matches_the_owner_formula(dim, theta):
    name, ax = dim
    n = X.shape[ax]
    mask = np.ones(n)
    mask[n - round(n * (1.0 - 0.625) * theta) :] = 0.0
    k = kspace(X) * (mask[:, None] if ax == -2 else mask)
    want = np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    )
    got = degrade("physics_registry", "partial_fourier", X, theta, options={"axis": name})
    np.testing.assert_allclose(got, want, atol=1e-5 * np.abs(X).max())


def test_partial_fourier_unknown_axis_raises():
    with pytest.raises(ValueError, match="axis must be 'ky' or 'kx'"):
        degrade("physics_registry", "partial_fourier", X, 0.0, options={"axis": "kz"})


@pytest.mark.parametrize("theta", [0.37, 0.7, 1.0])
def test_native_cartesian_keeps_the_owners_line_count(theta):
    h = X.shape[2]
    r = 1.0 + 7.0 * theta
    n_center = min(max(1, int(h * 0.08)), max(1, round(h / r)))
    want = max(n_center, round(h / r))
    y = degrade("physics_registry", "cartesian_undersamp", X, theta)
    k = np.fft.fft2(y, norm="ortho")  # line count only: centring does not change it
    kept = (np.abs(np.fft.fftshift(k, axes=(-2,))) > 1e-6).any(axis=(0, 1, 3))
    assert kept.sum() == want


def kspace(y):
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(y, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    )


def test_native_spike_reads_the_stream_at_its_layout_and_is_nested():
    b, c, h, w = X.shape
    rand = np.empty(b * (h * w + 2 * c * h * w), np.float32)
    native.stream_fill_uniform(MASTER, "degradation_axis", ["spike"], rand, 0)
    opts = {"max_probability": 0.2}
    for t in (0.3, 1.0):
        np.testing.assert_array_equal(
            degrade("physics_registry", "spike", X, t, options=opts),
            degrade("physics_registry", "spike", X, t, options=opts, draws={"rand": rand}),
        )
    k = kspace(X)
    added = [
        kspace(degrade("physics_registry", "spike", X, t, options=opts)) - k for t in (0.3, 1.0)
    ]
    hit = [np.abs(a) > 1e-4 * np.abs(k).max() for a in added]
    assert hit[0].any() and (hit[0] <= hit[1]).all() and hit[1].sum() > hit[0].sum()
    np.testing.assert_allclose(added[0][hit[0]], added[1][hit[0]], rtol=1e-4)
    with pytest.raises(ValueError, match="cannot be combined"):
        degrade("physics_registry", "spike", X, 0.5, options={"probability": 0.1, **opts})


VIB = np.load(Path(__file__).parent / "goldens" / "degrade_vibration_axis_golden.npz")


def vibrate(theta, axis, **options):
    x = VIB["x"]
    out = np.empty_like(x)
    native.degrade_into(
        "physics_registry", "mechanical_vibration", x, out, theta, 7,
        options={"frequency_hz": 37.0, "axis": axis, **options},
        inputs={"voxel_mm": VIB["voxel_mm"]}, draws={"rand": VIB["rand"]},
    )  # fmt: skip
    return out


@pytest.mark.parametrize("theta", [0.37, 1.0])
@pytest.mark.parametrize("axis", ["pe", "ro"])
def test_mechanical_vibration_axis_matches_the_frozen_owner(axis, theta):
    want = VIB[f"out__{axis}__{theta}"]
    change = np.abs(want - VIB["x"]).max()
    assert change > 0
    assert np.abs(vibrate(theta, axis) - want).max() <= 1e-4 * change


@pytest.mark.parametrize("bad", ["kz", "x", "PE", 1])
def test_mechanical_vibration_unknown_axis_raises(bad):
    with pytest.raises(ValueError, match=r"axis must be one of \('pe', 'ro'\)"):
        vibrate(0.0, bad)
