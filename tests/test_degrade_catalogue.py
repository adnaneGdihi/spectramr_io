"""The catalogue axes against their owners (``goldens/degrade_catalogue_*_golden.npz``).

Same protocol as ``test_degrade_kspace.py``: the owners' recorded draws (float64 ones kept in
float64) at θ in {0, 0.37, 0.7, 1}, complex, real and non-finite inputs; NaN and inf positions
agree, finite values within ``FFT_RTOL`` of the output's max, bitwise at θ = 0 (the owners
return ``x``). Native draws: the stream at each module's documented layout, nested in θ.
"""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native")
GOLDENS = Path(__file__).parent / "goldens"
FILES = {f: np.load(GOLDENS / f"degrade_catalogue_{f}_golden.npz") for f in ("motion", "fieldwarp")}
FFT_RTOL = 1e-6
#: Owners that return ``x`` at θ = 0 (bitwise there); the others run their arithmetic.
IDENTITY_AT_ZERO = {"respiratory_motion", "local_intermittent_motion", "b0_drift"}


def bound(axis, theta):
    """The parity bound, of the output's max."""
    if axis == "susceptibility":
        # The field's FFT-pair error enters as the phase 2πθ ΔB0.
        return FFT_RTOL * (1 + 2 * np.pi * theta)
    if axis == "b0_geometric_distortion":
        # The field's float32 mean (torch's cascade order, f64 here) moves an EPI pixel 8x further.
        return 4 * FFT_RTOL
    return FFT_RTOL


MASTER = 20261205
RNG = np.random.default_rng(12)
X = (RNG.standard_normal((3, 2, 16, 12)) + 1j * RNG.standard_normal((3, 2, 16, 12))).astype(
    np.complex64
)
B = X.shape[0]


def cases():
    for file, z in FILES.items():
        for key in z.files:
            if key.startswith("out__"):
                _, source, axis, variant, kind, theta = key.split("__")
                yield file, source, axis, variant, kind, float(theta)


def degrade(axis, x, theta, master=MASTER, **kw):
    out = np.empty_like(x)
    native.degrade_into("physics_registry", axis, x, out, theta, master, **kw)
    return out


@pytest.mark.parametrize("file, source, axis, variant, kind, theta", sorted(cases()))
def test_parity_given_the_owner_draws(file, source, axis, variant, kind, theta):
    z = FILES[file]
    case = f"{source}__{axis}__{variant}__{kind}__{theta}"
    draws = {k.rsplit("__", 1)[1]: z[k] for k in z.files if k.startswith(f"draw__{case}__")}
    opts = json.loads(str(z[f"opts__{axis}__{variant}"]))
    x, want = z[f"x__{kind}"], z[f"out__{case}"]
    got = degrade(axis, x, theta, int(z["meta__master"]), options=opts, draws=draws or None)
    assert got.dtype == want.dtype and got.shape == want.shape
    a, b = got.view(got.real.dtype), want.view(want.real.dtype)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.array_equal(a[np.isinf(b)], b[np.isinf(b)])
    f = np.isfinite(b)
    if theta == 0 and axis in IDENTITY_AT_ZERO:
        assert np.array_equal(a[f], b[f])
    else:
        assert np.abs(a[f] - b[f]).max() <= bound(axis, theta) * np.abs(b[f]).max()


def uniform(axis, n, dtype):
    out = np.empty(n, dtype)
    native.stream_fill_uniform(MASTER, "degradation_axis", [axis], out, 0)
    return out


def normal(axis, n):
    out = np.empty(n, np.float32)
    native.stream_fill_normal(MASTER, "degradation_axis", [axis], out, 0)
    return out


LAYOUTS = {
    "respiratory_motion": lambda: {"t0": uniform("respiratory_motion", 1, np.float64)},
    "local_intermittent_motion": lambda: {
        "block": uniform("local_intermittent_motion", 1, np.float64),
        "rand": uniform("local_intermittent_motion", 8 * B, np.float32),
    },
    # (6 + max(2, H // 16) max(2, W // 16)) and (H // 16 + 1)(W // 16 + 1) normals per sample.
    "b0_geometric_distortion": lambda: {"randn": normal("b0_geometric_distortion", 10 * B)},
    "susceptibility": lambda: {"randn": normal("susceptibility", 2 * B)},
}


@pytest.mark.parametrize("axis", sorted(LAYOUTS))
@pytest.mark.parametrize("theta", [0.3, 0.8, 1.0])
def test_native_draws_are_the_stream_at_the_documented_layout(axis, theta):
    np.testing.assert_array_equal(
        degrade(axis, X, theta), degrade(axis, X, theta, draws=LAYOUTS[axis]())
    )


def fft2c(x):
    ax = (-2, -1)
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x, axes=ax), norm="ortho"), axes=ax)


def moved_lines(y):
    """Per sample, the phase-encode lines whose k-space differs from the input's."""
    d = np.abs(fft2c(y) - fft2c(X)).max(axis=(1, 3))
    return d > 1e-4 * np.abs(fft2c(X)).max()


def test_local_motion_moves_one_nested_block_of_lines():
    thetas = (0.2, 0.5, 0.8, 1.0)
    moved = [moved_lines(degrade("local_intermittent_motion", X, t)) for t in thetas]
    v = uniform("local_intermittent_motion", 1, np.float64)[0]
    h = X.shape[2]
    for t, m in zip(thetas, moved, strict=True):
        n = round(t * 0.3 * h)
        start = int(np.floor(v * (h - n)))
        block = np.zeros(h, bool)
        block[start : start + n] = True
        assert not (m & ~block).any() and m.any()
    for lo, hi in pairwise(moved):
        assert not (lo & ~hi).any()


def test_respiratory_shift_is_a_line_phase_linear_in_theta():
    # Without the AP scaling only the SI shift is left: r(2θ) = r(θ)^2 line by line.
    opts = {"peak_ap_scale": 0.0}
    k0 = fft2c(X)
    r1 = fft2c(degrade("respiratory_motion", X, 0.3, options=opts)) / k0
    r2 = fft2c(degrade("respiratory_motion", X, 0.6, options=opts)) / k0
    np.testing.assert_allclose(r2, r1**2, atol=2e-4)
    np.testing.assert_allclose(np.abs(r1), 1.0, atol=2e-4)


@pytest.mark.parametrize(
    "opts, match",
    [
        ({"si_axis": "slice"}, "needs a volume"),
        ({"si_axis": "ro"}, "distinct"),
        ({"trace": "square"}, "trace must be"),
        ({"reference": "inhale"}, "reference must be"),
        ({"peak_ap_scale": 1.0}, "peak_ap_scale"),
        ({"n_states": 1}, "n_states"),
    ],
)
def test_respiratory_options_raise_as_the_owner(opts, match):
    with pytest.raises(ValueError, match=match):
        degrade("respiratory_motion", X, 0.5, options=opts)


def test_respiratory_axes_take_none_as_the_default():
    np.testing.assert_array_equal(
        degrade("respiratory_motion", X, 0.7, options={"si_axis": None, "ap_axis": None}),
        degrade("respiratory_motion", X, 0.7),
    )


def test_susceptibility_phase_is_linear_in_theta():
    # Native draws do not depend on θ, so the field does not: angle(y / x) / θ is one map.
    r1 = degrade("susceptibility", X, 0.2) / X
    r2 = degrade("susceptibility", X, 0.4) / X
    np.testing.assert_allclose(np.angle(r1) / 0.2, np.angle(r2) / 0.4, atol=1e-4)
    assert (np.abs(r2) <= np.abs(r1) + 1e-6).all()


@pytest.mark.parametrize(
    "axis, opts, ff",
    [
        ("b0_drift", {}, None),
        ("b0_drift", {"sequence": "epi", "esp_s": 0.0007}, None),
        ("chemical_shift", {"fat_fraction": 0.5}, 0.5),
    ],
)
def test_line_shifts_are_linear_in_theta(axis, opts, ff):
    # The k-space factor is exp(-2πi f d θ): r(2θ) = r(θ)^2 (chemical_shift: its fat part).
    k0 = fft2c(X)

    def r(t):
        q = fft2c(degrade(axis, X, t, options=opts)) / k0
        return q if ff is None else (q - (1 - ff)) / ff

    np.testing.assert_allclose(r(0.6), r(0.3) ** 2, atol=5e-4)


def test_b0_geometric_displacement_grows_with_theta():
    base = degrade("b0_geometric_distortion", X, 0.0)
    moved = [
        np.linalg.norm(degrade("b0_geometric_distortion", X, t) - base) for t in (0.2, 0.5, 1.0)
    ]
    assert moved[0] > 0 and all(a < b for a, b in pairwise(moved))
