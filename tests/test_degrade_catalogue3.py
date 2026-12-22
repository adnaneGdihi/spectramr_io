"""Session 9's ops beyond their golden parity (``test_degrade_catalogue.py`` holds that): options
refused with the torch owners' texts, outputs against theirs frozen in
``degrade_retired_golden.npz`` (``gen_degrade_retired_golden.py``), digests of the native realisation at 1 and 4 threads, and
the structure each owner documents.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from _degrade_inputs import with_voxel

native = pytest.importorskip("spectramr_io")
MASTER = 20261206
RNG = np.random.default_rng(91)
X = (RNG.standard_normal((2, 2, 15, 10)) + 1j * RNG.standard_normal((2, 2, 15, 10))).astype(
    np.complex64
)


def degrade(axis, x, theta, threads=None, **kw):
    out = np.empty_like(x)
    native.degrade_into(
        "physics_registry", axis, x, out, theta, MASTER, threads=threads, **with_voxel(axis, kw)
    )
    return out


def fft2c(x):
    ax = (-2, -1)
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x, axes=ax), norm="ortho"), axes=ax)


#: Subject maps for field_contrast: T1, T2 (ms) per sample, PD flat to a batch of one.
QMAPS = {
    "t1": RNG.uniform(300.0, 2500.0, (2, 1, 15, 10)).astype(np.float32),
    "t2": RNG.uniform(30.0, 250.0, (2, 1, 15, 10)).astype(np.float32),
    "pd": RNG.uniform(0.2, 1.0, (1, 1, 15, 10)).astype(np.float32),
}
NATIVE_QMAPS = {f"qmaps.{k}": v for k, v in QMAPS.items()}

#: sha256 of the native output at θ = 0.6 on ``X`` (native draws), any thread count.
DIGESTS = {
    "sar_limited_flip": "732d47eca6fdcae238b43ac200a0751e0d3d9ffcb47a85cc1b9d7b554017b39d",
    "field_contrast": "b07efb53ea6b32682119b345bd391007375f4d81675361034707beb2cfe69b4e",
    "cs_recon_artifacts": "0d3641abad25fd6137bf9ee86a556286262743fdc93c95d0bae2fe8f5852b0b0",
}
EXTRA = {"field_contrast": {"inputs": NATIVE_QMAPS}}

GOLDEN = Path(__file__).parent / "goldens" / "degrade_retired_golden.npz"
#: name -> (theta, options) of the sar_limited_flip outputs held in the golden.
SAR_CASES = {
    "te25": (0.7, {"te_ms": 25.0}),
    "te35": (0.7, {"te_ms": 35.0}),
    "etl_true": (0.5, {"etl": True}),
    "esp_true": (0.5, {"esp_ms": True}),
}
ECHO_ETL, ECHO_THETA = 16, 0.8
NON_FINITE = (np.nan, np.inf, -np.inf)


def frozen(key):
    with np.load(GOLDEN) as z:
        return z[key]


def cs_poisoned(bad, part):
    x = X.copy()
    v = x[0, 1, 7, 3]
    x[0, 1, 7, 3] = complex(bad, v.imag) if part == "re" else complex(v.real, bad)
    return x


def fat_poisoned(bad, dtype):
    x = X.copy() if dtype == "complex" else np.abs(X).astype(np.float32)
    f = x.view(np.float32)
    f[0, 1, 7, 3], f[1, 0, 2, 4] = bad, bad
    fat = np.random.default_rng(3).uniform(0.0, 1.0, (1, 1, *X.shape[2:])).astype(np.float32)
    return x, fat


@pytest.mark.parametrize("axis", sorted(DIGESTS))
def test_the_native_realisation_is_pinned_at_any_thread_count(axis, torch213_rank_rule):
    kw = EXTRA.get(axis, {})
    one = hashlib.sha256(degrade(axis, X, 0.6, threads=1, **kw).tobytes()).hexdigest()
    assert one == hashlib.sha256(degrade(axis, X, 0.6, threads=4, **kw).tobytes()).hexdigest()
    assert one == DIGESTS[axis]


@pytest.mark.parametrize(
    "axis, opts, match",
    [
        ("sar_limited_flip", {"etl": 0}, "etl must be a positive integer, got 0"),
        ("sar_limited_flip", {"etl": 16.0}, "etl must be a positive integer, got 16.0"),
        ("sar_limited_flip", {"esp_ms": 0.0}, "must be positive, got 0.0, 1000.0, 80.0"),
        ("sar_limited_flip", {"t2_ms": float("nan")}, "must be positive, got 10.0, 1000.0, nan"),
        ("sar_limited_flip", {"t1_ms": -5}, "must be positive, got 10.0, -5, 80.0"),
        (
            "sar_limited_flip",
            {"te_ms": 400.0},
            r"TE=400.0 ms .* puts the echo at 40, outside 1..16",
        ),
        ("sar_limited_flip", {"te_ms": 4.0}, r"puts the echo at 0, outside 1..16"),
        ("sar_limited_flip", {"te_ms": float("nan")}, "cannot convert float NaN to integer"),
    ],
)
def test_options_raise_as_the_owner(axis, opts, match):
    with pytest.raises(ValueError, match=match):
        degrade(axis, X, 0.5, options=opts)


def test_options_are_checked_before_the_zero_shortcut():
    with pytest.raises(ValueError, match=r"outside 1\.\.16"):
        degrade("sar_limited_flip", X, 0.0, options={"te_ms": 400.0})
    np.testing.assert_array_equal(degrade("sar_limited_flip", X, 0.0), X)


def test_te_rounds_half_to_even_as_python():
    # 25 / 10 = 2.5 rounds to echo 2, 35 / 10 = 3.5 to echo 4: Python's round, not half up.
    for name in ("te25", "te35"):
        theta, opts = SAR_CASES[name]
        y = degrade("sar_limited_flip", X, theta, options=opts)
        want = frozen(f"sar__{name}")
        np.testing.assert_allclose(y, want, atol=1e-6 * np.abs(want).max())


def test_lines_take_the_owners_echo_weights():
    theta = ECHO_THETA
    r = fft2c(degrade("sar_limited_flip", X, theta)) / fft2c(X)
    np.testing.assert_allclose(r.imag, 0.0, atol=1e-4)
    np.testing.assert_allclose(r.real[0, 0, :, 0], frozen("sar__line_weights"), rtol=1e-4)
    np.testing.assert_allclose(r, np.broadcast_to(r[..., :1], r.shape), atol=1e-4)


def test_a_sample_does_not_depend_on_the_batch_and_a_real_image_stays_real():
    full = degrade("sar_limited_flip", X, 0.6)
    np.testing.assert_array_equal(full[1:], degrade("sar_limited_flip", X[1:], 0.6))
    y = degrade("sar_limited_flip", np.abs(X), 0.6)
    assert y.dtype == np.float32 and (y >= 0).all()


def test_voxel_mm_is_required_and_unread():
    with pytest.raises(ValueError, match="voxel_mm"):
        out = np.empty_like(X)
        native.degrade_into("physics_registry", "sar_limited_flip", X, out, 0.5, MASTER)
    a = degrade("sar_limited_flip", X, 0.5, inputs={"voxel_mm": (3.0, 0.5, 0.7)})
    np.testing.assert_array_equal(a, degrade("sar_limited_flip", X, 0.5))


@pytest.mark.parametrize(
    "opts, match",
    [
        ({"b0_T": 0.0}, "field_contrast: b0_T must be > 0, got 0.0"),
        ({"b0_T": float("inf")}, "field_contrast: b0_T must be a finite number, got inf"),
        ({"b0_T": 0.04}, "field_contrast: b0_T must exceed 0.05 T, got 0.04"),
        ({"ti_ms": 900.0}, "ti_ms is not read"),
        ({"te_ms": 600.0}, "field_contrast: te_ms=600.0 must be < tr_ms=500.0"),
        ({"sequence": "bssfp"}, "sequence 'bssfp' is not described by the Ernst equation"),
        ({"fa_deg": 200.0}, "fa_deg must be <= 180, got 200.0"),
        (
            {"sequence": "spin_echo", "fa_deg": 45},
            "spin_echo is a 90 degree sequence, got fa_deg=45.0",
        ),
        ({"gamma_t2": -1.0}, "field_contrast: gamma_t2 must be > 0, got -1.0"),
    ],
)
def test_field_contrast_options_raise_as_the_owner(opts, match):
    with pytest.raises(ValueError, match=match):
        degrade("field_contrast", X, 0.5, options=opts, inputs=NATIVE_QMAPS)


def test_field_contrast_maps_are_checked_as_the_owner():
    with pytest.raises(ValueError, match="requires input qmaps but none was given"):
        degrade("field_contrast", X, 0.5)
    with pytest.raises(ValueError, match="qmaps must be a mapping with 't1' and 't2'"):
        degrade("field_contrast", X, 0.5, inputs={"qmaps.t1": QMAPS["t1"]})
    bad = {**QMAPS, "t2": QMAPS["t2"][:, :, :, :9]}
    match = r"qmaps\['t2'\] must be \(B\|1, C\|1, ...\) with spatial shape \(15, 10\), got torch.Size\(\[2, 1, 15, 9\]\)"
    with pytest.raises(ValueError, match=match):
        degrade("field_contrast", X, 0.5, inputs={f"qmaps.{k}": v for k, v in bad.items()})


def test_field_contrast_keeps_the_phase_and_the_support_mean():
    y = degrade("field_contrast", X, 0.7, inputs=NATIVE_QMAPS)
    np.testing.assert_allclose(np.angle(y), np.angle(X), atol=1e-5)
    for s in range(X.shape[0]):
        ax = np.abs(X[s])
        sup = ax > 0.1 * ax.max()
        np.testing.assert_allclose(np.abs(y[s])[sup].sum(), ax[sup].sum(), rtol=1e-5)
    np.testing.assert_array_equal(degrade("field_contrast", X, 0.0, inputs=NATIVE_QMAPS), X)
    full = degrade("field_contrast", X, 0.6, inputs=NATIVE_QMAPS)
    one = {**NATIVE_QMAPS, "qmaps.t1": QMAPS["t1"][1:], "qmaps.t2": QMAPS["t2"][1:]}
    np.testing.assert_array_equal(full[1:], degrade("field_contrast", X[1:], 0.6, inputs=one))


@pytest.mark.parametrize(
    "axis, opts, match",
    [
        ("tse_t2_blur", {"esp_ms": True}, "esp_ms must be a positive number, got True"),
        ("tse_t2_blur", {"etl": True}, "etl must be an integer >= 2"),
        ("t1_shot_blur", {"t1_ms": True}, "t1_ms must be a positive number, got True"),
        ("flow_voids", {"te_ms": True}, "flow_voids: te_ms must be a finite number > 0; got True"),
        (
            "flow_ghosts",
            {"tr_ms": True},
            "flow_ghosts: tr_ms must be a finite number > 0; got True",
        ),
    ],
)
def test_a_bool_is_refused_where_the_owner_refuses_one(axis, opts, match):
    with pytest.raises(ValueError, match=match):
        degrade(axis, X, 0.5, options=opts)


def test_a_bool_field_strength_is_refused_as_the_owner():
    match = "field_contrast: b0_T must be a finite number, got True"
    with pytest.raises(ValueError, match=match):
        degrade("field_contrast", X, 0.5, options={"b0_T": True}, inputs=NATIVE_QMAPS)


@pytest.mark.parametrize("name", ["etl_true", "esp_true"])
def test_a_bool_is_an_int_where_the_owner_takes_one(name):
    # transmit_sar checks isinstance(etl, int) and esp_ms > 0: True passes as 1 for both.
    theta, opts = SAR_CASES[name]
    want = frozen(f"sar__{name}")
    got = degrade("sar_limited_flip", X, theta, options=opts)
    np.testing.assert_allclose(got, want, atol=1e-6 * np.abs(want).max())


@pytest.mark.parametrize(
    "opts, match",
    [
        ({"r_max": 0.5}, "cs_recon_artifacts: need r_max >= 1, lambda_max >= 0, lambda_ramp > 0"),
        ({"center_fraction": 0.0}, "0 < center_fraction <= 1"),
        ({"iterations": 0}, "cs_recon_artifacts: iterations must be an integer >= 1; got 0"),
        ({"iterations": 2.0}, "cs_recon_artifacts: iterations must be an integer >= 1; got 2.0"),
        ({"alpha": -1.0}, "alpha must be >= 0, got -1.0"),
    ],
)
def test_cs_options_raise_as_the_owner(opts, match):
    with pytest.raises(ValueError, match=match):
        degrade("cs_recon_artifacts", X, 0.5, options=opts)


def test_cs_is_per_sample_and_zero_lambda_is_the_zero_filled_projection():
    full = degrade("cs_recon_artifacts", X, 0.6)
    np.testing.assert_array_equal(full[1:], degrade("cs_recon_artifacts", X[1:], 0.6))
    np.testing.assert_array_equal(degrade("cs_recon_artifacts", X, 0.0), X)
    # No threshold: every iteration is the data-consistency projection of a consistent image.
    opts = {"lambda_max": 0.0, "wavelet_levels": 0}
    one, many = (
        degrade("cs_recon_artifacts", X, 0.6, options={**opts, "iterations": n}) for n in (1, 9)
    )
    np.testing.assert_allclose(many, one, atol=1e-5 * np.abs(one).max())


@pytest.mark.parametrize("bad", NON_FINITE)
@pytest.mark.parametrize("part", ["re", "im"])
def test_cs_non_finite_spreads_over_its_plane_as_the_owner(bad, part):
    # The owner's fft2c spreads a NaN or infinity over its whole plane, whatever the drawn lines.
    x = cs_poisoned(bad, part)
    want = frozen(f"cs__{bad}__{part}")
    for threads in (1, 4):
        got = degrade("cs_recon_artifacts", x, 0.6, threads=threads)
        a, b = got.view(np.float32), want.view(np.float32)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        np.testing.assert_array_equal(np.isinf(a), np.isinf(b))
        assert np.isnan(a.reshape(2, 2, -1)[0, 1]).all()
        # The other sample keeps the hybrid path, bitwise the all-finite call's.
        clean = degrade("cs_recon_artifacts", X, 0.6, threads=threads)
        np.testing.assert_array_equal(got[1], clean[1])


@pytest.mark.parametrize("bad", NON_FINITE)
@pytest.mark.parametrize("dtype", ["complex", "real"])
def test_chemical_shift_phase_non_finite_is_the_owners_x_times_gain(bad, dtype):
    # Given a fat map no draw is read, so the two agree to the gain's ulps; a non-finite part
    # lands where torch's complex-by-real multiply puts it (inf times the zero imaginary is NaN).
    x, fat = fat_poisoned(bad, dtype)
    want = frozen(f"csp__{bad}__{dtype}")
    for threads in (1, 4):
        got = degrade("chemical_shift_phase", x, 0.6, threads=threads, inputs={"fat_map": fat})
        a, b = got.view(np.float32), want.view(np.float32)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        np.testing.assert_array_equal(a[np.isinf(b)], b[np.isinf(b)])
        fin = np.isfinite(b)
        np.testing.assert_allclose(a[fin], b[fin], rtol=0, atol=1e-6 * np.abs(b[fin]).max())
