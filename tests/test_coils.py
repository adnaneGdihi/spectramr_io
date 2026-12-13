"""Coil kernels against the Python coil owners (``goldens/coils_golden.npz``, ``gen_coils_golden.py``).

Bitwise: the keep sets and the zeroing given the owners' draws (``CoilDropout``, ``CoilSubset``,
D50 ``full``), the covariance mask, and the RSS step of ``CoilCombineTransform``. Its SENSE step
within ``SENSE_ULP`` (the relative floor's denominator). Within ``SUM_ULP`` ulp: the unit-RSS renormalisation, per-channel RSS and channel groups, where
torch sums some columns in another order (its outer-dimension sum reduces the last
``post % (4 x vector width)`` columns alone, so the boundary depends on dtype and CPU). Paths
through an FFT: ``FFT_RTOL``. Coil compression lives in ``test_linalg.py`` beside the Gram and the eigensolver.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io")
Z = np.load(Path(__file__).parent / "goldens" / "coils_golden.npz")
#: The FFT round trip of D50 ``partial`` and the combine paths (complex64, ``max|a-b| / max|b|``).
FFT_RTOL = 2e-6
SUM_ULP = 2
SENSE_ULP = 4
#: ESPIRiT maps, absolute (unit-norm maps; the owner is complex64 end to end, this float64).
ESPIRIT_TOL = 1e-4


def bits(a):
    a = np.ascontiguousarray(a)
    return a.view(np.uint32 if a.dtype in (np.float32, np.complex64) else np.uint64)


def same(a, b):
    """Bitwise, every NaN counted equal (the payload is the hardware's)."""
    a, b = np.asarray(a), np.asarray(b)
    fa, fb = a.view(a.real.dtype), b.view(b.real.dtype)
    nan = np.isnan(fa) & np.isnan(fb)
    return a.shape == b.shape and np.array_equal(
        np.where(nan, 0, bits(fa)), np.where(nan, 0, bits(fb))
    )


def ulps(a, b):
    """Largest elementwise distance in units of ``b``'s last place; every non-finite must agree."""
    ra, rb = (
        np.asarray(a).view(np.asarray(a).real.dtype),
        np.asarray(b).view(np.asarray(b).real.dtype),
    )
    assert ra.shape == rb.shape and np.array_equal(np.isfinite(ra), np.isfinite(rb))
    f = np.isfinite(rb)
    return (np.abs(ra[f] - rb[f]) / np.spacing(np.abs(rb[f]))).max(initial=0)


def zeroed(x, drop, **kw):
    out = np.empty_like(x)
    native.zero_coils_into(x, out, drop, **kw)
    return out


def unit(maps, **kw):
    out = np.empty_like(maps)
    native.unit_coil_rss_into(maps, out, **kw)
    return out


@pytest.mark.parametrize("case", ["dropout_fired", "dropout_magnitude", "dropout_idle", "subset"])
def test_subset_and_dropout_are_the_owner_given_its_draws(case):
    g = lambda k: Z[f"{case}/{k}"]  # noqa: E731
    keep = np.zeros(g("in/input").shape[0], bool)
    if case == "subset":
        native.coil_subset_keep_into(keep, [0, 2, 3])
    else:
        fired, count = (int(v) for v in g("draws"))
        native.coil_dropout_keep_into(keep, 0.95, 2, draws=(bool(fired), count, list(g("perm"))))
    assert np.array_equal(keep, g("out/keep"))
    drop = ~keep
    assert same(zeroed(g("in/input"), drop), g("out/input"))
    assert same(zeroed(g("in/target"), drop, per_coil=2), g("out/target"))
    cov = np.empty_like(g("in/cov"))
    native.mask_covariance_into(g("in/cov"), keep, cov)
    assert same(cov, g("out/cov"))
    maps = g("in/maps")
    key = "sensitivity" if case == "dropout_magnitude" else "sensitivity_complex"
    want = g(f"out/{key}")
    got = unit(zeroed(maps, drop)) if drop.any() else maps
    assert ulps(got, want) <= SUM_ULP


def test_stream_draws_fire_at_the_declared_rate_and_repeat():
    keep = np.zeros(8, bool)
    fired = [native.coil_dropout_keep_into(keep, 0.25, 3, seed=7, index=i) for i in range(4000)]
    assert abs(np.mean(fired) - 0.25) < 4 * np.sqrt(0.25 * 0.75 / 4000)
    a, b = np.zeros(8, bool), np.zeros(8, bool)
    native.coil_dropout_keep_into(a, 0.9, 2, seed=7, index=11)
    native.coil_dropout_keep_into(b, 0.9, 2, seed=7, index=11)
    assert np.array_equal(a, b)
    with pytest.raises(ValueError, match="min_coils"):
        native.coil_dropout_keep_into(np.zeros(2, bool), 0.5, 2)
    with pytest.raises(ValueError, match="probability"):
        native.coil_dropout_keep_into(keep, 1.0, 2)


def d50_dead(u, h):
    dead = np.zeros((u.shape[0], u.shape[1] - 1), bool)
    first = [native.d50_dead_into(dead[b], 0.7, lines=h, u=list(u[b])) for b in range(u.shape[0])]
    return dead, np.asarray(first)


def test_d50_full_is_the_owner_given_its_uniforms():
    x, u = Z["d50_full/x"], Z["d50_full/u"]
    dead, _ = d50_dead(u, x.shape[-2])
    assert dead.sum(axis=1).tolist() == [3, 3, 3]
    assert same(zeroed(x, dead, rule="select"), Z["d50_full/out"])


def test_d50_partial_composes_with_the_centred_fft():
    x, u, rank = Z["d50_partial/x"], Z["d50_partial/u"], Z["d50_partial/rank"]
    b, _, h, w = x.shape
    dead, first = d50_dead(u, h)
    region = (rank[0][None, :] >= first[:, None])[:, :, None].repeat(w, axis=2).astype(np.uint8)
    k, kz, out = np.empty_like(x), np.empty_like(x), np.empty_like(x)
    native.fftc_into(x, k, axes=[-2, -1])
    native.zero_coils_into(k, kz, dead, region=region.reshape(b, h * w), rule="select")
    native.fftc_into(kz, out, axes=[-2, -1], inverse=True)
    got = np.where(dead[:, :, None, None], out, x)
    want = Z["d50_partial/out"]
    assert same(got[~dead], want[~dead])
    fin = np.isfinite(want)
    assert np.array_equal(fin, np.isfinite(got))
    assert np.abs(got[fin] - want[fin]).max() <= FFT_RTOL * np.abs(want[fin]).max()


def test_rss_and_sense_steps():
    img, maps = Z["combine/images"], Z["combine/maps"]
    c, d, h, w = img.shape
    rss = np.empty((1, d, h, w), np.float32)
    native.rss_into(img, rss, 0)
    assert same(rss, Z["combine/step_rss"])
    assert same(rss.transpose(0, 2, 3, 1), Z["combine/rss_image"])
    sense = np.empty(img.shape[1:], np.complex64)
    native.sense_combine_into(img, maps, sense)
    # The golden is the stage's retired `+ 1e-8` over |S|^2 from |S|; the floor's (conj(S) S).real
    # moves the denominator by an ulp (lanes/REPIN.md, L9e SENSE floor row). No pixel is floored.
    assert ulps(sense, Z["combine/step_sense"][0]) <= SENSE_ULP
    per = np.empty((d, h, 2 * w), np.float32)
    native.rss_into(img.view(np.float32), per, 0)
    pc = per.view(np.complex64)
    assert ulps(pc.real, Z["combine/step_per_channel_re"][0]) <= SUM_ULP
    assert ulps(pc.imag, Z["combine/step_per_channel_im"][0]) <= SUM_ULP
    groups = np.empty((2, d, h, w), np.float32)
    native.rss_into(img.reshape(2, c // 2, d, h, w), groups, 1)
    assert ulps(groups.transpose(0, 2, 3, 1), Z["combine/rss_image_g2"]) <= SUM_ULP
    for name, image in (("sense", sense), ("rss_per_channel", pc)):
        k = np.empty_like(image)
        native.fftc_into(np.ascontiguousarray(image), k, axes=[-2, -1])
        want = Z[f"combine/{name}"][0]
        assert np.abs(k.transpose(1, 2, 0) - want).max() <= FFT_RTOL * np.abs(want).max(), name


@pytest.mark.parametrize("dt", ["torch.complex64", "torch.complex128", "torch.float32"])
def test_unit_coil_rss_within_the_sum_order(dt):
    assert ulps(unit(Z[f"unit/{dt}/in"]), Z[f"unit/{dt}/out"]) <= SUM_ULP


def test_outputs_may_not_alias_inputs_and_non_finite_input_does_not_panic():
    x = Z["d50_full/x"].copy()
    with pytest.raises(ValueError, match="overlap"):
        native.zero_coils_into(x, x, np.zeros((3, 6), bool), rule="select")
    with pytest.raises(ValueError, match="overlap"):
        native.unit_coil_rss_into(x, x)
    bad = np.full((4, 8, 8), np.nan, np.complex64)
    out = unit(bad)
    assert np.isnan(out).all()
    sense = np.empty((8, 8), np.complex64)
    native.sense_combine_into(bad, bad, sense)
    assert np.isnan(sense).all()


def test_call_releases_the_gil():
    x = (np.random.default_rng(1).standard_normal((16, 512, 512, 2)).astype(np.float32)).view(
        np.complex64
    )[..., 0]
    out, ticks, done = np.empty_like(x), [], threading.Event()

    def tick():
        while not done.is_set():
            ticks.append(1)

    t = threading.Thread(target=tick)
    t.start()
    native.unit_coil_rss_into(x, out, threads=1)
    done.set()
    t.join()
    assert len(ticks) > 10


@pytest.mark.parametrize(
    ("name", "kw"),
    [("default", {}), ("keep8", {"max_n_keep": 8, "eigen_threshold": 0.9, "phase_ref_coil": 2})],
)
def test_espirit_maps_match_the_owner(name, kw):
    k, (r0, r1, c0, c1) = Z["espirit/kspace"], Z["espirit/window"]
    maps = np.empty_like(k)
    kept = native.espirit_maps_into(
        k, maps, (int(r0), int(r1)), (int(c0), int(c1)), threads=3, **kw
    )
    want = Z[f"espirit/{name}"]
    assert np.abs(maps - want).max() <= ESPIRIT_TOL, np.abs(maps - want).max()
    again = np.empty_like(k)
    assert (
        native.espirit_maps_into(k, again, (int(r0), int(r1)), (int(c0), int(c1)), threads=1, **kw)
        == kept
    )
    assert np.array_equal(maps, again)


def test_espirit_refuses_a_rank_deficient_calibration_and_non_finite_data():
    k = Z["espirit/kspace"].copy()
    with pytest.raises(ValueError, match="rank-deficient"):
        native.espirit_maps_into(k, np.empty_like(k), (14, 22), (14, 22))
    k[0, 0, 20, 18] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        native.espirit_maps_into(k, np.empty_like(k), (8, 32), (6, 30))
