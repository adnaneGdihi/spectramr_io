"""NUFFT trajectories, ``RadialDCF`` and the prefix Pipe-Menon density compensation against the
owners (``trajectories.TrajectoryFactory``, ``gridding.RadialDCF``,
the retired ``IterativeDCF``, kept here as ``_pipe_menon``), plus the refusals each rule plants.

The prefix DCF is the NUFFT-grid Pipe-Menon, not the owner's sample-distance iteration (owner
ruling 2026-12-09), so it is tested for structure and rank agreement rather than for bits."""

from __future__ import annotations

import math

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
torch = pytest.importorskip("torch")

#: Radians; libm against SLEEF `cos`/`sin` moves a float32 coordinate by under 1e-6.
COORD_ATOL = 1e-5
DCF_RTOL = 1e-5

CASES = [
    ("radial", (40, 36), {}),
    ("radial", (40, 36), {"num_spokes": 16}),
    ("radial", (33, 50), {"num_spokes": 33, "samples_per_spoke": 50, "golden_angle": True}),
    ("golden_angle", (32, 48), {"num_spokes": 20}),
    ("spiral", (40, 36), {"num_arms": 6}),
    ("spiral", (40, 36), {"num_arms": 5, "num_turns": 3.5, "samples_per_arm": 90}),
    ("spiral", (32, 32), {"num_arms": 7, "samples_per_arm": 64, "golden_angle": True}),
    ("epi", (40, 36), {}),
    ("epi", (40, 36), {"acceleration": 3}),
]


def _owner(kind, im, params):
    from spectramr.infrastructure.physics.trajectories import TrajectoryFactory

    if kind == "golden_angle":
        kind, params = "radial", {**params, "golden_angle": True}
    k, d = getattr(TrajectoryFactory, f"get_{kind}_trajectory")(im, **params)
    return k.numpy(), d.numpy()


@pytest.mark.parametrize(("kind", "im", "params"), CASES)
def test_trajectory_and_dcf_match_the_owner(kind, im, params) -> None:
    k, d = native.masks.nufft_trajectory(kind, *im, params or None)
    want_k, want_d = _owner(kind, im, params)
    assert k.dtype == np.float32 and d.dtype == np.float32
    assert k.shape == want_k.shape and d.shape == want_d.shape
    assert np.abs(k - want_k).max() <= COORD_ATOL
    np.testing.assert_allclose(d, want_d, rtol=DCF_RTOL, atol=0)
    assert native.masks.nufft_trajectory_len(kind, *im, params or None) == k.shape[1]


@pytest.mark.parametrize("seed", [0, 1])
def test_ramp_dcf_matches_radial_dcf(seed) -> None:
    from spectramr.infrastructure.physics.gridding import RadialDCF

    spokes, per = 24 + seed, 48
    k, _ = native.masks.nufft_trajectory(
        "radial", 40, 36, {"num_spokes": spokes, "samples_per_spoke": per}
    )
    want = RadialDCF(spokes, per).forward(torch.from_numpy(k).T).numpy()
    np.testing.assert_allclose(native.masks.nufft_ramp_dcf(k, spokes, per), want, rtol=DCF_RTOL, atol=0)


@pytest.mark.parametrize(
    ("kind", "params", "match"),
    [
        ("cartesian", None, "Unknown trajectory type"),
        ("radial", {"num_spoke": 8}, "unknown parameter"),
        ("radial", {"num_spokes": 0}, ">= 1"),
        ("golden_angle", {"golden_angle": True}, "unknown parameter"),
        ("spiral", {"variable_density": False}, "unknown parameter"),
        ("spiral", {"dt": 4e-6}, "unknown parameter"),
        ("spiral", {"samples_per_arm": 1}, "samples_per_arm"),
        ("epi", {"acceleration": 0}, "acceleration"),
        ("epi", {"acceleration": 41}, "acceleration"),
    ],
)
def test_bad_requests_are_refused(kind, params, match) -> None:
    with pytest.raises(ValueError, match=match):
        native.masks.nufft_trajectory(kind, 40, 36, params)


def test_ramp_dcf_refusals() -> None:
    k = np.zeros((2, 8), np.float32)
    for spokes, per in [(0, 8), (1, 1)]:
        with pytest.raises(ValueError):
            native.masks.nufft_ramp_dcf(k, spokes, per)
    with pytest.raises(ValueError, match=r"\(2, N\)"):
        native.masks.nufft_ramp_dcf(np.zeros((3, 8), np.float32), 1, 8)


def _spiral(arms=6, per=64, im=24):
    k, _ = native.masks.nufft_trajectory(
        "spiral",
        im,
        im,
        {"num_arms": arms, "num_turns": 2.0, "samples_per_arm": per, "golden_angle": True},
    )
    return np.ascontiguousarray(k)


def test_prefix_rows_are_the_dcf_of_each_prefix_alone() -> None:
    k = _spiral()
    m = k.shape[1]
    lens = [m, 300, 200, 96]
    got = native.nufft2d_prefix_dcf(k, lens, 24, 24, 10, normalise=False)
    assert got.shape == (len(lens), m)
    for row, n in zip(got, lens, strict=True):
        want = native.nufft2d_dcf(np.ascontiguousarray(k[:, :n]), 24, 24, 10)
        assert row[:n].tobytes() == want.tobytes()
        assert not row[n:].any()
    norm = native.nufft2d_prefix_dcf(k, lens, 24, 24, 10)
    for row, n in zip(norm, lens, strict=True):
        assert abs(float(row[:n].astype(np.float64).mean()) - 1.0) < 1e-5


def _ranks(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def _pipe_menon(points):
    """The retired ``IterativeDCF``: 25 Pipe-Menon steps on a Kaiser-Bessel kernel of sample distance."""
    d = np.linalg.norm(points[:, None] - points[None], axis=-1)
    kernel = np.where(d <= 2.0, np.i0(13.9 * np.sqrt(np.clip(1 - (d / 2.0) ** 2, 0, None))), 0.0)
    w = np.ones(len(points))
    for _ in range(25):
        w /= np.maximum(kernel @ w, 1e-6)
    return w / w.mean()


def test_prefix_dcf_ranks_agree_with_the_owner() -> None:
    k = _spiral()
    m = k.shape[1]
    lens = [m, 300, 200, 96]
    grid = k.T.astype(np.float64) * (24 / (2 * math.pi))
    want = [np.pad(_pipe_menon(grid[:n]), (0, m - n)) for n in lens]
    got = native.nufft2d_prefix_dcf(k, lens, 24, 24, 10)
    for g, w, n in zip(got, want, lens, strict=True):
        assert not w[n:].any() and not g[n:].any()
        rho = np.corrcoef(_ranks(g[:n]), _ranks(w[:n]))[0, 1]
        assert rho > 0.5, f"rank correlation {rho:.3f} on a prefix of {n}"


def test_prefix_bytes_do_not_depend_on_the_thread_count() -> None:
    k = _spiral()
    lens = [k.shape[1], 300, 200, 96, 50]
    one = native.nufft2d_prefix_dcf(k, lens, 24, 24, 6, threads=1)
    four = native.nufft2d_prefix_dcf(k, lens, 24, 24, 6, threads=4)
    assert one.tobytes() == four.tobytes()


def test_prefix_refusals() -> None:
    k = _spiral()
    m = k.shape[1]
    for lens in ([0], [m + 1]):
        with pytest.raises(ValueError, match="prefix length"):
            native.nufft2d_prefix_dcf(k, lens, 24, 24, 4)
    with pytest.raises(ValueError, match="out must be"):
        native.nufft2d_prefix_dcf_into(k, [m], 24, 24, 4, np.zeros((2, m), np.float32))
    bad = k.copy()
    bad[0, 3] = 5.0
    with pytest.raises(ValueError):
        native.nufft2d_prefix_dcf(bad, [m], 24, 24, 4)
