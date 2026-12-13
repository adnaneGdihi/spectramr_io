"""Kernel-family cases of the census: every degradation ``degrade_table()`` lists, plus the
normalisation, selection, mask, Poisson-disc, coil, collate and elementwise kernels the module
exports. A case is ``(family, name, setup)``; ``setup(threads)`` returns ``(call, bytes_moved)``
or raises, and the raise is the reason printed for an untimed case.

Inputs: one 16-coil 320x320 slice (complex64 ``X``, float32 magnitude ``M``) and one float32
320x320 slice ``R``; degradations take ``(1, 16, 320, 320)`` complex64 at theta 0.6.
"""

from __future__ import annotations

import numpy as np
import spectramr_io as nat

RNG = np.random.default_rng(0)
X = (RNG.standard_normal((16, 320, 320)) + 1j * RNG.standard_normal((16, 320, 320))).astype(
    np.complex64
)
M = np.abs(X).astype(np.float32)
R = np.abs(RNG.standard_normal((1, 320, 320))).astype(np.float32)
X4 = X[None]
THETA, MASTER = 0.6, 7

MASK_PARAMS = {
    "random_cartesian": {"core_fraction": 0.08, "fraction": 0.25},
    "linear": {"core_fraction": 0.08, "fraction": 0.25},
    "nested": {"core_fraction": 0.08, "fraction": 0.25},
    "uniform_cartesian": {"line_axis": "y", "center_fraction": 0.08, "fraction": 0.25},
    "equispaced": {"line_axis": "y", "center_fraction": 0.08, "fraction": 0.25},
    "variable_density_1d": {
        "line_axis": "y",
        "center_fraction": 0.08,
        "current_center_fraction": 0.08,
        "fraction": 0.25,
        "density_power": 2.0,
    },
    "variable_density_2d_gaussian": {"core_fraction": 0.08, "fraction": 0.25, "sigma_scaling": 0.3},
    "variable_density": {"core_fraction": 0.08, "fraction": 0.25, "density_power": 2.0},
    "density_nested": {"core_fraction": 0.08, "fraction": 0.25, "density_power": 2.0},
    "variable_density_cava": {"center_fraction": 0.08, "fraction": 0.25},
    "partial_fourier": {"line_axis": "y", "pf_fraction": 0.625, "center_fraction": 0.08},
    "low_pass": {"fraction": 0.25},
    "learned_pattern": {"fraction": 0.25},
}


def _degrade(source: str, axis: str):
    def setup(threads):
        out = np.empty_like(X4)
        kw = {"threads": threads}

        def call():
            nat.degrade_into(source, axis, X4, out, THETA, MASTER, **kw)

        try:
            call()
        except ValueError as e:  # the case names the input it reads; give the neutral one
            if "voxel_mm" in str(e):
                kw["inputs"] = {"voxel_mm": None}
            elif "pools a statistic" in str(e):
                kw["pool"] = "call"
            else:
                raise
            call()
        return call, 2 * X4.nbytes

    return setup


def _into(fn, x, out_like=None, **kw):
    def setup(threads):
        out = np.empty_like(x if out_like is None else out_like)
        call = lambda: fn(x, out, threads=threads, **kw)  # noqa: E731
        call()
        return call, x.nbytes + out.nbytes

    return setup


def _plain(fn, nbytes, *args, threaded=False, **kw):
    def setup(threads):
        extra = {"threads": threads} if threaded else {}
        call = lambda: fn(*args, **kw, **extra)  # noqa: E731
        call()
        return call, nbytes

    return setup


def _mask(name: str):
    def setup(threads):
        out = np.zeros((320, 320), np.uint8)
        call = lambda: nat.masks.mask_into(name, MASK_PARAMS[name], out, seed=0)  # noqa: E731
        call()
        return call, out.nbytes

    return setup


def _poisson(radius_need=0.25):
    def setup(threads):
        allowed = np.ones((320, 320), bool)
        r = nat.masks.poisson_radius(allowed, int(radius_need * allowed.size))
        out = np.zeros((1, 320, 320), bool)
        call = lambda: nat.masks.poisson_disc_into(allowed, r, out, seed=0)  # noqa: E731
        call()
        return call, out.nbytes

    return setup


def _coil_bases(threads):
    bases = np.empty((1, 16, 8), np.complex64)
    call = lambda: nat.fit_coil_bases_into(X4, bases, 8, threads=threads)  # noqa: E731
    call()
    return call, X.nbytes


def _apply_bases(threads):
    bases = np.empty((1, 16, 8), np.complex64)
    nat.fit_coil_bases_into(X4, bases, 8, threads=threads)
    out = np.empty((1, 8, 320, 320), np.complex64)
    call = lambda: nat.apply_coil_bases_into(X4, bases, out, threads=threads)  # noqa: E731
    call()
    return call, X.nbytes + out.nbytes


def _collate(threads):
    import torch

    items = [torch.from_numpy(X.copy()) for _ in range(8)]
    out = torch.empty((8, *X.shape), dtype=torch.complex64)
    call = lambda: nat.collate_stack_into(items, out, threads=threads)  # noqa: E731
    call()
    return call, 2 * out.numel() * 8


def cases() -> list[tuple[str, str, object]]:
    # The rank rule the gan_mri bootstrap sets from the installed torch (<= 2.13: input dtype).
    nat.set_quantile_rank_rule(True)
    out: list[tuple[str, str, object]] = []
    try:
        table = nat.degrade_table()
    except AttributeError as e:  # the table is a parity export
        out.append(("degrade", "degrade_table", lambda t, e=e: (_ for _ in ()).throw(e)))
        table = []
    for source, axis, status in table:
        if status == "ported":
            out.append(("degrade", f"{source}:{axis}", _degrade(source, axis)))
        else:
            out.append(("degrade", f"{source}:{axis}", _refused(status)))
    out += [
        ("norm", "zscore_into M", _into(nat.zscore_into, M)),
        ("norm", "minmax_into M", _into(nat.minmax_into, M)),
        ("norm", "percentile_into M", _into(nat.percentile_into, M)),
        ("norm", "percentile_into X", _into(nat.percentile_into, X, clamp=False)),
        ("norm", "kspace_normalize_into X", _into(nat.kspace_normalize_into, X)),
        (
            "norm",
            "kspace_normalize_into X log",
            _into(nat.kspace_normalize_into, X, log_scaling=True),
        ),
        ("norm", "kspace_scale X", _plain(nat.kspace_scale, X.nbytes, X, "kspace", threaded=True)),
        ("select", "quantile_torch M", _plain(nat.quantile_torch, M.nbytes, M.ravel(), 0.99)),
        ("select", "kth_value M", _plain(nat.kth_value, M.nbytes, M.ravel(), M.size // 2)),
        ("select", "min_max M", _plain(nat.min_max, M.nbytes, M)),
        (
            "arith",
            "complex_abs_into X",
            _plain(nat.complex_abs_into, X.nbytes + M.nbytes, X, np.empty_like(M)),
        ),
        (
            "arith",
            "rss_into X",
            _plain(nat.rss_into, X.nbytes + R.nbytes, X, np.empty((320, 320), np.float32), 0),
        ),
        ("arith", "reduce mean M", _plain(nat.reduce, M.nbytes, M, "mean")),
        ("arith", "reduce std M", _plain(nat.reduce, M.nbytes, M, "std")),
        (
            "mask",
            "line_mask_into random",
            _plain(
                nat.masks.line_mask_into,
                320,
                "random",
                {"acceleration": 4.0, "center_fraction": 0.08, "min_gap": 1},
                np.zeros(320, np.uint8),
            ),
        ),
        ("poisson", "poisson_disc_into 320x320", _poisson()),
        (
            "poisson",
            "poisson_quantised_radius 320x320",
            _plain(nat.masks.poisson_quantised_radius, 0, 320, 320, 2.0),
        ),
        ("coils", "fit_coil_bases_into 16->8", _coil_bases),
        ("coils", "apply_coil_bases_into 16->8", _apply_bases),
        (
            "coils",
            "zero_coils_into X",
            _plain(
                nat.zero_coils_into,
                2 * X.nbytes,
                X,
                np.empty_like(X),
                np.array([True] + [False] * 15),
                threaded=True,
            ),
        ),
        (
            "coils",
            "unit_coil_rss_into X",
            _plain(nat.unit_coil_rss_into, 2 * X.nbytes, X, np.empty_like(X), threaded=True),
        ),
        (
            "coils",
            "sense_combine_into X",
            _plain(
                nat.sense_combine_into,
                2 * X.nbytes,
                X,
                X,
                np.empty((320, 320), np.complex64),
                threaded=True,
            ),
        ),
        ("collate", "collate_stack_into 8x(16,320,320)c64", _collate),
        ("math", "flip_into X", _plain(nat.flip_into, 2 * X.nbytes, X, np.empty_like(X), [1, 2])),
        (
            "math",
            "pad_into X",
            _plain(
                nat.pad_into,
                2 * X.nbytes,
                X,
                np.empty((16, 336, 336), np.complex64),
                [(0, 0), (8, 8), (8, 8)],
                "constant",
            ),
        ),
    ]
    out += [("mask", f"mask_into {n}", _mask(n)) for n in MASK_PARAMS]
    return out


def _refused(status: str):
    def setup(threads):
        raise RuntimeError(f"the degrade table marks it {status}")

    return setup
