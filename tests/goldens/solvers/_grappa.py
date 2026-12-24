"""GRAPPA rows of the manifest: inputs and measured bounds only, no reference output is stored."""

from __future__ import annotations

import numpy as np
from _checks import require
from _refs import ifft2c, rel
from grappa_check import calibration_windows, fit, normal_residual, patterns, reconstruct

WINDOW, LAM, LAM_EXACT = (5, 5), 0.01, 1e-10


def rss(k):
    return np.sqrt((np.abs(ifft2c(k)) ** 2).sum(0))


def grappa(d, book):
    mask = d["mask_grappa_r2"].astype(bool)
    full = d["kspace"].astype(np.complex128)
    y = full * mask

    windows = calibration_windows(y, mask, WINDOW)
    residual, fewest = 0.0, np.inf
    for key in patterns(mask, WINDOW):
        A, T, W = fit(windows, np.frombuffer(key, bool).reshape(WINDOW), LAM)
        residual = max(residual, normal_residual(A, T, W, LAM))
        fewest = min(fewest, A.shape[0] / A.shape[1])
    out = reconstruct(y, mask, WINDOW, LAM)
    require(residual < 1e-10, f"grappa normal equations {residual}")
    require(np.array_equal(out[:, mask], y[:, mask]), "acquired samples changed")

    truth = rss(full)
    zero_filled, filled = rel(rss(y), truth), rel(rss(out), truth)
    require(filled < zero_filled, f"grappa {filled} vs zero-filled {zero_filled}")
    common = {"mask": "grappa_r2", "reference": "grappa_check.py (numpy lstsq), run by the test"}
    params = {"window": list(WINDOW), "calib_border": "interior"}
    book.add(
        "grappa_m4raw_r2",
        **common,
        tolerance={
            "filled_rel_l2_vs_grappa_check": 1e-4,
            "normal_residual": 1e-4,
            "acquired": "unchanged",
            "rss_rel_l2": "below zero_filled_rss_rel_l2",
        },
        params={**params, "lam": LAM},
        inputs=["kspace", "mask_grappa_r2"],
        zero_filled_rss_rel_l2=zero_filled,
        zero_filled_kspace_rel_l2=rel(y, full),
        checks={
            "normal_residual": residual,
            "min_equations_per_unknown": fewest,
            "grappa_check_rss_rel_l2": filled,
            "grappa_check_kspace_rel_l2": rel(out, full),
        },
    )

    exact = d["grappa_synthetic_kspace"].astype(np.complex128)
    out = reconstruct(exact, mask, WINDOW, LAM_EXACT)
    holes = np.zeros_like(mask)
    holes[2:-2, 2:-2] = True  # the window lies inside the grid
    holes &= ~mask
    error = rel(out[:, holes], exact[:, holes])
    require(error < 1e-5, f"grappa exact recovery {error}")
    book.add(
        "grappa_exact_recovery_r2",
        **common,
        tolerance={"rel_l2": 1e-4, "region": "unsampled points with 2 <= i < H-2 and 2 <= j < W-2"},
        params={**params, "lam": LAM_EXACT},
        inputs=["grappa_synthetic_kspace", "mask_grappa_r2"],
        checks={"grappa_check_rel_l2": error},
    )
