"""Zero-filled, CG-SENSE, Tikhonov, unfolding and the operator norm."""

from __future__ import annotations

import numpy as np
import sigpy as sp
import sigpy.mri.app as mri_app
from _checks import MASKS, damped_lsqr, require
from _refs import Sense, ifft2c, rel


def zero_filled(d, book):
    mine = np.sqrt((np.abs(ifft2c(d["fov_kspace"])) ** 2).sum(0))
    err = rel(mine, d["fov_reconstruction_rss"])
    require(err < 1e-6, f"dataset RSS {err}")
    book.add(
        "zero_filled_dataset_rss",
        reference="M4Raw reconstruction_rss (dataset), inputs['fov_reconstruction_rss']",
        tolerance={"rel_l2": 1e-6},
        inputs=["fov_kspace"],
        checks={"numpy_rss_vs_dataset": err},
    )
    for name in MASKS:
        A = Sense(d["maps"], d[f"mask_{name}"], d["kspace"])
        coil = ifft2c(A.y)
        rss = np.sqrt((np.abs(coil) ** 2).sum(0))
        sense = (np.conj(A.S) * coil).sum(0)
        err = rel(sp.mri.linop.Sense(A.S).H(A.y), sense)
        require(err < 1e-10, f"zero-filled vs sigpy {err}")
        checks = {"sigpy_Sense_H": err}
        book.add(
            f"zero_filled_rss_{name}",
            array=rss,
            reference="numpy RSS of the centred IFFT",
            tolerance={"rel_l2": 1e-6},
            mask=name,
            checks=checks,
        )
        book.add(
            f"zero_filled_sense_{name}",
            array=sense,
            reference="sigpy.mri.linop.Sense.H",
            tolerance={"rel_l2": 1e-6},
            mask=name,
            checks=checks,
        )


def alias_solve(A, mu, r=2):
    """Closed form for the mask ``j % r == 0``: one ``r x r`` system per alias set."""
    C, H, W = A.S.shape
    q = W // r
    phase = np.exp(-2j * np.pi * (-(W // 2)) * np.arange(r) / r)
    E = A.S.reshape(C, H, r, q) * phase[None, None, :, None]
    gram = np.einsum("chaq,chbq->hqab", np.conj(E), E) / r
    top = float(np.linalg.eigvalsh(gram).max())
    rhs = A.b.reshape(H, r, q).transpose(0, 2, 1)[..., None]
    x = np.linalg.solve(gram + mu * np.eye(r), rhs)[..., 0]
    return x.transpose(0, 2, 1).reshape(H, W), top


def sigpy_sense(A, mask, mu, iters=500):
    return mri_app.SenseRecon(
        A.y, A.S, lamda=mu, weights=mask.astype(np.float64), max_iter=iters, tol=0, show_pbar=False
    ).run()


def cg_sense(d, book):
    for name in MASKS:
        mask = d[f"mask_{name}"]
        A = Sense(d["maps"], mask, d["kspace"])
        mu = 0.01 * A.L
        x = sigpy_sense(A, mask, mu)
        checks = {
            "normal_equation_residual": rel(A.normal(x) + mu * x, A.b),
            "scipy_lsqr": rel(damped_lsqr(A.linear_operator(), A.y, mu).reshape(x.shape), x),
        }
        if name == "uniform_r2":
            checks["alias_closed_form"] = rel(alias_solve(A, mu)[0], x)
        require(max(checks.values()) < 1e-7, f"cg_sense {name}: {checks}")
        book.add(
            f"cg_sense_{name}",
            array=x,
            reference="sigpy.mri.app.SenseRecon(weights=mask)",
            tolerance={"rel_l2": 2e-5},
            mask=name,
            params={"mu_rel": 0.01, "mu_abs": mu, "L": A.L, "x_ref": None, "run": "tol 1e-6"},
            checks=checks,
        )


def tikhonov(d, book):
    mask = d["mask_random_r4"]
    A = Sense(d["maps"], mask, d["kspace"])
    mu, ref = 0.1 * A.L, A.b.copy()
    op = sp.mri.linop.Sense(A.S, weights=mask.astype(np.float64))
    x = sp.app.LinearLeastSquares(
        op, A.y.copy(), lamda=mu, z=ref, max_iter=500, tol=0, show_pbar=False
    ).run()
    res = rel(A.normal(x) + mu * x, A.b + mu * ref)
    require(res < 1e-7, f"tikhonov {res}")
    book.add(
        "tikhonov_sense_xref_random_r4",
        array=x,
        reference="sigpy.app.LinearLeastSquares(lamda, z=x_ref)",
        tolerance={"rel_l2": 2e-5},
        mask="random_r4",
        params={"mu_rel": 0.1, "mu_abs": mu, "x_ref": "zero_filled_sense_random_r4"},
        checks={"normal_equation_residual": res},
    )


def unfold_and_norm(d, book):
    A = Sense(d["maps"], d["mask_uniform_r2"], d["kspace"])
    mu = 1e-6 * A.L
    x, top = alias_solve(A, mu)
    res = rel(A.normal(x) + mu * x, A.b)
    require(res < 1e-8, f"sense_unfold {res}")
    book.add(
        "sense_unfold_uniform_r2",
        array=x,
        reference="closed form per alias set (numpy)",
        tolerance={"rel_l2": 1e-4},
        mask="uniform_r2",
        params={"mu_abs": mu},
        checks={"normal_equation_residual": res},
    )
    for name in MASKS:
        A = Sense(d["maps"], d[f"mask_{name}"], d["kspace"])
        value = line_mask_norm(A)
        v = A.b / np.linalg.norm(A.b)
        for _ in range(200):
            w = A.normal(v)
            estimate = float(np.linalg.norm(w))
            v = w / estimate
        checks = {"bound_L": A.L, "power_iteration_200_from_below": estimate / value}
        if name == "uniform_r2":
            checks["alias_closed_form_rel"] = abs(top - value) / value
            require(checks["alias_closed_form_rel"] < 1e-8, f"norm {checks}")
        require(estimate <= value * (1 + 1e-10) <= A.L * (1 + 2e-10), f"norm {checks}")
        require(estimate >= 0.97 * value, f"norm {checks}")
        book.add(
            f"power_iteration_{name}",
            reference="eigvalsh of A^H A, one dense matrix per row",
            tolerance={"rel": 0.02, "note": "from below; never above bound_L"},
            mask=name,
            value=value,
            checks=checks,
        )


def line_mask_norm(A):
    """``||A||^2`` for a mask that is constant along H: ``A^H A`` then splits into one matrix per row."""
    profile = A.M[0, 0]
    require(bool((A.M[0] == profile).all()), "not a line mask along W")
    w = len(profile)
    F = np.fft.fftshift(
        np.fft.fft(np.fft.ifftshift(np.eye(w), axes=0), axis=0, norm="ortho"), axes=0
    )
    gram = F.conj().T @ (profile[:, None] * F)
    rows = np.einsum("chi,ij,chj->hij", np.conj(A.S), gram, A.S, optimize=True)
    return float(np.linalg.eigvalsh(rows).max())
