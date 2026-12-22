"""L1, wavelet, TV, joint, nuclear and LLR goldens."""

from __future__ import annotations

import numpy as np
import sigpy as sp
import sigpy.mri.app as mri_app
from _checks import MASKS, require
from _refs import (
    Sense,
    Wavelet,
    admm_tv,
    fista,
    fista_loop,
    grad,
    grad_adj,
    ifft2c,
    nuclear,
    pdhg,
    prox_residual,
    rel,
    svt,
)


def composite(A, prox, lam, value, x):
    return A.data(x) + lam * value(x)


def proximal_row(book, key, A, prox, value, lam_rel, *, iter_tol=1e-4, long=4000, **fields):
    """A 50-iteration FISTA iterate, and FISTA's ``J`` at 100, 200 and ``long`` iterations.

    These problems are flat outside the map support, so no run here certifies the minimum:
    ``objective`` is the lowest value seen (an upper bound on it), cross-checked against PDHG.
    """
    lam = lam_rel * A.s
    iterate = fista(A, prox, lam, 50)
    at = {n: composite(A, prox, lam, value, fista(A, prox, lam, n)) for n in (100, 200)}
    last = fista(A, prox, lam, long)
    at[long] = composite(A, prox, lam, value, last)
    other = composite(A, prox, lam, value, pdhg(A, long, prox_x=prox))
    best = min(at[long], other)
    checks = {
        "hand_written_fista_at_50": rel(fista_loop(A, prox, lam, 50), iterate),
        "pdhg_vs_fista": (other - at[long]) / best,
        "prox_gradient_residual": prox_residual(A, prox, lam, last),
    }
    require(checks["hand_written_fista_at_50"] < 1e-10, f"{key}: {checks}")
    require(checks["pdhg_vs_fista"] > -1e-2, f"{key}: {checks}")
    require(checks["prox_gradient_residual"] < 1e-4, f"{key}: {checks}")
    require(at[long] <= at[100] * (1 + 1e-6), f"{key}: {at}")
    book.add(
        key,
        array=iterate,
        reference="sigpy.alg.GradientMethod(accelerate=True), sigpy/pywt/numpy operators",
        tolerance={
            "rel_l2_at_50_iterations": iter_tol,
            "objective_at_rel": 1e-4,
            "converged_gap_above_objective": 2e-3,
        },
        params={
            "lambda_rel": lam_rel,
            "lambda_abs": lam,
            "s": A.s,
            "L": A.L,
            "step": 1.0 / A.L,
            "x_init": "A^H y",
            **fields.pop("params", {}),
        },
        objective=best,
        objective_at=at,
        checks=checks,
        **fields,
    )


def l1_methods(d, book):
    for name in MASKS:
        A = Sense(d["maps"], d[f"mask_{name}"], d["kspace"])
        for wave in ("db4", "haar"):
            if wave == "haar" and name != "uniform_r2":
                continue
            W = Wavelet(wave)
            proximal_row(
                book,
                f"l1_wavelet_{wave}_{name}",
                A,
                W.prox,
                W.value,
                0.01,
                mask=name,
                params={"wavelet": wave, "levels": 3},
            )
    A = Sense(d["maps"], d["mask_uniform_r2"], d["kspace"])
    proximal_row(
        book,
        "l1_image_uniform_r2",
        A,
        lambda v, t: sp.soft_thresh(t, v),
        lambda x: float(np.abs(x).sum()),
        0.003,
        mask="uniform_r2",
    )


def wavelet_transform(d, book):
    image = (np.conj(d["stack_maps"]) * ifft2c(d["stack_kspace"][0])).sum(0).astype(np.complex64)
    for wave in ("db4", "haar"):
        W = Wavelet(wave)
        c = W.fwd(image.astype(np.complex128))
        checks = {
            "roundtrip": rel(W.inv(c), image),
            "energy": abs(np.linalg.norm(c) / np.linalg.norm(image.astype(np.complex128)) - 1),
        }
        require(max(checks.values()) < 1e-10, f"wavelet {checks}")
        book.add(
            f"wavelet_{wave}_coefficients",
            array=c,
            reference="pywt.dwt mode=periodization",
            tolerance={"rel_l2": 1e-6},
            params={"levels": 3},
            inputs=["SENSE-combined image: sum conj(stack_maps) * ifft2c(stack_kspace[0])"],
            checks=checks,
        )


def tv(d, book):
    for name in MASKS:
        mask = d[f"mask_{name}"]
        A = Sense(d["maps"], mask, d["kspace"])
        v_shape = (2, *A.b.shape)
        lam = 0.003 * A.s
        for kind in ("aniso", "iso"):
            iso = kind == "iso"

            def shrink(v, t, iso=iso):
                if not iso:
                    return sp.soft_thresh(t, v)
                mag = np.linalg.norm(v, axis=0, keepdims=True)
                return v * np.maximum(0.0, 1.0 - t / np.maximum(mag, 1e-300))

            ball = sp.prox.L2Proj(v_shape, lam, axes=(0,))
            box = sp.prox.Conj(sp.prox.L1Reg(v_shape, lam))

            def dual(v, iso=iso, ball=ball, box=box):
                return ball(1.0, v) if iso else box(1.0, v)

            def J(x, A=A, iso=iso, lam=lam):
                g = grad(x)
                value = np.linalg.norm(g, axis=0).sum() if iso else np.abs(g).sum()
                return A.data(x) + lam * float(value)

            run = {"G": grad, "adjoint_g": grad_adj, "dual": dual, "norm_g": 8.0}
            x = pdhg(A, 8000, **run)
            values = {
                "sigpy_pdhg_8000": J(x),
                "admm_600x5cg_rho0.3L": J(admm_tv(A, lam, grad, grad_adj, shrink, 600, 0.3)),
            }
            if not iso:
                app = mri_app.TotalVariationRecon(
                    A.y, A.S, lam, weights=mask.astype(np.float64), max_iter=4000, show_pbar=False
                )
                values["sigpy_TotalVariationRecon_4000"] = J(app.run())
            best = min(values.values())
            checks = {k: (v - best) / best for k, v in values.items()}
            require(sorted(checks.values())[1] < 1e-2, f"tv {kind} {name}: {checks}")
            checks["reference_pdhg_gap_at_400"] = (J(pdhg(A, 400, **run)) - best) / best
            checks["reference_admm_gap_at_150"] = (
                J(admm_tv(A, lam, grad, grad_adj, shrink, 150, 0.1)) - best
            ) / best
            book.add(
                f"tv_{kind}_{name}",
                array=x,
                reference="lowest objective of sigpy PDHG, ADMM and (aniso) sigpy TotalVariationRecon",
                tolerance={"converged_gap_above_objective": 2e-4, "rel_l2": None},
                mask=name,
                params={
                    "lambda_rel": 0.003,
                    "lambda_abs": lam,
                    "boundary": "periodic",
                    "difference": "forward",
                    "L": A.L,
                    "s": A.s,
                },
                objective=best,
                checks=checks,
            )


def stack_methods(d, book):
    A = Sense(d["stack_maps"], d["stack_mask"], d["stack_kspace"])
    W = Wavelet("db4")
    rows = [
        (
            "joint_l1_wavelet_stack",
            W.group_prox,
            W.group_value,
            0.01,
            {"wavelet": "db4", "levels": 3, "group_axis": "E"},
        ),
        ("nuclear_stack", svt, nuclear, 0.02, {"casorati": "(H W) x E"}),
        (
            "llr_fixed_shift_stack",
            lambda v, t: svt(v, t, 8),
            lambda x: nuclear(x, 8),
            0.02,
            {"block": 8, "shift": "fixed (0, 0)"},
        ),
    ]
    for key, prox, value, lam_rel, params in rows:
        proximal_row(book, key, A, prox, value, lam_rel, long=3000, mask="stack", params=params)
