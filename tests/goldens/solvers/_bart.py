"""BART stage: cross-checks and BART-only goldens, written to ``bart_outputs.npz`` and ``bart.json``.

Runs only when ``$BART_TOOLBOX_PATH/bart`` exists (the tool's own library path must be set).
Zero-filled and CG-SENSE must match the sigpy goldens before anything else is recorded. ``pics``
always gets ``-w 1 -S`` and the mask. Arrays are BART-ordered: space 0-2, coils 3, echoes 5,
coefficients 6.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import sigpy as sp
from _checks import MASKS, require
from _refs import Sense, Wavelet, fista, grad, grad_adj, ifft2c, nuclear, rel, svt


def binary():
    root = os.environ.get("BART_TOOLBOX_PATH")
    return Path(root) / "bart" if root else None


def _run(command, *arrays, **files):
    from bart import bart

    out = bart(1, command, *arrays, **files)
    require(bart.ERR == 0, f"bart {command}: {bart.stderr}")
    return np.squeeze(out)


def _ksp(k):
    """``(C, H, W)`` to ``(H, W, 1, C)``; ``(E, C, H, W)`` to ``(H, W, 1, C, 1, E)``."""
    if k.ndim == 3:
        return np.moveaxis(k, 0, -1)[:, :, None, :]
    return np.moveaxis(k, (0, 1), (-1, -2))[:, :, None, :, None, :]


def _pics(options, d, mask):
    x = _run(
        f"pics -w 1 -S {options}",
        _ksp(d["kspace"]),
        _ksp(d["maps"]),
        p=d[f"mask_{mask}"][:, :, None, None],
    )
    return x


def _stack_pics(options, d, **files):
    mask = np.moveaxis(d["stack_mask"], 0, -1)[:, :, None, None, None, :]
    x = _run(
        f"pics -w 1 -S {options}", _ksp(d["stack_kspace"]), _ksp(d["stack_maps"]), p=mask, **files
    )
    return np.moveaxis(x, -1, 0)


def gate(d, arrays, rows):
    checks = {
        "zero_filled_coil_images": rel(
            _run("fft -u -i 3", _ksp(d["kspace"])), ifft2c(d["kspace"]).transpose(1, 2, 0)
        )
    }
    for name in MASKS:
        mu = rows[f"cg_sense_{name}"]["params"]["mu_abs"]
        x = _pics(f"-l2 -r {mu:.9g} -i 100", d, name)
        checks[f"cg_sense_{name}"] = rel(x, arrays[f"cg_sense_{name}"])
    require(max(checks.values()) < 1e-4, f"BART gate: {checks}")
    return checks


def _compare(J, x, best, golden=None):
    out = {"objective_gap_vs_sigpy_side": (J(x) - best) / best}
    if golden is not None:
        out["rel_l2_vs_sigpy_side"] = rel(x, golden)
    return out


def total_variation(d, arrays, rows):
    report = {}
    for name in MASKS:
        A = Sense(d["maps"], d[f"mask_{name}"], d["kspace"])
        for kind in ("iso", "aniso"):
            key = f"tv_{kind}_{name}"
            lam = rows[key]["params"]["lambda_abs"]
            reg = (
                f"-R T:3:0:{lam:.9g}" if kind == "iso" else f"-R T:1:0:{lam:.9g} -R T:2:0:{lam:.9g}"
            )

            def J(x, A=A, lam=lam, kind=kind):
                g = grad(x)
                value = np.linalg.norm(g, axis=0).sum() if kind == "iso" else np.abs(g).sum()
                return A.data(x) + lam * float(value)

            x = _pics(f"{reg} -i 1500 -C 10", d, name)
            report[key] = _compare(J, x, rows[key]["objective"], arrays[key])
    return report


class AllCoefficients(Wavelet):
    """Thresholds the approximation band too, as BART's ``wavelet_thresh`` does."""

    def detail(self, shape):
        return np.ones(shape[-2:], bool)


def wavelet(d, rows, out):
    A = Sense(d["maps"], d["mask_uniform_r2"], d["kspace"])
    W, lam = AllCoefficients("haar"), rows["l1_wavelet_haar_uniform_r2"]["params"]["lambda_abs"]
    reference = fista(A, W.prox, lam, 4000)
    x = _pics(f"-n --wavelet=haar -R W:3:0:{lam:.9g} -i 4000", d, "uniform_r2")
    J = lambda v: A.data(v) + lam * W.value(v)  # noqa: E731
    out["l1_wavelet_haar_all_uniform_r2"] = reference
    return {**_compare(J, x, J(reference), reference), "objective": J(reference), "lambda_abs": lam}


def low_rank(d, arrays, rows):
    A = Sense(d["stack_maps"], d["stack_mask"], d["stack_kspace"])
    lam = rows["llr_fixed_shift_stack"]["params"]["lambda_abs"]
    h, w = A.b.shape[-2:]
    pixels, frames, blocks = 64, len(A.b), (h // 8) * (w // 8)
    width = np.sqrt(pixels) + np.sqrt(frames) + np.sqrt(np.log(blocks * min(pixels, frames)))
    x = _stack_pics(f"-n -b 8 -R L:3:3:{lam / width:.9g} -i 1500 -C 10", d)
    J = lambda v: A.data(v) + lam * nuclear(v, 8)  # noqa: E731
    golden = fista(A, lambda v, t: svt(v, t, 8), lam, 3000)
    return {
        **_compare(J, x, rows["llr_fixed_shift_stack"]["objective"], golden),
        "gwidth": float(width),
        "bart_lambda": float(lam / width),
    }


def subspace(d, arrays, rows):
    mu = rows["subspace_cg_stack"]["params"]["mu_abs"]
    basis = d["stack_basis"][None, None, None, None, None]
    x = _stack_pics(f"-l2 -r {mu:.9g} -i 100", d, B=basis)
    return {"rel_l2_vs_sigpy_side": rel(x, arrays["subspace_cg_stack"])}


def tgv_reference(A, lam, symmetric, iters=8000):
    """``min ||Ax-y||^2/2 + lam ||Dx - v|| + 2 lam ||E v||`` by sigpy PDHG; ``x`` and the objective.

    ``D`` is the forward difference; ``E`` differences ``"backward"`` (SPEC) or ``"forward"`` (BART).
    """
    shape = A.b.shape
    step = 1 if symmetric == "backward" else -1

    def diff(a, axis):
        return step * (a - np.roll(a, step, axis))

    def diff_h(a, axis):
        return step * (a - np.roll(a, -step, axis))

    def E(v):
        return np.stack([diff(v[0], 0), diff(v[1], 1), (diff(v[0], 1) + diff(v[1], 0)) / 2])

    def Eh(q):
        # the off-diagonal entry is counted twice in the Frobenius norm
        return np.stack(
            [diff_h(q[0], 0) + diff_h(q[2], 1) / 2, diff_h(q[1], 1) + diff_h(q[2], 0) / 2]
        )

    n, m = A.b.size, A.y.size
    weight = np.sqrt([1.0, 1.0, 2.0])[:, None, None]

    def K(z):
        x, v = z[:n].reshape(shape), z[n:].reshape(2, *shape)
        return np.concatenate([A.fwd(x).ravel(), (grad(x) - v).ravel(), (weight * E(v)).ravel()])

    def Kh(u):
        data = u[:m].reshape(A.y.shape)
        p, q = u[m : m + 2 * n].reshape(2, *shape), u[m + 2 * n :].reshape(3, *shape)
        return np.concatenate([(A.adj(data) + grad_adj(p)).ravel(), (Eh(weight * q) - p).ravel()])

    def ball(a, radius):
        return a / np.maximum(1.0, np.linalg.norm(a, axis=0, keepdims=True) / radius)

    def proxfc(s, u):
        p, q = u[m : m + 2 * n].reshape(2, *shape), u[m + 2 * n :].reshape(3, *shape)
        data = (u[:m] - s * A.y.ravel()) / (1.0 + s)
        return np.concatenate([data, ball(p, lam).ravel(), ball(q, 2 * lam).ravel()])

    rng = np.random.default_rng(0)
    a = rng.standard_normal(3 * n) + 1j * rng.standard_normal(3 * n)
    b = rng.standard_normal(m + 5 * n) + 1j * rng.standard_normal(m + 5 * n)
    lhs, rhs = np.vdot(b, K(a)), np.vdot(Kh(b), a)
    require(abs(lhs - rhs) < 1e-10 * abs(lhs), f"tgv adjoint {lhs} {rhs}")
    sigma = 0.1
    z = np.zeros(3 * n, np.complex128)
    alg = sp.alg.PrimalDualHybridGradient(
        proxfc,
        lambda t, v: v,
        K,
        Kh,
        z,
        np.zeros(m + 5 * n, np.complex128),
        0.99 / (sigma * (A.L + 16)),
        sigma,
        max_iter=iters,
    )
    while not alg.done():
        alg.update()
    x, v = alg.x[:n].reshape(shape), alg.x[n:].reshape(2, *shape)
    norms = lambda a: float(np.linalg.norm(a, axis=0).sum())  # noqa: E731
    return x, A.data(x) + lam * norms(grad(x) - v) + 2 * lam * norms(weight * E(v))


def tgv(d, rows, out):
    A = Sense(d["maps"], d["mask_uniform_r2"], d["kspace"])
    lam = rows["tv_iso_uniform_r2"]["params"]["lambda_abs"]
    x = _pics(f"-R G:3:0:{lam:.9g} --alpha 1:2 -i 1500 -C 10", d, "uniform_r2")
    spec, objective = tgv_reference(A, lam, "backward")
    same, _ = tgv_reference(A, lam, "forward")
    out["tgv_uniform_r2"] = spec
    return {
        "objective": objective,
        "lambda_abs": lam,
        "alpha1_alpha0": [1, 2],
        "bart_rel_l2_vs_spec_discretisation": rel(x, spec),
        "bart_rel_l2_vs_same_direction_discretisation": rel(x, same),
    }


def nlinv(d, out):
    mask = d["mask_grappa_r2"]
    image = _run("nlinv -i 8 -S", _ksp(d["kspace"] * mask))
    full = np.sqrt((np.abs(ifft2c(d["kspace"])) ** 2).sum(0))
    zero = np.sqrt((np.abs(ifft2c(d["kspace"] * mask)) ** 2).sum(0))

    def error(a):
        a = np.abs(a)
        return rel(a * (np.vdot(a, full).real / np.vdot(a, a).real), full)

    out["nlinv_grappa_r2"] = image
    return {"scaled_magnitude_rel_l2_vs_full_rss": error(image), "zero_filled": error(zero)}


def sake(d):
    mask = d["mask_random_r4"].astype(bool)
    fed = d["kspace"] * mask
    # -o 1 soft-thresholds the data mismatch by 1: exact consistency once |k| < 0.5
    scale = 0.5 / np.abs(fed).max()
    full = np.moveaxis(_run("sake -i 50 -s 0.22", _ksp(fed * scale)), -1, 0) / scale
    return {
        "sampled_rel_change": rel(full[:, mask], fed[:, mask]),
        "kspace_rel_l2": rel(full, d["kspace"]),
        "zero_filled_kspace_rel_l2": rel(fed, d["kspace"]),
    }


def homodyne(d):
    """A zero-phase real image with the last 3/8 of W removed must come back."""
    real = np.abs(ifft2c(d["kspace"][0])).astype(np.complex64)
    partial = sp.fft(real, axes=(0, 1), norm="ortho").astype(np.complex64)
    partial[:, int(real.shape[1] * 5 / 8) :] = 0
    x = _run("homodyne 1 0.625", partial[:, :, None])
    scale = np.vdot(x, real) / np.vdot(x, x)
    zero = sp.ifft(partial, axes=(0, 1), norm="ortho")
    return {
        "nmse": rel(x, real) ** 2,
        "nmse_after_scale": rel(scale * x, real) ** 2,
        "fitted_scale_abs": float(abs(scale)),
        "zero_filled_nmse": rel(zero, real) ** 2,
    }


def run(target, inputs, arrays, rows):
    if binary() is None or not binary().is_file():
        print("BART stage not run: $BART_TOOLBOX_PATH/bart does not exist")
        return
    root = binary().parent
    sys.path.append(str(root / "python"))
    out = {}
    report = {
        "version": (root / "version.txt").read_text().strip(),
        "gate": gate(inputs, arrays, rows),
    }
    steps = {
        "total_variation": lambda: total_variation(inputs, arrays, rows),
        "l1_wavelet_haar_all_coefficients": lambda: wavelet(inputs, rows, out),
        "llr": lambda: low_rank(inputs, arrays, rows),
        "subspace": lambda: subspace(inputs, arrays, rows),
        "tgv": lambda: tgv(inputs, rows, out),
        "nlinv": lambda: nlinv(inputs, out),
        "sake": lambda: sake(inputs),
        "homodyne": lambda: homodyne(inputs),
    }
    for name, step in steps.items():
        report[name] = step()
        print(name, json.dumps(report[name]), flush=True)
    np.savez_compressed(
        target / "bart_outputs.npz", **{k: np.asarray(v, np.complex64) for k, v in out.items()}
    )
    (target / "bart.json").write_text(json.dumps(report, indent=1) + "\n")
