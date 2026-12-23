"""``nlinv_temporal``, ``enlive`` and ``jsense`` against code that is not ours: a float64 NumPy
version of the temporal scheme, and the stored BART and sigpy images of the golden M4Raw slice.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from spectramr_io import solvers
from test_solvers_nonlinear import (
    SOLVER_GOLDENS,
    combined,
    golden,  # noqa: F401  (fixture)
    interleaved,
    magnitude_error,
    phase_error,
)


def transform(x, inverse=False):
    op = np.fft.ifft2 if inverse else np.fft.fft2
    return np.fft.fftshift(op(np.fft.ifftshift(x, (-2, -1)), norm="ortho"), (-2, -1))


def temporal_reference(y, mask, damping=0.9, steps=8):
    """Uecker's frame-by-frame NLINV in complex128, ``y (T, C, H, W)`` and ``mask (T, H, W)``:
    Gauss-Newton on ``(rho, c^)`` with ``c = F^H (w c^)``, each frame started at and penalised
    about ``damping`` times the one before, the data of a frame of root-mean-square norm 100."""
    frames, coils, h, w = y.shape
    rows, cols = ((np.arange(n) - n // 2) / n for n in (h, w))
    weight = (1 + 220.0 * (rows[:, None] ** 2 + cols[None] ** 2)) ** -16.0
    y = y * mask[:, None]
    scale = 100 * np.sqrt(frames) / np.linalg.norm(y)
    y, u, images = y * scale, None, []
    for t, m in enumerate(mask):
        about = np.zeros((coils + 1, h, w), complex) if u is None else damping * u
        u = about.copy()
        if t == 0:
            u[0] = 1
        for n in range(steps):
            alpha = 0.5**n
            rho, c = u[0], transform(weight * u[1:], True)

            def jacobian(d):
                return m * transform(d[0] * c + rho * transform(weight * d[1:], True))

            def adjoint(r):
                z = transform(m * r, True)
                by_image = (c.conj() * z).sum(0)[None]
                return np.concatenate([by_image, weight * transform(rho.conj() * z)])

            r = adjoint(y[t] - m * transform(rho * c)) - alpha * (u - about)
            step, p, rr = np.zeros_like(r), r.copy(), np.vdot(r, r).real
            stop = 0.1**2 * rr
            for _ in range(30):
                q = adjoint(jacobian(p)) + alpha * p
                a = rr / np.vdot(p, q).real
                step, r = step + a * p, r - a * q
                new = np.vdot(r, r).real
                if new <= stop:
                    break
                p, rr = r + new / rr * p, new
            u = u + step
        c = transform(weight * u[1:], True)
        images.append(u[0] * np.sqrt((np.abs(c) ** 2).sum(0)) / scale)
    return torch.from_numpy(np.stack(images))


def test_nlinv_temporal_is_the_numpy_scheme():
    if not (SOLVER_GOLDENS / "inputs.npz").exists():
        pytest.skip(f"no solver goldens at {SOLVER_GOLDENS}")
    k = torch.from_numpy(np.load(SOLVER_GOLDENS / "inputs.npz")["kspace"].copy())
    data, mask = interleaved(k)
    lines = mask.numpy().reshape(len(data), -1, mask.shape[-1])
    full = np.broadcast_to(lines, (len(data), *k.shape[-2:])).astype(np.float64)
    want = temporal_reference(data.numpy().astype(np.complex128), full)
    got = solvers.solve("nlinv_temporal", data, mask=mask).image
    errors = [phase_error(a, b) for a, b in zip(got, want, strict=True)]
    print(f"nlinv_temporal against NumPy, per frame: {errors}")
    assert max(errors) < 1e-5  # float32 against float64; 3e-7 measured


@pytest.mark.parametrize(
    ("name", "agreement"),
    # BART starts its sets differently: 0.0175 measured. sigpy's maps are a smoothness-regularised
    # kernel model, not polynomials: 0.080 measured, under the zero-filled 0.114.
    [("enlive", 0.03), ("jsense", 0.1)],
)
def test_it_agrees_with_the_third_party_image(golden, name, agreement):  # noqa: F811
    k, mask, full, zero, _ = golden
    reference = torch.from_numpy(np.load(SOLVER_GOLDENS / "nonlinear.npz")[f"{name}_grappa_r2"])
    reference = combined(reference.movedim(-1, 0)) if reference.dim() == 3 else reference.abs()
    image = combined(solvers.solve(name, k, mask=mask).image)
    ours, theirs = magnitude_error(image, full), magnitude_error(reference, full)
    between = magnitude_error(image, reference)
    print(
        f"{name}: ours {ours:.4f}, reference {theirs:.4f}, between {between:.4f}, zero {zero:.4f}"
    )
    assert between < agreement
    assert ours < theirs + 0.005
