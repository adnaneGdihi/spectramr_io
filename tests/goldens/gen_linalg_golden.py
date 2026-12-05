"""Write ``linalg_golden.npz`` for ``test_linalg.py`` from the Python owners of the coil linear algebra.

Run from the repository root: ``PYTHONPATH=src python native/tests/goldens/gen_linalg_golden.py``.
Cases: ``torch.linalg.eigh`` on Hermitian batches; ``zca_whitener`` and ``coil_whitening._Basis``
(committed and scan covariances, kept subsets); ``whiten_coils`` (complex and interleaved);
``fit_svd_bases`` / ``apply_svd_bases`` (both solvers, calibration band, interleaved);
``m4raw_noise._coil_covariance`` (the pooled, masked covariance estimate).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spectramr.data.transforms.coil_whitening import _Basis
from spectramr.infrastructure.physics import coil_basis, coil_compression, m4raw_noise

HERE = Path(__file__).parent
G = torch.Generator().manual_seed(23)
OUT: dict[str, np.ndarray] = {}


def cplx(*shape, dtype=torch.complex64):
    z = torch.complex(
        torch.randn(*shape, generator=G, dtype=torch.float64),
        torch.randn(*shape, generator=G, dtype=torch.float64),
    )
    return z.to(dtype)


def low_rank(s, c, n, energies, sigma):
    """``(s, c, n)`` coil data: one coil profile per energy, plus white noise of std ``sigma``."""
    x = cplx(s, c, n, dtype=torch.complex128) * sigma
    for e in energies:
        x += e * cplx(s, c, 1, dtype=torch.complex128) * cplx(s, 1, n, dtype=torch.complex128)
    return x.to(torch.complex64)


def interleave(z):
    """``(S, C, ...)`` complex -> ``(S, 2C, ...)`` real, ``0::2`` real and ``1::2`` imaginary."""
    return torch.stack([z.real, z.imag], dim=2).flatten(1, 2).contiguous()


def eigh_cases():
    for n in (1, 4, 16, 48):
        b = cplx(3 if n < 50 else 1, n, n, dtype=torch.complex128)
        a = b @ b.conj().transpose(-2, -1) / n
        w, v = torch.linalg.eigh(a)
        OUT[f"eigh/{n}/a"], OUT[f"eigh/{n}/w"], OUT[f"eigh/{n}/v"] = a.numpy(), w.numpy(), v.numpy()


def zca_cases():
    committed = m4raw_noise.single_repetition_covariance(dtype=torch.complex128)
    b = cplx(8, 8)
    scan = (b @ b.conj().T / 8 + 0.1 * torch.eye(8)).to(torch.complex64)
    for name, cov in (("committed", committed), ("scan", scan)):
        for kname, keep in (("all", None), ("sub", torch.arange(cov.shape[0]) % 3 != 1)):
            basis = _Basis(cov, keep)
            key = f"zca/{name}/{kname}"
            OUT[f"{key}/cov"] = cov.numpy()
            OUT[f"{key}/keep"] = (
                torch.ones(cov.shape[0], dtype=torch.bool) if keep is None else keep
            ).numpy()
            OUT[f"{key}/whiten"], OUT[f"{key}/unwhiten"] = (
                basis.whiten.numpy(),
                basis.unwhiten.numpy(),
            )
            OUT[f"{key}/condition"] = np.array(basis.condition)
    w = coil_basis.zca_whitener(scan)[0]
    k = cplx(3, 8, 12, 10)
    OUT["whiten/w"], OUT["whiten/k"] = w.numpy(), k.numpy()
    OUT["whiten/out"] = coil_basis.whiten_coils(k, w).numpy()
    OUT["whiten/out_pairs"] = coil_basis.whiten_coils(interleave(k), w).numpy()


def compression_cases():
    s, c, h, w = 2, 16, 16, 12
    energies = [10.0 / (1.6**j) for j in range(10)]
    x = low_rank(s, c, h * w, energies, 0.05).reshape(s, c, h, w)
    OUT["compress/x"] = x.numpy()
    for solver in ("svd", "eigh"):
        for lines in (None, 12):
            key = f"compress/{solver}/{lines}"
            bases = coil_compression.fit_svd_bases(x, 6, lines, solver=solver)
            OUT[f"{key}/bases"] = bases.numpy()
            OUT[f"{key}/out"] = coil_compression.apply_svd_bases(x, bases).numpy()
    bases = coil_compression.fit_svd_bases(interleave(x), 6, None, solver="svd")
    OUT["compress/pairs/bases"] = bases.numpy()
    OUT["compress/pairs/out"] = coil_compression.apply_svd_bases(interleave(x), bases).numpy()
    deficient = low_rank(2, 8, 64, [3.0, 1.0], 0.0).reshape(2, 8, 8, 8)
    OUT["compress/deficient/x"] = deficient.numpy()
    OUT["compress/deficient/bases"] = coil_compression.fit_svd_bases(deficient, 4).numpy()


def covariance_cases():
    a = cplx(2, 4, 16, 12)
    mask = torch.rand(16, 12, generator=G) < 0.6
    OUT["cov/x"], OUT["cov/mask"] = a.to(torch.complex128).numpy(), mask.numpy()
    OUT["cov/out"] = m4raw_noise._coil_covariance(a.to(torch.complex128), mask).numpy()


if __name__ == "__main__":
    eigh_cases()
    zca_cases()
    compression_cases()
    covariance_cases()
    OUT["meta/versions"] = np.array(f"torch {torch.__version__}, numpy {np.__version__}")
    np.savez_compressed(HERE / "linalg_golden.npz", **OUT)
    print(f"wrote {len(OUT)} arrays to {HERE / 'linalg_golden.npz'}")
