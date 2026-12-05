"""Write ``coils_golden.npz`` for ``test_coils.py`` from the Python coil owners.

Run from the repository root: ``PYTHONPATH=src python native/tests/goldens/gen_coils_golden.py``.
The owners' random draws are recorded by wrapping the torch calls they make (``torch.rand``,
``torch.randint``, ``torch.randperm`` for ``CoilDropout``; ``per_sample_rand`` and
``acquisition_ranks`` for D50), so the native kernels can be given the same draws.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import torch
from spectramr.data.backend import tio
from spectramr.data.transforms.coil_subset import CoilDropout, CoilSubset
from spectramr.data.transforms.kspace_coil_transforms import CoilCombineTransform
from spectramr.infrastructure.physics import coil_basis, coil_sensitivity
from spectramr.infrastructure.physics.degradations.catalogue import receive_adc
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

HERE = Path(__file__).parent
G = torch.Generator().manual_seed(11)
OUT: dict[str, np.ndarray] = {}


def cplx(*shape):
    return torch.complex(torch.randn(*shape, generator=G), torch.randn(*shape, generator=G))


def planted(x):
    """Signed zeros, an infinity and a NaN in coils 0 and 1, so the zero rules show."""
    flat = x.view(-1)
    flat[0] = complex(-0.0, -0.0)
    flat[1] = complex(float("inf"), 1.0)
    flat[x[0].numel() + 2] = complex(float("nan"), 2.0)
    flat[x[0].numel() + 3] = complex(-2.0, -0.0)
    return x


@contextlib.contextmanager
def recorded(module, names, log):
    saved = {n: getattr(module, n) for n in names}

    def wrap(n):
        def f(*a, **k):
            r = saved[n](*a, **k)
            log.append((n, r.clone() if isinstance(r, torch.Tensor) else r))
            return r

        return f

    for n in names:
        setattr(module, n, wrap(n))
    try:
        yield
    finally:
        for n, f in saved.items():
            setattr(module, n, f)


def subject(c, magnitude_only=False):
    inp = planted(cplx(c, 10, 8, 2))
    target = torch.randn(2 * c, 10, 8, 2, generator=G)
    maps = cplx(c, 10, 8, 2)
    cov = (cplx(c, c) @ cplx(c, c).conj().T).to(torch.complex64)
    images = {
        "input": tio.ScalarImage(tensor=inp.clone()),
        "target": tio.ScalarImage(tensor=target.clone()),
    }
    if magnitude_only:
        images["sensitivity"] = tio.ScalarImage(tensor=maps.abs())
    else:
        images["sensitivity_complex"] = tio.ScalarImage(tensor=maps.clone())
    s = tio.Subject(**images, noise_covariance=cov.clone())
    return s, {
        "input": inp,
        "target": target,
        "maps": maps.abs() if magnitude_only else maps,
        "cov": cov,
    }


def store(name, raw, out):
    for k, v in raw.items():
        OUT[f"{name}/in/{k}"] = v.numpy()
    for k in ("input", "target", "sensitivity_complex", "sensitivity"):
        if k in out:
            OUT[f"{name}/out/{k}"] = out[k].data.numpy()
    OUT[f"{name}/out/cov"] = out["noise_covariance"].numpy()
    OUT[f"{name}/out/keep"] = out["coil_keep"].numpy()


def dropout_cases():
    for name, seed, mag in (
        ("dropout_fired", 1, False),
        ("dropout_magnitude", 4, True),
        ("dropout_idle", 2, False),
    ):
        torch.manual_seed(seed)
        s, raw = subject(6, magnitude_only=mag)
        log: list = []
        prob = 0.0 if name == "dropout_idle" else 0.95
        with recorded(torch, ("rand", "randint", "randperm"), log):
            out = CoilDropout(probability=prob, min_coils=2).apply_transform(s)
        d = dict(log)
        fired = float(d["rand"]) < prob
        OUT[f"{name}/draws"] = np.array([int(fired), int(d.get("randint", 0))], np.int64)
        OUT[f"{name}/perm"] = d["randperm"].numpy() if "randperm" in d else np.zeros(0, np.int64)
        store(name, raw, out)
    s, raw = subject(5)
    store("subset", raw, CoilSubset(keep=[0, 2, 3], reference="subset").apply_transform(s))


def d50_cases():
    for mode in ("full", "partial"):
        x = planted(cplx(3, 6, 16, 12))
        log: list = []
        with recorded(receive_adc, ("per_sample_rand", "acquisition_ranks"), log):
            y = receive_adc.coil_dropout_2d(x.clone(), 0.7, seed=5, mode=mode)
        d = dict(log)
        OUT[f"d50_{mode}/x"] = x.numpy()
        OUT[f"d50_{mode}/u"] = d["per_sample_rand"].numpy()
        if mode == "partial":
            OUT[f"d50_{mode}/rank"] = d["acquisition_ranks"][0].numpy()
        OUT[f"d50_{mode}/out"] = y.numpy()


def combine_cases():
    k = cplx(8, 16, 12, 2)
    k[0, 0, 0, 0] = complex(-0.0, 0.0)
    images = ifft2c(k.permute(0, 3, 1, 2))
    maps = coil_basis.unit_coil_rss(cplx(8, 2, 16, 12), coil_dim=0)
    OUT["combine/kspace"] = k.numpy()
    OUT["combine/images"] = images.numpy()
    OUT["combine/maps"] = maps.numpy()
    # The owner's image-domain steps, each the expression its method evaluates.
    OUT["combine/step_rss"] = torch.sqrt(
        torch.sum(torch.abs(images) ** 2, dim=0, keepdim=True)
    ).numpy()
    OUT["combine/step_per_channel_re"] = torch.sqrt(
        torch.sum(images.real**2, dim=0, keepdim=True)
    ).numpy()
    OUT["combine/step_per_channel_im"] = torch.sqrt(
        torch.sum(images.imag**2, dim=0, keepdim=True)
    ).numpy()
    num = torch.sum(maps.conj() * images, dim=0, keepdim=True)
    den = torch.sum(torch.abs(maps) ** 2, dim=0, keepdim=True) + 1e-8
    OUT["combine/step_sense"] = (num / den).numpy()
    t = CoilCombineTransform
    OUT["combine/rss"] = t(method="rss")._rss_combine(k).numpy()
    OUT["combine/rss_image"] = t(method="rss_image")._rss_image_combine(k).numpy()
    OUT["combine/rss_image_g2"] = (
        t(method="rss_image", channel_groups=2)._rss_image_combine(k).numpy()
    )
    OUT["combine/rss_per_channel"] = t(method="rss_per_channel")._rss_per_channel_combine(k).numpy()
    sens = maps.permute(0, 2, 3, 1).contiguous()
    OUT["combine/sense"] = t(method="sense")._sense_combine(k, sens).numpy()
    for dt in (torch.complex64, torch.complex128, torch.float32):
        m = cplx(6, 9, 7, 2).to(dt) if dt.is_complex else torch.randn(6, 9, 7, 2, generator=G)
        OUT[f"unit/{dt}/in"] = m.numpy()
        OUT[f"unit/{dt}/out"] = coil_basis.unit_coil_rss(m, coil_dim=0).numpy()


def espirit_cases():
    """Smooth coil profiles on an ellipse with background, plus noise: the maps' support edge is soft."""
    c, h, w = 6, 40, 36
    y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    obj = ((x / 0.7) ** 2 + (y / 0.8) ** 2 < 1).to(torch.complex64) * (1 + 0.3 * torch.cos(3 * x))
    ang = torch.arange(c) * 2 * torch.pi / c
    prof = torch.exp(
        -(
            (x - 0.9 * torch.cos(ang)[:, None, None]) ** 2
            + (y - 0.9 * torch.sin(ang)[:, None, None]) ** 2
        )
    )
    maps = prof * torch.exp(1j * (ang[:, None, None] + 0.5 * x))
    k = fft2c((maps * obj).to(torch.complex64)) + 0.002 * cplx(c, h, w)
    k = k[None].contiguous()
    rows, cols = coil_sensitivity.espirit_acs_window(h, w, 24)
    OUT["espirit/kspace"] = k.numpy()
    OUT["espirit/window"] = np.array([rows.start, rows.stop, cols.start, cols.stop])
    for name, kw in (
        ("default", {}),
        ("keep8", {"max_n_keep": 8, "eigen_threshold": 0.9, "phase_ref_coil": 2}),
    ):
        OUT[f"espirit/{name}"] = coil_sensitivity.estimate_csm_espirit(k, c, **kw).numpy()


if __name__ == "__main__":
    dropout_cases()
    d50_cases()
    combine_cases()
    espirit_cases()
    OUT["meta/versions"] = np.array(f"torch {torch.__version__}, numpy {np.__version__}")
    np.savez_compressed(HERE / "coils_golden.npz", **OUT)
    print(f"wrote {len(OUT)} arrays to {HERE / 'coils_golden.npz'}")
