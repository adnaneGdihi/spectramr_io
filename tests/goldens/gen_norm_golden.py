"""Write ``norm_golden.npz`` for ``test_norm.py`` from the Python normalization owners.

Run from the repository root: ``PYTHONPATH=src python native/tests/goldens/gen_norm_golden.py``.
Each case ``{i}`` stores ``op`` (the native function), ``x``, ``kw`` (JSON keyword arguments for
the native call), ``out`` (the owner's output, absent for scale-only cases) and ``stat`` (the
owner's returned statistics as float64).
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import torch
from spectramr.data.normalization import image_math, kspace_log, kspace_scale

HERE = Path(__file__).parent
G = torch.Generator().manual_seed(5)


def _real(*shape, dtype=torch.float32):
    return (torch.randn(*shape, generator=G, dtype=torch.float64) * 3 + 1).to(dtype)


def _complex(*shape):
    return torch.complex(_real(*shape), _real(*shape))


def _stat(*v):
    return np.asarray([float(t) for t in v], np.float64)


def cases():
    for dt in (torch.float32, torch.float64):
        x = _real(4, 12, 10, dtype=dt)
        out, (m, s) = image_math.normalize_zscore(x)
        yield "zscore_into", x, {"eps": 1e-8}, out, _stat(m, s)
        out, (lo, hi) = image_math.normalize_minmax(x, out_range=(-1.0, 2.0))
        yield "minmax_into", x, {"out_range": [-1.0, 2.0]}, out, _stat(lo, hi)
    flat = torch.full((3, 5), 2.5)
    yield "minmax_into", flat, {}, image_math.normalize_minmax(flat)[0], _stat(2.5, 2.5)
    a = _real(3, 12, 10).abs()
    for kw in ({}, {"out_range": (-1.0, 1.0)}, {"clamp": False, "min_scale": 50.0}):
        out, s = image_math.normalize_percentile(a, **kw)
        yield "percentile_into", a, kw, out, _stat(s)
    # compute_magnitude pairs any real (2c, h, w) as Re/Im, a real magnitude image included.
    a = _real(4, 12, 10).abs()
    out, s = image_math.normalize_percentile(a)
    yield "percentile_into", a, {"pairs": (2, 120)}, out, _stat(s)
    out, s = image_math.normalize_percentile(a)
    yield (
        "kspace_denormalize_into",
        out,
        {"scale": float(s)},
        image_math.denormalize_percentile(out, s),
        (_stat(s)),
    )
    m = _real(3, 12, 10).abs()
    yield "unary_into", m, {"op": "log1p"}, kspace_log.compress_magnitude_log(m), _stat()
    big = m * 20
    yield "decompress_magnitude", big, {}, kspace_log.decompress_magnitude_log(big), _stat()
    z = _complex(3, 12, 10)
    out, s = image_math.normalize_percentile(z, percentile=0.95, clamp=False)
    yield "percentile_into", z, {"percentile": 0.95, "clamp": False}, out, _stat(s)
    st = _real(2, 12, 10)
    out, s = image_math.normalize_percentile(st)
    yield "percentile_into", st, {"pairs": (1, 120)}, out, _stat(s)
    for log in (False, True):
        out, s = kspace_scale.normalize_kspace_robust(z, log_scaling=log)
        yield "kspace_normalize_into", z, {"log_scaling": log}, out, _stat(s)
        yield (
            "kspace_denormalize_into",
            out,
            {"scale": float(s), "log_scaling": log},
            (kspace_scale.denormalize_kspace_robust(out, s, log_scaling=log)),
            _stat(s),
        )
        il = _real(6, 12, 10)
        out, s = kspace_scale.normalize_kspace_robust(il, log_scaling=log)
        yield "kspace_normalize_into", il, {"log_scaling": log, "pairs": (3, 120)}, out, _stat(s)
        yield (
            "kspace_denormalize_into",
            out,
            {
                "scale": float(s),
                "log_scaling": log,
                "pairs": (3, 120),
            },
            kspace_scale.denormalize_kspace_robust(out, s, log_scaling=log),
            _stat(s),
        )
    for h, w in ((12, 10), (25, 31)):
        k = _complex(3, h, w)
        for cf, pe in ((0.08, -1), (0.1, -2)):
            spec = types.SimpleNamespace(
                eps=1e-8,
                percentile=0.95,
                log_scaling=True,
                center_fraction=cf,
                phase_encode_axis=pe,
            )
            kw = {"percentile": 0.95, "center_fraction": cf}
            yield (
                "kspace_scale",
                k,
                kw | {"domain": "kspace", "log_scaling": True},
                None,
                (_stat(kspace_scale._kspace_patch_scale(spec, k, 0))),
            )
            k4 = k.unsqueeze(1)
            yield (
                "kspace_scale",
                k4,
                kw | {"domain": "image"},
                None,
                _stat(kspace_scale._image_scale(spec, k, 0)),
            )
            yield (
                "kspace_scale",
                k4,
                kw | {"domain": "acs", "phase_encode_axis": pe},
                None,
                (_stat(kspace_scale._acs_scale(spec, k, 0))),
            )
            yield (
                "kspace_scale",
                k4,
                kw | {"domain": "acs_window"},
                None,
                (_stat(kspace_scale._acs_window_scale(spec, k, 0))),
            )
    # Interleaved real input: the owner's patch narrows dims (1, 2) of a (c, 1, h, w) magnitude.
    il = _real(6, 12, 10)
    spec = types.SimpleNamespace(eps=1e-8, percentile=0.95, log_scaling=True, center_fraction=0.25)
    kw = {"domain": "kspace", "percentile": 0.95, "center_fraction": 0.25, "log_scaling": True}
    kw |= {"pairs": (3, 120), "magnitude_shape": [3, 1, 12, 10]}
    yield "kspace_scale", il, kw, None, _stat(kspace_scale._kspace_patch_scale(spec, il, 0))


def main() -> None:
    payload: dict[str, np.ndarray] = {}
    n = 0
    for n, (op, x, kw, out, stat) in enumerate(cases()):
        payload[f"{n}_op"] = np.asarray(op)
        payload[f"{n}_x"] = x.numpy()
        payload[f"{n}_kw"] = np.asarray(json.dumps(kw))
        payload[f"{n}_stat"] = stat
        if out is not None:
            payload[f"{n}_out"] = out.numpy()
    np.savez_compressed(HERE / "norm_golden.npz", **payload)
    print("wrote", n + 1, "normalization cases")


if __name__ == "__main__":
    main()
