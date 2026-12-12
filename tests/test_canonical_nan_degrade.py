"""The canonical-NaN gate over every ported degrade op (``degrade_table``), CPU only.

Each op runs on a complex64 and a float32 input with ``seed_specials`` planted (payload NaNs of
both signs, a signalling NaN, both infinities) at theta 0.6. A computed NaN must be ``f32::NAN``
(0x7fc00000, per part of a complex value); an op listed in ``MOVES`` may instead write only NaN
bytes some input lane holds, so a move that starts computing turns red. An op that refuses both
inputs (an input it needs that the gate does not build) is skipped with its error.
"""

from __future__ import annotations

import numpy as np
import pytest
from _degrade_inputs import with_voxel
from _device_parity import seed_specials

nat = pytest.importorskip("spectramr_io")

CANON = 0x7FC00000
SEED, THETA, SHAPE = 20261210, 0.6, (1, 2, 24, 20)
# coil_dropout keeps its live coil planes as they came in; only the dead ones are computed.
MOVES: frozenset[str] = frozenset({"coil_dropout"})
OPS = [(s, n) for s, n, st in nat.degrade_table() if st == "ported"]


def _kwargs(name: str) -> dict:
    """The inputs an op needs beyond ``x``: the pool of a pooled statistic, quantitative maps."""
    t1 = np.full((SHAPE[0], 1, *SHAPE[2:]), 800.0, np.float32)
    maps = {"qmaps.t1": t1, "qmaps.t2": t1 / 10, "qmaps.pd": t1 / 800}
    kw = {
        "imperfect_inversion": {"options": {"ti_ms": 600.0}, "inputs": {"voxel_mm": None, **maps}},
        "field_contrast": {"inputs": maps},
    }.get(name, {})
    return with_voxel(name, kw)


def _input(dtype: str) -> np.ndarray:
    rng = np.random.default_rng(7)
    x = rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE)
    x = x.astype(np.complex64) if dtype == "complex64" else np.abs(x).astype(np.float32)
    return seed_specials(x)


def _lanes(a: np.ndarray) -> np.ndarray:
    f = a.view(np.float32) if np.iscomplexobj(a) else a
    return f.reshape(-1)


@pytest.mark.parametrize(("source", "name"), OPS, ids=[f"{s}:{n}" for s, n in OPS])
def test_every_computed_nan_is_canonical(source, name) -> None:
    ran, refusals, bad = 0, [], []
    for dtype in ("complex64", "float32"):
        x = _input(dtype)
        out = np.empty_like(x)
        kw = _kwargs(name)
        try:
            try:
                nat.degrade_into(source, name, x, out, THETA, SEED, **kw)
            except ValueError as e:
                if "pools a statistic" not in str(e):
                    raise
                nat.degrade_into(source, name, x, out, THETA, SEED, pool="call", **kw)
        except (ValueError, TypeError, RuntimeError) as e:
            refusals.append(f"{dtype}: {e}")
            continue
        ran += 1
        f = _lanes(out)
        b = f.view(np.uint32)
        nan = np.isnan(f)
        if name in MOVES:
            held = set(np.unique(_lanes(x).view(np.uint32)[np.isnan(_lanes(x))]).tolist())
            odd = set(np.unique(b[nan]).tolist()) - held - {CANON}
        else:
            odd = set(np.unique(b[nan & (b != CANON)]).tolist())
        if odd:
            bad.append(f"{dtype}: {int(nan.sum())} NaN lanes, bytes {sorted(map(hex, odd))[:4]}")
    if not ran:
        pytest.skip("; ".join(refusals)[:300])
    assert not bad, f"{source}:{name}: " + "; ".join(bad)
