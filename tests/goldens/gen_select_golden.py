"""Write the selection goldens the native kernels are tested against (``test_select.py``).

Run from the repository root: ``PYTHONPATH=src python native/tests/goldens/gen_select_golden.py``.

``select_golden.npz``, one case ``i`` per input ``{i}_x`` (float32 or float64):

- ``{i}_q`` and ``{i}_torch``: ``core/quantile.py::robust_quantile(x, q, max_elems=m)`` per q,
  with ``{i}_max`` = m (a small m exercises the stride decimation);
- ``{i}_p`` and ``{i}_numpy``: ``np.percentile(x, tuple(p))`` as ``RescaleIntensity`` calls it,
  float64 (the owner's call, ``data/volumes/rescale.py``).

Sizes straddle the owner's 4096-element fast-path threshold, and the data include ties,
infinities (numpy's rank rule turns an infinite maximum into NaN) and NaN.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spectramr.core.quantile import QUANTILE_MAX_ELEMS, robust_quantile

HERE = Path(__file__).parent
RNG = np.random.default_rng(20261205)
QS = [0.0, 0.005, 0.01, 0.25, 0.5, 0.9, 0.99, 0.995, 0.999, 1.0]
PS = [0.0, 0.5, 1.0, 2.5, 50.0, 95.0, 99.0, 99.5, 100.0]


def _inputs():
    yield RNG.standard_normal(1).astype(np.float32), QUANTILE_MAX_ELEMS
    yield RNG.standard_normal(7).astype(np.float32), QUANTILE_MAX_ELEMS
    yield RNG.standard_normal(4095).astype(np.float32), QUANTILE_MAX_ELEMS
    yield (RNG.gamma(2.0, 3.0, 20_000) ** 2).astype(np.float32), QUANTILE_MAX_ELEMS
    yield RNG.integers(0, 50, 9_001).astype(np.float32), QUANTILE_MAX_ELEMS  # heavy ties
    yield RNG.standard_normal(12_345).astype(np.float64), QUANTILE_MAX_ELEMS
    yield RNG.random(10_007).astype(np.float32) * 1e4, 1_000  # stride 11
    x = RNG.standard_normal(5_000).astype(np.float32)
    x[[3, 77]] = np.inf
    x[9] = -np.inf
    yield x, QUANTILE_MAX_ELEMS
    x = RNG.standard_normal(4_500).astype(np.float32)
    x[100] = np.nan
    yield x, QUANTILE_MAX_ELEMS


def main() -> None:
    payload: dict[str, np.ndarray] = {}
    for i, (x, m) in enumerate(_inputs()):
        t = torch.from_numpy(x)
        torch_q = [robust_quantile(t, q, max_elems=m).item() for q in QS]
        numpy_p = np.percentile(x.copy(), tuple(PS))
        payload |= {
            f"{i}_x": x,
            f"{i}_max": np.int64(m),
            f"{i}_q": np.asarray(QS),
            f"{i}_torch": np.asarray(torch_q, dtype=x.dtype),
            f"{i}_p": np.asarray(PS),
            f"{i}_numpy": np.asarray(numpy_p, dtype=np.float64),
        }
    np.savez_compressed(HERE / "select_golden.npz", **payload)
    print(f"wrote {len(payload) // 6} cases, torch {torch.__version__}, numpy {np.__version__}")


if __name__ == "__main__":
    main()
