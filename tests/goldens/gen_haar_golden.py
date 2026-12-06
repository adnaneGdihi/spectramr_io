"""Write ``haar_golden.tsv``: ``recon_cs.haar_transform`` over ``(H, W)`` for ``kernels/haar.rs``.

Run from the repository root: ``PYTHONPATH=src python native/tests/goldens/gen_haar_golden.py``.
Each row is one plane: ``kind h w levels`` (``kind`` is ``real`` or ``complex``), then three blocks
of float32 bits separated by ``|``: the input, its forward transform, and the inverse transform of
that forward transform. Complex values are written ``re im`` interleaved.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spectramr.infrastructure.physics.degradations.catalogue.recon_cs import haar_transform

OUT = Path(__file__).parent / "haar_golden.tsv"


def bits(t: torch.Tensor) -> list[str]:
    a = torch.view_as_real(t).numpy() if t.is_complex() else t.numpy()
    return [f"{v:08x}" for v in np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).ravel()]


def main() -> None:
    rng = np.random.default_rng(66)
    rows = []
    for h, w, levels in [
        (2, 2, 1),
        (8, 8, 1),
        (8, 8, 3),
        (16, 12, 2),
        (4, 24, 2),
        (12, 4, 2),
        (32, 32, 4),
    ]:
        for kind in ("real", "complex"):
            x = rng.standard_normal((h, w)) * 10.0 ** rng.uniform(-3, 3, (h, w))
            if kind == "complex":
                x = x + 1j * rng.standard_normal((h, w))
            t = torch.from_numpy(x.astype(np.complex64 if kind == "complex" else np.float32))
            fwd = haar_transform(t, (-2, -1), levels)
            inv = haar_transform(fwd, (-2, -1), levels, inverse=True)
            blocks = [" ".join(bits(b)) for b in (t, fwd, inv)]
            rows.append("\t".join([kind, str(h), str(w), str(levels), *blocks]))
    OUT.write_text(f"# torch {torch.__version__}\n" + "\n".join(rows) + "\n")
    print(OUT, len(rows), "rows")


if __name__ == "__main__":
    main()
