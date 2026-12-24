"""Write ``masks_static_golden.npz``: ``MaskGenerator().generate_mask`` for ``radial`` (with and
without ``golden_angle``) and ``spiral`` over planes and accelerations.

Run: ``PYTHONPATH=<gan_mri dev src> python tests/goldens/gen_masks_golden_static.py``.
Keys ``{i}_kind``, ``{i}_golden`` (0/1), ``{i}_shape``, ``{i}_R``, ``{i}_mask`` (uint8 ``(H, W)``);
a request the owner raises on is ``{i}_error`` with its exception name and no mask.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from spectramr.infrastructure.physics.sampling import MaskGenerator

HERE = Path(__file__).parent
SHAPES = [(33, 40), (64, 64), (48, 32)]
ACCEL = [1.0, 1.5, 2.0, 3.7, 8.0, 100.0]
CASES = [("radial", False), ("radial", True), ("spiral", False)]


def main() -> None:
    payload: dict[str, np.ndarray] = {}
    i = 0
    for kind, golden in CASES:
        for shape in SHAPES:
            for r in ACCEL:
                kw = {"golden_angle": True} if golden else {}
                payload[f"{i}_kind"] = np.array(kind)
                payload[f"{i}_golden"] = np.array(int(golden))
                payload[f"{i}_shape"] = np.array(shape)
                payload[f"{i}_R"] = np.array(r)
                try:
                    m = MaskGenerator().generate_mask(kind, shape, r, **kw)
                    payload[f"{i}_mask"] = m.numpy().astype(np.uint8)
                except Exception as e:  # the owner's refusal is part of the contract
                    payload[f"{i}_error"] = np.array(type(e).__name__)
                i += 1
    np.savez_compressed(HERE / "masks_static_golden.npz", **payload)
    print(f"wrote {i} static cases, {sum(k.endswith('_error') for k in payload)} refused")


if __name__ == "__main__":
    main()
