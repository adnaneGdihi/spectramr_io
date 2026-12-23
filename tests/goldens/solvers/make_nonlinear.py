"""Rebuild ``nonlinear.npz``: third-party images for plausibility checks of ``enlive`` and ``jsense``.

    python tests/goldens/solvers/make_nonlinear.py

``enlive`` is BART ``nlinv -m 2 -i 8 -S`` (needs ``$BART_TOOLBOX_PATH``); ``jsense`` is the CG-SENSE
image, times the maps' root-sum-of-squares, of sigpy's ``JsenseRecon`` maps. Both read the golden
slice of ``inputs.npz`` with ``mask_grappa_r2``, at the tools' default settings. BART's second map
set stays empty on this slice (norm 1e-7), so the ``enlive`` entry is in effect its ``nlinv``.
"""

from pathlib import Path

import numpy as np
import sigpy.mri as mr
from _bart import _ksp, _run, binary

HERE = Path(__file__).resolve().parent


def main():
    d = np.load(HERE / "inputs.npz")
    mask = d["mask_grappa_r2"].astype(np.float32)
    y = d["kspace"] * mask
    weights = np.broadcast_to(mask, y.shape[-2:]).astype(np.float32)

    if binary() is None or not binary().is_file():
        raise SystemExit("$BART_TOOLBOX_PATH/bart does not exist")
    enlive = _run("nlinv -m 2 -i 8 -S", _ksp(y))

    maps = mr.app.JsenseRecon(y, weights=weights, ksp_calib_width=24, show_pbar=False).run()
    image = mr.app.SenseRecon(y, maps, weights=weights, lamda=0, max_iter=30, show_pbar=False).run()
    jsense = np.abs(image) * np.sqrt((np.abs(maps) ** 2).sum(0))

    np.savez_compressed(
        HERE / "nonlinear.npz",
        enlive_grappa_r2=np.ascontiguousarray(enlive, np.complex64),
        jsense_grappa_r2=np.ascontiguousarray(jsense, np.float32),
    )


if __name__ == "__main__":
    main()
