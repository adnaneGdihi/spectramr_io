"""Rebuild ``inputs.npz``, ``outputs.npz`` and ``manifest.json`` from M4Raw and third-party references.

    OMP_NUM_THREADS=4 python tests/goldens/solvers/make_goldens.py [--out DIR]

Needs h5py, sigpy, pywt, scipy and fastmri. ``$SPECTRAMR_DATABASES`` overrides the dataset root.
Every golden is checked by a second route before it is written; a failed check raises. The BART
stage (``_bart.py``) runs last, when ``$BART_TOOLBOX_PATH/bart`` exists.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "4")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _bart
import _grappa as grappa
import _methods_linear as linear
import _methods_other as other
import _methods_prox as prox
import numpy as np
from _inputs import build_inputs, versions

BUILDERS = (
    linear.zero_filled,
    linear.cg_sense,
    linear.tikhonov,
    linear.unfold_and_norm,
    prox.l1_methods,
    prox.wavelet_transform,
    prox.tv,
    grappa.grappa,
    prox.stack_methods,
    other.subspace,
    other.nufft,
)


class Book:
    """Collects the arrays and one manifest row per golden."""

    def __init__(self):
        self.arrays, self.rows = {}, {}

    def add(self, key, *, reference, tolerance, checks, array=None, **fields):
        if array is not None:
            single = np.complex64 if np.iscomplexobj(array) else np.float32
            self.arrays[key] = np.ascontiguousarray(array, single)
        row = dict(reference=reference, tolerance=tolerance, **fields, checks=checks)
        self.rows[key] = row
        print(key, json.dumps(checks), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    inputs = build_inputs()
    book = Book()
    for build in BUILDERS:
        build(inputs, book)
    np.savez_compressed(out / "inputs.npz", **inputs)
    np.savez_compressed(out / "outputs.npz", **book.arrays)
    manifest = {"versions": versions(), "goldens": book.rows}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    _bart.run(out, inputs, book.arrays, book.rows)


if __name__ == "__main__":
    main()
