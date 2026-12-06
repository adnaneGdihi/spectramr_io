"""Every ported op, on a call large enough that its parallel paths run (above ``PAR_MIN_BYTES`` =
1 MiB and ten 16 Ki chunks), returns the same bytes at one and at four threads.

The small-input digests elsewhere compare two serial runs; this file is the one that reaches the
threaded code.
"""

from __future__ import annotations

import numpy as np
import pytest
from _degrade_inputs import VOXEL_AXES

native = pytest.importorskip("spectramr_native")

RNG = np.random.default_rng(2026)
SHAPE = (2, 4, 128, 160)
BIG = (RNG.standard_normal(SHAPE) + 1j * RNG.standard_normal(SHAPE)).astype(np.complex64)
PLANE = RNG.uniform(0.2, 1.0, (SHAPE[0], 1, *SHAPE[2:])).astype(np.float32)
QMAPS = {"qmaps.t1": 2500.0 * PLANE, "qmaps.t2": 250.0 * PLANE, "qmaps.pd": PLANE}
#: Subject inputs an op cannot run without (the voxel ops take ``voxel_mm=None``).
INPUTS = {"field_contrast": QMAPS, "imperfect_inversion": QMAPS}
#: Options an op needs to run at all, or to stay cheap at this size.
OPTS = {
    "imperfect_inversion": {"ti_ms": 600.0},
    "cs_recon_artifacts": {"iterations": 2},
    "correlated_coil_noise": {"n_coils": SHAPE[1]},
}
POOLED = ("gaussian_noise", "rician_noise", "contrast")


def ported():
    return sorted((s, a) for s, a, st in native.degrade_table() if st.startswith("ported"))


def run(source, axis, x, threads):
    inputs = dict(INPUTS.get(axis, {}))
    if axis in VOXEL_AXES:
        inputs["voxel_mm"] = None
    out = np.empty_like(x)
    native.degrade_into(
        source,
        axis,
        x,
        out,
        0.6,
        7,
        threads=threads,
        options=OPTS.get(axis),
        inputs=inputs or None,
        pool="call" if axis in POOLED else None,
    )
    return out


@pytest.mark.parametrize("source, axis", ported())
@pytest.mark.parametrize("real", [False, True])
def test_a_parallel_sized_call_is_the_same_bytes_at_one_and_four_threads(source, axis, real):
    x = np.abs(BIG) if real else BIG
    one = run(source, axis, x, 1)
    assert one.tobytes() == run(source, axis, x, 4).tobytes()


def test_a_twin_chain_is_the_same_bytes_at_one_and_four_threads():
    chain = [
        "b0_distortion", "magic_angle", "b1", "b0", "eddy_current", "spike_noise", "rf_zipper",
        "undersampling", "rf_crosstalk",
    ]  # fmt: skip

    def chained(threads):
        out = np.empty_like(BIG)
        native.degrade_into("twin_native", "motion", BIG, out, 0.6, 7, threads=threads, chain=chain)
        return out

    assert chained(1).tobytes() == chained(4).tobytes()
