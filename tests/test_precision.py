"""The precision plan, the casts and the float16 pair encoding against their owners, bitwise.

Goldens: ``goldens/gen_precision_goldens.py`` (``data/precision.py`` and
``data/collation/device_lift.py`` at integration commit acf1e1b89f). The casts include every
float16 halfway point class, so the float64 -> float16 double rounding through float32 that
torch performs (and numpy does not) is exercised.
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

GOLDENS = Path(__file__).parent / "goldens"


def _bits_equal(got, want):
    assert got.dtype == want.dtype and got.shape == want.shape
    nan = np.isnan(want)
    assert np.array_equal(np.isnan(got), nan)
    assert got[~nan].tobytes() == want[~nan].tobytes()


def test_the_plan_answers_like_precision_plan_for_every_mode_and_dtype():
    rows = defaultdict(dict)
    with open(GOLDENS / "precision_table.tsv", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows[(r["mode"], r["compute"])][(r["dtype"], r["field"])] = r["value"]
    assert len(rows) == 12
    for (mode, compute), want in rows.items():
        t = native.precision_table(mode, None if compute == "-" else compute)
        got = {("-", k): str(v) for k, v in t["provenance"].items()}
        got[("-", "casts_down_at_entry")] = str(t["casts_down_at_entry"])
        for d, row in t["dtypes"].items():
            got.update({(d, k): v for k, v in row.items()})
        assert got == want, (mode, compute)


def test_casts_match_tensor_to_bitwise():
    with np.load(GOLDENS / "precision_casts.npz") as z:
        g = {k: z[k] for k in z.files}
    n = 0
    for key, want in g.items():
        if key.startswith("src/"):
            continue
        src = g[f"src/{key.split('->')[0]}"]
        out = np.empty_like(want)
        native.cast_into(src, out)
        _bits_equal(out, want)
        n += 1
    assert n == 6 * 3 + 4
    f64 = g["src/float64"]
    assert not np.array_equal(
        f64.astype(np.float16), g["float64->float16"], equal_nan=True
    )  # numpy differs


def test_pairs_match_hold_and_rebuild():
    with np.load(GOLDENS / "precision_pairs.npz") as z:
        g = {k: z[k] for k in z.files}
    for i in range(3):
        z, held = g[f"{i}/z"], g[f"{i}/held"]
        out = np.empty_like(held)
        native.hold_as_pair_into(z, out)
        _bits_equal(out, held)
        for c, dt in (("float32", np.complex64), ("float64", np.complex128)):
            want = g[f"{i}/rebuilt_{c}"]
            back = np.empty((1, *want.shape), dt)
            native.rebuild_from_pair_into(held[None], back)
            _bits_equal(back[0], want)


def test_paired_keys_and_refusals():
    assert native.PAIR_MARKER == "held_complex_pairs"
    assert native.paired_keys(["target,input", "input,target,"]) == ["input", "target"]
    with pytest.raises(ValueError):
        native.paired_keys([])
    with pytest.raises(ValueError, match="disagree"):
        native.paired_keys(["input", "target"])
    with pytest.raises(TypeError):
        native.cast_into(np.zeros(3, np.complex64), np.zeros(3, np.float32))  # complex -> real
    with pytest.raises(TypeError):
        native.hold_as_pair_into(np.zeros((2, 3), np.float32), np.zeros((4, 3), np.float16))
    with pytest.raises(ValueError):
        native.hold_as_pair_into(np.zeros((2, 3), np.complex64), np.zeros((2, 3), np.float16))
    with pytest.raises(ValueError):
        native.rebuild_from_pair_into(
            np.zeros((1, 3, 2), np.float16), np.zeros((1, 1, 2), np.complex64)
        )
    with pytest.raises(ValueError):
        native.precision_table("quad")
