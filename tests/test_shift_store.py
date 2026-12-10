"""The NEX shift store writer (core/shift_store.rs): byte parity with the Python writer it
replaced, and the planted violations it refuses (wrong shape, wrong dtype, a stored group
rewritten in place).

The oracle is the retired writer's own expression, ``json.dumps({**header, "groups": {sorted}})``
over ``[list(s) for s in v]``, kept here so the bytes stay pinned after its deletion.
"""

import json
import math

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

_HEADER = {"format": 1, "registration_slices": 4, "upsample": 50}


def _oracle(groups: dict) -> bytes:
    payload = {**_HEADER, "groups": {k: [list(s) for s in v] for k, v in sorted(groups.items())}}
    return json.dumps(payload).encode()


def _write(root, groups: dict):
    return native.write_shift_groups(
        root, [(k, np.asarray(v, dtype=np.float64)) for k, v in groups.items()]
    )


def _random_shifts(rng, n):
    """Shifts across the float range repr writes positionally and in exponent form."""
    exp = rng.integers(-320, 306, size=(n, 2)).astype(np.float64)
    out = rng.standard_normal((n, 2)) * 10.0**exp
    out[0] = (0.0, -0.0)
    return [tuple(map(float, r)) for r in out]


def test_the_bytes_are_the_python_writers_on_synthetic_groups(tmp_path):
    rng = np.random.default_rng(7)
    groups = {
        f"2022{i:06d}_T1{r:02d}.h5|x": _random_shifts(rng, 3) for i in range(40) for r in (1, 2)
    }
    # sub-pixel shifts on the 1/50 px grid, as the estimator writes them
    groups["2022061203_T101.h5|2022061203_T102.h5|2022061203_T103.h5"] = [
        (0.0, 0.0),
        (round(0.37 * 50) / 50, -1.0 / 50),
        (2.0 / 50, 13.0 / 50),
    ]
    groups['naïve|ключ|\U0001f600|tab\t"q"\\'] = [(0.1, 0.2)]
    path = _write(tmp_path, groups)
    assert path.read_bytes() == _oracle(groups)


def test_float_repr_matches_python_on_many_doubles(tmp_path):
    rng = np.random.default_rng(11)
    bits = rng.integers(0, 2**63, size=20000, dtype=np.uint64) | (
        rng.integers(0, 2, size=20000, dtype=np.uint64) << np.uint64(63)
    )
    xs = [float(x) for x in bits.view(np.float64) if math.isfinite(float(x))]
    xs += [
        1e16,
        1e-5,
        1e-4,
        9999999999999998.0,
        5e-324,
        0.1 + 0.2,
        83823317418145.625,
        1527095539390664.25,
    ]
    pairs = list(zip(xs[0::2], xs[1::2], strict=False))
    path = _write(tmp_path, {"g": pairs})
    assert path.read_bytes() == _oracle({"g": pairs})


def test_merging_into_an_existing_store_is_the_python_merge(tmp_path):
    a = {"g1": [(0.0, 0.0), (0.5, -0.25)]}
    b = {"g0": [(1.0, 2.0)], "g1": a["g1"]}
    _write(tmp_path, a)
    path = _write(tmp_path, b)
    assert path.read_bytes() == _oracle({**a, **b})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["nex_shifts.json", "nex_shifts.json.lock"]


def test_a_store_python_wrote_is_read_back_and_extended(tmp_path):
    old = {"a|b": [(0.0, 0.0), (0.12, -3.5e-07)]}
    (tmp_path / "nex_shifts.json").write_bytes(_oracle(old))
    assert dict(native.read_shift_groups(tmp_path)) == old
    path = _write(tmp_path, {"c|d": [(0.0, 1.0)]})
    assert path.read_bytes() == _oracle({**old, "c|d": [(0.0, 1.0)]})


@pytest.mark.parametrize(
    "shifts",
    [np.zeros((3, 3)), np.zeros(4), np.zeros((2, 2, 1)), np.zeros((0, 2))],
    ids=["three-columns", "flat", "3d", "empty"],
)
def test_a_wrong_shape_is_refused_and_nothing_is_written(tmp_path, shifts):
    with pytest.raises(ValueError, match=r"\(n, 2\)|at least one"):
        native.write_shift_groups(tmp_path, [("g", shifts)])
    assert not (tmp_path / "nex_shifts.json").exists()


@pytest.mark.parametrize("dtype", [np.float32, np.int64, np.complex128, object])
def test_a_wrong_dtype_is_refused_not_cast(tmp_path, dtype):
    with pytest.raises(TypeError, match="float64"):
        native.write_shift_groups(tmp_path, [("g", np.zeros((2, 2), dtype=dtype))])
    for pairs in ([(0, 1)], [(0.0, np.float32(1.0))], [(0.0, True)], [0.0, 1.0]):
        with pytest.raises(TypeError, match="float64 or Python floats"):
            native.write_shift_groups(tmp_path, [("g", pairs)])
    assert not (tmp_path / "nex_shifts.json").exists()


def test_float_pairs_write_the_same_bytes_as_the_array(tmp_path):
    pairs = [(0.0, 0.0), (0.08, -0.12), (np.float64(0.12), -0.34)]
    a = native.write_shift_groups(tmp_path / "a", [("g", pairs)]).read_bytes()
    b = _write(tmp_path / "b", {"g": pairs}).read_bytes()
    assert a == b == _oracle({"g": pairs})
    with pytest.raises(ValueError, match=r"\(n, 2\)"):
        native.write_shift_groups(tmp_path / "c", [("g", [(0.0, 1.0, 2.0)])])


def test_a_non_finite_shift_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not finite"):
        _write(tmp_path, {"g": [(math.nan, 0.0)]})


def test_an_existing_group_is_not_silently_overwritten(tmp_path):
    path = _write(tmp_path, {"g": [(0.0, 0.0), (0.5, 0.5)]})
    before = path.read_bytes()
    _write(tmp_path, {"g": [(0.0, 0.0), (0.5, 0.5)]})  # the same shifts: a no-op
    with pytest.raises(ValueError, match="already holds other shifts"):
        _write(tmp_path, {"g": [(0.0, 0.0), (0.5, 0.25)], "h": [(1.0, 1.0)]})
    assert path.read_bytes() == before


def test_a_store_made_with_other_settings_is_refused(tmp_path):
    payload = {**_HEADER, "upsample": 100, "groups": {}}
    (tmp_path / "nex_shifts.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="upsample"):
        native.read_shift_groups(tmp_path)
    with pytest.raises(ValueError, match="upsample"):
        _write(tmp_path, {"g": [(0.0, 0.0)]})
