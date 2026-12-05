"""Rust DICOM reader against the frozen pydicom ``DicomStrategy`` output (goldens/dicom_strategy.npz).

``read_dicom(..., float_dtype=...)`` must equal the old strategy's data bitwise in single
(float32) and double (float64) precision: lone RescaleSlope / RescaleIntercept applied, float32
rescale rounded per op as NumPy does, large int32 / uint32 samples rounded as NumPy casts them.
The strategy's leading axes ((1, H, W) file, (1, D, H, W) series, (1, 1, H, W) one slice) are
the route's, so the reader's array is compared against the golden without them.
"""

import numpy as np
import pytest
from _golden import Golden, same_bits

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

GOLDEN = Golden("dicom_strategy")
FLOAT = {"single": "float32", "double": "float64"}
OUT_CASES = GOLDEN.out_cases("single")


def _read(case: str, tmp_path, variant: str, into: bool = False):
    base, _, pick = case.partition("@")
    path = GOLDEN.materialize(base, tmp_path)
    sel = (int(pick),) if pick else ()
    if not into:
        return native.read_dicom(str(path), sel, float_dtype=FLOAT[variant])
    want = GOLDEN.out(variant, case)
    out = np.empty(want.shape[2:] if pick else want.shape[1:], FLOAT[variant])
    attrs = native.read_dicom_into(str(path), out, sel, float_dtype=FLOAT[variant])
    return out, attrs


@pytest.mark.parametrize("variant", sorted(FLOAT))
@pytest.mark.parametrize("case", OUT_CASES)
def test_reader_equals_the_strategy_bitwise(tmp_path, case, variant):
    want = GOLDEN.out(variant, case)
    got, _ = _read(case, tmp_path, variant)
    assert same_bits(got, want[0, 0] if "@" in case else want[0]), case


@pytest.mark.parametrize("variant", sorted(FLOAT))
def test_into_equals_the_strategy_bitwise(tmp_path, variant):
    for case in ("both_frac", "series_per_slice", "series_per_slice@2"):
        d = tmp_path / case.replace("@", "_")
        d.mkdir()
        got, _ = _read(case, d, variant, into=True)
        want = GOLDEN.out(variant, case)
        assert same_bits(got, want[0, 0] if "@" in case else want[0]), case


@pytest.fixture
def tmp_case(tmp_path):
    def make(case):
        d = tmp_path / case
        d.mkdir()
        return GOLDEN.materialize(case, d)

    return make


def test_lone_rescale_tag_is_applied_and_reported(tmp_case):
    """A lone RescaleSlope or RescaleIntercept is applied with the other at its identity;
    the attrs report the applied values (pydicom's ``apply_rescale`` needs both tags)."""
    plain, _ = native.read_dicom(str(tmp_case("none")))
    arr, attrs = native.read_dicom(str(tmp_case("slope2")))
    assert arr.dtype == np.float64 and np.array_equal(arr, plain * 2.0)
    assert (attrs["scl_slope"], attrs["scl_inter"], attrs["scaling_applied"]) == (2.0, 0.0, True)
    arr, attrs = native.read_dicom(str(tmp_case("inter")))
    assert np.array_equal(arr, plain - 1024.0)
    assert (attrs["scl_slope"], attrs["scl_inter"], attrs["scaling_applied"]) == (
        1.0,
        -1024.0,
        True,
    )


def test_float_dtype_without_rescale_is_the_cast(tmp_case):
    path = str(tmp_case("none"))
    raw, _ = native.read_dicom(path)
    got, attrs = native.read_dicom(path, float_dtype="float32")
    assert raw.dtype == np.int16 and same_bits(got, raw.astype(np.float32))
    assert attrs["scaling_applied"] is False


@pytest.mark.parametrize("bad", ["float16", "f4", "", "Float32"])
def test_unknown_float_dtype_raises(tmp_case, bad):
    path = str(tmp_case("none"))
    with pytest.raises(ValueError, match="float_dtype"):
        native.read_dicom(path, float_dtype=bad)
    with pytest.raises(ValueError, match="float_dtype"):
        native.read_dicom_into(path, np.empty(1, np.float32), float_dtype=bad)


def test_into_rejects_the_wrong_float(tmp_case):
    path = str(tmp_case("both_frac"))
    shape = native.read_dicom(path)[0].shape
    with pytest.raises(ValueError, match="float32"):
        native.read_dicom_into(path, np.empty(shape, np.float64), float_dtype="float32")


def test_golden_records_its_libraries():
    assert "numpy=" in GOLDEN.versions and "pydicom=" in GOLDEN.versions
