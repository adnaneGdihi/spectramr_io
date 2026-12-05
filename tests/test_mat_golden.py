"""Rust MAT reader against the frozen h5py / scipy ``MatStrategy`` output (goldens/mat_strategy.npz).

v7.3 comes back in the HDF5 dataspace's axis order (what h5py, and so the strategy, returned),
v5 in MATLAB's; real and complex, 1-D to 4-D, integers, logicals and a struct field, bitwise.
The strategy builds a complex compound as ``real + 1j * imag``, which is not a copy where a part
is infinite or a signed zero; ``special`` holds those values and pins exactly where the reader's
plain copy differs.
"""

import numpy as np
import pytest
from _golden import Golden, same_bits

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

GOLDEN = Golden("mat_strategy")
CASES = [c for c in GOLDEN.out_cases("header") if c != "v73@special"]


def _read(tmp_path, case):
    stem, _, key = case.partition("@")
    path = GOLDEN.materialize(stem, tmp_path)
    return native.read_mat(str(path), key.replace(".", "/"))


@pytest.mark.parametrize("case", CASES)
def test_reader_equals_the_strategy_bitwise(tmp_path, case):
    got, attrs = _read(tmp_path, case)
    want = GOLDEN.out("header", case)
    assert same_bits(got, want), (case, got.shape, want.shape, got.dtype, want.dtype)
    if case.startswith("v73@") and "/" not in case and case != "v73@s.kb":
        assert attrs["matlab_dims"] == tuple(reversed(want.shape))


def test_special_values_differ_only_where_the_strategy_does_arithmetic(tmp_path):
    got, _ = _read(tmp_path, "v73@special")
    want = GOLDEN.out("header", "v73@special")
    assert got.dtype == want.dtype == np.complex128 and got.shape == want.shape
    pairs = np.stack([got.view(np.float64), want.view(np.float64)])
    differ = pairs[0].view(np.uint64) != pairs[1].view(np.uint64)
    # MATLAB (2, 4) -> dataspace (4, 2); the last axis of the view interleaves (re, im). The
    # reader copies the stored parts; `real + 1j * imag` makes the real part NaN where imag is
    # inf or NaN (0 * inf), and turns a -0.0 real or imaginary part into +0.0.
    where = {tuple(map(int, i)) for i in zip(*np.nonzero(differ), strict=True)}
    assert where == _expected_mismatches(got), where
    assert np.isnan(want[2, 0].real) and np.isnan(want[3, 1].real)
    assert not np.signbit(want[0, 0].imag) and got[0, 0].imag == 0 and np.signbit(got[0, 0].imag)


def _expected_mismatches(got: np.ndarray) -> set[tuple[int, ...]]:
    out = set()
    for *lead, col in np.ndindex(got.shape):
        re, im = got[(*lead, col)].real, got[(*lead, col)].imag
        if (not np.isfinite(im) and not np.isnan(re)) or (re == 0 and np.signbit(re)):
            out.add((*lead, 2 * col))
        if im == 0 and np.signbit(im):
            out.add((*lead, 2 * col + 1))
    return out


def test_golden_records_its_libraries():
    assert all(f"{lib}=" in GOLDEN.versions for lib in ("numpy", "h5py", "scipy"))
