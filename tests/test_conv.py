"""The native Gaussian filter against ``data/volumes/noise.py::blur`` (scipy.ndimage).

Goldens (``goldens/gen_conv_golden.py``) hold the owner's output and the weights scipy applied.
With those weights injected the convolution is bitwise. With the kernel's own weights (libm
``exp``; NumPy's AVX-512 ``exp`` differs by an ulp on ~5% of taps) float32 measured bitwise and
float64 2.6e-16 relative; the bounds are 1 ulp (float32) and 1e-14 relative (float64).
"""

import os
import signal
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")
ndi = pytest.importorskip("scipy.ndimage")

GOLDENS = Path(__file__).parent / "goldens"
MODES = ["reflect", "mirror", "nearest", "wrap", "constant"]


def _cases():
    with np.load(GOLDENS / "conv_golden.npz") as z:
        ids = sorted({int(k.split("_")[0]) for k in z.files})
        return [{k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}_")} for i in ids]


@pytest.mark.parametrize("case", _cases(), ids=lambda c: f"{c['x'].shape}-{c['x'].dtype}")
def test_blur_matches_the_owner(case):
    x, want = case["x"], case["out"]
    y = x
    for a in range(3):
        w = case[f"w{a}"]
        if w.size:
            out = np.empty_like(x)
            native.correlate1d_into(y, out, list(w), a)
            y = out
    np.testing.assert_array_equal(y, want, err_msg="injected weights must be bitwise")
    got = np.empty_like(x)
    native.gaussian_filter_into(x, got, list(case["std"] / case["spacing"]))
    if x.dtype == np.float32:
        np.testing.assert_array_max_ulp(got, want, maxulp=1)
    else:
        assert np.max(np.abs(got - want)) <= 1e-14 * np.max(np.abs(want))


@pytest.mark.parametrize("mode", MODES)
def test_every_boundary_mode_matches_scipy(mode):
    x = np.random.default_rng(1).standard_normal((5, 3, 11)).astype(np.float64)
    for axis in range(3):
        w = [0.1, -0.3, 0.7, 0.2]  # even length, asymmetric
        out = np.empty_like(x)
        native.correlate1d_into(x, out, w, axis, mode=mode, cval=0.25)
        want = ndi.correlate1d(x, w, axis, mode=mode, cval=0.25)
        np.testing.assert_allclose(out, want, rtol=1e-14, atol=1e-15)
    out = np.empty_like(x)
    native.gaussian_filter_into(x, out, [2.5, 4.0, 0.8], mode=mode, cval=0.25)
    want = ndi.gaussian_filter(x, [2.5, 4.0, 0.8], mode=mode, cval=0.25)
    np.testing.assert_allclose(out, want, rtol=1e-13, atol=1e-14)


def test_bitwise_across_thread_counts_and_refusals():
    x = np.random.default_rng(2).standard_normal((9, 40, 33)).astype(np.float32)
    one, four = np.empty_like(x), np.empty_like(x)
    native.gaussian_filter_into(x, one, [1.5, 0.7, 2.2], threads=1)
    native.gaussian_filter_into(x, four, [1.5, 0.7, 2.2], threads=4)
    assert one.tobytes() == four.tobytes()
    with pytest.raises(ValueError, match="overlap"):
        native.gaussian_filter_into(x, x, [1.0, 1.0, 1.0])
    with pytest.raises(TypeError, match="dtype"):
        native.gaussian_filter_into(x.astype(np.int16), np.empty_like(x, np.int16), [1, 1, 1])
    with pytest.raises(ValueError, match="mode"):
        native.gaussian_filter_into(x, one, [1, 1, 1], mode="bogus")
    with pytest.raises(ValueError, match="sigmas"):
        native.gaussian_filter_into(x, one, [1.0, 1.0])


def test_runs_in_a_forked_child_after_the_parent_ran_it():
    x = np.random.default_rng(3).standard_normal((16, 32, 32)).astype(np.float32)
    want = np.empty_like(x)
    native.gaussian_filter_into(x, want, [1.5, 1.5, 1.5], threads=4)
    pid = os.fork()
    if pid == 0:
        signal.alarm(30)
        ok = False
        try:
            got = np.empty_like(x)
            native.gaussian_filter_into(x, got, [1.5, 1.5, 1.5], threads=4)
            ok = got.tobytes() == want.tobytes()
        finally:
            os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child status {status}"
