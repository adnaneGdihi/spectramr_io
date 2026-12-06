"""``kernels/shift`` against frozen goldens of its Python owners (``goldens/gen_shift_golden.py``).

``shift_kspace``: the ramp is the owner's complex128 ``exp`` (``cos``/``sin`` of a float64 phase,
glibc on both sides) rounded once to the k-space dtype, then one complex multiply. Torch multiplies
its vector body unfused and its scalar tail with whatever contraction the build chose (which
elements fall in the tail depends on the instruction set), so each output is within
``2 eps |k|`` of the owner's (``|ramp| = 1``: one rounding, one fused-versus-unfused difference).
``fourier_shift`` is allclose: torch's float32 ``cos``/``sin`` are SLEEF (within 1 ulp, about 6e-8
relative, of glibc's) and its FFT is pocketfft. One ulp of the ramp moves each output by at most
6e-8 of the plane's norm; a float32 FFT pair adds about ``eps * log2(H W)`` (8e-7 at 16 x 12) of it,
so 2e-6 of the largest magnitude bounds both with room; complex128 planes see the ramp's 6e-8 alone.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native")

GOLDEN = Path(__file__).parent / "goldens" / "shift_golden.npz"


@pytest.fixture(scope="module")
def g():
    with np.load(GOLDEN) as z:
        return {k: z[k] for k in z.files}


@pytest.mark.parametrize("name", ["c64_even", "c64_odd", "c128_even"])
def test_fourier_shift_matches_the_owner(g, name):
    x = g[f"fs_in_{name}"].copy()
    shifts = [tuple(map(float, s)) for s in g[f"fs_shift_{name}"].reshape(-1, 2)]
    native.fourier_shift_inplace(x, shifts)
    want = g[f"fs_out_{name}"]
    assert x.dtype == want.dtype
    tol = (2e-6 if x.dtype == np.complex64 else 2e-7) * np.abs(want).max()
    np.testing.assert_allclose(x, want, rtol=0, atol=tol)


@pytest.mark.parametrize("name", ["c64", "c64_odd", "c64_zero", "c128"])
def test_shift_kspace_matches_the_owner_within_two_ulp(g, name):
    k = g[f"sk_in_{name}"].copy()
    dy, dx = map(float, g[f"sk_shift_{name}"])
    native.shift_kspace_inplace(k, dy, dx)
    want = g[f"sk_out_{name}"]
    assert k.dtype == want.dtype
    bound = 2 * np.finfo(k.real.dtype).eps * np.abs(g[f"sk_in_{name}"])
    assert np.all(np.abs(k.real - want.real) <= bound)
    assert np.all(np.abs(k.imag - want.imag) <= bound)


_SHIFT_DIGEST = """
import hashlib
import numpy as np
import spectramr_native as native
g = np.random.default_rng(3)
x = (g.standard_normal((8, 256, 256)) + 1j * g.standard_normal((8, 256, 256))).astype(np.complex64)
native.fourier_shift_inplace(x, [(0.37 * p, -1.25 + p) for p in range(8)])
native.shift_kspace_inplace(x, 0.4, -0.7)
print(hashlib.blake2b(x.tobytes()).hexdigest(), native.num_threads())
"""


def test_thread_count_changes_nothing():
    # 4 MiB, above PAR_MIN_BYTES: the FFT runs parallel. The count is fixed at a process's first
    # call, so each count runs in its own interpreter.
    out = []
    for t in ("1", "4"):
        env = dict(os.environ, RAYON_NUM_THREADS=t)
        r = subprocess.run(
            [sys.executable, "-c", _SHIFT_DIGEST],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert r.returncode == 0, r.stderr[-800:]
        digest, used = r.stdout.split()
        assert used == t
        out.append(digest)
    assert out[0] == out[1]


def test_a_shift_count_that_is_not_one_per_plane_raises(g):
    x = g["fs_in_c64_even"].copy()
    with pytest.raises(ValueError, match="shifts for 6 planes"):
        native.fourier_shift_inplace(x, [(0.0, 1.0)])
