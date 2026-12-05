"""The native centred FFTs against goldens from the Python owner, and the binding's contract.

Goldens (``goldens/gen_fft_golden.py``): ``fft2c``/``ifft2c``/``fftnc``/``fft1c`` in complex64, the
same sequence in float64 torch for complex128, and upstream torchio's ``FourierTransform``.
Error is norm-relative, ``max|a - b| / max|b|`` per case; the bounds carry about 4x margin over
the measured maximum (see ``native/README.md``).
"""

import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

GOLDENS = Path(__file__).parent / "goldens"
BOUND = {np.complex64: 1.3e-6, np.complex128: 4e-15}  # measured 3.2e-7 and 8.8e-16


def _cases(name):
    with np.load(GOLDENS / name) as z:
        ids = sorted({int(k.split("_")[0]) for k in z.files})
        return [{k: z[f"{i}_{k}"] for k in ("x", "fwd", "inv", "axes")} for i in ids]


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), np.finfo(np.float64).tiny))


def _run(x, axes, inverse, convention="centred"):
    out = np.empty_like(x)
    native.fftc_into(x, out, [int(a) for a in axes], inverse=inverse, convention=convention)
    return out


@pytest.mark.parametrize("name", ["fft_golden_c64.npz", "fft_golden_c128.npz"])
def test_centred_matches_the_owner_golden(name):
    worst = 0.0
    for c in _cases(name):
        bound = BOUND[c["x"].dtype.type]
        for inverse, key in ((False, "fwd"), (True, "inv")):
            got = _run(c["x"], c["axes"], inverse)
            assert got.dtype == c["x"].dtype
            err = _rel(got, c[key])
            worst = max(worst, err)
            assert err < bound, f"{c['x'].shape} {c['axes']} {key}: {err:.3e}"
        if tuple(c["axes"]) == (-2, -1):
            assert _rel(native.fft2c(c["x"]), c["fwd"]) < bound
            assert _rel(native.ifft2c(c["x"]), c["inv"]) < bound
    print(f"{name}: max relative error {worst:.3e}")


def test_torchio_convention_matches_torchio():
    for c in _cases("fft_golden_torchio.npz"):
        bound = BOUND[c["x"].dtype.type]
        assert _rel(_run(c["x"], c["axes"], False, "torchio"), c["fwd"]) < bound
        assert _rel(_run(c["x"], c["axes"], True, "torchio"), c["inv"]) < bound
        # A leading channel axis is torchio applied per channel.
        stack = np.stack([c["x"], 2 * c["x"]])
        got = _run(stack, (-3, -2, -1), False, "torchio")
        assert _rel(got[1], 2 * c["fwd"]) < bound


def test_live_parity_with_fft2c_at_a_production_size():
    torch = pytest.importorskip("torch")
    fft_ops = pytest.importorskip("spectramr.infrastructure.physics.fft_ops")
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((2, 4, 256, 320)) + 1j * rng.standard_normal((2, 4, 256, 320))).astype(
        np.complex64
    )
    t = torch.from_numpy(x)
    assert _rel(native.fft2c(x), fft_ops.fft2c(t).numpy()) < BOUND[np.complex64]
    assert _rel(native.ifft2c(x), fft_ops.ifft2c(t).numpy()) < BOUND[np.complex64]


def test_in_place_equals_into_bitwise():
    x = (np.arange(3 * 17 * 10) * (0.3 + 0.7j)).reshape(3, 17, 10).astype(np.complex64)
    into = _run(x, (-2, -1), False)
    y = x.copy()
    native.fftc_inplace(y, [-2, -1])
    assert into.tobytes() == y.tobytes()


def test_bad_arguments_raise():
    x = np.zeros((4, 6), np.complex64)
    with pytest.raises(ValueError, match="overlap"):
        native.fft2c_into(x, x)
    big = np.zeros((8, 6), np.complex64)
    with pytest.raises(ValueError, match="overlap"):
        native.fft2c_into(big[:4], big[2:6])
    with pytest.raises(TypeError):
        native.fft2c_into(x, np.zeros((4, 6), np.complex128))
    with pytest.raises(TypeError):
        native.fft2c(np.zeros((4, 6), np.float32))
    with pytest.raises(TypeError):
        native.fft2c([[1j]])
    with pytest.raises(ValueError, match="C-contiguous"):
        native.fft2c(np.zeros((4, 12), np.complex64)[:, ::2])
    with pytest.raises(ValueError, match="C-contiguous"):
        native.fft2c(np.asfortranarray(np.zeros((4, 6), np.complex64)))
    with pytest.raises(ValueError, match="shape"):
        native.fft2c_into(x, np.zeros((6, 4), np.complex64))
    with pytest.raises(ValueError, match="convention"):
        native.fftc_into(x, np.empty_like(x), [0], convention="numpy")
    for axes in ([], [2], [0, 0], [-3]):
        with pytest.raises(ValueError):
            native.fftc_into(x, np.empty_like(x), axes)
    with pytest.raises(ValueError):
        native.fft2c(np.zeros(5, np.complex64))


_HASH = """
import hashlib, numpy as np, spectramr_native as n
x = (np.random.default_rng(0).standard_normal((12, 4, 33, 32)) * (1 + 0.5j)).astype(np.complex64)
y = np.empty_like(x); n.fftc_into(x, y, [1, 2, 3], inverse=True)
print(hashlib.sha256(n.fft2c(x).tobytes() + y.tobytes()).hexdigest())
"""


def test_result_does_not_depend_on_the_thread_count():
    def digest(threads):
        env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
        return subprocess.run(
            [sys.executable, "-c", _HASH], env=env, check=True, capture_output=True, text=True
        ).stdout

    assert digest(1) == digest(4) == digest(7)


def test_fft_runs_in_a_forked_child_after_the_parent_ran_it():
    x = (np.arange(8 * 64 * 64) % 7).reshape(8, 64, 64).astype(np.complex64)

    def call():
        return bool(np.allclose(native.ifft2c(native.fft2c(x)), x, atol=1e-4))

    assert call()
    pid = os.fork()
    if pid == 0:
        signal.alarm(30)
        ok = False
        try:
            ok = call()
        finally:
            os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child status {status}"
