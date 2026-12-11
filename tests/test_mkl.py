"""The opt-in MKL backend: the one selector, provenance, the named refusal, and the CBWR pin.

The default build answers ``mkl_provenance() == {"feature": False}``. The backend is chosen once
per process by ``SPECTRAMR_IO_BACKEND`` (``rust`` default, ``mkl``, ``auto``) or
``set_backend``; an unknown value raises. Under ``mkl`` in a ``--features mkl`` build the coil
Gram runs ``zherk``, the ESPIRiT eighs ``zheevr``, coil mixing ``cgemm``/``zgemm`` and listed FFT
shapes DFTI; a library that cannot be opened (``SPECTRAMR_MKL_RT``, the test seam) raises the
named class from every kernel instead of falling back, while ``auto`` runs Rust and says why.
``MKL_CBWR`` in the environment cannot move the pin; ``SPECTRAMR_IO_MKL_CBWR=fastest`` asks for
``AUTO``. Each case runs in its own interpreter, since the selection and the library are fixed once.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io")
MKL = native.mkl_provenance()["feature"]
needs_mkl = pytest.mark.skipif(not MKL, reason="the default build; rebuild with --features mkl")

GRAM = """
import numpy as np, spectramr_io as n
x = (np.random.default_rng(5).standard_normal((1, 16, 4096 * 3))
     + 1j * np.random.default_rng(6).standard_normal((1, 16, 4096 * 3))).astype(np.complex64)
out = np.zeros((1, 16, 16), np.complex128)
"""


def _python(code: str, **env: str) -> subprocess.CompletedProcess[str]:
    e = {**os.environ, "SPECTRAMR_IO_BACKEND": "mkl", **env}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=e,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_the_refusal_class_exists_in_every_build():
    assert issubclass(native.NativeMklUnavailable, RuntimeError)
    if not MKL:
        assert native.mkl_provenance() == {"feature": False}


@needs_mkl
def test_provenance_reads_the_pin_back():
    p = native.mkl_provenance()
    assert (p["cbwr"], p["threading_layer"], p["interface_layer"], p["gram"]) == (
        "AVX2",
        "sequential",
        "lp64",
        "zherk",
    )
    assert (p["espirit_calibration_eigh"], p["mix"]) == ("zheevr", "cgemm/zgemm")
    assert "2025.1" in p["version"] and p["library"]


@needs_mkl
@pytest.mark.parametrize("path", ["/nonexistent/libmkl_rt.so.2", "", "libc.so.6"])
def test_an_unopenable_mkl_raises_the_named_class(path):
    # Planted: a build that fell back to the hand-written Gram would print "served" here.
    r = _python(
        GRAM
        + """
try:
    n.coil_gram_into(x, out)
    print("served")
except n.NativeMklUnavailable as e:
    print("refused", e)
try:
    n.mkl_provenance()
except n.NativeMklUnavailable:
    print("provenance refused")
""",
        SPECTRAMR_MKL_RT=path,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("refused native MKL unavailable"), r.stdout
    assert "provenance refused" in r.stdout


MIX_AND_ESPIRIT = """
import numpy as np, spectramr_io as n
r = np.random.default_rng(1)
x = (r.standard_normal((2, 4, 3000)) + 1j * r.standard_normal((2, 4, 3000))).astype(np.complex64)
k = (r.standard_normal((1, 4, 32, 32)) + 1j * r.standard_normal((1, 4, 32, 32))).astype(np.complex64)
calls = {
    "mix": lambda: n.coil_mix_into(np.eye(4, dtype=np.complex64), x, np.zeros_like(x)),
    "espirit": lambda: n.espirit_maps_into(k, np.zeros_like(k), (4, 28), (4, 28)),
}
"""


@needs_mkl
@pytest.mark.parametrize("kernel", ["mix", "espirit"])
def test_mix_and_espirit_refuse_an_unopenable_mkl(kernel):
    # Planted: a fallback to the hand-written mixing or calibration eigh would print "served".
    code = (
        MIX_AND_ESPIRIT
        + f"""
try:
    calls["{kernel}"]()
    print("served")
except n.NativeMklUnavailable as e:
    print("refused", e)
"""
    )
    r = _python(code, SPECTRAMR_MKL_RT="/nonexistent/libmkl_rt.so.2")
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("refused native MKL unavailable"), r.stdout
    assert "cannot open /nonexistent/libmkl_rt.so.2" in r.stdout
    served = _python(code)
    assert served.returncode == 0 and served.stdout.startswith("served"), served.stderr
    # The Rust backend never opens MKL, so the missing library does not matter there.
    rust = _python(
        code, SPECTRAMR_MKL_RT="/nonexistent/libmkl_rt.so.2", SPECTRAMR_IO_BACKEND="rust"
    )
    assert rust.returncode == 0 and rust.stdout.startswith("served"), rust.stdout + rust.stderr


PROVENANCE = "import spectramr_io as n\ntry:\n    print(sorted(n.backend_provenance().items()))\nexcept Exception as e:\n    print(type(e).__name__, e)\n"


def test_the_backend_defaults_to_rust_and_refuses_unknown_values():
    r = _python(PROVENANCE, SPECTRAMR_IO_BACKEND="rust")
    assert "('backend', 'rust')" in r.stdout and "('fft_route_isa'" in r.stdout, r.stdout + r.stderr
    for name, value in (("SPECTRAMR_IO_BACKEND", "MKL "), ("SPECTRAMR_IO_MKL_CBWR", "avx512")):
        bad = _python(PROVENANCE, **{name: value})
        # Planted: a selector that degraded an unknown value to the default would print the dict.
        assert bad.returncode == 0 and not bad.stdout.startswith("["), bad.stdout + bad.stderr
        assert value.strip() in bad.stdout, bad.stdout


@needs_mkl
def test_auto_runs_rust_and_says_why_when_mkl_cannot_open():
    r = _python(
        PROVENANCE, SPECTRAMR_IO_BACKEND="auto", SPECTRAMR_MKL_RT="/nonexistent/libmkl_rt.so.2"
    )
    assert "('backend', 'rust')" in r.stdout, r.stdout + r.stderr
    assert "auto: Rust, because" in r.stdout and "/nonexistent/libmkl_rt.so.2" in r.stdout
    ok = _python(PROVENANCE, SPECTRAMR_IO_BACKEND="auto")
    assert "('backend', 'mkl')" in ok.stdout and "auto: MKL opened" in ok.stdout, ok.stdout


@needs_mkl
def test_set_backend_works_once_and_before_first_use():
    code = """
import spectramr_io as n
n.set_backend("mkl", "avx2")
print(n.backend_provenance()["backend"])
try:
    n.set_backend("rust")
    print("moved")
except Exception as e:
    print("refused", type(e).__name__)
"""
    r = _python(code, SPECTRAMR_IO_BACKEND="rust")
    assert r.stdout.split()[:2] == ["mkl", "refused"], r.stdout + r.stderr


@needs_mkl
def test_mkl_cbwr_in_the_environment_cannot_move_the_pin():
    code = (
        GRAM
        + "n.coil_gram_into(x, out); print(n.mkl_provenance()['cbwr'], out.tobytes().hex()[:64])"
    )
    pinned = _python(code)
    for value in ("AUTO", "COMPATIBLE", "AVX512"):
        r = _python(code, MKL_CBWR=value)
        assert r.returncode == 0, r.stderr
        assert r.stdout == pinned.stdout and r.stdout.startswith("AVX2 "), (value, r.stdout)
    fastest = _python(code, SPECTRAMR_IO_MKL_CBWR="fastest")
    assert fastest.returncode == 0 and fastest.stdout.startswith("AUTO "), fastest.stdout


@needs_mkl
@pytest.mark.parametrize("torch_first", [True, False])
def test_mkl_coexists_with_torch(torch_first):
    code = (
        ("import torch\n" if torch_first else "")
        + GRAM
        + "n.coil_gram_into(x, out)\n"
        + ("" if torch_first else "import torch\n")
        + """
t = torch.from_numpy(x[0].astype(np.complex128))
ref = (t @ t.conj().T / x.shape[2]).numpy()
a = torch.randn(64, 64, dtype=torch.float64)
assert torch.allclose(a @ torch.linalg.inv(a), torch.eye(64, dtype=torch.float64), atol=1e-8)
print(float(np.abs(out[0] - ref).max() / np.abs(ref).max()), n.mkl_provenance()["cbwr"])
"""
    )
    r = _python(code)
    assert r.returncode == 0, r.stderr
    err, cbwr = r.stdout.split()
    assert float(err) < 1e-12 and cbwr == "AVX2", r.stdout


@needs_mkl
def test_mkl_gram_matches_the_float64_sum():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((2, 6, 5000)) + 1j * rng.standard_normal((2, 6, 5000))).astype(
        np.complex64
    )
    out = np.zeros((2, 6, 6), np.complex128)
    assert native.coil_gram_into(x, out) == 5000
    w = x.astype(np.complex128)
    ref = np.einsum("pik,pjk->pij", w, w.conj()) / 5000
    # numpy's own float64 sum over 5000 terms carries ~1e-14; parity with the hand-written Gram
    # (4e-15) is pinned in kernels/mkl/tests.rs.
    assert np.abs(out - ref).max() / np.abs(ref).max() < 1e-13
