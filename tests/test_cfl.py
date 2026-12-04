"""BART `.cfl`/`.hdr` native reader against `BartCflStrategy` (the Python oracle).

The oracle decodes the same files, so the comparison is on the logical array, which must match
bitwise. Layout differs by design: the native array is Fortran-contiguous. Refusals run in a child
process under an address-space cap, so an allocation sized from a corrupt header cannot pass.
"""

import os
import resource
import subprocess
import sys

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")
from spectramr.data.io_strategies import BartCflStrategy  # noqa: E402

DIMS16 = 16


def write_pair(base, arr, dims=None):
    """A BART pair: `arr` as complex64 in column-major order, its header padded to 16 dims."""
    dims = list(arr.shape) + [1] * (DIMS16 - arr.ndim) if dims is None else dims
    base.with_suffix(".hdr").write_text("# Dimensions\n" + " ".join(map(str, dims)) + "\n")
    np.asarray(arr, dtype="<c8").ravel(order="F").tofile(base.with_suffix(".cfl"))
    return base


def _oracle(base):
    return BartCflStrategy().load(str(base))["data"].numpy()


def _data(shape, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


@pytest.mark.parametrize("form", ["cfl", "hdr", "bare"])
def test_matches_bart_reader_bitwise(tmp_path, form):
    base = write_pair(tmp_path / "arr", _data((5, 6, 7)))
    path = {"cfl": base.with_suffix(".cfl"), "hdr": base.with_suffix(".hdr"), "bare": base}[form]
    got, attrs = native.read_cfl(str(path))
    want = _oracle(base)
    assert got.shape == want.shape == (5, 6, 7) + (1,) * 13
    assert got.dtype == want.dtype == np.complex64
    assert np.array_equal(got, want)
    assert tuple(attrs["bart_dims"]) == want.shape
    assert attrs["source_format"] == "bart_cfl"


def test_native_layout_is_fortran_and_the_oracle_is_c(tmp_path):
    base = write_pair(tmp_path / "arr", _data((4, 5, 6)))
    got, _ = native.read_cfl(str(base))
    assert got.flags.f_contiguous and not got.flags.c_contiguous
    assert _oracle(base).flags.c_contiguous
    assert np.array_equal(np.ascontiguousarray(got), _oracle(base))


SELECTIONS = [
    (slice(1, 4), 2, Ellipsis),
    (Ellipsis, slice(0, 2)),
    (0, 0, 0),
    (-1, -2),
    (slice(None), slice(2, 5), slice(None)),
    (Ellipsis,),
]


@pytest.mark.parametrize("sel", SELECTIONS, ids=[repr(s) for s in SELECTIONS])
def test_selections_match_numpy_indexing(tmp_path, sel):
    base = write_pair(tmp_path / "arr", _data((5, 6, 7), seed=3))
    got, _ = native.read_cfl(str(base), sel)
    want = _oracle(base)[sel]
    assert got.shape == want.shape
    assert np.array_equal(got, want)


def test_header_comments_and_blank_lines_are_skipped(tmp_path):
    arr = _data((3, 2))
    base = write_pair(tmp_path / "arr", arr)
    base.with_suffix(".hdr").write_text(
        "# Dimensions\n\n# more\n" + " ".join(["3", "2"] + ["1"] * 14)
    )
    got, _ = native.read_cfl(str(base))
    assert np.array_equal(got, _oracle(base))


def test_a_dotted_basename_resolves_as_python_does(tmp_path):
    base = write_pair(tmp_path / "scan.v2", _data((2, 3)))
    got, _ = native.read_cfl(str(base.with_suffix(".cfl")))
    assert np.array_equal(got, _oracle(base))


_PROBE = """
import sys, numpy as np, spectramr_native as n
try:
    got = eval(sys.argv[1], {"n": n, "np": np})
except Exception as e:
    print("RAISED", type(e).__name__, str(e)[:200])
else:
    print("RETURNED", type(got).__name__)
"""


def _probe(call):
    """`call` in a fresh interpreter with a 1 GiB address-space cap."""

    def cap():
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))

    r = subprocess.run(
        [sys.executable, "-c", _PROBE, call],
        capture_output=True,
        text=True,
        timeout=120,
        preexec_fn=cap,
        env={**os.environ},
    )
    assert r.returncode == 0, f"interpreter died ({r.returncode}): {r.stderr[-400:]}"
    return r.stdout.strip()


def _write_raw(base, hdr, payload):
    base.with_suffix(".hdr").write_text(hdr)
    base.with_suffix(".cfl").write_bytes(payload)
    return base


@pytest.mark.parametrize(
    "hdr, payload_elems, exc",
    [
        ("4294967296 4294967296 4294967296\n", 4, "ValueError"),  # product overflows u64
        ("1073741824 1 1 1\n", 4, "ValueError"),  # 8 GiB claimed, 32 bytes present
        ("2 -3\n", 6, "ValueError"),  # negative dimension
        ("2 x\n", 6, "ValueError"),  # not an integer
        (" ".join(["1"] * 17) + "\n", 1, "ValueError"),  # more than BART's 16 dims
        ("# only a comment\n", 1, "ValueError"),  # no dimension line
    ],
)
def test_corrupt_headers_raise_under_a_cap(tmp_path, hdr, payload_elems, exc):
    base = _write_raw(tmp_path / "arr", hdr, np.zeros(payload_elems, "<c8").tobytes())
    out = _probe(f"n.read_cfl({str(base)!r})")
    assert out.startswith(f"RAISED {exc}"), out


def test_planted_selection_violations_raise(tmp_path):
    base = write_pair(tmp_path / "arr", _data((4, 4)))
    with pytest.raises(ValueError, match="unit-step"):
        native.read_cfl(str(base), (slice(None, None, 2),))
    with pytest.raises(ValueError, match="unit-step"):
        native.read_cfl(str(base), (slice(None, None, -1),))


def test_planted_size_mismatch_and_missing_pair_raise(tmp_path):
    base = write_pair(tmp_path / "arr", _data((4, 4)))
    base.with_suffix(".cfl").write_bytes(b"\0" * 8 * 15)
    with pytest.raises(ValueError, match="mismatch"):
        native.read_cfl(str(base))
    with pytest.raises(OSError):
        native.read_cfl(str(tmp_path / "missing"))
    hdr_only = tmp_path / "hdr_only"
    hdr_only.with_suffix(".hdr").write_text("2 2\n")
    with pytest.raises(OSError):
        native.read_cfl(str(hdr_only))
