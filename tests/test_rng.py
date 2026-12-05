"""Seed derivation and stream fills through the Python bindings.

``derive_seed`` is checked live against ``spectramr.core.seeding._hash`` (the Rust test checks the
committed golden); fills are checked for purity in the draw index and for their distribution.
"""

import math
import os
import signal

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")
seeding = pytest.importorskip("spectramr.core.seeding", reason="needs PYTHONPATH=src")

CASES = [
    (0, "mask", ()),
    (42, "noise", (0, "train")),
    (-7, "data_sample", (2**63, -(2**70), "")),
    (2**64 + 3, "ünïcödé", ("名前", 10**30)),
    (10**40, "", tuple(range(20))),
]


@pytest.mark.parametrize(("root", "name", "scope"), CASES)
def test_derive_seed_is_byte_identical_to_python(root, name, scope):
    assert native.derive_seed(root, name, list(scope)) == seeding._hash(root, name, scope)


def test_declared_stream_matches_derive_seed():
    assert native.derive_seed(1234, "mask", [3]) == seeding.derive_seed(1234, "mask", (3,))


@pytest.mark.parametrize("bad", [True, 1.5, None, b"x"])
def test_scope_items_other_than_int_or_str_raise(bad):
    with pytest.raises(TypeError):
        native.derive_seed(1, "mask", [bad])
    with pytest.raises(TypeError):
        native.derive_seed(bad, "mask", [])


@pytest.mark.parametrize("fill", ["stream_fill_uniform", "stream_fill_normal"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_chunked_fill_equals_one_fill(fill, dtype):
    f = getattr(native, fill)
    whole = np.empty(1001, dtype)
    f(42, "noise", [0], whole)
    parts = np.empty(1001, dtype)
    for a, b in [(0, 3), (3, 4), (4, 500), (500, 1001)]:
        f(42, "noise", [0], parts[a:b], start=a)
    assert whole.tobytes() == parts.tobytes()


def test_float32_normal_is_its_own_kind_with_unit_moments_and_a_bounded_tail():
    n = 200_000
    a, b = np.empty(n, np.float32), np.empty(n, np.float64)
    native.stream_fill_normal(1, "noise", [], a, start=5)
    native.stream_fill_normal(1, "noise", [], b, start=5)
    assert not np.array_equal(a, b.astype(np.float32))
    z = np.sort(a.astype(np.float64))
    phi = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
    assert np.max(np.abs(phi - (np.arange(n) + 0.5) / n)) + 0.5 / n < 1.95 / math.sqrt(n)
    assert abs(z.mean()) < 5 / math.sqrt(n) and abs(z.var() - 1) < 5 * math.sqrt(2 / n)
    assert np.abs(z).max() <= 5.77


def test_a_large_fill_is_the_same_on_one_thread_and_many():
    whole = np.empty(3 << 18, np.float32)
    native.stream_fill_normal(9, "noise", [2], whole)
    parts = np.empty_like(whole)
    for a in range(0, len(parts), 1000):
        native.stream_fill_normal(9, "noise", [2], parts[a : a + 1000], start=a)
    assert whole.tobytes() == parts.tobytes()


def test_fill_distributions():
    n = 200_000
    u = np.empty(n)
    native.stream_fill_uniform(7, "mask", [1], u)
    assert u.min() >= 0.0 and u.max() < 1.0
    ks_u = np.max(np.abs(np.sort(u) - (np.arange(n) + 0.5) / n)) + 0.5 / n
    z = np.empty(n)
    native.stream_fill_normal(7, "mask", [1], z)
    phi = 0.5 * (1 + np.vectorize(math.erf)(np.sort(z) / math.sqrt(2)))
    ks_z = np.max(np.abs(phi - (np.arange(n) + 0.5) / n)) + 0.5 / n
    bound = 1.95 / math.sqrt(n)  # KS critical value at alpha = 0.001
    assert ks_u < bound and ks_z < bound
    assert abs(z.mean()) < 5 / math.sqrt(n) and abs(z.var() - 1) < 5 * math.sqrt(2 / n)


def test_bad_outputs_raise():
    with pytest.raises(TypeError):
        native.stream_fill_uniform(1, "mask", [], np.empty(4, np.int32))
    with pytest.raises(ValueError):
        native.stream_fill_uniform(1, "mask", [], np.empty((4, 4))[:, ::2])
    with pytest.raises(ValueError):
        native.stream_fill_uniform(1, "mask", [], np.empty(4), start=2**64 - 2)


def test_fill_runs_in_a_forked_child_after_the_parent_ran_it():
    def call():
        z = np.empty(1 << 16, np.float32)
        native.stream_fill_normal(3, "noise", [0], z)
        return bool(np.isfinite(z).all())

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
