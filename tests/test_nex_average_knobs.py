"""``average_reps``' ``mode``, ``exclude_index``, ``pair_position``, ``shifts`` and ``threads``
against ``m4raw_dataset._average_reps``, the owner of the loader's online NEX target.

Owner and host agree bitwise on ``complex_mean`` without shifts and are allclose elsewhere (the
owner sums the phase inner product and rotates in float32; the supplied-shift ramp is within 2 ulp
of torch's multiply). Every ``PARITY`` line is a measured maximum. The planted violations each move
the result by more than ``PLANT`` times the tolerance, so the assertions can fail.
"""

from __future__ import annotations

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
owner_ds = pytest.importorskip("spectramr.data.datasets.m4raw_dataset")
owner_reg = pytest.importorskip("spectramr.data.datasets.m4raw_registration")

from spectramr_io import dispatch, gpu, nex  # noqa: E402

CUDA = gpu.available() and torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")
TOL = 1e-4
TOL_DEVICE = 1e-5
PLANT = 30
SHAPE = (6, 2, 32, 24)
SHIFTS = [(0.0, 0.0), (1.5, -2.0), (-0.5, 1.0), (2.0, 0.5)]


def noise(seed: int, shape=SHAPE) -> np.ndarray:
    g = np.random.default_rng(seed)
    return (g.standard_normal(shape) + 1j * g.standard_normal(shape)).astype(np.complex64)


def group(n: int = 4, seed: int = 0, shape=SHAPE) -> list[np.ndarray]:
    """``n`` noisy repetitions, each rotated by its own global phase."""
    base = noise(seed, shape)
    return [
        (base * np.exp(1j * 0.9 * j) + 0.05 * noise(seed + 50 + j, shape)).astype(np.complex64)
        for j in range(n)
    ]


def owner(reps, mode="phase_aligned_mean", exclude=None, shifts=None, pair=0) -> np.ndarray:
    ts = [torch.from_numpy(r) for r in reps]
    return owner_ds._average_reps(ts, mode, exclude, shifts, pair).numpy()


def asis(shifts):
    """The owner's ``shifts=None``: average as acquired, which here is ``registration="none"``."""
    return None if shifts is not None else "none"


def rel(a, b) -> float:
    return float(np.abs(a - b).max() / np.abs(b).max())


CASES = [
    ("complex_mean", None, None),
    ("complex_mean", 2, None),
    ("complex_mean", 0, SHIFTS),
    ("phase_aligned_mean", None, None),
    ("phase_aligned_mean", 1, None),
    ("phase_aligned_mean", 3, SHIFTS),
    ("phase_aligned_mean", None, SHIFTS),
    ("rep_pair", 0, None),
    ("rep_pair", 2, SHIFTS),
]


@pytest.mark.parametrize(("mode", "exclude", "shifts"), CASES)
def test_cpu_matches_the_owner(mode, exclude, shifts):
    reps = group()
    got = nex.average_reps(
        reps, mode=mode, exclude_index=exclude, shifts=shifts, registration=asis(shifts)
    )
    want = owner(reps, mode, exclude, shifts)
    err = rel(got.kspace, want)
    print(f"PARITY cpu {mode} ex={exclude} shifts={shifts is not None} rel={err:.3e}")
    assert err < TOL
    if mode == "complex_mean" and shifts is None:
        np.testing.assert_array_equal(got.kspace, want)
    assert got.window is None if shifts else got.window is not None
    if shifts:
        np.testing.assert_array_equal(got.shifts, np.asarray(shifts))
        assert got.registration == "supplied"


@pytest.mark.parametrize("pair", [0, 1, 2])
def test_rep_pair_position_matches_the_owner(pair):
    reps = group()
    got = nex.average_reps(reps, mode="rep_pair", exclude_index=1, pair_position=pair)
    assert rel(got.kspace, owner(reps, "rep_pair", 1, None, pair)) < TOL


def test_three_repetition_leave_one_out_matches_the_owner_with_estimated_shifts():
    reps = group(3, seed=7)
    ts = [torch.from_numpy(r) for r in reps]
    w = owner_reg.registration_window(SHAPE[0])
    est = owner_reg.group_shifts([t[w.start : w.stop] for t in ts])
    got = nex.average_reps(reps, exclude_index=0)
    want = owner(reps, "phase_aligned_mean", 0, est)
    assert rel(got.kspace, want) < TOL


def test_threads_do_not_change_the_result():
    shape = (4, 4, 128, 128)
    reps = group(3, 3, shape)
    base = nex.average_reps(reps, shifts=SHIFTS[:3], exclude_index=1, threads=1).kspace
    for t in (2, 4, 8):
        got = nex.average_reps(reps, shifts=SHIFTS[:3], exclude_index=1, threads=t).kspace
        np.testing.assert_array_equal(got, base)
    with pytest.raises(ValueError, match="threads must be positive"):
        nex.average_reps(reps, threads=0)


def test_unknown_and_contradictory_arguments_raise():
    reps = group(3)
    cases = [
        ({"mode": "median"}, "Unknown target_mode"),
        ({"mode": "r2r"}, "not an average"),
        ({"mode": "rep_pair"}, "exclude_index"),
        ({"exclude_index": 3}, "outside"),
        ({"exclude_index": -1}, "non-negative"),
        ({"mode": "rep_pair", "exclude_index": 0, "pair_position": 2}, "position 2"),
        ({"shifts": SHIFTS[:2]}, "need \\(3, 2\\)"),
        ({"shifts": [(0, 0), (np.nan, 0), (0, 0)]}, "finite"),
        ({"shifts": SHIFTS[:3], "registration": "translation"}, "replace the estimate"),
    ]
    for kw, msg in cases:
        with pytest.raises(ValueError, match=msg):
            nex.average_reps(reps, **kw)
    with pytest.raises(ValueError, match="no repetitions"):
        nex.average_reps(reps[:1], exclude_index=0)


def test_planted_violations_move_the_result():
    reps = group()
    good = nex.average_reps(reps, exclude_index=2, shifts=SHIFTS).kspace
    wrong_anchor = nex.average_reps(reps, shifts=SHIFTS).kspace  # dropped exclusion
    no_shift = nex.average_reps(reps, exclude_index=2, registration="none").kspace
    flipped = nex.average_reps(reps, exclude_index=2, shifts=[(-y, -x) for y, x in SHIFTS]).kspace
    anchor_first = owner(reps, "phase_aligned_mean", None, SHIFTS)  # phase frame of rep 0
    for bad in (wrong_anchor, no_shift, flipped, anchor_first):
        assert rel(bad, good) > PLANT * TOL


@needs_cuda
@pytest.mark.parametrize(("mode", "exclude", "shifts"), CASES)
def test_cuda_matches_the_host(mode, exclude, shifts):
    reps = group()
    kw = {"mode": mode, "exclude_index": exclude, "shifts": shifts, "registration": asis(shifts)}
    host = nex.average_reps(reps, **kw)
    dev = nex.average_reps([torch.from_numpy(r).cuda() for r in reps], **kw)
    err = rel(dev.kspace.cpu().numpy(), host.kspace)
    print(f"PARITY cuda {mode} ex={exclude} shifts={shifts is not None} rel={err:.3e}")
    assert dev.backend == "cuda" and err < TOL_DEVICE
    np.testing.assert_allclose(dev.shifts, host.shifts, atol=1e-9)


@needs_cuda
def test_cuda_refuses_host_threads_and_bad_arguments():
    reps = [torch.from_numpy(r).cuda() for r in group(3)]
    with pytest.raises(ValueError, match="threads is a host knob"):
        nex.average_reps(reps, exclude_index=0, threads=2)
    with pytest.raises(ValueError, match="outside"):
        nex.average_reps(reps, exclude_index=5)
    with pytest.raises(ValueError, match="Unknown target_mode"):
        nex.average_reps(reps, mode="median")
    assert dispatch.refuse_host_threads  # the same refusal as every other CUDA entry
