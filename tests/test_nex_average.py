"""The registered NEX average and its files against their Python owner and the real M4Raw tree.

Owner: ``nex_averaging`` (``average_group``, ``average_split``, ``group_split``) over
``m4raw_dataset._average_reps`` and ``m4raw_registration.group_shifts``. Allclose, not bitwise: the
owner sums the phase inner product and rotates in float32 where this sums in float64. Every
``PARITY`` line is a measured maximum, so the tolerances can be re-derived. The existing
``nex_averaged`` tree holds the unregistered average, so it is compared with ``registration="none"``.
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import pytest

native = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
owner = pytest.importorskip("spectramr.data.nex_averaging")
owner_ds = pytest.importorskip("spectramr.data.datasets.m4raw_dataset")
owner_reg = pytest.importorskip("spectramr.data.datasets.m4raw_registration")

from spectramr_io import gpu, nex  # noqa: E402

CUDA = gpu.available() and torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")
ROOT = Path(os.environ.get("M4RAW_ROOT", "/project/johnsson/agdihi/gan_mri/databases/m4raw"))
VAL = "multicoil_val/multicoil_val"
needs_data = pytest.mark.skipif(not (ROOT / "data" / VAL).is_dir(), reason="needs the M4Raw tree")

#: Average against the owner's, relative to the owner's peak: the owner's float32 phase sums.
TOL_OWNER = 1e-4
#: The device average against the host one: both sum in float64; sin/cos, atan2 and the reduction
#: order differ.
TOL_DEVICE = 1e-5
#: Every planted violation moves the result by more than this many times the tolerance.
PLANT = 30
SHAPE = (6, 2, 32, 24)


def noise(seed: int, shape=SHAPE) -> np.ndarray:
    g = np.random.default_rng(seed)
    return (g.standard_normal(shape) + 1j * g.standard_normal(shape)).astype(np.complex64)


def group(seed: int = 0, n: int = 3, shape=SHAPE) -> list[np.ndarray]:
    """``n`` repetitions of one volume, displaced and rotated against the first, with fresh noise."""
    base = noise(seed, shape)
    moves = [(0.0, 0.0), (1.5, -2.0), (-0.5, 1.0), (2.0, 0.5)]
    out = []
    for j in range(n):
        k = owner_reg.shift_kspace(torch.from_numpy(base), *moves[j]).numpy()
        out.append((k * np.exp(1j * 0.7 * j) + 0.05 * noise(seed + 100 + j, shape)).astype(np.complex64))
    return out


def owner_average(reps: list[np.ndarray]):
    ts = [torch.from_numpy(r) for r in reps]
    w = owner_reg.registration_window(ts[0].shape[0])
    shifts = owner_reg.group_shifts([t[w.start : w.stop] for t in ts])
    avg = owner_ds._average_reps(ts, "phase_aligned_mean", shifts=shifts)
    return avg.numpy(), shifts


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max() / np.abs(b).max())


def same_nonfinite(a: np.ndarray, b: np.ndarray) -> bool:
    return bool((np.isnan(a) == np.isnan(b)).all() and (np.isinf(a) == np.isinf(b)).all())


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_cpu_average_matches_the_owner(n):
    reps = group(1, n)
    got = nex.average_reps(reps)
    want, shifts = owner_average(reps)
    err = rel(got.kspace, want)
    print(f"PARITY cpu n={n} kspace rel={err:.3e} shifts={np.abs(got.shifts - np.asarray(shifts)).max():.3e}")
    assert got.backend == "cpu" and got.registration == "translation"
    win = owner_reg.registration_window(SHAPE[0])
    assert got.window == (win.start, win.stop)
    np.testing.assert_allclose(got.shifts, np.asarray(shifts), atol=1e-9)
    assert err < TOL_OWNER


def test_cpu_dtype_and_tensor_paths():
    reps = group(2, 3)
    a = nex.average_reps(reps)
    t = nex.average_reps([torch.from_numpy(r) for r in reps])
    assert isinstance(t.kspace, torch.Tensor)
    np.testing.assert_array_equal(t.kspace.numpy(), a.kspace)
    d = nex.average_reps([r.astype(np.complex128) for r in reps])
    assert d.kspace.dtype == np.complex128 and rel(d.kspace.astype(np.complex64), a.kspace) < 1e-5


def test_registration_none_is_the_unregistered_mean_and_unknown_raises():
    reps = group(3, 3)
    got = nex.average_reps(reps, registration="none")
    ts = [torch.from_numpy(r) for r in reps]
    want = owner_ds._average_reps(ts, "phase_aligned_mean").numpy()
    assert rel(got.kspace, want) < TOL_OWNER and not got.shifts.any()
    with pytest.raises(ValueError, match="'translation' or 'none'"):
        nex.average_reps(reps, registration="rigid")
    with pytest.raises(ValueError, match="no repetitions"):
        nex.average_reps([])
    with pytest.raises(ValueError, match="share one shape"):
        nex.average_reps([reps[0], reps[1][:5]])


def test_planted_violations_move_the_average():
    reps = group(4, 3)
    good = nex.average_reps(reps).kspace
    ts = [torch.from_numpy(r) for r in reps]
    no_align = torch.stack(ts).mean(0).numpy()  # dropped phase alignment
    no_reg = nex.average_reps(reps, registration="none").kspace  # dropped registration
    two = nex.average_reps(reps[:2]).kspace  # wrong repetition count
    for bad in (no_align, no_reg, two):
        assert rel(bad, good) > PLANT * TOL_OWNER


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
def test_non_finite_positions_match_the_owner(bad):
    reps = group(5, 3)
    # outside the registration window, so the shifts stay finite
    reps[1][0, 1, 3, 4] = complex(float(bad), 0.0)
    got = nex.average_reps(reps)
    want, _ = owner_average(reps)
    print(
        f"PARITY nonfinite {bad} nan={int(np.isnan(got.kspace).sum())} inf={int(np.isinf(got.kspace).sum())}"
    )
    assert same_nonfinite(got.kspace, want)
    fin = np.isfinite(want)
    assert rel(got.kspace[fin], want[fin]) < TOL_OWNER


def write_h5(path: Path, kspace: np.ndarray, *, real: bool = False, recon: bool = True) -> Path:
    with h5py.File(path, "w") as f:
        data = np.stack([kspace.real, kspace.imag], axis=-1) if real else kspace
        f.create_dataset("kspace", data=data, chunks=(1, *data.shape[1:]))
        f["kspace"].attrs["unit"] = "arb"
        f.create_dataset("ismrmrd_header", data="<header/>")
        if recon:
            f.create_dataset("reconstruction_rss", data=np.zeros((SHAPE[0], 8, 8), np.float32))
        f.attrs["acquisition"] = "AXT1"
        f.attrs["patient_id"] = "abc"
        f.attrs["max"] = 1.25
    return path


def attrs_of(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        return {k: (v.dtype.str if hasattr(v, "dtype") else type(v).__name__, np.asarray(v).tolist())
                for k, v in f.attrs.items()}  # fmt: skip


def layout_of(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        return {k: (f[k].shape, f[k].dtype.str, f[k].chunks, f[k].compression, f[k].compression_opts,
                    f[k].shuffle, {a: np.asarray(v).tolist() for a, v in f[k].attrs.items()})
                for k in f}  # fmt: skip


def assert_same_file(ours: Path, theirs: Path) -> float:
    """Same datasets, storage and attributes; returns the k-space error against ``theirs``."""
    assert attrs_of(ours) == attrs_of(theirs)
    assert layout_of(ours) == layout_of(theirs)
    with h5py.File(ours) as a, h5py.File(theirs) as b:
        return rel(a["kspace"][()], b["kspace"][()])


def make_group(tmp_path: Path, reps: list[np.ndarray], real: bool = False):
    d = tmp_path / "src"
    d.mkdir(exist_ok=True)
    return [write_h5(d / f"2022010101_T1{j + 1:02d}.h5", r, real=real) for j, r in enumerate(reps)]


@pytest.mark.parametrize("real", [False, True], ids=["complex", "real_pair"])
def test_file_matches_the_owner(tmp_path, real):
    paths = make_group(tmp_path, group(6, 3), real)
    theirs, ours = tmp_path / "owner.h5", tmp_path / "ours.h5"
    owner.average_group(paths, theirs)
    rec = nex.average_group(paths, ours, device="cpu")
    err = assert_same_file(ours, theirs)
    print(f"PARITY file real={real} kspace rel={err:.3e}")
    assert err < TOL_OWNER and rec["status"] == "averaged" and len(rec["shifts"]) == 3
    with h5py.File(ours) as f:
        assert "reconstruction_rss" not in f and list(f.attrs["dropped_kspace_derived_datasets"]) == [
            "reconstruction_rss"
        ]


def test_file_without_dropped_datasets_matches_the_owner(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    paths = [write_h5(d / f"2022010101_T2{j + 1:02d}.h5", r, recon=False) for j, r in enumerate(group(7, 2))]
    theirs, ours = tmp_path / "owner.h5", tmp_path / "ours.h5"
    owner.average_group(paths, theirs)
    nex.average_group(paths, ours, device="cpu")
    assert assert_same_file(ours, theirs) < TOL_OWNER


def test_planted_file_violations_fail_the_comparison(tmp_path):
    paths = make_group(tmp_path, group(8, 3))
    theirs, ours = tmp_path / "owner.h5", tmp_path / "ours.h5"
    owner.average_group(paths, theirs)
    nex.average_group(paths, ours, device="cpu")
    assert assert_same_file(ours, theirs) < TOL_OWNER
    wrong_count = tmp_path / "two.h5"  # wrong repetition count
    nex.average_group(paths[:2], wrong_count, device="cpu")
    with pytest.raises(AssertionError):
        assert_same_file(wrong_count, theirs)
    missing = tmp_path / "missing.h5"  # a missing attribute
    nex.average_group(paths, missing, device="cpu")
    with h5py.File(missing, "r+") as f:
        del f.attrs["nex_registration_shifts"]
    with pytest.raises(AssertionError):
        assert_same_file(missing, theirs)
    plain = tmp_path / "plain.h5"  # dropped phase alignment: the plain mean written in its place
    with h5py.File(theirs) as t:
        shape = t["kspace"].shape
    nex._copy_kspace(paths[0], plain, np.mean([nex.read_kspace(p) for p in paths], 0), {})
    with h5py.File(plain) as a, h5py.File(theirs) as b:
        assert rel(a["kspace"][()], b["kspace"][()]) > PLANT * TOL_OWNER and a["kspace"].shape == shape


def test_mixed_grids_are_refused(tmp_path):
    a, b = group(9, 2), group(10, 1, (6, 2, 16, 24))
    d = tmp_path / "src"
    d.mkdir()
    paths = [write_h5(d / "2022010101_T101.h5", a[0]), write_h5(d / "2022010101_T102.h5", b[0])]
    rec = nex.average_group(paths, tmp_path / "o.h5", device="cpu")
    assert rec == owner.average_group(paths, tmp_path / "t.h5")
    assert rec["status"].startswith("refused: repetitions on different grids")
    assert not (tmp_path / "o.h5").exists()


def test_split_matches_the_owner_and_refuses(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for subj in ("2022010101", "2022010102"):
        for c, n in (("T1", 3), ("FLAIR", 2)):
            for j, r in enumerate(group(11, n)):
                write_h5(src / f"{subj}_{c}{j + 1:02d}.h5", r)
    assert {k: [p.name for p in v] for k, v in nex.group_split(src).items()} == {
        k: [p.name for p in v] for k, v in owner.group_split(src).items()
    }
    theirs, ours = tmp_path / "t", tmp_path / "o"
    want = owner.average_split(src, theirs)
    got = nex.average_split(src, ours, device="cpu")
    assert [{k: v for k, v in r.items() if k != "shifts"} for r in got] == [
        {k: v for k, v in r.items() if k != "shifts"} for r in want
    ]
    for r in got:
        assert assert_same_file(ours / r["file"], theirs / r["file"]) < TOL_OWNER
    with pytest.raises(FileExistsError):
        nex.average_split(src, ours, device="cpu")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        nex.group_split(empty)
    write_h5(src / "2022010103_T100.h5", noise(1))
    with pytest.raises(ValueError, match="already an average"):
        nex.group_split(src)
    (src / "2022010103_T100.h5").unlink()
    write_h5(src / "odd.h5", noise(1))
    with pytest.raises(ValueError, match="is not <subject>_<contrast><NN>.h5"):
        nex.group_split(src)


def test_estimator_constants_are_the_owners():
    assert native.nex_estimator() == (owner_reg.REGISTRATION_SLICES, owner_reg.SHIFT_UPSAMPLE)
    assert nex.AVERAGE_MODE == owner.AVERAGE_MODE and nex.AVERAGE_REGISTRATION == owner.AVERAGE_REGISTRATION


def real_groups(n: int = 3) -> list[tuple[str, list[Path]]]:
    src = ROOT / "data" / VAL
    groups = {}
    for p in sorted(src.glob("*.h5")):
        groups.setdefault(p.stem[:-2], []).append(p)
    pick = [(k, v) for k, v in groups.items() if len(v) >= 2 and k.endswith(("_T1", "_FLAIR", "_T2"))]
    return pick[:n]


@needs_data
def test_real_groups_match_the_owner(tmp_path):
    for key, paths in real_groups():
        theirs, ours = tmp_path / f"{key}_o.h5", tmp_path / f"{key}_n.h5"
        owner.average_group(paths, theirs)
        nex.average_group(paths, ours, device="cpu")
        err = assert_same_file(ours, theirs)
        print(f"REAL owner {key} n={len(paths)} kspace rel={err:.3e}")
        assert err < TOL_OWNER


@needs_data
def test_real_groups_match_the_existing_unregistered_tree():
    for key, paths in real_groups():
        stored = ROOT / "nex_averaged" / VAL / f"{key}00.h5"
        if not stored.is_file():
            pytest.skip(f"{stored} is not in the tree")
        got = nex.average_reps([nex.read_kspace(p) for p in paths], registration="none")
        want = nex.read_kspace(stored)
        err = rel(got.kspace, want)
        print(f"REAL tree {key} n={len(paths)} kspace rel={err:.3e}")
        assert err < TOL_OWNER
        shared = {"acquisition", "patient_id", "max"}
        with h5py.File(stored) as t, h5py.File(paths[0]) as s:
            assert all(np.all(t.attrs[k] == s.attrs[k]) for k in shared)
            assert list(t.attrs["nex_average_sources"]) == [p.name for p in paths]
            assert t.attrs["nex_average_count"] == len(paths) and t.attrs["nex_phase_anchor"] == paths[0].name


@needs_cuda
@pytest.mark.parametrize("n", [1, 2, 3])
def test_cuda_matches_the_host(n):
    reps = group(12, n)
    host = nex.average_reps(reps)
    dev = nex.average_reps([torch.from_numpy(r).cuda() for r in reps])
    err = rel(dev.kspace.cpu().numpy(), host.kspace)
    print(f"PARITY cuda n={n} kspace rel={err:.3e} shifts={np.abs(dev.shifts - host.shifts).max():.3e}")
    assert dev.backend == "cuda" and dev.kspace.is_cuda
    np.testing.assert_allclose(dev.shifts, host.shifts, atol=1e-9)
    assert err < TOL_DEVICE


@needs_cuda
def test_cuda_none_registration_and_nonfinite_and_refusals():
    reps = group(13, 3)
    host = nex.average_reps(reps, registration="none")
    dev = nex.average_reps([torch.from_numpy(r).cuda() for r in reps], registration="none")
    assert rel(dev.kspace.cpu().numpy(), host.kspace) < TOL_DEVICE and not dev.shifts.any()
    for bad in (np.nan, np.inf):
        r2 = group(14, 3)
        r2[1][0, 1, 3, 4] = bad
        h = nex.average_reps(r2).kspace
        d = nex.average_reps([torch.from_numpy(r).cuda() for r in r2]).kspace.cpu().numpy()
        assert same_nonfinite(d, h)
        fin = np.isfinite(h)
        assert rel(d[fin], h[fin]) < TOL_DEVICE
    with pytest.raises(NotImplementedError, match="complex64"):
        nex.average_reps([torch.from_numpy(r.astype(np.complex128)).cuda() for r in reps])
    with pytest.raises(ValueError, match="mixes devices"):
        nex.average_reps([torch.from_numpy(reps[0]).cuda(), torch.from_numpy(reps[1])])
    with pytest.raises(ValueError, match="'translation' or 'none'"):
        nex.average_reps([torch.from_numpy(r).cuda() for r in reps], registration="rigid")


@needs_cuda
def test_cuda_file_matches_the_owner(tmp_path):
    paths = make_group(tmp_path, group(15, 3))
    theirs, ours = tmp_path / "owner.h5", tmp_path / "ours.h5"
    owner.average_group(paths, theirs)
    nex.average_group(paths, ours, device="cuda")
    assert assert_same_file(ours, theirs) < TOL_OWNER


@needs_cuda
@needs_data
def test_cuda_real_group_matches_the_host():
    for key, paths in real_groups(2):
        reps = [nex.read_kspace(p) for p in paths]
        host = nex.average_reps(reps)
        dev = nex.average_reps([torch.from_numpy(r).cuda() for r in reps])
        err = rel(dev.kspace.cpu().numpy(), host.kspace)
        print(
            f"REAL cuda {key} n={len(paths)} kspace rel={err:.3e}"
            f" shifts={np.abs(dev.shifts - host.shifts).max():.3e}"
        )
        assert err < TOL_DEVICE and np.abs(dev.shifts - host.shifts).max() < 0.021
