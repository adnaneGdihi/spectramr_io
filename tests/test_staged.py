"""Node-local copies: once registered, a copy serves every reader's next open with the same values
and the source's identity, in a forked child too; a missing copy or a changed source is not used."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

sio = pytest.importorskip("spectramr_io")
native = pytest.importorskip("spectramr_io._native")

ARRAY = np.random.default_rng(0).normal(size=(6, 8, 10)).astype(np.float32)
FORMATS = ["a.npy", "a.npz", "a.h5", "a.nii", "a.nii.gz", "a.mha", "a.nrrd", "a.mat", "a.pt"]


@pytest.fixture(autouse=True)
def _own_table():
    native.staged_clear()
    yield
    native.staged_clear()


def _write(path: Path) -> None:
    kind, raw = path.suffix, ARRAY.tobytes()
    if kind == ".h5":
        with pytest.importorskip("h5py").File(path, "w") as f:
            f.create_dataset("x", data=ARRAY, chunks=(1, 8, 10), compression="gzip")
    elif kind == ".mha":
        head = "NDims = 3\nDimSize = 10 8 6\nElementType = MET_FLOAT\nElementDataFile = LOCAL\n"
        path.write_bytes(head.encode() + raw)
    elif kind == ".nrrd":
        head = "NRRD0004\ntype: float\ndimension: 3\nsizes: 10 8 6\nendian: little\nencoding: raw"
        path.write_bytes(f"{head}\n\n".encode() + raw)
    elif kind == ".mat":
        pytest.importorskip("scipy.io").savemat(path, {"x": ARRAY})
    elif kind == ".pt":
        torch = pytest.importorskip("torch")
        torch.save(torch.from_numpy(ARRAY), path)
    elif kind == ".npz":
        np.savez(path, x=ARRAY)
    elif kind == ".npy":
        np.save(path, ARRAY)
    else:
        sio.save(str(path), ARRAY, affine=np.eye(4))


def _values(path: Path) -> bytes:
    key = "x" if path.suffix == ".mat" else None
    return np.ascontiguousarray(sio.load(str(path), key=key).array).tobytes()


def _stage(source: Path, name: str = "copy") -> Path:
    at = source.parent / name / source.name
    at.parent.mkdir()
    time.sleep(2.1)  # past the window in which a file has no usable identity
    identity = native.staged_identity(source)
    shutil.copy2(source, at)
    native.staged_register(source, at, identity)
    return at


def _stats() -> dict[str, int]:
    return dict(native.staged_stats())


@pytest.mark.parametrize("name", FORMATS)
def test_a_copy_serves_the_next_read_with_the_same_values(tmp_path: Path, name: str) -> None:
    source = tmp_path / name
    _write(source)
    before = _values(source)
    _stage(source)
    served = _stats()["served"]
    assert _values(source) == before
    assert _stats()["served"] > served


def test_a_missing_copy_falls_back_and_is_counted_once(tmp_path: Path) -> None:
    source = tmp_path / "a.npy"
    np.save(source, ARRAY)
    at, vanished = _stage(source), _stats()["vanished"]
    at.unlink()
    source_opens = _stats()["source"]
    for _ in range(3):
        assert np.array_equal(sio.load(str(source)).array, ARRAY)
    got = _stats()
    assert (got["entries"], got["vanished"]) == (0, vanished + 1)
    assert got["source"] >= source_opens + 3


def test_a_rewritten_source_is_read_itself(tmp_path: Path) -> None:
    source = tmp_path / "a.npy"
    np.save(source, ARRAY)
    _stage(source)
    np.save(source, ARRAY * 2)
    assert np.array_equal(sio.load(str(source)).array, ARRAY * 2)


def test_a_source_rewritten_during_the_copy_is_refused(tmp_path: Path) -> None:
    source, at = tmp_path / "a.npy", tmp_path / "b.npy"
    np.save(source, ARRAY)
    with pytest.raises(ValueError, match="changed less than 2 s ago"):
        native.staged_identity(source)
    time.sleep(2.1)
    identity = native.staged_identity(source)
    shutil.copy2(source, at)
    np.save(source, ARRAY[:3])
    with pytest.raises(ValueError, match="changed while it was copied"):
        native.staged_register(source, at, identity)
    with pytest.raises(ValueError, match="identity"):
        native.staged_register(source, at, "not an identity")


def test_a_forked_child_reads_the_copy(tmp_path: Path) -> None:
    source = tmp_path / "a.npy"
    np.save(source, ARRAY)
    _stage(source)
    served = _stats()["served"]
    pid = os.fork()
    if pid == 0:
        ok = np.array_equal(sio.load(str(source)).array, ARRAY) and _stats()["served"] == served + 1
        os._exit(0 if ok else 1)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0


def test_first_use_lists_each_file_once_in_item_order(tmp_path: Path) -> None:
    paths = [str(tmp_path / f"{k}.h5") for k in "abc"]
    entries = [(p, s, p, [], []) for p in paths for s in range(2)]
    options = [
        ("head.CoilCombineTransform.method", "rss"),
        ("head.CoilCombineTransform.pairing", "slice_interleave"),
        ("precision", "single"), ("compute", None),
    ]  # fmt: skip
    index = native.DatasetIndex("universal_fastmri_h5", entries, options)
    assert native.staged_first_use(index, [5, 0, 4, 1]) == [paths[2], paths[0]]
    with pytest.raises((IndexError, ValueError)):
        native.staged_first_use(index, [6])


def test_copies_registered_in_the_middle_of_a_pass_change_no_batch(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    plane = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)

    rng, paths = np.random.default_rng(1), []
    for k in range(6):
        paths.append(tmp_path / f"{k}.h5")
        ksp = rng.normal(size=(4, 2, 16, 16)) + 1j * rng.normal(size=(4, 2, 16, 16))
        with h5py.File(paths[-1], "w") as f:
            f.create_dataset(
                "kspace", data=ksp.astype(np.complex64), chunks=(1, 2, 16, 16), compression="gzip"
            )

    class Slices:
        def __init__(self) -> None:
            entries = [(str(p), s, p.stem, [], []) for p in paths for s in range(4)]
            options = [
                ("head.CoilCombineTransform.method", "rss"),
                ("head.CoilCombineTransform.pairing", "slice_interleave"),
                ("precision", "single"), ("compute", None),
            ]  # fmt: skip
            self._core = native.DatasetIndex("universal_fastmri_h5", entries, options)

        def __len__(self) -> int:
            return len(self._core)

        def __getitem__(self, i: int):
            return self._core.get(i, plane.ScalarImage, plane.Subject, None)  # no NIfTI file here

    def one_pass(stage_after: int | None) -> list[bytes]:
        loader = plane.SubjectsLoader(Slices(), batch_size=2, num_workers=2)
        out = []
        for k, batch in enumerate(loader):
            if k == stage_after:
                for p in paths:
                    _stage(p, f"copy_{p.stem}")
            out.append(
                b"".join(v["data"].numpy().tobytes() for v in batch.values() if isinstance(v, dict))
            )
        return out

    whole, served = one_pass(None), _stats()["served"]
    assert len(set(whole)) == 12
    assert one_pass(3) == whole
    assert _stats()["served"] > served and _stats()["entries"] == 6
