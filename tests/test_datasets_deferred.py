"""`dataset_defer_coil_head`: an index that serves every coil, and the stage that gives the items
the index serves with its head, on the host and through a device chain."""

from __future__ import annotations

import pickle

import h5py
import numpy as np
import pytest

native = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
plane = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)

from spectramr_io import _native, gpu
from spectramr_io.transfer import to_device

FAMILY = "universal_fastmri_h5"
GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)


def _index(folder, method, extra=()):
    g = np.random.default_rng(0)
    entries = []
    for n in range(2):
        path = folder / f"v{n}.h5"
        if not path.exists():
            with h5py.File(path, "w") as f:
                k = g.standard_normal((3, 4, 16, 12)) + 1j * g.standard_normal((3, 4, 16, 12))
                f["kspace"] = k.astype(np.complex64)
        entries.append((str(path), None, "g", [], [("file_id", f"f{n}")]))
    head = "head.CoilCombineTransform."
    options = [(f"{head}method", method), (f"{head}pairing", "slice_interleave")]
    options += [("precision", "single"), ("compute", None), *extra]
    return native.DatasetIndex(FAMILY, entries, options)


def _get(idx, i):
    from spectramr.data.encodings import read_nifti

    return idx.get(i, plane.ScalarImage, plane.Subject, read_nifti)


def _shell(name, options):
    from spectramr_io.subjects.transform import NativeStage, Transform

    class Head(NativeStage, Transform):
        _plane_stage = name

        def _plane_options(self):
            return dict(options)

    return Head()


METHODS = ["rss", "rss_image", "flatten", "magnitude"]


@pytest.mark.parametrize("method", METHODS)
def test_the_stage_on_the_raw_item_is_the_index_with_its_head(tmp_path, method):
    idx = _index(tmp_path, method)
    raw, stage, options = _native.dataset_defer_coil_head(idx)
    assert raw.digest() != idx.digest() and len(raw) == len(idx)
    raw = pickle.loads(pickle.dumps(raw))
    for i in range(2):
        want, item = _get(idx, i), _get(raw, i)
        assert item["kspace"].data.shape[0] == 4
        got = _shell(stage, options)(item)
        for key in ("kspace", "input", "target"):
            assert torch.equal(got[key].data, want[key].data), key


def test_an_index_with_nothing_to_leave_out_or_nothing_left_says_so(tmp_path):
    assert _native.dataset_defer_coil_head(_index(tmp_path, "none")) is None
    raw, *_ = _native.dataset_defer_coil_head(_index(tmp_path, "rss"))
    with pytest.raises(ValueError, match="already"):
        _native.dataset_defer_coil_head(raw)


@GPU
@pytest.mark.parametrize("method", METHODS)
def test_a_device_chain_starts_with_the_head(tmp_path, method):
    from spectramr_io.gpu_chain import PlaneKey, chain_input, run_chain

    idx = _index(tmp_path, method)
    raw, stage, options = _native.dataset_defer_coil_head(idx)
    chain = plane.Compose([_shell(stage, options), plane.RandomFlip(axes=(0,), p=1.0)])
    host = _native.plane_collate([dict(_get(raw, i)) for i in range(2)])
    moved = chain_input(to_device(host, "cuda"), host)
    got = run_chain(chain, moved, key=PlaneKey(3, 0, ["0", "1"]))
    gpu.check()
    flip = plane.Compose([plane.RandomFlip(axes=(0,), p=1.0)])
    done = []
    for i in range(2):
        with plane.draw_scope(str(i), pass_index=0, seed=3):
            done.append(dict(flip(_get(idx, i))))
    want = _native.plane_collate(done)
    for key in ("kspace", "input", "target"):
        g, w = got[key]["data"].cpu(), want[key]["data"]
        assert (g.dtype, g.shape) == (w.dtype, w.shape), key
        assert float((g - w).abs().max()) <= 1e-6 * float(w.abs().max()), key
