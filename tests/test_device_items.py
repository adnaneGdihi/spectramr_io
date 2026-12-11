"""The device item tier through the plane loader and ``DevicePrefetcher``: the device batch is
bitwise the batch without the tier, under each budget, worker count and policy; later passes are
served as holes; the device budget is never exceeded; a dataset that hands back another object
than the index built gets no holes; a plain loop never sees a hole; a ``HoledBatch`` reached by
anything but ``to_device`` raises on every access; and the knob is checked and stamped.

The first configure of a process wins, so every scenario runs in a fresh interpreter.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
torch = pytest.importorskip("torch")
native = pytest.importorskip("spectramr_io")
pytest.importorskip("spectramr.data.plane", exc_type=ImportError)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the device tier needs CUDA")

_CHILD = textwrap.dedent(
    """
    import copy, hashlib, json, sys
    import torch
    import spectramr_io as native
    from spectramr.data import plane
    from spectramr.data.plane import SubjectsLoader
    from spectramr.data.plane.draws import draw_scope
    from spectramr.data.volumes.encodings import read_nifti

    cfg = json.loads(sys.argv[1])
    if cfg["items"] is not None:
        native.reader_cache_configure_items(cfg["items"], item_policy=cfg["policy"])
    if cfg["device"] is not None:
        native.reader_cache_configure_device_items(cfg["device"])

    class DS:
        def __init__(self, paths):
            entries = [(p, s, p, [], []) for p in paths for s in range(4)]
            self._core = native.DatasetIndex("universal_fastmri_h5", entries, [
                ("head.CoilCombineTransform.method", "rss"),
                ("head.CoilCombineTransform.pairing", "slice_interleave"),
                ("precision", "single"), ("compute", None)])
        def __len__(self):
            return len(self._core)
        def __getitem__(self, i):
            s = self._core.get(i, plane.ScalarImage, plane.Subject, read_nifti)
            return copy.deepcopy(s) if cfg["copying"] else s

    loader = SubjectsLoader(DS(cfg["paths"]), batch_size=3, num_workers=cfg["workers"],
                            shuffle=True)
    out, peak, manifests = [], 0, 0
    for p in range(cfg["passes"]):
        loader.set_epoch(p)
        h = hashlib.blake2b(digest_size=16)
        with draw_scope("t", pass_index=p, seed=5):
            if cfg["move"] == "prefetch":
                batches = native.DevicePrefetcher(loader, "cuda", depth=2)
            elif cfg["move"] == "to_device":
                batches = (native.to_device(b, "cuda") for b in loader)
            else:
                batches = iter(loader)
            for b in batches:
                manifests += type(b).__name__ == "HoledBatch"
                h.update(b["kspace"]["data"].cpu().numpy().tobytes())
                a = b["kspace"]["affine"]  # numpy from the collate, never moved
                h.update((a.cpu().numpy() if isinstance(a, torch.Tensor) else a).tobytes())
                peak = max(peak, native.reader_cache_stats()["device_bytes_resident"])
        out.append(h.hexdigest())
    print(json.dumps({"digests": out, "stats": dict(native.reader_cache_stats()), "peak": peak,
                      "manifests": manifests}))
    """
)


def _write(root):
    root.mkdir(exist_ok=True)
    out = []
    g = np.random.default_rng(11)
    for n in range(5):
        k = g.standard_normal((4, 3, 16, 12)) + 1j * g.standard_normal((4, 3, 16, 12))
        path = root / f"f{n}.h5"
        with h5py.File(path, "w") as f:
            f["kspace"] = k.astype(np.complex64)
        out.append(str(path))
    return out


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    out = _write(tmp_path_factory.mktemp("device_items"))
    # Files changed within the reader cache's racy window (2 s) are served but never kept.
    time.sleep(2.1)
    return out


def run(paths, device=None, items=None, policy="belady", workers=0, move="prefetch", passes=3,
        copying=False) -> dict:
    cfg = {"paths": paths, "device": device, "items": items, "policy": policy,
           "workers": workers, "move": move, "passes": passes, "copying": copying}
    r = subprocess.run([sys.executable, "-c", _CHILD, json.dumps(cfg)], capture_output=True,
                       check=False, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-1500:]
    return json.loads(r.stdout.strip().splitlines()[-1])


SLOT = 16 * 12 * 8 + 16 * 8  # one combined slice, complex64, and its affine (an upper bound)


@cuda
@pytest.mark.parametrize("workers", [0, 4])
@pytest.mark.parametrize("policy", ["belady", "lru"])
@pytest.mark.parametrize("frac", [0.25, None])
def test_the_device_batch_does_not_depend_on_the_tier(paths, workers, policy, frac):
    off = run(paths, workers=workers)
    budget = int(frac * 20 * SLOT) if frac else 1 << 30
    on = run(paths, device=budget, workers=workers, policy=policy, items=0)
    assert on["digests"] == off["digests"]
    assert on["peak"] <= budget and on["stats"]["device_pinned"] == 0, on["stats"]
    assert on["manifests"] == 0  # a HoledBatch never reaches the caller
    if frac is None:
        assert on["stats"]["device_holes"] >= 2 * 20, on["stats"]


@cuda
@pytest.mark.parametrize("move", ["to_device", "host"])
def test_a_loop_outside_the_prefetcher_never_sees_a_hole(paths, move):
    off = run(paths, move=move)
    on = run(paths, device=1 << 30, move=move, workers=4)
    assert on["digests"] == off["digests"] and on["manifests"] == 0
    assert on["stats"]["device_holes"] == 0 and on["stats"]["device_admitted"] == 0, on["stats"]


@cuda
def test_a_dataset_that_hands_back_a_copy_gets_no_holes(paths):
    off = run(paths, copying=True)
    on = run(paths, device=1 << 30, copying=True)
    assert on["digests"] == off["digests"]
    assert on["stats"]["device_holes"] == 0 and on["stats"]["device_admitted"] == 0, on["stats"]


_RAW = textwrap.dedent(
    """
    import copy, io, json, pickle, sys
    import torch
    import spectramr_io as native
    from spectramr_io.device_items import HoledBatch, consumer
    from spectramr.data import plane
    from spectramr.data.plane import SubjectsLoader
    from spectramr.data.volumes.encodings import read_nifti

    native.reader_cache_configure_device_items(1 << 30)

    class DS:
        def __init__(self, paths):
            entries = [(p, s, p, [], []) for p in paths for s in range(4)]
            self._core = native.DatasetIndex("universal_fastmri_h5", entries, [
                ("head.CoilCombineTransform.method", "rss"),
                ("head.CoilCombineTransform.pairing", "slice_interleave"),
                ("precision", "single"), ("compute", None)])
        def __len__(self):
            return len(self._core)
        def __getitem__(self, i):
            return self._core.get(i, plane.ScalarImage, plane.Subject, read_nifti)

    loader = SubjectsLoader(DS(json.loads(sys.argv[1])), batch_size=3, num_workers=0)
    with consumer():  # as DevicePrefetcher does, then the batch escapes it
        b = next(iter(loader))
    assert type(b) is HoledBatch, type(b)
    uses = {
        "index": lambda: b["kspace"], "to": lambda: b.to("cpu"), "keys": lambda: b.keys(),
        "items": lambda: b.items(), "iter": lambda: list(b), "len": lambda: len(b),
        "in": lambda: "kspace" in b, "dict": lambda: dict(b), "bool": lambda: bool(b),
        "pickle": lambda: pickle.dumps(b), "save": lambda: torch.save(b, io.BytesIO()),
        "copy": lambda: copy.copy(b), "deepcopy": lambda: copy.deepcopy(b),
        "stack": lambda: torch.stack([b]), "pin": lambda: native.pin_batch(b).to("cpu"),
        "to_cpu": lambda: native.to_device(b, "cpu"),
    }
    out = {}
    for name, use in uses.items():
        try:
            use()
            out[name] = "returned"
        except (RuntimeError, ValueError, TypeError) as e:
            out[name] = type(e).__name__
    print(json.dumps(out))
    """
)


def test_a_holed_batch_raises_on_every_access_but_to_device(paths):
    r = subprocess.run([sys.executable, "-c", _RAW, json.dumps(paths)], capture_output=True,
                       text=True, timeout=300, check=False)
    assert r.returncode == 0, r.stderr[-1500:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert "returned" not in got.values(), got
    assert got["to_cpu"] == "ValueError" and got["index"] == "RuntimeError", got


def test_the_device_budget_is_checked_and_stamped():
    code = (
        "import json, spectramr_io as n\n"
        "n.reader_cache_configure_device_items(1000)\n"
        "try:\n    n.reader_cache_configure_device_items(1001)\nexcept ValueError: print('budget')\n"
        "print(json.dumps(n.reader_cache_provenance()))\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       timeout=60, check=False)
    lines = r.stdout.split("\n")
    assert lines[0] == "budget", r.stderr[-800:]
    assert json.loads(lines[1])["device_item_budget_bytes"] == 1000
