"""The reader cache's item tier through the plane loader: every pass serves the same bytes with the
cache off and on, under each policy, budget and worker count, across a resumed pass; the budget is
never exceeded; a hit is a private copy; a file rewritten between passes is read again; and on a
cyclic order Belady keeps hits where LRU has none.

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
native = pytest.importorskip("spectramr_io")
pytest.importorskip("spectramr.data.plane", exc_type=ImportError)

_CHILD = textwrap.dedent(
    """
    import hashlib, json, sys
    import spectramr_io as native
    from spectramr.data import plane
    from spectramr.data.plane import SubjectsLoader
    from spectramr_io.subjects.draws import draw_scope
    from spectramr.data.encodings import read_nifti

    cfg = json.loads(sys.argv[1])
    if cfg["budget"] is not None:
        native.reader_cache_configure_items(cfg["budget"], item_policy=cfg["policy"])
    if cfg.get("readahead"):
        native.reader_cache_configure_readahead(cfg["readahead"])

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

    ds = DS(cfg["paths"])
    loader = SubjectsLoader(ds, batch_size=3, num_workers=cfg["workers"], shuffle=cfg["shuffle"])
    out, peak = [], 0
    for p in range(cfg["passes"]):
        if p == cfg.get("rewrite_before"):
            import h5py, numpy as np
            with h5py.File(cfg["paths"][0], "r+") as f:
                f["kspace"][...] = f["kspace"][...] * 2
        if p == cfg.get("resume_at"):
            loader.sampler.skip_next_epoch(5)
        loader.set_epoch(p)
        h = hashlib.blake2b(digest_size=16)
        with draw_scope("t", pass_index=p, seed=5):
            for b in loader:
                h.update(b["kspace"]["data"].numpy().tobytes())
                peak = max(peak, native.reader_cache_stats()["item_bytes_resident"])
        out.append(h.hexdigest())
    native.reader_cache_flush_readahead()  # hints run on their own thread
    s = dict(native.reader_cache_stats())
    item = ds[0]["kspace"].data
    item.mul_(0)
    again = float(ds[0]["kspace"].data.abs().sum())
    print(json.dumps({"digests": out, "stats": s, "peak": peak, "again": again}))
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


@pytest.fixture
def paths(tmp_path):
    out = _write(tmp_path)
    # Files changed within the reader cache's racy window (2 s) are served but never kept.
    time.sleep(2.1)
    return out


def run(paths, budget=None, policy="belady", workers=0, shuffle=True, passes=3, **kw) -> dict:
    cfg = dict(paths=paths, budget=budget, policy=policy, workers=workers, shuffle=shuffle,
               passes=passes, **kw)
    r = subprocess.run([sys.executable, "-c", _CHILD, json.dumps(cfg)], capture_output=True, check=False,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-1500:]
    return json.loads(r.stdout.strip().splitlines()[-1])


ITEM = 16 * 12 * 8 + 4096  # one combined slice, complex64, plus the entry charge (upper bound)


@pytest.mark.parametrize("workers", [0, 4])
@pytest.mark.parametrize("policy", ["belady", "lru"])
@pytest.mark.parametrize("frac", [0.25, 1.0, None])
def test_values_do_not_depend_on_the_cache(paths, workers, policy, frac):
    off = run(paths, workers=workers)
    budget = int(frac * 20 * ITEM) if frac else 1 << 30
    on = run(paths, budget=budget, policy=policy, workers=workers)
    assert on["digests"] == off["digests"]
    assert on["peak"] <= budget
    assert on["stats"]["item_budget_bytes"] == budget and on["stats"]["item_policy"] == policy
    if frac is None:
        assert on["stats"]["item_hits"] >= 2 * 20 - 1, on["stats"]


def test_a_resumed_pass_serves_the_same_items(paths):
    off = run(paths, resume_at=1)
    on = run(paths, budget=10 * ITEM, resume_at=1)
    assert on["digests"] == off["digests"]


def test_a_hit_is_a_private_copy(paths):
    on = run(paths, budget=100 * ITEM, passes=1)
    assert on["again"] > 0


def test_a_file_rewritten_between_passes_is_read_again(tmp_path):
    # The rewrite is not idempotent, so each run reads its own copy of the files.
    a, b = _write(tmp_path / "off"), _write(tmp_path / "on")
    time.sleep(2.1)
    off = run(a, rewrite_before=2)
    on = run(b, budget=100 * ITEM, rewrite_before=2)
    assert on["digests"] == off["digests"]
    assert on["stats"]["item_stale"] >= 1
    # Rebuilt right after the rewrite, inside the racy window: served, not kept.
    assert on["stats"]["item_racy"] >= 1


def test_belady_beats_lru_on_a_cyclic_order(paths):
    lru = run(paths, budget=10 * ITEM, policy="lru", shuffle=False, passes=4)
    bel = run(paths, budget=10 * ITEM, policy="belady", shuffle=False, passes=4)
    assert lru["digests"] == bel["digests"]
    assert lru["stats"]["item_hits"] == 0
    assert bel["stats"]["item_hits"] > 0 and bel["stats"]["item_bypassed"] > 0


def test_an_unknown_policy_and_a_changed_budget_raise():
    code = (
        "import spectramr_io as n\n"
        "try:\n    n.reader_cache_configure_items(10, 'lfu')\nexcept ValueError: print('policy')\n"
        "n.reader_cache_configure_items(10)\n"
        "try:\n    n.reader_cache_configure_items(11)\nexcept ValueError: print('budget')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       timeout=60, check=False)
    assert r.stdout.split() == ["policy", "budget"], r.stderr[-800:]


def test_the_memo_budget_is_set_once_and_stated():
    code = (
        "import spectramr_io as n\n"
        "n.reader_cache_configure_memo(456)\n"
        "try:\n    n.reader_cache_configure_memo(457)\nexcept ValueError: print('budget')\n"
        "print(n.reader_cache_provenance()['memo_budget_bytes'])\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       timeout=60, check=False)
    assert r.stdout.split() == ["budget", "456"], r.stderr[-800:]


def test_provenance_states_what_each_tier_was_configured_with():
    code = (
        "import json, spectramr_io as n\n"
        "n.reader_cache_configure_items(123, item_policy='lru')\n"
        "print(json.dumps(n.reader_cache_provenance()))\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       timeout=60, check=False)
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["item_policy"] == "lru" and got["item_budget_bytes"] == 123, got
    assert got["block_eviction"] == "lru" and got["racy_window_ns"] == 2_000_000_000, got


@pytest.mark.parametrize("workers", [0, 4])
def test_readahead_hints_the_next_batches_and_changes_no_value(paths, workers):
    off = run(paths, workers=workers)
    on = run(paths, workers=workers, readahead=2)
    assert on["digests"] == off["digests"]
    assert on["stats"]["readahead_items"] > 0 and on["stats"]["readahead_failed"] == 0
    held = run(paths, workers=workers, readahead=2, budget=1 << 30)
    assert held["digests"] == off["digests"]
    # Items the item tier holds are not hinted again in later passes.
    assert held["stats"]["readahead_items"] < on["stats"]["readahead_items"]


def test_the_readahead_depth_is_checked_and_stamped():
    code = (
        "import json, spectramr_io as n\n"
        "n.reader_cache_configure_readahead(3)\n"
        "try:\n    n.reader_cache_configure_readahead(4)\nexcept ValueError: print('depth')\n"
        "print(json.dumps(n.reader_cache_provenance()))\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       timeout=60, check=False)
    lines = r.stdout.strip().splitlines()
    assert lines[0] == "depth", r.stderr[-800:]
    assert json.loads(lines[-1])["readahead_batches"] == 3
