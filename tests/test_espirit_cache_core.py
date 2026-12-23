"""`EspiritCacheCore`'s disk layer from Python: off by default, allowed on both chains, a directory
it cannot use refused when it is built, and the knobs (not the counts) carried by a pickle."""

import os
import pickle

import pytest

native = pytest.importorskip("spectramr_io")
Core = native.EspiritCacheCore
ZERO = {"hits": 0, "misses": 0, "rejected": 0, "writes": 0, "write_failed": 0, "bytes": 0,
        "write_error": None}  # fmt: skip


def test_no_directory_is_the_memory_cache_alone() -> None:
    for core in (Core(), Core(64, "VAL"), Core(None, "TRAIN"), Core(0, cache_dir=None)):
        assert core.cache_dir is None and core.disk_stats() is None and core.cached_scans() == 0
    assert (Core().cache_max_mb, Core(None, "TRAIN").cache_max_mb) == (256.0, 0.0)


@pytest.mark.parametrize("chain", [None, "TRAIN", "VAL"])
def test_a_directory_is_created_and_kept_on_every_chain(tmp_path, chain) -> None:
    d = tmp_path / "a" / "maps"
    core = Core(0, chain, d)
    assert core.cache_dir == str(d) and core.disk_stats() == ZERO
    assert os.listdir(d) == [], "the write probe is removed"
    clone = pickle.loads(pickle.dumps(core))
    assert (clone.cache_dir, clone.loader_chain, clone.cache_max_mb) == (str(d), chain, 0.0)
    assert clone.disk_stats() == ZERO


def test_the_train_chain_still_refuses_a_memory_budget(tmp_path) -> None:
    with pytest.raises(ValueError, match="cannot hit on the train chain"):
        Core(8, "TRAIN", str(tmp_path))


def test_an_unusable_directory_raises_at_construction(tmp_path) -> None:
    for relative in ("maps", ""):
        with pytest.raises(ValueError, match="absolute"):
            Core(0, cache_dir=relative)
    (tmp_path / "file").write_text("x")
    with pytest.raises(OSError, match="cache_dir"):
        Core(0, cache_dir=tmp_path / "file" / "maps")
    if os.geteuid() == 0:
        pytest.skip("root writes anywhere")
    tmp_path.chmod(0o500)
    try:
        with pytest.raises(OSError, match="cache_dir"):
            Core(0, cache_dir=tmp_path)
    finally:
        tmp_path.chmod(0o700)
