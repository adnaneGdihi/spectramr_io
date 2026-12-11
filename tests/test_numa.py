"""A loader pass's worker threads bind to the CPUs it is given (``plane_item_pass(cpus=...)``),
observed from inside ``__getitem__``; a set that cannot be honoured raises before any thread
starts; the GPU's local CPUs come from sysfs."""

from __future__ import annotations

import os
import threading

import pytest
import torch

io = pytest.importorskip("spectramr_io")
from spectramr_io import numa  # noqa: E402

ALLOWED = sorted(os.sched_getaffinity(0))


class _Seen(torch.utils.data.Dataset):
    """A non-stock dataset: each item records the CPUs its thread may run on."""

    def __init__(self, n: int) -> None:
        self.n, self.seen, self.lock = n, [], threading.Lock()

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i):
        with self.lock:
            self.seen.append(frozenset(os.sched_getaffinity(0)))
        return {"x": torch.full((3,), float(i))}


def _pass(ds, workers, cpus):
    batches = [[0, 1], [2, 3], [4, 5]]
    return io.plane_item_pass(ds, False, batches, 0, 1, None, workers, 2, cpus=cpus)


def test_worker_threads_run_on_the_given_cpus_and_the_pass_reports_them():
    ds, cpus = _Seen(6), ALLOWED[:1]
    live = _pass(ds, 2, cpus)
    out = list(live)
    assert live.cpus == cpus and len(out) == 3
    assert ds.seen and all(s == frozenset(cpus) for s in ds.seen)
    assert set(os.sched_getaffinity(0)) == set(ALLOWED)  # the caller is never rebound


def test_an_unbound_pass_reports_none():
    assert _pass(_Seen(6), 2, None).cpus is None


@pytest.mark.parametrize(
    ("workers", "cpus", "match"),
    [(0, ALLOWED[:1], "num_workers=0"), (2, [], "at least one"), (2, [10**6], "not in")],
)
def test_a_set_that_cannot_be_honoured_raises(workers, cpus, match):
    with pytest.raises(ValueError, match=match):
        _pass(_Seen(6), workers, cpus)


def test_a_cpulist_parses():
    assert numa.parse_cpulist("0-2,7,10-11\n") == [0, 1, 2, 7, 10, 11]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_gpu_local_cpus_are_allowed_cpus_of_its_node():
    cpus = io.gpu_local_cpus("cuda")
    assert set(cpus) <= set(ALLOWED)
    node = io.gpu_numa_node("cuda")
    assert node is None or node >= 0
