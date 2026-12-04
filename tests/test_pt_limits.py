"""Limits of the native ``.pt`` reader on tensor-only archives that are hostile in shape: deep
nesting, shared containers, reference cycles, MARK/POP and the GIL during a listing. Each archive
is a real zip holding ``data.pkl``, so the whole read path runs. A crash (abort, PanicException)
or a hang fails the test by itself."""

import io
import pickle
import sys
import threading
import time
import zipfile

import pytest

torch = pytest.importorskip("torch")
native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")


def _zip(path, pkl: bytes) -> str:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("archive/data.pkl", pkl)
        z.writestr("archive/byteorder", b"little")
        z.writestr("archive/version", "3\n")
        z.writestr("archive/data/0", b"\0" * 48)
    return str(path)


class _Storage:
    def __init__(self, key, numel):
        self.key, self.numel = key, numel


class _Store(pickle.Pickler):
    """Pickles tensors the way ``torch.save`` does: a storage becomes a persistent id."""

    def persistent_id(self, obj):
        if isinstance(obj, _Storage):
            return ("storage", torch.FloatStorage, obj.key, "cpu", obj.numel)
        return None


class _Tensor:
    def __init__(self, storage, offset, size, stride):
        self.args = (storage, offset, size, stride)

    def __reduce__(self):
        from collections import OrderedDict

        s, off, size, stride = self.args
        return (torch._utils._rebuild_tensor_v2, (s, off, size, stride, False, OrderedDict()))


def _dag(levels):
    """``[x, x]`` repeated: 2**levels paths from one stored tensor; pickle memoizes the sharing."""
    node = _Tensor(_Storage("0", 12), 0, (3, 4), (4, 1))
    for _ in range(levels):
        node = [node, node]
    return node


def _pickled(obj) -> bytes:
    buf = io.BytesIO()
    _Store(buf, protocol=2).dump(obj)
    return buf.getvalue()


def test_a_million_level_chain_is_dropped_and_refused_by_the_listing(tmp_path):
    # The review's input: one memo GET and one APPEND per level, two stack values deep. It is
    # built as a chain and dropped iteratively; the listing refuses it past the depth limit.
    pkl = b"\x80\x02]q\x00" + b"h\x00]q\x00a0" * 1_000_000 + b"."
    path = _zip(tmp_path / "chain.pt", pkl)
    with pytest.raises(ValueError, match="nest deeper than 64"):
        native.list_pt(path)
    with pytest.raises(KeyError):
        native.read_pt(path)


def _wrapped(tensor, lists):
    node = tensor
    for _ in range(lists):
        node = [node]
    return node


def test_a_tensor_at_the_listing_depth_limit_is_listed(tmp_path):
    # A tensor 64 lists down is the deepest the reader lists; 65 lists down is refused.
    path = _zip(tmp_path / "d64.pt", _pickled(_wrapped(_dag(0), 64)))
    assert len(native.list_pt(path)) == 1


def test_a_tensor_past_the_listing_depth_limit_is_refused(tmp_path):
    path = _zip(tmp_path / "d65.pt", _pickled(_wrapped(_dag(0), 65)))
    with pytest.raises(ValueError, match="nest deeper than 64"):
        native.list_pt(path)
    with pytest.raises(ValueError, match="nest deeper than 64"):
        native.read_pt(path, "/".join(["0"] * 65))


def test_a_self_appending_list_is_refused_as_a_cycle(tmp_path):
    path = _zip(tmp_path / "cycle.pt", b"\x80\x02]q\x00h\x00a.")
    with pytest.raises(ValueError, match="cycle"):
        native.read_pt(path)
    with pytest.raises(ValueError, match="cycle"):
        native.list_pt(path)


def test_a_shared_dag_within_the_budget_lists_every_path(tmp_path):
    path = _zip(tmp_path / "dag.pt", _pickled(_dag(10)))
    rows = native.list_pt(path)
    assert len(rows) == 1 << 10
    assert len({r[0] for r in rows}) == 1 << 10


def test_a_shared_dag_over_the_entry_budget_is_refused(tmp_path):
    # 2**19 paths from a 1 KB pickle: refused at the entry budget, not listed.
    path = _zip(tmp_path / "wide.pt", _pickled(_dag(19)))
    with pytest.raises(ValueError, match="entries"):
        native.list_pt(path)


def test_list_pt_lets_other_threads_run_while_it_parses(tmp_path):
    # With the GIL held, the main thread cannot run until the listing returns. The switch interval
    # is raised so the interpreter does not hand the GIL over between "start" and the call.
    path = _zip(tmp_path / "gil.pt", _pickled(_dag(17)))
    box = {}

    def work():
        box["start"] = time.perf_counter()
        native.list_pt(path)
        box["end"] = time.perf_counter()

    previous = sys.getswitchinterval()
    sys.setswitchinterval(1.0)
    try:
        worker = threading.Thread(target=work)
        worker.start()
        overlapped = 0
        while worker.is_alive():
            if "start" in box and "end" not in box:
                overlapped += 1
        worker.join()
    finally:
        sys.setswitchinterval(previous)
    assert overlapped > 1000, overlapped


@pytest.mark.parametrize(
    "pkl",
    [b"\x80\x02N(0t.", b"\x80\x02](0e.", b"\x80\x02}(0u."],
    ids=["tuple", "appends", "setitems"],
)
def test_a_stack_popped_below_its_mark_is_a_value_error(tmp_path, pkl):
    # Raised as PanicException before the MARK check; that is a BaseException, not a ValueError.
    path = _zip(tmp_path / "mark.pt", pkl)
    with pytest.raises(ValueError, match="below its MARK"):
        native.read_pt(path)
