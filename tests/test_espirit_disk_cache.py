"""The ESPIRiT stage with a disk cache, through the plane: maps bitwise those of a run without one,
from another process or a forked child too, and a write that fails costs no maps."""

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

nat = pytest.importorskip("spectramr_io")
T = pytest.importorskip("spectramr.data.plane")


def _kspace(dtype, d=1, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((2, 4, 32, 30, d))
    if dtype.is_complex:
        return torch.from_numpy(x[0] + 1j * x[1]).to(dtype)
    return torch.from_numpy(x.transpose(1, 0, 2, 3, 4).reshape(8, 32, 30, d).copy()).to(dtype)


def _maps(core, k):
    from spectramr_io.subjects.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = "ESPIRiTSensitivityTransform"

        def _plane_options(self):
            return {"acs_size": 16, "kernel_size": 3, "eigen_threshold": 0.5, "strict": True,
                    "keys": ("kspace",), "cache": core}  # fmt: skip

    sub = T.Subject(kspace=T.ScalarImage(tensor=k.clone()), file_id="f")
    out = nat.plane_stage_apply(Shell(), sub)
    return out["sensitivity_complex"].data, out["sensitivity"].data


def _same(a, b):
    return all(x.dtype == y.dtype and x.numpy().tobytes() == y.numpy().tobytes()
               for x, y in zip(a, b, strict=True))  # fmt: skip


def _core(d, mb=0):
    return nat.EspiritCacheCore(mb, "TRAIN" if mb == 0 else "VAL", d)


@pytest.mark.parametrize("d", [1, 3])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128, torch.float32, torch.float64])
def test_maps_read_back_are_the_estimate_bitwise(tmp_path, dtype, d) -> None:
    k = _kspace(dtype, d)
    want = _maps(nat.EspiritCacheCore(0), k)
    first, second = _core(tmp_path), _core(tmp_path, mb=8)
    assert _same(_maps(first, k), want)
    assert _same(_maps(second, k), want) and _same(_maps(second, k), want)
    a, b = first.disk_stats(), second.disk_stats()
    assert (a["hits"], a["misses"], a["writes"]) == (0, 1, 1)
    assert (b["hits"], b["misses"], b["writes"]) == (1, 0, 0), "memory answers the second lookup"
    assert second.cached_scans() == 1
    [f] = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert a["bytes"] == f.stat().st_size


def test_a_write_that_fails_later_keeps_the_maps(tmp_path) -> None:
    if os.geteuid() == 0:
        pytest.skip("root writes anywhere")
    core, k = _core(tmp_path), _kspace(torch.complex64)
    tmp_path.chmod(0o500)
    try:
        with pytest.warns(RuntimeWarning, match="keeps no more maps in") as said:
            first = _maps(core, k)
            _maps(core, _kspace(torch.complex64, seed=9))
    finally:
        tmp_path.chmod(0o700)
    assert len(said) == 1 and _same(first, _maps(nat.EspiritCacheCore(0), k))
    s = core.disk_stats()
    assert (s["write_failed"], s["writes"]) == (1, 0) and "Permission denied" in s["write_error"]


RACE = """
import sys, torch
sys.path.insert(0, sys.argv[2])
import test_espirit_disk_cache as t
core = t._core(sys.argv[1])
ks = [t._kspace(torch.complex64, seed=s) for s in range(6)]
want = [t._maps(None, k) for k in ks]
print("ready", flush=True); sys.stdin.readline()
assert all(t._same(t._maps(core, k), w) for _ in range(5) for k, w in zip(ks, want))
s = core.disk_stats()
assert s["hits"] + s["misses"] == 30 and s["rejected"] == s["write_failed"] == 0, s
print("ok", flush=True)
"""


def test_two_processes_on_the_same_keys_agree(tmp_path) -> None:
    here = os.path.dirname(__file__)
    ps = [subprocess.Popen([sys.executable, "-c", RACE, str(tmp_path), here], text=True,
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE)
          for _ in range(2)]  # fmt: skip
    for p in ps:
        assert p.stdout.readline() == "ready\n"
    for p in ps:  # both running before either is waited for
        p.stdin.write("\n")
        p.stdin.flush()
    outs = [p.communicate(timeout=120)[0] for p in ps]
    assert outs == ["ok\n", "ok\n"] and [p.returncode for p in ps] == [0, 0]
    kept = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert len(kept) == 6 and all(p.suffix == ".maps" and p.name[0] != "." for p in kept)


def test_a_forked_child_reads_what_its_parent_wrote(tmp_path) -> None:
    core, k = _core(tmp_path), _kspace(torch.complex64)
    want = _maps(core, k)
    pid = os.fork()
    if pid == 0:
        ok = False
        try:
            ok = _same(_maps(core, k), want) and core.disk_stats()["hits"] == 1
        finally:
            os._exit(0 if ok else 1)
    assert os.waitpid(pid, 0)[1] == 0
    assert core.disk_stats()["hits"] == 0, "the child counts on its own copy"
