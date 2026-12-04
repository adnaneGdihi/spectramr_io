"""The native ``.pt`` reader refuses what it cannot describe, and never executes a pickle.

Gadget pickles are written into a real zip; the reader must raise ``ValueError`` naming the callable,
and the canary file the gadget would create must not exist. torch's own weights-only load refuses
the same files, which is the oracle that they are gadgets. Corrupt archives are read in a child
process with an address-space cap and a peak-RSS cap, and only the documented exception classes may
come back (a Rust panic surfaces as ``PanicException`` and fails the test).
"""

import io
import json
import os
import pickle
import subprocess
import sys
import zipfile

import pytest

torch = pytest.importorskip("torch")
native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

ALLOWED = {"ValueError", "OSError", "NotImplementedError", "KeyError", "IndexError", "TypeError"}
RSS_CAP_KIB = 400 * 1024
AS_CAP = 2560 * 1024 * 1024


class _Touch:
    """Reduces to ``os.system`` of a touch command: the classic gadget."""

    def __init__(self, canary):
        self.canary = canary

    def __reduce__(self):
        return (os.system, (f"touch {self.canary}",))


class _Eval:
    def __reduce__(self):
        return (eval, ("__import__('os').system('touch /nonexistent_dir/x')",))


class _Plain:
    """A plain instance: pickles as NEWOBJ, whose class global must be refused by name."""


def _zip(path, pkl: bytes, storages=None, byteorder=b"little", compress=zipfile.ZIP_STORED) -> str:
    with zipfile.ZipFile(path, "w", compress) as z:
        z.writestr("archive/data.pkl", pkl, compress_type=compress)
        z.writestr("archive/byteorder", byteorder)
        z.writestr("archive/version", "3\n")
        for key, raw in (storages or {"0": b"\0" * 64}).items():
            z.writestr(f"archive/data/{key}", raw)
    return str(path)


def _gadget_pickles(canary):
    return {
        "os.system-protocol2": pickle.dumps(_Touch(canary), protocol=2),
        "os.system-protocol4": pickle.dumps(_Touch(canary), protocol=4),
        "builtins.eval": pickle.dumps(_Eval(), protocol=4),
        "instance-NEWOBJ": pickle.dumps(_Plain(), protocol=2),
        "raw-NEWOBJ-opcode": b"\x80\x02}\x81.",
        "raw-OBJ-opcode": b"\x80\x02}o.",
        "raw-BUILD-on-dict": b"\x80\x02}}b.",
        "persistent-tag-module": b"\x80\x02(X\x06\x00\x00\x00moduleK\x01tQ.",
        "trailing-bytes": b"\x80\x02N.junk",
    }


@pytest.mark.parametrize("name", list(_gadget_pickles("/x")))
def test_gadget_pickles_raise_without_side_effects(tmp_path, name):
    canary = tmp_path / "canary"
    pkl = _gadget_pickles(str(canary))[name]
    path = _zip(tmp_path / "g.pt", pkl)
    with pytest.raises(
        ValueError, match=r"refused|malformed|trailing|after STOP|persistent|opcode"
    ):
        native.read_pt(path)
    with pytest.raises(ValueError):
        native.list_pt(path)
    assert not canary.exists(), "a refused pickle executed its gadget"


@pytest.mark.parametrize("name", ["os.system-protocol2", "os.system-protocol4"])
def test_the_refusal_names_the_callable(tmp_path, name):
    path = _zip(tmp_path / "n.pt", _gadget_pickles(str(tmp_path / "c"))[name])
    with pytest.raises(ValueError, match=r"(posix|os)\.system"):
        native.read_pt(path)


def test_torch_refuses_the_same_gadget_files(tmp_path):
    """Oracle: torch's weights-only unpickler also refuses the gadget, so the fixture is hostile."""
    canary = tmp_path / "canary"
    path = _zip(tmp_path / "t.pt", _gadget_pickles(str(canary))["os.system-protocol4"])
    with pytest.raises(pickle.UnpicklingError):
        torch.load(path, weights_only=True)
    assert not canary.exists()


class _Store(pickle.Pickler):
    """Pickles tensors the way torch.save does: a storage becomes a persistent id."""

    def persistent_id(self, obj):
        if isinstance(obj, _Storage):
            return ("storage", torch.FloatStorage, obj.key, "cpu", obj.numel)
        return None


class _Storage:
    def __init__(self, key, numel):
        self.key, self.numel = key, numel


class _Tensor:
    def __init__(self, storage, offset, size, stride):
        self.args = (storage, offset, size, stride)

    def __reduce__(self):
        from collections import OrderedDict

        s, off, size, stride = self.args
        return (torch._utils._rebuild_tensor_v2, (s, off, size, stride, False, OrderedDict()))


def _tensor_pkl(obj) -> bytes:
    buf = io.BytesIO()
    _Store(buf, protocol=2).dump(obj)
    return buf.getvalue()


def _floats(n: int) -> bytes:
    return b"\0" * (4 * n)


CORRUPT = {
    "numel-far-past-member": ({"key": "0", "numel": 10**12}, (3, 4), (4, 1), {"0": _floats(12)}),
    "view-reaches-past-storage": ({"key": "0", "numel": 11}, (3, 4), (4, 1), {"0": _floats(11)}),
    "size-overflows": ({"key": "0", "numel": 12}, (2**40, 2**40), (1, 1), {"0": _floats(12)}),
    "negative-stride": ({"key": "0", "numel": 12}, (3, 4), (-4, 1), {"0": _floats(12)}),
    "member-missing": ({"key": "7", "numel": 12}, (3, 4), (4, 1), {"0": _floats(12)}),
    "member-short": ({"key": "0", "numel": 12}, (3, 4), (4, 1), {"0": _floats(3)}),
}


@pytest.mark.parametrize("name", list(CORRUPT))
def test_inconsistent_tensors_raise(tmp_path, name):
    spec, size, stride, storages = CORRUPT[name]
    storage = _Storage(spec["key"], spec["numel"])
    pkl = _tensor_pkl(_Tensor(storage, 0, size, stride))
    path = _zip(tmp_path / "c.pt", pkl, storages)
    with pytest.raises((ValueError, KeyError)):
        native.read_pt(path)


def test_oversized_pickle_is_refused(tmp_path):
    # Deflated, so the 65 MiB pickle costs little disk; the cap is checked on the declared size.
    big = _zip(tmp_path / "big.pt", b"\x80\x02" + b"N" * (65 << 20), compress=zipfile.ZIP_DEFLATED)
    with pytest.raises(ValueError, match="limit"):
        native.read_pt(big)


def test_the_value_stack_is_capped_at_4096(tmp_path):
    # 4097 empty lists left on the stack: the push that exceeds the cap is refused, not stored.
    stack = _zip(tmp_path / "stack.pt", b"\x80\x02" + b"]" * 4097 + b".")
    with pytest.raises(ValueError, match="stack deeper than 4096"):
        native.read_pt(stack)


def test_big_endian_archives_are_refused(tmp_path):
    pkl = _tensor_pkl(_Tensor(_Storage("0", 12), 0, (3, 4), (4, 1)))
    be = _zip(tmp_path / "be.pt", pkl, byteorder=b"big")
    with pytest.raises(NotImplementedError, match="big"):
        native.read_pt(be)


def _child_read(paths: list[str]) -> list[dict]:
    """Read every path in a child with an address-space cap; report exception class and peak RSS.

    The peak is the child's own VmHWM: ru_maxrss would inherit the parent's high-water mark across fork.
    """
    code = (
        "import json, sys\n"
        "import spectramr_native as n\n"
        "out = []\n"
        "for p in json.loads(sys.argv[1]):\n"
        "    try:\n"
        "        n.read_pt(p)\n"
        "        out.append({'p': p, 'exc': None})\n"
        "    except BaseException as e:\n"
        "        out.append({'p': p, 'exc': type(e).__name__, 'msg': str(e)[:160]})\n"
        "hwm = [int(l.split()[1]) for l in open('/proc/self/status') if l.startswith('VmHWM')][0]\n"
        "print(json.dumps({'rows': out, 'rss_kib': hwm}))\n"
    )

    def limit():
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (AS_CAP, AS_CAP))

    proc = subprocess.run(
        [sys.executable, "-c", code, json.dumps(paths)],
        capture_output=True,
        text=True,
        preexec_fn=limit,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _corrupt_files(tmp_path) -> list[str]:
    good = tmp_path / "good.pt"
    torch.save({"a": torch.arange(12.0).reshape(3, 4), "b": torch.zeros(5)}, good)
    raw = good.read_bytes()
    files = [str(tmp_path / "empty.pt")]
    (tmp_path / "empty.pt").write_bytes(b"")
    files.append(str(tmp_path / "pk-only.pt"))
    (tmp_path / "pk-only.pt").write_bytes(b"PK")
    for i, cut in enumerate([4, 22, 100, len(raw) // 2, len(raw) - 30, len(raw) - 1]):
        p = tmp_path / f"cut{i}.pt"
        p.write_bytes(raw[:cut])
        files.append(str(p))
    for i, at in enumerate(range(0, len(raw), max(1, len(raw) // 40))):
        p = tmp_path / f"flip{i}.pt"
        b = bytearray(raw)
        b[at] ^= 0xFF
        p.write_bytes(bytes(b))
        files.append(str(p))
    rnd = tmp_path / "random.pt"
    rnd.write_bytes(b"PK\x03\x04" + os.urandom(4096))
    files.append(str(rnd))
    return files


def test_corrupt_archives_raise_documented_errors_under_caps(tmp_path):
    files = _corrupt_files(tmp_path)
    report = _child_read(files)
    assert report["rss_kib"] < RSS_CAP_KIB, report["rss_kib"]
    bad = [r for r in report["rows"] if r["exc"] not in (None, *ALLOWED)]
    assert not bad, bad
    assert all(
        r["exc"] is not None for r in report["rows"] if r["p"].endswith(("empty.pt", "pk-only.pt"))
    )
