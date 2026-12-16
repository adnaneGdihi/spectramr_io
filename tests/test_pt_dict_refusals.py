"""``read_pt_dict`` and ``read_pt_meta`` refuse what ``weights_only`` refuses, naming the file and
the offending global, and a corrupted archive raises with the file's path instead of returning
partial values. Corruptions are planted into real ``torch.save`` output, one per rule."""

import os
import zipfile

import pytest

torch = pytest.importorskip("torch")
native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")


class _Touch:
    def __init__(self, canary):
        self.canary = canary

    def __reduce__(self):
        return (os.system, (f"touch {self.canary}",))


def _rewrite(src, dst, edit):
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            for suffix, fn in edit.items():
                if info.filename.endswith(suffix):
                    data = fn(data)
            zout.writestr(info.filename, data)


@pytest.fixture
def good(tmp_path):
    torch.save({"a": torch.arange(8.0), "meta": {"k": 1}}, tmp_path / "good.pt")
    return tmp_path / "good.pt"


@pytest.mark.parametrize("read", [native.read_pt_dict, lambda p: native.read_pt_meta(p, "x")])
def test_an_unsupported_global_is_refused_by_name_and_never_run(tmp_path, read):
    canary = tmp_path / "canary"
    with zipfile.ZipFile(tmp_path / "g.pt", "w") as z:
        import pickle

        z.writestr("archive/data.pkl", pickle.dumps({"x": _Touch(canary)}, protocol=2))
        z.writestr("archive/byteorder", b"little")
    with pytest.raises(ValueError, match=r"g\.pt.*(posix|system)"):
        read(tmp_path / "g.pt")
    assert not canary.exists()


def test_a_truncated_storage_raises_with_the_path(tmp_path, good):
    _rewrite(good, tmp_path / "t.pt", {"/data/0": lambda b: b[:10]})
    with pytest.raises(ValueError, match=r"t\.pt.*declared size"):
        native.read_pt_dict(tmp_path / "t.pt")


def test_a_wrong_byteorder_raises_with_the_path(tmp_path, good):
    _rewrite(good, tmp_path / "b.pt", {"/byteorder": lambda b: b"big"})
    with pytest.raises(NotImplementedError, match=r"b\.pt.*big"):
        native.read_pt_dict(tmp_path / "b.pt")


def test_a_missing_storage_member_raises_with_the_path(tmp_path, good):
    with zipfile.ZipFile(good) as zin, zipfile.ZipFile(tmp_path / "m.pt", "w") as zout:
        for info in zin.infolist():
            if "/data/" not in info.filename:
                zout.writestr(info.filename, zin.read(info.filename))
    with pytest.raises(ValueError, match=r"m\.pt.*storage"):
        native.read_pt_dict(tmp_path / "m.pt")


def test_a_legacy_non_zip_file_and_a_missing_file_raise_with_the_path(tmp_path):
    (tmp_path / "old.pt").write_bytes(b"\x80\x02}.")
    with pytest.raises(NotImplementedError, match=r"old\.pt.*legacy"):
        native.read_pt_dict(tmp_path / "old.pt")
    with pytest.raises(OSError, match=r"nope\.pt"):
        native.read_pt_dict(tmp_path / "nope.pt")


def test_a_cyclic_payload_is_refused(tmp_path):
    a = {}
    a["self"] = a
    with zipfile.ZipFile(tmp_path / "c.pt", "w") as z:
        import pickle

        z.writestr("archive/data.pkl", pickle.dumps(a, protocol=2))
        z.writestr("archive/byteorder", b"little")
    with pytest.raises(ValueError, match=r"c\.pt"):
        native.read_pt_dict(tmp_path / "c.pt")
