"""Corrupt ISMRMRD input: every malformed file raises in a child process, never panics, and never allocates the declared size."""

import re
import subprocess
import sys
import textwrap

import h5py
import numpy as np
import pytest
from ismrmrd_helpers import same_bits
from spectramr_io.testing.ismrmrd import HEAD_DT, NC, NS, XML, acquisitions, write

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
if not hasattr(native, "read_ismrmrd"):
    pytest.skip("spectramr_io predates read_ismrmrd", allow_module_level=True)


_PROBE = textwrap.dedent(
    """
    import re, sys, spectramr_io as n
    try:
        n.read_ismrmrd(sys.argv[1])
    except Exception as e:
        out = "RAISED " + type(e).__name__ + " " + str(e)[:300]
    else:
        out = "RETURNED"
    hwm = re.search(r"VmHWM:\\s+(\\d+)", open("/proc/self/status").read())[1]
    print(hwm, out)
    """
)


RSS_LIMIT_KIB = 400 * 1024


def _raises_small(path, exc, match=""):
    r = subprocess.run([sys.executable, "-c", _PROBE, str(path)], capture_output=True, text=True,
                       timeout=120)  # fmt: skip
    assert r.returncode == 0, f"interpreter died ({r.returncode}): {r.stderr[-800:]}"
    hwm, out = r.stdout.strip().split(" ", 1)
    assert out.startswith(f"RAISED {exc}") and match in out, out
    assert int(hwm) < RSS_LIMIT_KIB, f"peak RSS {int(hwm) // 1024} MiB: {out}"


def _patched(tmp_path, name, ns=NS, **fields):
    """A one-acquisition contiguous file whose row 0 head fields (and data vlen count) are
    overwritten in place on disk, after h5py wrote a valid file."""
    acq = acquisitions(rows=[((), 0, 0)], ns=ns, td=0)
    path = write(tmp_path / f"{name}.h5", *acq)
    with h5py.File(path, "r") as f:
        ds = f["dataset/data"]
        base, ftype = ds.id.get_offset(), ds.id.get_type()
        names = [ftype.get_member_name(i).decode() for i in range(ftype.get_nmembers())]
        data_off = ftype.get_member_offset(names.index("data"))
        head_off = ftype.get_member_offset(names.index("head"))
    raw = bytearray(path.read_bytes())
    for field, value in fields.items():
        if field == "data_count":
            raw[base + data_off : base + data_off + 4] = np.uint32(value).tobytes()
            continue
        off = base + head_off + HEAD_DT.fields[field][1]
        b = np.asarray(value, HEAD_DT.fields[field][0].base).tobytes()
        raw[off : off + len(b)] = b
    path.write_bytes(bytes(raw))
    return path


def test_truncated_file_raises(mixed, tmp_path):
    raw = mixed[0].read_bytes()
    cut = tmp_path / "cut.h5"
    cut.write_bytes(raw[: len(raw) // 2])
    _raises_small(cut, "OSError")


def test_declared_payload_beyond_the_file_raises(tmp_path):
    big = 2 * 65535 * 1024  # the largest legal acquisition: 512 MiB of floats
    path = _patched(tmp_path, "big", number_of_samples=65535, active_channels=1024,
                    channel_mask=np.full(16, np.uint64(2**64 - 1)), data_count=big)  # fmt: skip
    _raises_small(path, "OSError", "payload bytes")


def test_samples_times_channels_beyond_the_mask_raises(tmp_path):
    path = _patched(tmp_path, "ovf", number_of_samples=65535, active_channels=65535,
                    data_count=2**32 - 1)  # fmt: skip
    _raises_small(path, "ValueError", "channel mask")


def test_an_unset_channel_mask_reads_as_all_active_channels(tmp_path):
    set_path = _patched(tmp_path, "mask_set")
    zero_path = _patched(tmp_path, "mask0", channel_mask=np.zeros(16, np.uint64))
    want, want_attrs = native.read_ismrmrd(str(set_path))
    got, attrs = native.read_ismrmrd(str(zero_path))
    assert same_bits(got, want)
    # The fixture's own mask names channels with a gap; an unset one counts from zero.
    assert list(attrs["channel_ids"]) == list(range(len(want_attrs["channel_ids"])))


def test_a_mask_that_disagrees_with_active_channels_raises(tmp_path):
    one = np.zeros(16, np.uint64)
    one[0] = 1
    path = _patched(tmp_path, "mask1", channel_mask=one)
    _raises_small(path, "ValueError", "sets 1 channels")


def test_zero_active_channels_raises(tmp_path):
    path = _patched(tmp_path, "nc0", active_channels=0, channel_mask=np.zeros(16, np.uint64))
    _raises_small(path, "ValueError", "active_channels 0")


def test_vlen_count_disagreeing_with_the_header_raises(tmp_path):
    _raises_small(_patched(tmp_path, "cnt", data_count=7), "ValueError", "differ")


def test_heap_object_shorter_than_its_reference_raises(tmp_path):
    # Header and count agree on 48 samples and fit the file, but the stored object holds 24.
    path = _patched(tmp_path, "short", number_of_samples=48, data_count=2 * 48 * NC)
    _raises_small(path, "OSError", "holds")


def test_heap_collection_beyond_the_file_raises(tmp_path):
    # 512 samples x 3 channels (12 KiB) sit in their own collection, apart from the xml's.
    path = _patched(tmp_path, "gcol", ns=512)
    raw = bytearray(path.read_bytes())
    at = [m.start() for m in re.finditer(b"GCOL", raw)]
    big = [a for a in at if int.from_bytes(raw[a + 8 : a + 16], "little") > 8 * 1024]
    assert len(big) == 1, at
    raw[big[0] + 8 : big[0] + 16] = (1 << 40).to_bytes(8, "little")
    path.write_bytes(bytes(raw))
    _raises_small(path, "OSError", "declares")


def test_missing_xml_raises(tmp_path):
    path = write(tmp_path / "noxml.h5", *acquisitions(), xml=None)
    _raises_small(path, "ValueError")
    with h5py.File(path, "a") as f:  # named explicitly, still no xml
        f["dataset"].attrs["x"] = 1
    with pytest.raises(ValueError, match="xml"):
        native.read_ismrmrd(str(path), group="dataset")


@pytest.mark.parametrize("ref", ["&foo;", "&#xZZ;", "&amp"])
def test_an_unknown_entity_in_the_xml_raises(tmp_path, ref):
    path = write(tmp_path / "ent.h5", *acquisitions(), xml=XML.replace("HFS", f"H{ref}S"))
    with pytest.raises(ValueError, match="entity"):
        native.read_ismrmrd(str(path))


def test_a_corrupt_trajectory_raises_before_the_output_is_written(tmp_path):
    path = write(tmp_path / "traj.h5", *acquisitions(rows=[((), 0, 0)]))
    shape = native.read_ismrmrd(str(path))[0].shape
    with h5py.File(path, "r") as f:
        ds = f["dataset/data"]
        base, ftype = ds.id.get_offset(), ds.id.get_type()
        names = [ftype.get_member_name(i).decode() for i in range(ftype.get_nmembers())]
        traj_off = ftype.get_member_offset(names.index("traj"))
    raw = bytearray(path.read_bytes())
    # The trajectory's vlen is (count u32, collection address u64, object index u32).
    at = base + traj_off + 12
    raw[at : at + 4] = np.uint32(60000).tobytes()
    path.write_bytes(bytes(raw))
    out = np.full(shape, complex(np.nan, np.nan), np.complex64)
    with pytest.raises(OSError, match="heap object 60000"):
        native.read_ismrmrd_into(str(path), None, out)
    assert np.isnan(out.view(np.float32)).all()
