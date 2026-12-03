"""Corrupt NIfTI headers raise ValueError, never panic or allocate what the header declares.

Probed on the pre-refactor build and kept as tests: an empty file, a 100-byte file, a header
cut inside its 348 bytes, and dims that declare far more voxels than the file holds.
"""

import struct

import pytest
from test_npy_png_robustness import _raises

nib = pytest.importorskip("nibabel")
pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")


def _header() -> bytes:
    h = nib.Nifti1Header()
    h.set_data_shape((4, 5, 6))
    h.set_data_dtype("int16")
    h["vox_offset"] = 352
    return h.binaryblock + bytes(4) + bytes(4 * 5 * 6 * 2)


@pytest.mark.parametrize(
    ("name", "make"),
    [
        ("empty", lambda raw: b""),
        ("hundred_bytes", lambda raw: raw[:100]),
        ("cut_inside_348", lambda raw: raw[:347]),
        (
            "oversized_dims",
            lambda raw: raw[:42] + struct.pack("<3h", 32767, 32767, 32767) + raw[48:],
        ),
    ],
)
def test_corrupt_header_raises_value_error(tmp_path, name, make):
    path = tmp_path / f"{name}.nii"
    path.write_bytes(make(_header()))
    _raises(f"n.read_nifti({str(path)!r})", "ValueError")
