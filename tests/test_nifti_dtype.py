"""``read_nifti(..., dtype=)`` against nibabel's ``get_fdata(dtype=)``, bit for bit.

``dtype=None`` is unchanged (float32 when the header scales, else the stored dtype), "float32" and
"float64" scale as nibabel does, anything else raises. Standalone of the Python reader: run with
``pytest --noconftest``.
"""

import nibabel as nib
import numpy as np
import pytest
from test_nifti import _data, write

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

DTYPES = [np.uint8, np.int8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64]
DTYPES += [np.float32, np.float64]
# Slopes a float32 header cannot hold (0.1) matter for NIfTI-2, which stores float64.
SCALINGS = [
    (0.1, 0.1),
    (0.37, -12.5),
    (-2.0, 0.0),
    (1.0, 5.5),
    (1e30, 0.0),
    (1e-3, 1e5),
    (3.0, 0.0),
]


def image(tmp_path, dtype, slope, inter, version=1, gz=None, be=False):
    data = _data((5, 6, 7), dtype, seed=2)
    data.flat[::5] = 0
    if np.dtype(dtype).kind == "f":
        data.flat[3] = -0.0
    p = write(tmp_path / f"v.nii{'.gz' if gz else ''}", data, slope=slope, inter=inter, version=version, gz=gz, be=be)
    return p, nib.load(str(p), mmap=False)


def same(got, want):
    assert got.dtype == want.dtype.newbyteorder("=")
    assert got.shape == want.shape
    assert np.ascontiguousarray(got).tobytes() == np.ascontiguousarray(want).tobytes()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("slope", "inter"), SCALINGS)
@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("gz", [None, "zlib"])
def test_float_reads_equal_get_fdata(tmp_path, dtype, slope, inter, version, gz):
    p, img = image(tmp_path, dtype, slope, inter, version, gz)
    for name, np_dtype in [("float64", np.float64), ("float32", np.float32)]:
        got, meta = native.read_nifti(str(p), dtype=name)
        same(got, img.get_fdata(dtype=np_dtype))
        assert meta["output_dtype"] == name
        out = np.empty(got.shape, np_dtype, order="F")
        assert native.read_nifti_into(str(p), out, dtype=name)["output_dtype"] == name
        same(out, got)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("be", [False, True])
def test_unscaled_float_reads_cast_directly(tmp_path, dtype, be):
    p, img = image(tmp_path, dtype, 1.0, 0.0, be=be)
    for name, np_dtype in [("float64", np.float64), ("float32", np.float32)]:
        same(native.read_nifti(str(p), dtype=name)[0], img.get_fdata(dtype=np_dtype))
        same(native.read_nifti(p.read_bytes(), dtype=name)[0], img.get_fdata(dtype=np_dtype))


@pytest.mark.parametrize(
    ("dtype", "scaled", "want"),
    [
        (np.int16, False, "int16"),
        (np.int16, True, "float32"),
        (np.float64, False, "float64"),
        (np.float64, True, "float32"),
        (np.uint8, False, "uint8"),
    ],
)
def test_default_is_unchanged_and_stamped(tmp_path, dtype, scaled, want):
    p, _ = image(tmp_path, dtype, *((0.5, 1.0) if scaled else (1.0, 0.0)))
    for got, meta in [native.read_nifti(str(p)), native.read_nifti(str(p), dtype=None)]:
        assert str(got.dtype) == want
        assert "output_dtype" not in meta
    assert "output_dtype" not in native.read_nifti_header(str(p))


@pytest.mark.parametrize("bad", ["float16", "int16", "f4", "", "Float32", "double"])
def test_an_unknown_dtype_name_raises(tmp_path, bad):
    p, _ = image(tmp_path, np.int16, 1.0, 0.0)
    with pytest.raises(ValueError, match="dtype"):
        native.read_nifti(str(p), dtype=bad)
    with pytest.raises(ValueError, match="dtype"):
        native.read_nifti_into(str(p), np.empty((5, 6, 7), np.float32, order="F"), dtype=bad)


@pytest.mark.parametrize("bad", [np.float32, np.dtype("float64"), 32, 1.5])
def test_a_non_string_dtype_raises(tmp_path, bad):
    p, _ = image(tmp_path, np.int16, 1.0, 0.0)
    with pytest.raises(TypeError, match="dtype"):
        native.read_nifti(str(p), dtype=bad)


def test_into_checks_the_buffer_against_the_requested_dtype(tmp_path):
    p, _ = image(tmp_path, np.int16, 0.5, 0.0)
    with pytest.raises(ValueError, match="float64 array .* got dtype float32"):
        native.read_nifti_into(str(p), np.empty((5, 6, 7), np.float32, order="F"), dtype="float64")
    with pytest.raises(ValueError, match="float32 array .* got dtype int16"):
        native.read_nifti_into(str(p), np.empty((5, 6, 7), np.int16, order="F"), dtype="float32")


@pytest.mark.parametrize("name", ["float32", "float64"])
def test_a_complex_image_refuses_a_float_dtype(tmp_path, name):
    data = (np.arange(30) + 1j).reshape(5, 6).astype(np.complex64)
    p = write(tmp_path / "c.nii", data)
    with pytest.raises(ValueError, match="complex"):
        native.read_nifti(str(p), dtype=name)
    got, _ = native.read_nifti(str(p))
    assert got.dtype == np.complex64
