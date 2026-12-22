"""Every ``read_*_into`` refuses an ``out`` of the wrong dtype with a ``ValueError``."""

import numpy as np
import pytest
from _volume_writers import _data
from test_volume_selector import FORMATS

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")


@pytest.mark.parametrize("name", [*FORMATS, "nifti", "npy"])
def test_a_wrong_out_dtype_is_a_value_error(tmp_path, name):
    arr = np.asfortranarray(_data((4, 5, 6), np.int16))
    if name in FORMATS:
        p = FORMATS[name](tmp_path / "v", arr, False)
    else:
        p = tmp_path / ("v.nii" if name == "nifti" else "v.npy")
        save = native.write_npy if name == "npy" else native.write_nifti
        save(str(p), arr, *([np.eye(4)] if name == "nifti" else []))
    args = (None,) if name == "npy" else ()
    into = getattr(native, f"read_{name}_into")
    with pytest.raises(ValueError, match="int16 array .* got dtype float32"):
        into(str(p), *args, np.empty((4, 5, 6), np.float32, order="F"))
