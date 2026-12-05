"""`Image` geometry and constructor rules against the Python owner, bitwise.

Goldens: ``goldens/gen_volume_goldens.py`` (``volume_geometry.npz``): ``Image.spacing``,
``origin``, ``orientation`` on identity, flips, an axis permutation, a zero column, a shear, a
45-degree rotation (an exact tie in nibabel's ``io_orientation``) and 40 random affines, and
the dtype ``Image`` holds a tensor in.
"""

from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

GOLDENS = Path(__file__).parent / "goldens" / "volume_geometry.npz"


def _load():
    with np.load(GOLDENS) as z:
        return {k: z[k] for k in z.files}


def test_spacing_origin_and_orientation_match_image():
    g = _load()
    n = sum(1 for k in g if k.endswith("/affine") and not k.startswith("ctor"))
    assert n == 46
    for i in range(n):
        got = native.geometry_of(g[f"{i}/affine"])
        assert np.array(got["spacing"]).tobytes() == g[f"{i}/spacing"].tobytes(), i
        assert np.array(got["origin"]).tobytes() == g[f"{i}/origin"].tobytes(), i
        codes = ["-" if c is None else c for c in got["orientation"]]
        assert codes == list(g[f"{i}/orientation"]), i


def test_the_constructor_widens_like_image():
    g = _load()
    for i in range(5):
        x = g[f"ctor/{i}/x"]
        info = native.image_info(x)
        assert info["dtype"] == str(g[f"ctor/{i}/held"]), x.dtype
        assert info["memory"] == int(g[f"ctor/{i}/memory"])
        assert info["is_2d"] == bool(g[f"ctor/{i}/is_2d"])
        assert info["num_channels"] == x.shape[0] and info["spatial_shape"] == list(x.shape[1:])


def test_the_constructor_refuses_what_image_refuses():
    with pytest.raises(ValueError):
        native.image_info(np.zeros((2, 3, 4), np.float32))  # not 4-D
    with pytest.raises(ValueError):
        native.image_info(np.zeros((1, 2, 2, 2), np.float32), domain="kspace")  # k-space is complex
    with pytest.raises(ValueError):
        native.image_info(np.zeros((1, 2, 2, 2), np.float32), kind="mask")
    with pytest.raises(ValueError):
        native.geometry_of(np.full((4, 4), np.nan))
    with pytest.raises(ValueError):
        native.geometry_of(np.eye(3))
