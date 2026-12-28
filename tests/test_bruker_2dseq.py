"""Bruker 2dseq images on files written from the documented layout (no scanner file has been read)."""

import numpy as np
import pytest

sio = pytest.importorskip("spectramr_io", reason="build it first")

from spectramr_io.testing import bruker as synth
from spectramr_io.testing.bruker import Raw


def _pixels(shape, seed=0, high=250):
    return np.random.default_rng(seed).integers(0, high, shape)


@pytest.mark.parametrize("kind", list(synth.PIXEL_TYPES))
@pytest.mark.parametrize("big", [False, True])
def test_each_frame_is_scaled_by_its_own_slope(tmp_path, kind, big):
    data = _pixels((9, 7, 4))
    slope, offset = np.array([0.1, 1.5, -2.0, 1e-3]), np.array([0.0, 3.5, 1.0, -7.0])
    path = synth.write_2dseq(tmp_path, data, kind=kind, big=big, slope=slope, offset=offset)
    got, attrs = sio.load(path)
    np.testing.assert_array_equal(got, data * slope + offset)
    assert got.dtype == np.float64 and got.flags.f_contiguous
    assert attrs["scl_slopes"] == tuple(slope) and attrs["scaling_applied"] is True
    single = sio.read_bruker_2dseq(path, float_dtype="float32")[0]
    np.testing.assert_array_equal(single, (data * slope + offset).astype(np.float32))
    stored, attrs = sio.read_bruker_2dseq(path, rescale=False)
    assert stored.dtype == np.dtype(synth.PIXEL_TYPES[kind]) and not attrs["scaling_applied"]
    np.testing.assert_array_equal(stored, data)


@pytest.mark.parametrize("shape", [(9, 7, 6), (5, 4, 3, 6), (11, 6)])
def test_selection_matches_numpy_indexing(tmp_path, shape):
    data = _pixels(shape, seed=1)
    slope = np.arange(1.0, 7.0)
    path = synth.write_2dseq(tmp_path, data, big=True, slope=slope, offset=2.0)
    want = data * slope + 2.0
    for sel in [
        (Ellipsis, 3),
        (2, Ellipsis),
        (slice(None, None, -2), Ellipsis, slice(4, 1, -1)),
        (slice(1, 3), slice(0, 2)),
        (Ellipsis, slice(2, 2)),
        3,
    ]:
        got, attrs = sio.read_bruker_2dseq(path, selector=sel)
        np.testing.assert_array_equal(got, want[sel])
    assert attrs["shape_on_disk"] == shape


def _geometry(n, step, **kw):
    c, s = np.cos(0.3), np.sin(0.3)
    axes = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
    return {
        "VisuCoreExtent": [36.0, 28.0],
        "VisuCoreFrameThickness": [1.5],
        "VisuCoreOrientation": np.tile(axes.reshape(-1), (n, 1)),
        "VisuCorePosition": np.array([-10.0, 4.0, 2.0]) + np.outer(np.arange(n), step * axes[2]),
        **kw,
    }, axes


def test_affine_of_a_gapped_oblique_stack(tmp_path):
    visu, axes = _geometry(5, 2.25)
    path = synth.write_2dseq(tmp_path, _pixels((9, 7, 5)), visu=visu)
    a = sio.read_bruker_2dseq(path)[1]
    want = np.eye(4)
    want[:3, :3] = np.column_stack([axes[0] * 4, axes[1] * 4, axes[2] * 2.25])
    want[:3, 3] = [-10, 4, 2]
    np.testing.assert_allclose(a["affine"], want, atol=1e-12)
    np.testing.assert_allclose(a["spacing"], (4, 4, 2.25))
    assert a["frame"] == "LPS" and a["frame_positions"].shape == (5, 3)


def test_affine_uses_the_slice_frame_group(tmp_path):
    groups = Raw("( 2 )\n(3, <FG_ECHO>, <>, 0, 1) (4, <FG_SLICE>, <>, 1, 2)")
    visu, axes = _geometry(4, 2.0, VisuFGOrderDesc=groups)
    data = _pixels((9, 7, 12))
    first = sio.read_bruker_2dseq(synth.write_2dseq(tmp_path / "a", data, visu=visu))[1]
    assert first["frame_groups"] == (("FG_ECHO", 3), ("FG_SLICE", 4))
    np.testing.assert_allclose(first["affine"][:3, 2], 2.0 * axes[2], atol=1e-12)
    for k in ("VisuCorePosition", "VisuCoreOrientation"):
        visu[k] = np.repeat(visu[k], 3, axis=0)
    again = sio.read_bruker_2dseq(synth.write_2dseq(tmp_path / "b", data, visu=visu))[1]
    np.testing.assert_allclose(again["affine"], first["affine"])


def test_affine_of_a_volume_and_of_one_stored_in_reverse(tmp_path):
    visu, axes = _geometry(1, 0.0, VisuCoreExtent=[36.0, 28.0, 12.0])
    data = _pixels((9, 7, 6, 1))
    a = sio.read_bruker_2dseq(synth.write_2dseq(tmp_path / "a", data, visu=visu))[1]["affine"]
    np.testing.assert_allclose(a[:3, 2], 2.0 * axes[2])
    visu["VisuCoreDiskSliceOrder"] = "disk_reverse_slice_order"
    b = sio.read_bruker_2dseq(synth.write_2dseq(tmp_path / "b", data[:, :, ::-1], visu=visu))[1]
    # The same voxel has the same position either way.
    np.testing.assert_allclose(a @ [1, 2, 0, 1], b["affine"] @ [1, 2, 5, 1])
    np.testing.assert_allclose(a @ [1, 2, 4, 1], b["affine"] @ [1, 2, 1, 1])


def test_frames_without_one_affine_report_none(tmp_path):
    visu, _ = _geometry(3, 2.0)
    visu["VisuCorePosition"][2, 2] += 1.0
    a = sio.read_bruker_2dseq(synth.write_2dseq(tmp_path / "a", _pixels((9, 7, 3)), visu=visu))[1]
    assert a["affine"] is None and a["spacing"] is None and a["frame_positions"] is not None
    visu, _ = _geometry(3, 2.0)
    visu["VisuCoreOrientation"][1] = np.eye(3)[[1, 2, 0]].reshape(-1)
    a = sio.read_bruker_2dseq(synth.write_2dseq(tmp_path / "b", _pixels((9, 7, 3)), visu=visu))[1]
    assert a["affine"] is None
    a = sio.read_bruker_2dseq(synth.write_2dseq(tmp_path / "c", _pixels((9, 7, 3))))[1]
    assert a["affine"] is None and a["frame_orientations"] is None


def test_refusals_name_the_case(tmp_path):
    turned = {"VisuCoreTransposition": [0, 1, 0]}
    path = synth.write_2dseq(tmp_path / "a", _pixels((9, 7, 3)), visu=turned)
    with pytest.raises(NotImplementedError, match="VisuCoreTransposition"):
        sio.read_bruker_2dseq(path)
    path = synth.write_2dseq(tmp_path / "b", _pixels((8, 8, 3)), visu=turned)
    assert sio.read_bruker_2dseq(path)[1]["transposed"] is True
    with pytest.raises(ValueError, match="float_dtype"):
        sio.read_bruker_2dseq(path, float_dtype="int16")
    with pytest.raises(ValueError, match="rescale"):
        sio.read_bruker_2dseq(path, rescale=False, float_dtype="float32")
    (path.parent / "visu_pars").unlink()
    with pytest.raises(NotImplementedError, match="visu_pars"):
        sio.read_bruker_2dseq(path)
