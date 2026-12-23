"""The loader mask on real `M4RawRepetitionDataset` items whose repetitions differ: `input` and
`measured_kspace` are the mask times the input repetition and `target` stays the average, on both
routes and on both devices; an item with one k-space is masked from it, as before."""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
h5py = pytest.importorskip("h5py")
from _device_parity import assert_bitwise
from spectramr.data.plane.datasets.m4raw import M4RawRepetitionDataset
from spectramr.data.plane.project import KSpaceNormalizationTransform, PhysicsInformedMasking

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
S, C, H, W = 2, 2, 12, 32
MEASURED = ["input", "measured_kspace"]
ROUTES = {"single": ["T1"], "stacked": ["T1", "T2"], "separate": ["T2"], "target_only": ["T2"]}


def _repetition(seed: int) -> np.ndarray:
    g = np.random.default_rng(seed)
    return (g.standard_normal((S, C, H, W)) + 1j * g.standard_normal((S, C, H, W))).astype("c8")


@pytest.fixture
def scan(tmp_path):
    """Two contrasts of three unrelated repetitions each, as files and as arrays."""
    files, reps = [], {}
    for n, contrast in enumerate(["T1", "T2"]):
        for r in range(3):
            files.append(tmp_path / f"1001_{contrast}{r + 1:02d}.h5")
            reps[contrast, r] = _repetition(10 * n + r)
            with h5py.File(files[-1], "w") as f:
                f["kspace"] = reps[contrast, r]
    return files, reps


def _items(files, route: str) -> list:
    """The route's T1 -> T2 pair (or its T1 group), whole and unregistered, twice."""
    kw = {"single_contrast": True} if route == "single" else {
        "single_contrast": False, "source_layout": route, "target_contrasts": ("T2",)
    }  # fmt: skip
    ds = M4RawRepetitionDataset(
        files, target_mode="phase_aligned_mean", coil_processing_mode="none", **kw
    )
    return [ds[0], ds[0]]


def _interleaved(k: np.ndarray) -> torch.Tensor:
    """`(S, C, H, W)` as the loader's `(2C, H, W, S)` Re/Im pairs."""
    k = np.moveaxis(k, 0, -1)
    return torch.from_numpy(np.stack([k.real, k.imag], 1).reshape(2 * C, H, W, S))


def _mask() -> PhysicsInformedMasking:
    return PhysicsInformedMasking(acceleration=4, mask_direction="phase", phase_encode_axis=-1)


@pytest.mark.parametrize("route", ROUTES)
def test_the_input_is_the_masked_first_repetition_and_the_target_the_average(scan, route) -> None:
    files, reps = scan
    item = _items(files, route)[0]
    average = item["target"].data.clone()
    first = torch.cat([_interleaved(reps[c, 0]) for c in ROUTES[route]])
    out = _mask()(item)
    m = out["mask"].data
    assert 0 < float(m.mean()) < 1
    for key in MEASURED:
        assert torch.equal(out[key].data, m * first), key
        assert not torch.allclose(out[key].data, m * average), key
    for key in ["target", "kspace"]:
        assert torch.equal(out[key].data, average), key
    assert out["mask_source_key"] == "measured_kspace"


@pytest.mark.parametrize("reference", ["target", "input"])
def test_input_and_target_keep_one_scale(scan, reference) -> None:
    files, reps = scan
    raw = _items(files, "single")[0]
    average = raw["target"].data.clone()
    norm = KSpaceNormalizationTransform(scale_reference=reference)
    out = _mask()(norm(raw))
    scale, m = out["kspace_scale"], out["mask"].data
    torch.testing.assert_close(out["input"].data * scale, m * _interleaved(reps["T1", 0]))
    torch.testing.assert_close(out["target"].data * scale, average)


def test_an_item_with_one_kspace_is_masked_from_it() -> None:
    x = _interleaved(_repetition(5))
    out = _mask()(T.Subject(kspace=T.ScalarImage(tensor=x.clone())))
    for key in MEASURED:
        assert torch.equal(out[key].data, out["mask"].data * x), key
    assert torch.equal(out["target"].data, x)
    assert "mask_source_key" not in out


def _equispaced_items(scan) -> tuple:
    """Lines 0, 4, ... on items whose first repetition stores lines 3..29 and the average all 32."""
    files, _ = scan
    with h5py.File(files[0], "r+") as f:
        k = f["kspace"][()]
        k[..., :3] = k[..., 29:] = 0
        f["kspace"][...] = k
    stage = _mask()
    stage._native_mask = nat.LoaderMaskCore(4.0, 0.25, "x", "equispaced", 0)
    return stage, _items(files, "single")


def test_the_equispaced_lines_follow_the_measured_repetition(scan) -> None:
    stage, (item, _) = _equispaced_items(scan)
    first, average = item["input"].data.clone(), item["target"].data.clone()
    assert (average.abs().sum((0, 1, 3)) > 0).all()
    out = stage(item)
    m = out["mask"].data
    lines = m[0, 0, :, 0].nonzero().flatten().tolist()
    assert lines == sorted({4, 8, 12, 16, 20, 24, 28} | set(range(12, 20)))
    assert torch.equal(out["input"].data, m * first)
    assert torch.equal(out["target"].data, average)
    assert out["mask_source_key"] == "measured_kspace"


@pytest.mark.parametrize("extra", ["kspace_raw", "mask"])
def test_an_ambiguous_source_raises(scan, extra) -> None:
    item = _items(scan[0], "single")[0]
    item[extra] = T.ScalarImage(tensor=item["kspace"].data.clone())
    with pytest.raises(ValueError, match="ambiguous"):
        _mask()(item)


def _batch(items) -> dict:
    keys = ["input", "measured_kspace", "target", "kspace"]
    return {k: torch.stack([i[k].data for i in items]).contiguous().cuda() for k in keys}


@GPU
@pytest.mark.parametrize("route", ROUTES)
def test_the_device_masks_the_same_repetition(scan, route) -> None:
    from spectramr_io import gpu_stage

    items = _items(scan[0], route)
    # Two different items; `input` and `measured_kspace` are one tensor, so the key gets a new image.
    items[1]["measured_kspace"] = T.ScalarImage(tensor=items[1]["measured_kspace"].data * -0.5)
    stage, x = _mask(), _batch(items)
    dev = gpu_stage.stage("PhysicsInformedMasking", x, stage._plane_options(), image="kspace")
    host = [stage(i) for i in items]
    for key in [*MEASURED, "target", "mask"]:
        assert_bitwise(dev[key].cpu(), torch.stack([h[key].data for h in host]), key)
    assert list(dev["mask_source_key"]) == ["measured_kspace"] * 2


@GPU
def test_the_device_equispaced_lines_follow_the_measured_repetition(scan) -> None:
    from spectramr_io import gpu_stage

    stage, items = _equispaced_items(scan)
    x = _batch(items)
    dev = gpu_stage.stage("PhysicsInformedMasking", x, stage._plane_options(), image="kspace")
    host = [stage(i) for i in items]
    for key in [*MEASURED, "target", "mask"]:
        assert_bitwise(dev[key].cpu(), torch.stack([h[key].data for h in host]), key)
    assert not dev["mask"][:, :, :, 0].any()


@GPU
def test_the_device_copies_the_measured_repetition_and_refuses_an_ambiguous_batch(scan) -> None:
    from spectramr_io import gpu_stage

    x = _batch(_items(scan[0], "single"))
    out = gpu_stage.stage("_KSpaceToInputTransform", dict(x), {}, image="kspace")
    assert torch.equal(out["input"], x["measured_kspace"])
    assert torch.equal(out["target"], x["target"])
    options = _mask()._plane_options()
    with pytest.raises(ValueError, match="ambiguous"):
        gpu_stage.stage(
            "PhysicsInformedMasking", {**x, "kspace_raw": x["kspace"]}, options, image="kspace"
        )
