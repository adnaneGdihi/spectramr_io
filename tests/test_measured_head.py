"""A head of known shells as a T1-weighted volume: the shares that come back, the object made of them, and its play."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from spectramr_io.digitiser import Digitiser
from spectramr_io.fat_spectrum import FAT_TRAIN
from spectramr_io.measured_head import (
    SHARE_NAMES,
    head_from_t1w,
    object_from_shares,
)
from spectramr_io.measured_labels import class_values
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_library import parsed_sequence
from spectramr_io.tissue_maps import Slab

NEEDS = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=NEEDS)]
VOXEL = (2.0, 1.5, 1.5)
#: Outer radius of the white matter, the grey, the fluid, the skull and the fat, in mm.
RADII = (55.0, 60.0, 63.0, 69.0, 75.0)
ONE = ScannerCondition(field_t=3.0, n_coils=1, coil_seed=None)
FOV = (240.0, 240.0)


def head(shaded=True):
    """Balls in balls about a point that is not the middle of the volume."""
    n = (90, 128, 120)
    z, y, x = np.meshgrid(*(np.arange(m) * v for m, v in zip(n, VOXEL, strict=True)), indexing="ij")
    r = np.sqrt((z - 90) ** 2 + (y - 100) ** 2 + (x - 86) ** 2)
    image = np.select([r < edge for edge in RADII], [1.0, 0.76, 0.40, 0.0, 1.1], 0.0)
    if shaded:
        image = image * (1 + 0.2 * (y - 100) / 75)
    return torch.from_numpy((image * 700).astype(np.float32))


@pytest.fixture(scope="module")
def found():
    return head_from_t1w(head(), VOXEL)


def areas(shares, fov=FOV):
    return (shares.sum((1, 2)) * fov[0] * fov[1] / shares[0].numel()).tolist()


@pytest.mark.parametrize(("shaded", "near"), [(False, 0.04), (True, 0.15)])
def test_the_shells_come_back(shaded, near):
    """Shading of 20 percent over the head is divided out up to what the edge of the brain hides."""
    found = head_from_t1w(head(shaded), VOXEL)
    s = found.shares(found.top_mm - 90.0, slice_mm=2.0, fov_mm=FOV, shape=(480, 480))
    white, grey, fluid, fat, muscle = areas(s)
    disc = [np.pi * r * r for r in RADII]
    assert white == pytest.approx(disc[0], rel=near)
    assert white + grey + fluid == pytest.approx(disc[2], rel=0.05)
    assert fat + muscle == pytest.approx(disc[4] - disc[3], rel=0.15)
    assert float(s.sum(0).max()) < 1 + 1e-5 and float(s.min()) >= 0
    # The skull is empty, and the image is centred on the brain.
    assert float(s[:, 240, 240 + 2 * 66].sum()) < 0.05
    assert float(s[0, 240, 240]) > 0.9


def test_a_thick_slice_mixes_what_a_thin_one_parts(found):
    """Off the middle the shells lie oblique: 10 mm hold tissues side by side in a voxel."""
    at: Any = {"fov_mm": FOV, "shape": (240, 240)}
    mixed = [
        float(((s := found.shares(20.0, slice_mm=mm, **at)[0]) * (1 - s)).sum())
        for mm in (1.0, 10.0)
    ]
    assert mixed[1] > 1.5 * mixed[0]


def test_turned_is_the_transpose(found):
    a = found.shares(40.0, slice_mm=3.0, fov_mm=(200.0, 240.0), shape=(100, 160))
    b = found.shares(40.0, slice_mm=3.0, fov_mm=(240.0, 200.0), shape=(160, 100), turned=True)
    assert torch.equal(a, b.transpose(1, 2))


def gradient_echo():
    return parsed_sequence(
        "gradient_echo", matrix=(64, 64), fov_mm=FOV, slice_mm=5.0, tr_ms=40.0, te_ms=5.0, flip_deg=30.0, dummies=0
    )  # fmt: skip


def cut(found, n=64):
    return found.shares(60.0, slice_mm=5.0, fov_mm=FOV, shape=(n, n))


def test_each_tissue_has_its_values(found):
    s = cut(found)
    maps = object_from_shares(
        s, field_t=3.0, fov_mm=FOV, slice_mm=5.0, tissue_values={"csf": {"t2": 900.0}}
    )
    assert isinstance(maps, Slab) and len(maps.layers) == len(SHARE_NAMES)
    for name, share, m in zip(SHARE_NAMES, s, maps.layers, strict=True):
        want = class_values(name, 3.0)
        assert float(m.t1_ms[0, 0]) == pytest.approx(want["t1"])
        assert float(m.t2_ms[0, 0]) == pytest.approx(900.0 if name == "csf" else want["t2"])
        assert torch.allclose(m.pd / len(SHARE_NAMES), share * want["pd"], atol=1e-6)
        assert (float(m.ppm[0, 0]) < -3) == (name == "fat")
    split = object_from_shares(s, field_t=3.0, fov_mm=FOV, slice_mm=5.0, fat=FAT_TRAIN)
    assert len(split.layers) == len(SHARE_NAMES) + 1
    assert torch.allclose(split.pd, maps.pd, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_a_play_is_the_sum_of_the_tissues(found, device):
    maps = object_from_shares(cut(found).to(device), field_t=3.0, fov_mm=FOV, slice_mm=5.0)
    seq = gradient_echo()
    kw: Any = {"matrix": (64, 64), "method": "tissues"}
    got = play(seq, maps, ONE, noise_seed=None, **kw)
    want = sum(play(seq, m, ONE, noise_seed=None, **kw).signal for m in maps.layers) / len(
        maps.layers
    )
    assert float((got.signal - want).abs().max() / want.abs().max()) < 1e-5


def test_one_noise_and_one_converter(found):
    maps = object_from_shares(cut(found), field_t=3.0, fov_mm=FOV, slice_mm=5.0)
    seq = gradient_echo()
    kw: Any = {"matrix": (64, 64), "method": "tissues"}
    clean, noisy = (play(seq, maps, ONE, noise_seed=s, **kw) for s in (None, 3))
    alone = play(seq, replace(maps.layers[0], pd=maps.layers[0].pd * 0), ONE, noise_seed=3, **kw)
    left = noisy.signal - clean.signal
    assert float((left - alone.signal).abs().max() / alone.signal.abs().max()) < 1e-3
    coarse = play(seq, maps, replace(ONE, digitiser=Digitiser(bits=8)), noise_seed=None, **kw)
    assert len(torch.unique(coarse.signal.real)) <= 256


@NEEDS
def test_cuda_matches_the_cpu(found):
    far = cut(head_from_t1w(head().cuda(), VOXEL)).cpu()
    assert float((far - cut(found)).abs().max()) < 1e-3


def test_refusals(found):
    with pytest.raises(ValueError, match="fluid < grey"):
        head_from_t1w(head(), VOXEL, grey=0.3)
    with pytest.raises(ValueError, match="thinner"):
        head_from_t1w(head(), (0.4, 0.4, 0.4))
    with pytest.raises(ValueError, match="real"):
        head_from_t1w(head()[0], VOXEL)
    with pytest.raises(ValueError, match="outside"):
        found.shares(500.0, slice_mm=5.0, fov_mm=FOV, shape=(64, 64))
    s = cut(found)
    given: Any = {"field_t": 3.0, "fov_mm": FOV, "slice_mm": 5.0}
    with pytest.raises(ValueError, match="add up"):
        object_from_shares(s + 0.5, **given)
    with pytest.raises(ValueError, match="map for each"):
        object_from_shares(s, names=("fat",), **given)
    with pytest.raises(ValueError, match="tissue_values"):
        object_from_shares(s, tissue_values={"liver": {"t1": 1.0}}, **given)
    with pytest.raises(ValueError, match="t3"):
        object_from_shares(s, tissue_values={"fat": {"t3": 1.0}}, **given)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="positive"):
            object_from_shares(s, tissue_values={"fat": {"t2": bad}}, **given)
    with pytest.raises(ValueError, match="oversample"):
        object_from_shares(s, oversample=0, **given)
