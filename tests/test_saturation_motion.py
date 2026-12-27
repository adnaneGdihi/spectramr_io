"""The head moves between the images of a saturation scan: at rest nothing changes, a shift shifts the
image, B0 and B1+ stay with the scanner, and the transfer ratio shows the motion at the edges."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io.functional_nuisance import HeadMotion, draw_poses
from spectramr_io.saturation_scan import (
    Readout,
    SaturationTrain,
    acquire_cest,
    acquire_mt,
    prepared,
)
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.tissue_pools import tissue_pools

N, PIXEL = 32, 7.0
DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
MT = SaturationTrain(b1_ut=5.0, pulse_ms=10.0, shape="gaussian")
CEST = SaturationTrain(b1_ut=1.5, pulse_ms=100.0, pulses=20)
GRE = Readout(
    "gradient_echo", (N, N), tr_ms=40.0, te_ms=8.0, flip_deg=8.0, sequence={"dummies": 60}
)
EPI = Readout("echo_planar", (N, N), tr_ms=5000.0, te_ms=40.0, flip_deg=90.0)


def patient(device="cpu"):
    spec = pt.PatientSpec("brain", "healthy", 5)
    return pt.render_patient(spec, matrix=N, fov_mm=N * PIXEL, field_t=3.0, device=device)


def plain(maps, **kw):
    """One uniform coil, so that an image moves with the head."""
    ones = torch.ones((1, *maps.pd.shape), dtype=torch.complex64, device=maps.pd.device)
    return ScannerCondition(3.0, 1, coil_seed=None, coil_maps=ones, **kw)


def image(kspace):
    x = torch.fft.ifftshift(kspace, (-2, -1))
    return torch.fft.fftshift(torch.fft.ifft2(x), (-2, -1)).abs()[..., 0, :, :]


def slope(maps, scale):
    """A field that grows along x by ``scale`` per cell."""
    n = maps.pd.shape[1]
    return ((torch.arange(n, device=maps.pd.device) - n / 2) * scale).expand(maps.pd.shape)


@pytest.mark.parametrize("device", DEVICES)
def test_a_head_at_rest_gives_the_same_bits(device):
    maps = patient(device)
    pools, scanner = tissue_pools(maps), ScannerCondition(3.0, 2, coil_seed=1)
    kw = {"train": MT, "offset_hz": 2000.0, "readout": GRE, "noise_seed": 3}
    none = acquire_mt(maps, pools, scanner, **kw)
    zero = acquire_mt(maps, pools, scanner, poses=np.zeros((2, 3)), **kw)
    assert torch.equal(none.kspace, zero.kspace) and torch.equal(none.weight, zero.weight)
    assert not none.motion.any() and none.motion.shape == (2, 3) and none.record == zero.record
    # An image at rest is the one it was whatever the others do.
    one = acquire_mt(maps, pools, scanner, poses=[[0, 0, 0], [3.0, 0, 1.0]], **kw)
    assert torch.equal(one.kspace[0], none.kspace[0])
    assert not torch.equal(one.kspace[1], none.kspace[1])
    assert one.record["poses"] == one.motion.tolist() == [[0, 0, 0], [3.0, 0, 1.0]]
    assert (one.noise_std == none.noise_std).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["mt", "cest"])
def test_a_shift_in_the_plane_shifts_the_image(device, kind):
    maps = patient(device)
    pools, scanner = tissue_pools(maps), plain(maps)
    poses = [[0.0, 0.0, 0.0], [2 * PIXEL, -PIXEL, 0.0]]
    if kind == "mt":
        run = lambda p: acquire_mt(maps, pools, scanner, train=MT, offset_hz=2000.0,  # noqa: E731
                                   readout=GRE, noise_seed=None, poses=p)  # fmt: skip
    else:
        run = lambda p: acquire_cest(maps, pools, scanner, train=CEST, offsets_ppm=[-300.0, 3.5],  # noqa: E731
                                     readout=EPI, noise_seed=None, poses=p)  # fmt: skip
    still, moved = run(None), run(poses)
    want = image(still.kspace)[1].roll((-1, 2), (0, 1))
    got = image(moved.kspace)[1]
    assert float((got - want).abs().max()) < 2e-3 * float(want.max())
    # The truth stays with the head.
    assert torch.equal(moved.weight, still.weight)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("steady", [True, False])
def test_the_train_acts_with_the_field_where_the_head_lies(device, steady):
    maps = patient(device)
    pools = tissue_pools(maps)
    cell = PIXEL / maps.oversample
    b0, b1 = slope(maps, 2.0), 1.0 + slope(maps, 0.004)
    images = [(3.5, 1.5), (3.5, 1.5), (-3.5, 1.5)]
    kw = {"tr_ms": 5000.0, "flip_deg": 60.0, "steady": steady}
    # Four cells along x: the fields grow by four steps in every cell but those at the edge.
    poses = [[0.0] * 3, [4 * cell, 0.0, 0.0], [4 * cell, 0.0, 0.0]]
    got = prepared(maps, pools, plain(maps, b0_hz=b0, b1_scale=b1), CEST, images, poses=poses, **kw)
    rest = prepared(maps, pools, plain(maps, b0_hz=b0, b1_scale=b1), CEST, images, **kw)
    there = plain(maps, b0_hz=b0 + 8.0, b1_scale=b1 + 0.016)
    want = prepared(maps, pools, there, CEST, images, **kw)
    assert torch.equal(got[0], rest[0])
    assert float((want[1:] - rest[1:]).abs().max()) > 1e-3
    apart = (got[1:] - want[1:])[..., :-5].abs().amax((1, 2))
    if steady:
        assert float(apart.max()) < 2e-5
    else:  # the first image left its own, which fades
        assert 1e-4 < float(apart[1]) < 0.5 * float(apart[0])
    # Half a turn about the isocentre, which is the centre of cell 32.5, turns the slope over.
    half = prepared(
        maps, pools, plain(maps, b1_scale=b1), CEST, images[:1], poses=[[0, 0, 180.0]], **kw
    )
    turned = plain(maps, b1_scale=b1.flip(1).roll(2, 1))
    want = prepared(maps, pools, turned, CEST, images[:1], **kw)
    assert float((half - want)[..., 4:-4].abs().max()) < 2e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("steady", [True, False])
def test_in_uniform_fields_the_motion_changes_no_weight(device, steady):
    maps = patient(device)
    pools = tissue_pools(maps)
    images = [(o, 1.5) for o in (-300.0, 3.5, 2.0, -3.5)]
    poses = draw_poses(HeadMotion(walk_mm=2.0, walk_deg=2.0), 4, 4)
    kw = {"tr_ms": 5000.0, "flip_deg": 60.0, "steady": steady}
    scalar = prepared(maps, pools, plain(maps, b0_hz=12.0, b1_scale=0.9), CEST, images, **kw)
    ones = torch.ones_like(maps.pd)
    even = plain(maps, b0_hz=12.0 * ones, b1_scale=0.9 * ones)
    got = prepared(maps, pools, even, CEST, images, poses=poses, **kw)
    assert float((got - scalar).abs().max()) < 1e-6


def test_the_transfer_ratio_shows_the_motion_at_the_edges():
    maps = patient()
    pools, scanner = tissue_pools(maps), plain(maps)
    kw = {"train": MT, "offset_hz": 2000.0, "readout": GRE, "noise_seed": None}
    still = acquire_mt(maps, pools, scanner, **kw)
    moved = acquire_mt(maps, pools, scanner, poses=[[0, 0, 0], [4.0, 0.0, 0.0]], **kw)
    pool = torch.nn.functional.avg_pool2d(maps.pd[None], maps.oversample)[0]
    head = pool > 0.3
    ratio = [100 * (1 - m[1] / m[0]) for m in (image(still.kspace), image(moved.kspace))]
    error = (ratio[1] - ratio[0]).abs()
    code = maps.label_names.index("white_matter")
    white = (maps.labels == code)[None, None].float()
    deep = torch.nn.functional.avg_pool2d(white, 3 * maps.oversample, maps.oversample,
                                          padding=maps.oversample)[0, 0] == 1  # fmt: skip
    rim = head & (torch.nn.functional.avg_pool2d((~head)[None, None].float(), 3, 1, 1)[0, 0] > 0)
    assert int(deep.sum()) > 10 and int(rim.sum()) > 30
    assert float(error[rim].median()) > 5 * float(error[deep].median())
    assert float(error[rim].median()) > 5.0


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs a GPU")
def test_a_moving_series_is_the_same_on_both_devices():
    poses = draw_poses(HeadMotion(walk_mm=1.0, walk_deg=1.0), 3, 4)
    out = []
    for device in DEVICES:
        maps = patient(device)
        scanner = ScannerCondition(3.0, 2, coil_seed=1, b0_hz=slope(maps, 1.0),
                                   b1_scale=1.0 + slope(maps, 0.003))  # fmt: skip
        scan = acquire_cest(maps, tissue_pools(maps), scanner, train=CEST, readout=EPI, poses=poses,
                            offsets_ppm=[-300.0, 3.5, -3.5], noise_seed=None)  # fmt: skip
        out.append(scan.kspace.cpu())
    assert float((out[0] - out[1]).abs().max()) < 1e-4 * float(out[0].abs().max())


def test_errors_of_the_scanner_act_beside_the_motion():
    maps = patient()
    late = ScannerErrors(gradient_delay_us=(4.0, 0.0, 0.0))
    kw = {"train": MT, "offset_hz": 2000.0, "readout": GRE, "noise_seed": None,
          "poses": [[0, 0, 0], [0, 0, 5.0]]}  # fmt: skip
    pools = tissue_pools(maps)
    good = acquire_mt(maps, pools, plain(maps), **kw)
    bad = acquire_mt(maps, pools, replace(plain(maps), errors=late), **kw)
    apart = (good.kspace - bad.kspace).abs().amax((1, 2, 3)) / good.kspace.abs().amax((1, 2, 3))
    assert bool((apart > 1e-3).all())
