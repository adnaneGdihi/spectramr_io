"""Separation behind a fork and the jet through a neck: no net flux, no divergence, reversal where it is asked for."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import vessel_disease as vd
from spectramr_io.vessel_net import VesselNet
from spectramr_io.vessel_path import Path
from spectramr_io.vessel_separation import NeckJet, Separation, with_exchange
from spectramr_io.volume_flow import VolumeFlow

STEP = 0.5
#: A daughter along z whose parent comes from -x at 45 degrees.
FORK = VesselNet(
    {
        "common": Path([[-30.0, 0.0, -30.0], [0.0, 0.0, 0.0]], 4.0),
        "straight_on": Path([[0.0, 0.0, 0.0], [20.0, 0.0, 20.0]], 3.0),
        "daughter": Path([[0.0, 0.0, 0.0], [0.0, 0.0, 40.0]], 4.0),
    }
)


def block(monkeypatch, shape, first, parabola=0.0, device="cpu"):
    """All cells of a grid ``(z, y, x)`` move, those within ``parabola`` of the z axis as in a tube."""
    z, y, x = (
        f + STEP * torch.arange(n, device=device).double()
        for f, n in zip(first, shape, strict=True)
    )
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    layer = SimpleNamespace(
        pd=torch.zeros(shape[1:], device=device), slice_mm=STEP, oversample=1,
        fov_mm=(STEP * shape[1], STEP * shape[2]),
    )  # fmt: skip
    monkeypatch.setattr("spectramr_io.vessel_flow._positions", lambda _: (yy, xx))
    monkeypatch.setattr("spectramr_io.vessel_volume._heights", lambda _: z.double().cpu().numpy())
    monkeypatch.setattr("spectramr_io.vessel_volume._cell", lambda _: (STEP, STEP, STEP))
    n = math.prod(shape)
    unit = torch.zeros((3, *shape), device=device)
    if parabola:
        unit[2] = (1 - (xx**2 + yy**2) / parabola**2).clamp_min(0.0)
    never = torch.full((2, n), math.inf, dtype=torch.float64, device=device)
    return [layer] * shape[0], VolumeFlow(
        shape, torch.arange(n, device=device), unit.reshape(3, n),
        torch.zeros(n, dtype=torch.int64, device=device), [[10.0, 20.0]], never,
    )  # fmt: skip


def spread(v):
    return sum(torch.gradient(v[i], spacing=STEP, dim=d)[0] for i, d in ((0, 2), (1, 1), (2, 0)))


def behind(monkeypatch, strength, device="cpu"):
    where: Any = ((60, 20, 20), (0.25, -4.75, -4.75), 4.0)
    layers, flow = block(monkeypatch, *where, device)
    one = Separation("daughter", "common", strength=strength, length_radii=6.0)
    return flow, with_exchange(flow, layers, FORK, one)


def test_every_section_keeps_its_flow_and_blood_turns_only_above_one(monkeypatch):
    for strength in (0.8, 1.6):
        flow, got = behind(monkeypatch, strength)
        before, after = (f.unit.double().view(3, 60, 20, 20) for f in (flow, got))
        assert float((after[2] - before[2]).sum((1, 2)).abs().max()) < 1e-5 * float(
            before[2, 0].sum()
        )
        middle = after[2, 31]  # 4 + 12 mm behind the fork, in the middle of the region
        # The parent comes from -x, so the divider is at +x and the outer wall at -x.
        assert float(middle[:, :10].sum()) < float(middle[:, 10:].sum())
        assert bool((middle < -1e-6).any()) is (strength > 1)
        # u0 (1 - r^2) (1 + c x / R) in the middle, on the axis through x.
        x = torch.tensor([-4.75 + STEP * i for i in range(20)], dtype=torch.float64)
        r2 = (x**2 + 0.25**2) / 16
        want = (1 - r2).clamp_min(0) * (1 + strength * x / 4)
        assert torch.allclose(middle[10], want, atol=0.03)


def test_what_is_added_has_no_divergence(monkeypatch):
    flow, got = behind(monkeypatch, 1.0)
    more = (got.unit - flow.unit).double().view(3, 60, 20, 20)
    grid = -4.75 + STEP * torch.arange(20)
    inner = (grid[:, None] ** 2 + grid[None] ** 2).sqrt() < 3.0
    size = float(more[2].abs().max()) / 4.0  # the largest speed over the radius
    assert float(spread(more)[10:50, inner].abs().max()) < 0.06 * size


def test_the_jet_goes_in_on_the_far_side_and_out_on_the_near_one(monkeypatch):
    net = vd.with_aneurysm(
        VesselNet({"artery": Path([[-20.0, 0.0, 0.0], [20.0, 0.0, 0.0]], 2.0)}),
        "artery", at_mm=20.0, direction=(0, 1, 0), dome_mm=8.0, neck_mm=4.0,
    )  # fmt: skip
    layers, flow = block(monkeypatch, (20, 32, 20), (-4.75, -4.75, -4.75))
    got = with_exchange(flow, layers, net, NeckJet("artery", 0.4))
    v = got.unit.double().view(3, 20, 32, 20)
    # Blood runs along +x and the sac lies towards +y.
    assert float(v[1].sum((0, 2)).abs().max()) < 1e-6
    neck = v[1, :, 14]  # y = 2.25, at the wall of the artery
    assert float(neck[:, 10:].sum()) > 0 > float(neck[:, :10].sum())
    assert float(v[1].abs().max()) == pytest.approx(0.4, rel=0.05)
    assert got.record["exchange"][0]["kind"] == "NeckJet" and "exchange" not in flow.record


def test_refusals(monkeypatch):
    layers, flow = block(monkeypatch, (60, 20, 20), (0.25, -4.75, -4.75), 4.0)
    wrong: Any = "daughter"
    for one, words in (
        (Separation("straight_on", "common"), "no outer wall"),
        (Separation("daughter", "nowhere"), "no part"),
        (NeckJet("daughter"), "no aneurysm"),
    ):
        with pytest.raises(ValueError, match=words):
            with_exchange(flow, layers, FORK, one)
    with pytest.raises(TypeError, match="NeckJet"):
        with_exchange(flow, layers, FORK, wrong)
    for make in (lambda: Separation("a", "b", 3.0), lambda: Separation("a", "b", 1.0, 40.0),
                 lambda: NeckJet("a", 0.0)):  # fmt: skip
        with pytest.raises(ValueError, match="must be in"):
            make()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_adds_what_the_cpu_adds(monkeypatch):
    a, b = (behind(monkeypatch, 1.3, d)[1].unit.cpu() for d in ("cpu", "cuda"))
    assert torch.allclose(a, b, atol=1e-5)
