"""The turn in the sac of an aneurysm: no divergence, no net flow, the size that was asked for."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import vessel_disease as vd
from spectramr_io import vessel_volume as vv
from spectramr_io.vessel_net import VesselNet
from spectramr_io.vessel_path import Path
from spectramr_io.vessel_separation import with_exchange
from spectramr_io.vessel_vortex import SacVortex
from spectramr_io.volume_flow import VolumeFlow

N, STEP = 40, 0.25
NET = vd.with_aneurysm(
    VesselNet({"artery": Path([[-20.0, 0.0, 0.0], [20.0, 0.0, 0.0]], 2.0)}),
    "artery", at_mm=20.0, direction=(0, 1, 0), dome_mm=8.0, neck_mm=4.0,
)  # fmt: skip


def resting(monkeypatch, device="cpu"):
    """Cells at rest that fill a block round the sac."""
    middle = float(NET.parts["artery_sac"].points_mm.mean(0)[1])
    layer = SimpleNamespace(
        pd=torch.zeros((N, N), device=device), fov_mm=(N * STEP, N * STEP), oversample=1
    )
    axis = (torch.arange(N, device=device) + 0.5 - N / 2) * STEP
    y, x = torch.meshgrid(axis + middle, axis, indexing="ij")
    monkeypatch.setattr("spectramr_io.vessel_flow._positions", lambda _: (y, x))
    monkeypatch.setattr(vv, "_cell", lambda _: (STEP, STEP, STEP))
    monkeypatch.setattr(vv, "_heights", lambda _: axis.cpu().numpy())
    n = N**3
    never = torch.full((2, n), math.inf, dtype=torch.float64, device=device)
    return [layer] * N, VolumeFlow(
        (N, N, N), torch.arange(n, device=device), torch.zeros((3, n), device=device),
        torch.zeros(n, dtype=torch.int64, device=device), [[10.0, 20.0]], never,
    )  # fmt: skip


def test_the_turn_has_no_divergence_and_the_size_asked_for(monkeypatch):
    layers, flow = resting(monkeypatch)
    got = with_exchange(flow, layers, NET, SacVortex("artery", 0.3))
    v = got.unit.double().view(3, N, N, N)
    assert float(v.norm(dim=0).max()) == pytest.approx(0.3, rel=0.02)
    rate = sum(torch.gradient(v[i], spacing=STEP, dim=d)[0] for i, d in ((0, 2), (1, 1), (2, 0)))
    r = NET.parts["artery_sac"].radius_mm
    grid = (torch.arange(N) + 0.5 - N / 2) * STEP
    z, y, x = torch.meshgrid(grid, grid, grid, indexing="ij")
    inside = (x**2 + y**2 + z**2).sqrt() < r - 2 * STEP
    assert float(rate[inside].abs().max()) < 1e-6
    # Every section carries nothing.
    assert float(v[0].sum((0, 1)).abs().max()) < 1e-6 * N**2
    # The neck lies towards -y, and blood goes on along +x there.
    assert float(v[0, N // 2, N // 2 - 6, N // 2]) > 0 > float(v[0, N // 2, N // 2 + 6, N // 2])
    assert got.record["exchange"][0]["share"] == 0.3 and "exchange" not in flow.record


def test_refusals(monkeypatch):
    layers, flow = resting(monkeypatch)
    with pytest.raises(ValueError, match="share"):
        SacVortex("artery", 0.0)
    with pytest.raises(ValueError, match="no part"):
        with_exchange(flow, layers, NET, SacVortex("vein", 0.2))
    with pytest.raises(ValueError, match="no aneurysm"):
        with_exchange(flow, layers, NET, SacVortex("artery_neck", 0.2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_turns_as_the_cpu(monkeypatch):
    turn = SacVortex("artery", 0.3)
    a, b = (
        with_exchange(flow, layers, NET, turn).unit.cpu()
        for layers, flow in (resting(monkeypatch, d) for d in ("cpu", "cuda"))
    )
    assert torch.allclose(a, b, atol=1e-6)
