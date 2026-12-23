"""CUDA against host for the voxelwise fits and matching: ``solver:linfit``, ``solver:t2_loglin``,
``solver:adc_loglin``, ``solver:pc_velocity``, ``solver:b0_two_echo``, ``solver:t1_ir``,
``solver:r2star_varpro``, ``solver:mrf_match`` and ``solver:mrf_match_svd``
(``precision_table.rs``). A bound is per voxel, relative to the voxel's own value; the floor of
``r2star_varpro``, a difference of nearly equal numbers, is relative to the voxel's ``|y|`` peak."""

import pytest

torch = pytest.importorskip("torch")
from spectramr_io import gpu, solvers

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)


def series(items, e, h=33, w=41, seed=0, coils=None):
    """A decaying complex series with one dead pixel, ``(items, e[, coils], h, w)``."""
    g = torch.Generator().manual_seed(seed)
    tail = (h, w) if coils is None else (coils, h, w)
    t = torch.arange(1, e + 1, dtype=torch.float32) * 12
    base = 1 + torch.rand((items, *tail), generator=g)
    rate = 0.01 + 0.04 * torch.rand((items, *tail), generator=g)
    y = torch.stack([base * torch.exp(-t_ * rate) for t_ in t], 1)
    y = y * torch.polar(torch.ones_like(y), 3 * torch.rand_like(y))
    y = y + 0.002 * torch.randn(y.shape, dtype=torch.complex64, generator=g)
    y[..., 0, 0] = 0
    return y.to(torch.complex64), t


def cases():
    y, t = series(3, 7)
    design = torch.randn(7, 3, generator=torch.Generator().manual_seed(1))
    g = torch.Generator().manual_seed(2)
    atoms = torch.randn(300, 7, dtype=torch.complex64, generator=g)
    table = torch.rand(300, 2, generator=g)
    match = {"dictionary": atoms, "table": table}
    pc, _ = series(2, 4, coils=3)
    two, _ = series(2, 2, coils=3)
    return {
        "linfit": (y, {"design": design}, {}, 1e-5),
        "t2_loglin": (y, {"te": t}, {"floor": 0.01}, 1e-5),
        "adc_loglin": (y, {"b_values": t * 10}, {"weighting": "signal"}, 1e-5),
        "pc_velocity": (
            pc,
            {"venc": torch.tensor([50.0, 60, 70])},
            {"scheme": "four_point_reference"},
            1e-5,
        ),
        "b0_two_echo": (two, {"te": torch.tensor([4.0, 6.3])}, {}, 1e-5),
        "t1_ir": (y, {"ti": t.flip(0)}, {"data": "magnitude"}, 1e-4),
        "r2star_varpro": (y, {"te": t}, {"floor": True}, 1e-4),
        "mrf_match": (y, match, {"chunk": 64}, 1e-5),
        "mrf_match_svd": (y, match, {"energy": 0.9, "chunk": 64}, 1e-4),
    }


def held(name, host, dev, bound, peak):
    """Voxel by voxel, with a float32 absolute floor."""
    for key, want in host.outputs.items():
        got = dev.outputs[key].cpu()
        assert dev.outputs[key].is_cuda
        assert torch.equal(got.isnan(), want.isnan()), (name, key)
        want, got = want.nan_to_num(), got.nan_to_num()
        scale = peak if (name, key) == ("r2star_varpro", "floor") else want.abs()
        over = (got - want).abs() - (bound * scale + 1e-7)
        assert bool((over <= 0).all()), (name, key, float(over.max()))
    assert dev.status() == host.status()


@pytest.mark.parametrize("name", list(cases()))
def test_a_fit_agrees_with_the_host(name):
    y, arrays, kw, bound = cases()[name]
    host = solvers.solve(name, y, arrays=arrays, **kw)
    cuda = {k: v.cuda() for k, v in arrays.items()}
    dev = solvers.solve(name, y.cuda(), arrays=cuda, **kw)
    held(name, host, dev, bound, y.abs().amax(1) if y.ndim == 4 else None)
    one = solvers.solve(name, y[1].cuda(), arrays=cuda, **kw)
    for key, v in one.outputs.items():
        assert torch.equal(v.nan_to_num(), dev.outputs[key][1].nan_to_num()), ("batch", key)


def test_a_zero_atom_is_refused():
    y, arrays, kw, _ = cases()["mrf_match"]
    arrays["dictionary"][5] = 0
    for device in ("cpu", "cuda"):
        with pytest.raises(ValueError, match="zero"):
            moved = {k: v.to(device) for k, v in arrays.items()}
            solvers.solve("mrf_match", y.to(device), arrays=moved, **kw)


def test_an_all_zero_item_of_a_fit_stays_nan_and_invalid():
    y, arrays, kw, _ = cases()["b0_two_echo"]
    y[0] = 0
    for device in ("cpu", "cuda"):
        moved = {k: v.to(device) for k, v in arrays.items()}
        r = solvers.solve("b0_two_echo", y.to(device), arrays=moved, **kw)
        assert r.status()[0] == "no_signal" != r.status()[1], device
        assert r.outputs["b0"][0].isnan().all() and not r.outputs["valid"][0].any()
        assert r.outputs["valid"][1].any()
