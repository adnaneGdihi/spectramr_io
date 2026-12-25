"""CUDA against host for the ``sparsity`` lane, as the largest difference over the host's peak, at
most 1e-4. ``dlmri`` picks atoms by comparison, so rounding decides near a tie. The small problems are
noisy and few enough that a change of the last bits of the data flips no atom, which is checked. Among
the 65536 patches of an M4Raw slice some flip on any device, and there the device is held to what
changes of 1e-6 in the data do on the host."""

from typing import Any

import pytest

torch = pytest.importorskip("torch")
from _solver_problems import m4raw, on_cuda, peak, synthetic
from spectramr_io import gpu, solvers
from test_solvers_sparsity import noisy, points, scale_apart

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
CASES = [
    ("uwt_sense_pdhg", {"lam": 0.005, "max_iter": 60}),
    ("uwt_sense_pdhg", {"lam": 0.01, "wavelet": "haar", "threshold_approximation": True}),
    ("uwt_sense_admm", {"lam": 0.005, "max_iter": 20}),
    ("shearlet_sense_pdhg", {"lam": 0.005, "max_iter": 60}),
    ("shearlet_sense_admm", {"lam": 0.01, "levels": 2, "max_iter": 20}),
    ("dlmri", {"max_iter": 3}),
    ("dlmri", {"patch": 4, "atoms": 25, "sparsity": 4, "error": 0.03, "max_iter": 3}),
]


def result(name, k, **kw):
    return solvers.solve(name, k, **kw).image


def apart(name, k, **kw):
    host, device = result(name, k, **kw), result(name, k.cuda(), **on_cuda(kw)).cpu()
    g = torch.Generator().manual_seed(0)
    ulp = result(name, k * (1 + 6e-8 * torch.randn(k.shape, generator=g)), **kw)
    d, moved = peak(device, host), peak(ulp, host)
    print(f"{name} {tuple(k.shape)}: device {d:.1e}, one ulp of the data on the host {moved:.1e}")
    return d, moved


@pytest.mark.parametrize(("name", "options"), CASES)
def test_cuda_is_the_host_within_the_bound(name, options):
    k, maps = synthetic(items=3, coils=4, h=64, w=48)
    kw: dict[str, Any] = {"mask": points(64, 48), "maps": maps, **options}
    d, moved = apart(name, noisy(k), **kw)
    assert d <= 1e-4 and moved <= 1e-5


@pytest.mark.parametrize("name", ["uwt_sense_pdhg", "shearlet_sense_pdhg"])
def test_cuda_is_the_host_on_m4raw(name):
    k, maps = m4raw()
    kw: dict[str, Any] = {"mask": points(256, 256, 0.33, centre=20)}
    kw |= {"maps": maps, "lam": 0.005, "max_iter": 30}
    assert apart(name, k, **kw)[0] <= 1e-4


def test_dlmri_learns_from_data_of_any_unit_on_the_device():
    k, maps = synthetic(items=1, coils=3, h=24, w=20)
    apart, fixed = scale_apart(noisy(k).cuda(), maps.cuda(), points(24, 20).cuda())
    assert apart < 1e-6 and fixed > 1e-3


def test_dlmri_on_m4raw_differs_by_flipped_patches_only():
    k, maps = m4raw()
    kw: dict[str, Any] = {"mask": points(256, 256, 0.33, centre=20), "maps": maps}
    for its in (1, 3):
        host = result("dlmri", k, max_iter=its, **kw)
        device = result("dlmri", k.cuda(), max_iter=its, **on_cuda(kw)).cpu()
        nudged = []
        for seed in range(4):
            g = torch.Generator().manual_seed(seed)
            data = k * (1 + 1e-6 * torch.randn(k.shape, generator=g))
            nudged.append(peak(result("dlmri", data, max_iter=its, **kw), host))
        d, apart_by = peak(device, host), (device - host).abs() / host.abs().max()
        moved = (apart_by > 1e-5).double().mean().item()
        print(
            f"dlmri, {its}: {d:.1e}, nudged {nudged}, pixels {moved:.2%}, {apart_by.median():.1e}"
        )
        assert d <= 3 * max(nudged)
        if its == 1:  # a wrong kernel would move every pixel
            assert moved < 0.01 and apart_by.median() < 1e-7


@pytest.mark.parametrize("name", ["dlmri", "shearlet_sense_pdhg"])
def test_a_run_repeats_bitwise_on_the_device(name):
    k, maps = synthetic(items=2, coils=3, h=48, w=48)
    kw: dict[str, Any] = {"mask": points(48, 48), "maps": maps, "max_iter": 4}
    kw |= {"lam": 0.01} if name.startswith("shear") else {}
    kw = on_cuda(kw)
    assert torch.equal(result(name, k.cuda(), **kw), result(name, k.cuda(), **kw))
