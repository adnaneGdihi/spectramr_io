"""``b1_bloch_siegert`` of ``spectramr_io.solvers`` against a Bloch simulation of the off-resonant
pulse, a float64 NumPy reference and the qMRLab demo map; CUDA against the host
(``solver:b1_bloch_siegert`` of ``precision_table.rs``). The demo's licence is unverified: it is
read from the database, never copied."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _data_roots import DB
from spectramr_io import gpu, solvers

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
GAMMA = 2 * np.pi * 4257.747892  # rad/s/G
K, NOMINAL = 74.0, 0.06  # rad/G^2, about that of fermi() at 4 kHz; a peak field, G
DEMO = Path(DB) / "external/qmrlab_demo/extracted/b1_bs/b1_bs"


def field(h=40, w=50, low=0.5, high=1.4):
    return np.broadcast_to(np.linspace(low, high, w), (h, w)).copy()


def images(b1, coils=4, m0=100.0, noise=0.0, seed=0, k=K):
    """Coil images ``(2, C, H, W)`` with a receive phase and an off-resonance phase of their own."""
    g = np.random.default_rng(seed)
    h, w = b1.shape
    y, x = np.mgrid[:h, :w] / max(h, w)
    receive = [np.exp(1j * (c + 3 * x * c - 2 * y)) * (1 + 0.3 * c) for c in range(coils)]
    receive = np.stack(receive) / np.linalg.norm([1 + 0.3 * c for c in range(coils)])
    turn = k * (NOMINAL * b1) ** 2
    s = m0 * receive * np.exp(1j * (5 * x * y + np.stack([turn, -turn])))[:, None]
    return s + noise * (g.standard_normal(s.shape) + 1j * g.standard_normal(s.shape))


def solve(s, device="cpu", sigma=1.0, **kw):
    x = torch.from_numpy(np.ascontiguousarray(s, np.complex64)).to(device)
    kw = {"k_bs": K, "b1_nominal": NOMINAL, **kw}
    return solvers.solve("b1_bloch_siegert", x, noise_sigma=sigma, **kw)


def numpy_maps(res):
    return {k: v.cpu().numpy() for k, v in res.outputs.items()}


def fermi(t0=2.8e-3, a=0.2e-3, n=4000, length=8e-3):
    t = (np.arange(n) + 0.5) / n * length - length / 2
    return 1 / (1 + np.exp((np.abs(t) - t0) / a)), length / n


def transverse_phase(shape, dt, peak, offset):
    """The phase of ``mx + i my`` after the pulse, RF ``offset`` rad/s from the spins, by rotations
    of the magnetisation in the frame that turns with the RF."""
    m = np.array([1.0, 0.0, 0.0])
    for amplitude in shape * peak * GAMMA:
        axis = np.array([amplitude, 0.0, -offset])  # the spins turn at -offset in that frame
        rate = np.linalg.norm(axis)
        u, angle = axis / rate, rate * dt
        m = m * np.cos(angle) + np.cross(u, m) * np.sin(angle) + u * (u @ m) * (1 - np.cos(angle))
    return np.angle((m[0] + 1j * m[1]) * np.exp(1j * offset * dt * len(shape)))


def test_a_bloch_simulation_of_a_fermi_pulse_gives_its_peak_field():
    """The phase of the whole pulse, not of the expansion in ``B1^2 / w`` that ``k_bs`` is."""
    shape, dt = fermi()
    offset = 2 * np.pi * 4000
    k = GAMMA**2 * (shape**2).sum() * dt / (2 * offset)
    assert 60 < k < 90
    peaks = np.array([0.02, 0.04, 0.06, 0.08, 0.1])
    turn = [[transverse_phase(shape, dt, b, side * offset) for b in peaks] for side in (-1, 1)]
    s = 100 * np.exp(1j * np.array(turn))[:, None, None]
    got = numpy_maps(solve(s, sigma=1e-3, k_bs=k))
    assert (got["valid"] == 1).all()
    np.testing.assert_allclose(got["b1_peak"].ravel(), peaks, rtol=5e-3)
    # The order of the images is the sign of the offset.
    assert not numpy_maps(solve(s[::-1], sigma=1e-3, k_bs=k))["valid"].any()


@pytest.mark.parametrize("coils", [1, 4])
def test_it_is_the_numpy_reference(coils):
    s = images(field(), coils, noise=1.0).astype(np.complex64)
    got = numpy_maps(solve(s))
    a, b = s.astype(np.complex128)
    phase = np.angle((a * b.conj()).sum(0))
    ok = got["valid"] > 0
    assert ok.mean() > 0.99
    with np.errstate(invalid="ignore"):
        peak = np.sqrt(phase / (2 * K))
    for key, want in (("phase", phase), ("b1_peak", peak), ("b1", peak / NOMINAL)):
        np.testing.assert_allclose(got[key][ok], want[ok], rtol=2e-7, err_msg=key)
        assert np.isnan(got[key][~ok]).all()


@pytest.mark.parametrize("sigma", [1e-6, 1.0, 1e6])
def test_noise_is_not_valid_and_tissue_is(sigma):
    g = np.random.default_rng(1)
    z = g.standard_normal((2, 4, 200, 200)) + 1j * g.standard_normal((2, 4, 200, 200))
    out = numpy_maps(solve(sigma * z, sigma=sigma))
    assert out["valid"].mean() <= 0.005
    b1 = field()
    got = numpy_maps(solve(sigma * images(b1, noise=1.0, seed=2), sigma=sigma))
    ok = got["valid"] > 0
    assert ok.mean() > 0.99
    off = (got["b1"] - b1)[ok]
    print(f"median error {np.median(off):+.4f}, spread {np.median(np.abs(off)):.4f}")
    assert abs(np.median(off)) < 0.005


def test_a_phase_that_noise_can_make_is_not_valid():
    """Below ``k`` standard deviations a field is not told from none."""
    none = numpy_maps(solve(images(np.zeros((200, 200)), noise=1.0)))
    assert none["valid"].mean() <= 0.005


def test_the_wrong_order_is_seen_only_below_phase_max_two_pi():
    s = images(field(), noise=1.0)[::-1]
    assert not numpy_maps(solve(s))["valid"].any()
    turned = numpy_maps(solve(s, phase_max=2 * np.pi))
    assert (turned["valid"] == 1).all() and (turned["b1"] > 1.5 * field()).all()


def test_the_few_valid_voxels_of_a_weak_field_read_high():
    b1 = np.full((200, 200), 0.5)
    got = numpy_maps(solve(images(b1, coils=1, m0=10.0, noise=1.0)))
    ok = got["valid"] > 0
    assert 0.01 < ok.mean() < 0.1 and np.median(got["b1"][ok]) > 1.3 * 0.5


def test_phases_past_pi_need_phase_max():
    b1 = field(low=0.5, high=3.0)
    turn = 2 * K * (NOMINAL * b1) ** 2
    assert turn.max() > 1.5 * np.pi
    s = images(b1)
    short, long = numpy_maps(solve(s)), numpy_maps(solve(s, phase_max=1.8 * np.pi))
    assert ((short["valid"] == 1) == (turn < np.pi)).all()
    assert (long["valid"] == 1).all()
    np.testing.assert_allclose(long["b1"], b1, rtol=1e-5)
    np.testing.assert_allclose(short["b1"][turn < np.pi], b1[turn < np.pi], rtol=1e-5)


def test_zero_nan_and_batch():
    a, b = images(field(), noise=1.0), images(field(), noise=1.0, m0=20.0, seed=2)
    b[0, 1, 3, 4] = 0
    both, one = solve(np.stack([a, b, 0 * a])), solve(b)
    for key, v in one.outputs.items():
        assert torch.equal(both.outputs[key][1].nan_to_num(), v.nan_to_num()), key
    assert both.status() == ["converged", "converged", "no_signal"]
    assert not both.outputs["valid"][2].any() and both.outputs["b1"][2].isnan().all()
    want = one.outputs["valid"].double().mean()
    assert one.info["valid_share"].item() == pytest.approx(want.item())


def test_refusals():
    s = images(field())
    with pytest.raises(ValueError, match="needs two coil images"):
        solve(s[[0, 1, 1]])
    for bad in (1.0, 7.0):
        with pytest.raises(ValueError, match="phase_max"):
            solve(s, phase_max=bad)
    with pytest.raises(ValueError, match="significance"):
        solve(s, significance=1.0)
    x = torch.from_numpy(s.astype(np.complex64))
    given = {"k_bs": K, "b1_nominal": NOMINAL, "noise_sigma": 1.0}
    for key in given:
        kw = {k: v for k, v in given.items() if k != key}
        with pytest.raises(ValueError, match=key):
            solvers.solve("b1_bloch_siegert", x, **kw)
        with pytest.raises(ValueError, match=key):
            solvers.solve("b1_bloch_siegert", x, **kw, **{key: 0.0})


def test_the_qmrlab_demo():
    """Its map is ours up to the peak field of its 500 degree pulse, which the demo does not give."""
    nib = pytest.importorskip("nibabel")
    if not DEMO.is_dir():
        pytest.skip("needs qmrlab_demo under $SPECTRAMR_DATABASES")
    load = lambda name: np.asarray(nib.load(DEMO / name).dataobj, np.float64)[..., 0]  # noqa: E731
    names = [f"img{i}_bsPosPhase" for i in (2, 1)]  # image 2 has the larger phase
    s = np.stack(
        [
            load(f"{n}_Magnitude.nii") * np.exp(1j * np.pi / 4096 * load(f"{n}_Phase.nii"))
            for n in names
        ]
    )
    got = numpy_maps(solve(s[:, None], sigma=8.0))
    ok = got["valid"] > 0
    ratio = load("b1_bs.nii")[ok] / got["b1_peak"][ok]
    print(f"{ok.mean():.2f} valid, nominal peak field {1 / np.median(ratio):.4f} G")
    assert ok.mean() > 0.2
    assert np.abs(ratio / np.median(ratio) - 1).max() < 1e-4


@CUDA
def test_on_cuda_is_the_host():
    b1 = field(low=0.05, high=2.6)
    x = np.stack([images(b1, noise=3.0), images(b1[:, ::-1], m0=20.0, noise=3.0, seed=2)])
    for kw in ({}, {"phase_max": 5.0}):
        host, dev = (
            solve(x, sigma=3.0, **kw).outputs,
            solve(x, "cuda", sigma=3.0, **kw).outputs,
        )
        assert 0.1 < host["valid"].mean() < 0.95
        for key, want in host.items():
            got = dev[key].cpu()
            assert torch.equal(got.isnan(), want.isnan()), key
            want, got = want.nan_to_num(), got.nan_to_num()
            assert (got - want).abs().max() <= 2e-7 * want.abs().max(), key
