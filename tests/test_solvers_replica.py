"""``pseudo_replica`` against SENSE's closed-form g-factor (Pruessmann 1999) and a known noise."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import m4raw, rel
from spectramr_io import solvers


def problem():
    """M4Raw maps cropped to 64 x 64 and the uniform R = 2 mask along the last axis."""
    maps = m4raw()[1][0][:, 96:160, 64:128].contiguous()
    mask = torch.zeros(1, 64)
    mask[:, ::2] = 1
    return maps, mask


def sense_gfactor(maps):
    """``sqrt([E^-1]_rr E_rr)`` of the two pixels R = 2 folds together, ``E = S^H S``."""
    s = maps.numpy().astype(np.complex128)
    pair = np.stack([s[..., :32], s[..., 32:]], -1).transpose(1, 2, 0, 3)
    e = pair.conj().swapaxes(-1, -2) @ pair
    g = np.sqrt(
        np.real(
            np.diagonal(np.linalg.inv(e), axis1=-1, axis2=-2) * np.diagonal(e, axis1=-1, axis2=-2)
        )
    )
    return torch.from_numpy(np.concatenate([g[..., 0], g[..., 1]], -1)).float()


def test_cg_sense_replicas_give_the_sense_gfactor():
    maps, mask = problem()
    want = sense_gfactor(maps)
    k = torch.zeros_like(maps)
    kw = {"mask": mask, "maps": maps, "replicas": 400, "mu": 0.0, "max_iter": 60, "tol": 1e-7}
    r = solvers.pseudo_replica("cg_sense", k, **kw)
    off = (r["gfactor"] - want) / want
    err, bias = float(off.square().mean().sqrt()), float(off.mean())
    print(f"g-factor: rms relative error {err:.4f}, mean {bias:+.4f}")
    # 400 replicas spread the ratio by 1 / sqrt(800) = 3.5 %, and its mean over 4096 pixels by
    # under 0.1 %; a systematic 5 % error gives rms 6 % and mean 5 %.
    assert r["gfactor_spread"] == 800**-0.5 and r["reduction"] == 2
    assert err < 1.2 * r["gfactor_spread"] and abs(bias) < 0.01
    again = solvers.pseudo_replica("cg_sense", k, **kw)
    assert torch.equal(again["gfactor"], r["gfactor"])
    for scale in (1e-6, 1e6):
        c = scale**2 * torch.eye(4)
        scaled = solvers.pseudo_replica("cg_sense", k, covariance=c, **kw)
        assert rel(scaled["gfactor"], r["gfactor"]) < 1e-4


def test_the_noise_of_the_combined_full_grid_is_the_quadratic_form():
    maps, _ = problem()
    a = torch.complex(
        torch.randn(4, 4, generator=torch.Generator().manual_seed(3)), torch.zeros(4, 4)
    )
    cov = a @ a.mH + torch.eye(4)
    k, mask = torch.zeros_like(maps), torch.ones(1, 64)
    r = solvers.pseudo_replica("zero_filled", k, mask=mask, maps=maps, covariance=cov, replicas=400)
    want = torch.einsum("chw,cd,dhw->hw", maps.conj(), cov, maps).real.clamp_min(0).sqrt()
    off = (r["noise"] - want) / want
    err, bias = float(off.square().mean().sqrt()), float(off.mean())
    print(f"noise of the coil combination: rms relative error {err:.4f}, mean {bias:+.4f}")
    assert r["noise_spread"] == 0.5 / 399**0.5 and r["reduction"] == 1
    assert err < 1.2 * r["noise_spread"] and abs(bias) < 0.01


def test_a_penalty_lowers_the_amplification():
    maps, mask = problem()
    k = torch.zeros_like(maps)
    kw = {"mask": mask, "maps": maps, "replicas": 64}
    plain = solvers.pseudo_replica("cg_sense", k, mu=0.0, **kw)["gfactor"]
    ridge = solvers.pseudo_replica("cg_sense", k, mu=0.1, **kw)["gfactor"]
    assert float(ridge.median()) < 0.8 * float(plain.median())


def test_batch_size_and_device_do_not_change_the_answer():
    maps, mask = problem()
    k = torch.zeros_like(maps)
    kw = {"mask": mask, "maps": maps, "replicas": 8, "max_iter": 8}
    a = solvers.pseudo_replica("cg_sense", k, batch=8, **kw)["gfactor"]
    b = solvers.pseudo_replica("cg_sense", k, batch=3, **kw)["gfactor"]
    assert rel(b, a) < 1e-5
    if torch.cuda.is_available():
        kw |= {"mask": mask.cuda(), "maps": maps.cuda()}
        dev = solvers.pseudo_replica("cg_sense", k.cuda(), **kw)["gfactor"]
        assert rel(dev.cpu(), a) < 1e-4


def test_refusals():
    maps, mask = problem()
    k = torch.zeros_like(maps)
    with pytest.raises(ValueError, match="not a linear method"):
        solvers.pseudo_replica("l1_wavelet", k, mask=mask, maps=maps)
    with pytest.raises(ValueError, match="one problem"):
        solvers.pseudo_replica("cg_sense", k[None], mask=mask, maps=maps)
    with pytest.raises(ValueError, match="covariance must be"):
        solvers.pseudo_replica("cg_sense", k, mask=mask, maps=maps, covariance=torch.eye(3))
