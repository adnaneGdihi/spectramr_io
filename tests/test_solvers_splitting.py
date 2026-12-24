"""The splitting lane of ``spectramr_io.solvers``: TV and TGV against one another and against sigpy and
BART by the objective, the proximal and least-squares methods against the foundation's FISTA and CG,
and the partial-Fourier methods against their definitions.

The references run on a real M4Raw slice when ``$SPECTRAMR_DATABASES`` names one; BART's needs
``$BART_TOOLBOX_PATH``. The fastMRI check reads the owner's local copy and skips without it.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import fft2c, line_mask, m4raw, rel, required_options, synthetic
from spectramr_io import solvers

LAM = 0.002
TV = {"lambda_scale": "absolute", "tol": 0.0}
ITERATIONS = {
    "tv_sense_pdhg": {"max_iter": 600},
    "tv_sense_admm": {"max_iter": 150},
    "split_bregman_tv": {"max_iter": 300, "cg_iter": 2},
    "condat_vu_tv": {"max_iter": 800},
}


@pytest.fixture(scope="module")
def problem():
    k, maps = m4raw()
    mask = line_mask(256, 3, 20)
    lam = LAM * float(adjoint(k, mask, maps).abs().max())
    return k, maps, mask, lam


def forward(x, mask, maps):
    return mask * fft2c(maps * x)


def adjoint(y, mask, maps):
    return (maps.conj() * fft2c(mask * y, inverse=True)).sum(1, keepdim=True)


def differences(x):
    return torch.stack([torch.roll(x, -1, d) - x for d in (-2, -1)])


def objective(x, k, maps, mask, lam, isotropic):
    x = x.reshape(1, 1, *x.shape[-2:])
    d = differences(x).to(torch.complex128)
    norm = d.abs().square().sum(0).sqrt() if isotropic else d.abs()
    r = (forward(x, mask, maps) - mask * k).to(torch.complex128)
    return float(0.5 * r.abs().square().sum() + lam * norm.sum())


@pytest.mark.parametrize("tv", ["isotropic", "anisotropic"])
def test_the_tv_algorithms_reach_one_minimum(problem, tv):
    k, maps, mask, lam = problem
    found = {}
    for name, its in ITERATIONS.items():
        r = solvers.solve(name, k, mask=mask, maps=maps, lam=lam, tv=tv, **TV, **its)
        found[name] = objective(r.image, k, maps, mask, lam, tv == "isotropic")
        assert float(r.info["objective"]) == pytest.approx(found[name], rel=1e-4), name
    low = min(found.values())
    print(tv, {n: f"{(j - low) / low:.1e}" for n, j in found.items()})
    for name, j in found.items():
        assert (j - low) / low <= 2e-4, name


def test_anisotropic_tv_is_at_least_as_low_as_sigpys(problem):
    app = pytest.importorskip("sigpy.mri.app")
    k, maps, mask, lam = problem
    ref = app.TotalVariationRecon(
        (mask * k)[0].numpy(),
        maps[0].numpy(),
        lam,
        weights=mask.expand(4, 256, 256).numpy(),
        max_iter=600,
        show_pbar=False,
    ).run()
    r = solvers.solve(
        "tv_sense_pdhg", k, mask=mask, maps=maps, lam=lam, tv="anisotropic", max_iter=600, **TV
    )
    ours = objective(r.image, k, maps, mask, lam, False)
    theirs = objective(torch.from_numpy(ref), k, maps, mask, lam, False)
    print(f"tv against sigpy: ours {ours:.6e}, sigpy {theirs:.6e}")
    assert ours <= theirs * (1 + 2e-4)


def test_isotropic_tv_is_at_least_as_low_as_barts(problem):
    root = os.environ.get("BART_TOOLBOX_PATH")
    if not root:
        pytest.skip("needs $BART_TOOLBOX_PATH")
    sys.path.append(f"{root}/python")
    from bart import bart

    k, maps, mask, lam = problem

    def two_d(a):
        return np.ascontiguousarray(a[0].permute(1, 2, 0).numpy())[:, :, None, :]

    pattern = mask.expand(256, 256).numpy().astype(np.complex64)[:, :, None, None]
    ref = bart(
        1,
        f"pics -S -w 1 -R T:3:0:{lam} -i 300 -C 10",
        two_d(mask * k),
        two_d(maps),
        p=pattern,
    )
    assert bart.ERR == 0, bart.stderr
    r = solvers.solve(
        "tv_sense_pdhg", k, mask=mask, maps=maps, lam=lam, tv="isotropic", max_iter=600, **TV
    )
    ours = objective(r.image, k, maps, mask, lam, True)
    theirs = objective(torch.from_numpy(np.ascontiguousarray(ref)), k, maps, mask, lam, True)
    print(f"tv against BART: ours {ours:.6e}, BART {theirs:.6e}")
    assert ours <= theirs * (1 + 2e-4)


def test_tgv_is_bounded_by_tv(problem):
    k, maps, mask, lam = problem
    kw = {"mask": mask, "maps": maps, "lam": lam, "max_iter": 600, **TV}
    tgv = solvers.solve("tgv_sense_pdhg", k, **kw)
    tv = solvers.solve("tv_sense_pdhg", k, **kw)
    a, b = float(tgv.info["objective"]), float(tv.info["objective"])
    print(f"tgv {a:.6e} <= tv {b:.6e}")
    # v = 0 gives TGV the TV objective, so its minimum is no larger.
    assert a <= b * (1 + 2e-4)


def test_pogm_reaches_fistas_objective(problem):
    k, maps, mask, _ = problem
    kw = {"mask": mask, "maps": maps, "lam": 0.005, "max_iter": 200, "tol": 0.0}
    a = solvers.solve("pogm_l1_wavelet", k, **kw)
    b = solvers.solve("l1_wavelet", k, **kw)
    j, want = float(a.info["objective"]), float(b.info["objective"])
    print(f"pogm {j:.6e}, fista {want:.6e}, images {rel(a.image, b.image):.1e}")
    assert j <= want * (1 + 2e-4)


@pytest.mark.parametrize("frames", [1, 4])
def test_joint_sparsity_of_equal_frames_is_l1_at_lam_over_root_k(problem, frames):
    k, maps, mask, _ = problem
    lam = 0.005 * float(adjoint(k, mask, maps).abs().max())
    kw = {"mask": mask, "lambda_scale": "absolute", "max_iter": 50, "tol": 0.0}
    one = solvers.solve("l1_wavelet", k, maps=maps, lam=lam / frames**0.5, **kw)
    many = solvers.solve("joint_l1_wavelet", k.expand(frames, -1, -1, -1), maps=maps, lam=lam, **kw)
    assert many.image.shape == (frames, 256, 256)
    err = max(rel(f, one.image[0]) for f in many.image)
    print(f"joint over {frames} equal frames: {err:.1e}")
    assert err < 1e-5


@pytest.mark.parametrize("name", ["lsqr_sense", "pcg_sense"])
def test_the_least_squares_methods_solve_cg_senses_system(problem, name):
    k, maps, mask, _ = problem
    kw = {"mask": mask, "maps": maps, "mu": 0.02, "max_iter": 100, "tol": 1e-6}
    r = solvers.solve(name, k, **kw)
    err = rel(r.image, solvers.solve("cg_sense", k, **kw).image)
    print(f"{name} against cg_sense: {err:.1e}, {r.info['iterations'].item():.0f} its")
    assert err < 1e-4


def lines(k, pe_axis_length=256, first=96):
    """A partial-Fourier line mask along w: the columns from ``first`` on."""
    return (torch.arange(pe_axis_length) >= first).float().expand(k.shape[-2], -1)


def low_phase(k, mask):
    n = mask.shape[-1]
    c = n // 2
    half = min(c - int(mask[0].nonzero()[0]), n - 1 - c)
    j = torch.arange(n, dtype=torch.float64) - c
    hann = torch.where(j.abs() <= half, 0.5 + 0.5 * torch.cos(torch.pi * j / (half + 1)), 0.0)
    low = fft2c(k * hann.float(), inverse=True)
    return low / low.abs(), half


def test_homodyne_is_its_definition(problem):
    k = problem[0]
    mask = lines(k)
    p, half = low_phase(k, mask)
    j = torch.arange(256, dtype=torch.float64) - 128
    ramp = (1 + j / (half + 1)).clamp(0, 2).float() * mask[0]
    want = (fft2c(k * ramp, inverse=True) * p.conj()).real * p
    r = solvers.solve("homodyne", k, mask=mask, pe_axis="w")
    err = rel(r.outputs["coil_images"], want)
    print(f"homodyne against its definition: {err:.1e}")
    assert err < 1e-5


def test_pocs_pf_is_its_iteration_and_recovers_a_smooth_phase_object(problem):
    k = problem[0]
    mask = lines(k)
    p, _ = low_phase(k, mask)
    x = fft2c(mask * k, inverse=True)
    for _ in range(10):
        y = fft2c(x.abs() * p)
        x = fft2c(mask * k + (1 - mask) * y, inverse=True)
    r = solvers.solve("pocs_pf", k, mask=mask, pe_axis="w", max_iter=10, tol=0.0)
    got = r.outputs["coil_images"]
    print(f"pocs_pf against its loop: {rel(got, x):.1e}")
    assert rel(got, x) < 1e-5
    # The gain over zero filling is for signal with a smooth phase. The measured noise of the left
    # out lines is not conjugate symmetric and POCS makes it up from the other side (0.16 against
    # 0.14 zero filled on this slice), so the object is the slice's magnitude, without noise.
    full = fft2c(k, inverse=True).abs()
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 256), torch.linspace(-1, 1, 256), indexing="ij")
    smooth = fft2c(full * torch.polar(torch.ones_like(yy), 1.5 * xx + yy * yy))
    r = solvers.solve("pocs_pf", smooth, mask=mask, pe_axis="w", max_iter=10, tol=0.0)
    zero = fft2c(mask * smooth, inverse=True).abs()
    ours, theirs = rel(r.outputs["coil_images"].abs(), full), rel(zero, full)
    print(f"pocs_pf {ours:.4f}, zero filled {theirs:.4f}")
    assert ours < 0.25 * theirs


def test_partial_fourier_beats_zero_filling_on_a_high_snr_slice():
    """A fastMRI T2 slice (local data, never committed) at 5/8 of the phase-encode lines."""
    root = Path(os.environ.get("SPECTRAMR_DATABASES", "")) / "brain/fastmri/sim2rank_data"
    files = sorted(root.glob("*AXT2*.h5"))
    if not files:
        pytest.skip("needs fastMRI brain T2 under $SPECTRAMR_DATABASES")
    h5py = pytest.importorskip("h5py")
    with h5py.File(files[0], "r") as f:
        k = torch.from_numpy(f["kspace"][f["kspace"].shape[0] // 3])[None]
    w = k.shape[-1]
    mask = (torch.arange(w) >= w - round(w * 5 / 8)).float().expand(k.shape[-2], w)

    def rss(coils):
        return coils.abs().square().sum(1).sqrt()

    full = rss(fft2c(k, inverse=True))
    zero = rel(rss(fft2c(mask * k, inverse=True)), full)
    for name in ("homodyne", "pocs_pf"):
        r = solvers.solve(name, k, mask=mask, pe_axis="w")
        err = rel(rss(r.outputs["coil_images"]), full)
        print(f"{name} {err:.4f}, zero filled {zero:.4f}")
        assert err < zero


def test_partial_fourier_refusals(problem):
    k, maps, _, _ = problem
    for name in ("homodyne", "pocs_pf"):
        with pytest.raises(ValueError, match="pe_axis"):
            solvers.solve(name, k, mask=lines(k))
        with pytest.raises(ValueError, match="does not read maps"):
            solvers.solve(name, k, mask=lines(k), maps=maps, pe_axis="w")
        with pytest.raises(ValueError, match="partial_fourier_support"):
            solvers.solve(name, k, mask=line_mask(256, 3, 20), pe_axis="w")


@pytest.mark.parametrize(
    "name", ["tv_sense_pdhg", "tv_sense_admm", "pogm_l1_wavelet", "tgv_sense_pdhg", "pcg_sense"]
)
def test_a_splitting_method_refuses_an_unknown_option(problem, name):
    k, maps, mask, _ = problem
    with pytest.raises(ValueError, match=rf"{name}.*no option .iters."):
        solvers.solve(name, k, mask=mask, maps=maps, iters=3)


@pytest.mark.parametrize(
    "name",
    ["condat_vu_tv", "tv_sense_admm", "split_bregman_tv", "pogm_l1_wavelet", "pcg_sense"],
)
def test_a_method_that_needs_only_the_adjoint_takes_it(problem, name):
    k, maps, mask, _ = problem
    kw = {"mask": mask, "maps": maps, "max_iter": 20, "tol": 0.0} | required_options(name)
    a = solvers.solve(name, k, **kw)
    b = solvers.solve(name, adjoint=adjoint(k, mask, maps)[:, 0], **kw)
    assert rel(b.image, a.image) < 1e-5
    assert b.info["data_residual"].isnan().all()


@pytest.mark.parametrize("name", ["tv_sense_pdhg", "tgv_sense_pdhg", "lsqr_sense"])
def test_a_method_that_needs_kspace_refuses_the_adjoint(problem, name):
    k, maps, mask, _ = problem
    with pytest.raises(ValueError, match=rf"{name}.*does not read adjoint"):
        solvers.solve(
            name,
            adjoint=adjoint(k, mask, maps)[:, 0],
            mask=mask,
            maps=maps,
            **required_options(name),
        )


@pytest.mark.parametrize("name", ["homodyne", "pocs_pf"])
def test_a_weak_coil_keeps_its_signal_beside_a_strong_one(name):
    k, _ = synthetic(items=1, coils=1)
    k = k[:1, :1]
    two = torch.cat([k, k * 1e-5j], 1)
    mask = (torch.arange(48) >= 16).float().expand(64, 48)
    both = solvers.solve(name, two, mask=mask, **required_options(name)).outputs["coil_images"]
    alone = solvers.solve(name, two[:, 1:], mask=mask, **required_options(name))
    assert rel(both[:, 1], alone.outputs["coil_images"][:, 0]) < 1e-5
