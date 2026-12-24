"""The field-map methods of ``spectramr_io.solvers`` on the host: exact phantoms, gan_mri's own
functions (``$SPECTRAMR_ROOT``) and the QSM challenge volume (``$SPECTRAMR_DATABASES``)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _field_problems import challenge, complex_of, gan_mri, nrmse, spheres
from spectramr_io import solvers

VOXEL = {"voxel_z": 2.0, "voxel_y": 1.0, "voxel_x": 1.0}


def solve(name, x, mask, **kw):
    return solvers.solve(name, complex_of(x), mask=mask, **kw)


def test_tkd_inverts_gan_mris_dipole_forward():
    dipole = gan_mri("dipole")
    chi, mask = spheres()
    sizes = (2.0, 1.0, 1.0)
    field = dipole.apply_3d_dipole_kernel(chi[None, None], sizes)[0, 0]
    everywhere = torch.ones_like(mask)
    r = solve("qsm_tkd", field, everywhere, **VOXEL, threshold=1e-3)
    # What a threshold t keeps of chi: the frequencies with |D| >= t.
    d = dipole.get_dipole_kernel_3d(chi.shape, sizes)
    kept = torch.fft.ifftn(torch.fft.fftn(chi) * (d.abs() >= 1e-3)).real
    err = float((r.outputs["chi"] - kept).abs().max() / chi.abs().max())
    print(f"qsm_tkd of gan_mri's apply_3d_dipole_kernel: max error / peak {err:.2e}")
    assert err < 2e-3


def test_tkd_is_gan_mris():
    qsm = gan_mri("qsm")
    chi, mask = spheres(seed=1)
    field = gan_mri("dipole").apply_3d_dipole_kernel(chi[None, None], (2.0, 1.0, 1.0))[0, 0]
    ref = qsm.tkd_dipole_inversion(field[None, None], mask[None, None], (2.0, 1.0, 1.0))[0, 0]
    r = solve("qsm_tkd", field, mask, **VOXEL)
    err = float((r.outputs["chi"] - ref).norm() / ref.norm())
    print(f"qsm_tkd against tkd_dipole_inversion: {err:.2e}")
    assert err < 1e-4


@pytest.mark.parametrize(
    ("name", "kw", "bound"), [("qsm_tkd", {}, 95.0), ("qsm_l2", {"beta": 0.01}, 90.0)]
)
def test_the_challenge_volume(name, kw, bound):
    field, truth, mask = challenge()
    r = solve(name, field, mask, voxel_z=1.0, voxel_y=1.0, voxel_x=1.0, **kw)
    err = nrmse(r.outputs["chi"], truth, mask)
    print(f"{name} on qsm_challenge_2 Sim1: demeaned NRMSE {err:.1f} %")
    assert err < bound


def test_slices_volumes_and_batches():
    chi, mask = spheres()
    field = complex_of(chi)
    two = torch.stack([field, 3 * field])
    whole = solvers.solve("qsm_tkd", two, mask=mask, **VOXEL)
    assert (
        whole.outputs["chi"].shape == (2, *chi.shape)
        and whole.outputs["chi"].dtype == torch.float32
    )
    for i in range(2):
        one = solvers.solve("qsm_tkd", two[i], mask=mask, **VOXEL)
        assert torch.equal(one.outputs["chi"], whole.outputs["chi"][i])
    with pytest.raises(ValueError, match="voxel_z"):
        solvers.solve("qsm_tkd", field, mask=mask)
    with pytest.raises(ValueError, match="requires mask"):
        solvers.solve("qsm_tkd", field, **VOXEL)


def wrapped(x):
    return torch.angle(torch.exp(1j * x.double())).float()


def test_the_laplacian_unwrap_is_gan_mris():
    qsm = gan_mri("qsm")
    chi, _ = spheres()
    phase = wrapped(30 * chi)
    everywhere = torch.ones_like(chi)
    ref = qsm.laplacian_phase_unwrap(phase[None, None])[0, 0]
    data = torch.exp(1j * phase).to(torch.complex64)
    r = solvers.solve("unwrap_ls_3d", data, mask=everywhere, rhs="laplacian")
    err = float((r.outputs["phase"] - ref).abs().max() / ref.abs().max())
    print(f"unwrap_ls_3d against laplacian_phase_unwrap: {err:.2e}")
    assert err < 1e-4


def test_unwrap_recovers_a_ramp_that_wraps():
    y, x = torch.meshgrid(torch.arange(48.0), torch.arange(56.0), indexing="ij")
    phase = 0.4 * x + 0.3 * y
    data = torch.exp(1j * wrapped(phase)).to(torch.complex64)
    r = solvers.solve("unwrap_ls", data, mask=torch.ones_like(phase))
    off = r.outputs["phase"] - phase
    assert float((off - off.mean()).abs().max()) < 1e-3
    assert float(r.outputs["residues"]) == 0


def published_vsharp(field, mask, radii, voxel):
    """Li 2011 in float64 with zero-padded linear convolutions: the largest sphere (mm) inside
    the mask."""
    f, m = field.double(), mask.double()
    local, taken = torch.zeros_like(f), torch.zeros_like(f, dtype=torch.bool)
    for r in sorted(radii, reverse=True):
        q = [int(r / v + 1e-6) for v in voxel]
        axes = [
            torch.arange(-n, n + 1, dtype=torch.float64) * v for n, v in zip(q, voxel, strict=True)
        ]
        z, y, x = torch.meshgrid(*axes, indexing="ij")
        ball = (z**2 + y**2 + x**2 <= r * r + 1e-6).double()
        count = float(ball.sum())
        full = [n + 2 * k for n, k in zip(m.shape, q, strict=True)]
        window = tuple(slice(k, k + n) for n, k in zip(m.shape, q, strict=True))
        kernel = torch.fft.rfftn(ball, s=full)
        conv = lambda a: torch.fft.irfftn(torch.fft.rfftn(a, s=full) * kernel, s=full)[window]  # noqa: E731
        inside, total = conv(m), conv(f * m)
        new = (m > 0) & (inside > count - 0.5) & ~taken
        local[new] = (f - total / inside)[new]
        taken |= new
    return local.float(), taken


@pytest.mark.parametrize(
    ("radii", "voxel"), [([12, 9, 6, 3], (1.0, 1.0, 1.0)), ([7, 4, 2], (2.0, 1.0, 1.0))]
)
def test_vsharp_is_the_published_rule(radii, voxel):
    chi, mask = spheres((40, 48, 44), seed=2)
    field = gan_mri("dipole").apply_3d_dipole_kernel(chi[None, None], voxel)[0, 0]
    ref, taken = published_vsharp(field, mask, radii, voxel)
    sizes = dict(zip(("voxel_z", "voxel_y", "voxel_x"), voxel, strict=True))
    r = solve("vsharp", field, mask, radii=radii, **sizes)
    assert torch.equal(r.outputs["eroded_mask"] > 0, taken)
    err = float((r.outputs["local_field"] - ref).abs().max() / field.abs().max())
    print(f"vsharp radii={radii} voxel={voxel} against the float64 rule: {err:.2e}")
    assert err < 1e-5


def test_pdf_and_vsharp_remove_an_outside_source():
    dipole = gan_mri("dipole")
    chi, mask = spheres((48, 56, 52))
    source = torch.zeros_like(chi)
    source[:4, 20:36, 20:32] = 5.0
    source = source * (1 - mask)
    forward = lambda x: dipole.apply_3d_dipole_kernel(x[None, None], (1.0, 1.0, 1.0))[0, 0]  # noqa: E731
    local, background = forward(chi) * mask, forward(source) * mask
    total = local + background
    voxel = {"voxel_z": 1.0, "voxel_y": 1.0, "voxel_x": 1.0}
    cg = voxel | {"tol": 1e-6, "max_iter": 100}

    def error(name, field, truth, scale, **kw):
        r = solve(name, field, mask, **kw)
        kept = r.outputs.get("eroded_mask", mask) > 0
        return float((r.outputs["local_field"] - truth)[kept].norm() / scale[kept].norm())

    before = float((total - local).norm() / local.norm())
    pdf = error("pdf", total, local, local, **cg)
    vsharp = error("vsharp", total, local, local, **voxel)
    alone = error("pdf", background, 0 * local, background, **cg)
    print(
        f"background/local {before:.2f}; error/local: pdf {pdf:.3f}, vsharp {vsharp:.3f}, "
        f"background alone, left {alone:.3f}"
    )
    assert pdf < 0.5 and vsharp < 0.5 and alone < 0.2
    r = solve("pdf", total, mask, **cg)
    ones = solve("pdf", total, mask, weights=mask, **cg)
    assert torch.equal(ones.outputs["local_field"], r.outputs["local_field"])


def test_pdf_at_its_default_stop_is_the_float64_solution():
    # Run to tol 1e-3, the float32 map is 1.5e-2 from float64 here: CG loses orthogonality.
    (chi, mask), shape = spheres((48, 56, 52)), (48, 56, 52)
    k = np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij")
    k2 = sum(q * q for q in k)
    k2[0, 0, 0] = 1
    d = 1 / 3 - k[0] ** 2 / k2
    d[0, 0, 0] = 0
    conv = lambda x: np.fft.ifftn(d * np.fft.fftn(x)).real  # noqa: E731
    source = np.zeros(shape)
    source[:4, 20:36, 20:32] = 5.0
    w = mask.numpy().astype(float)
    total = w * conv(chi.numpy().astype(float) + (1 - w) * source)
    total = torch.from_numpy(total.astype(np.float32))
    r = solve("pdf", total, mask, voxel_z=1.0, voxel_y=1.0, voxel_x=1.0)

    total = total.numpy().astype(float)
    x = np.zeros(shape)
    res = (1 - w) * conv(w * total)
    p, rr = res.copy(), (res * res).sum()
    for _ in range(int(r.info["iterations"])):
        q = (1 - w) * conv(w * conv((1 - w) * p))
        a = rr / (p * q).sum()
        x, res = x + a * p, res - a * q
        rr, old = (res * res).sum(), rr
        p = res + rr / old * p
    ref = w * (total - conv((1 - w) * x))
    err = np.abs(r.outputs["local_field"].numpy() - ref).max() / np.abs(ref).max()
    print(f"pdf at its default stop, {int(r.info['iterations'])} steps: {err:.1e} from float64")
    assert err < 1e-4


def test_the_static_tissue_polynomial():
    y, x = torch.meshgrid(torch.linspace(-1, 1, 40), torch.linspace(-1, 1, 36), indexing="ij")
    flow = torch.zeros_like(x)
    flow[14:24, 12:22] = 30.0
    offset = 2.0 + 1.5 * x - 0.7 * y + 0.4 * x * y
    static = (flow == 0).float()
    r = solve("pc_background", flow + offset, static, order=2)
    assert float((r.outputs["corrected"] - flow).abs().max()) < 1e-3
    assert float((r.outputs["background"] - offset).abs().max()) < 1e-3
    # A zero weight takes the flow out of the fit as the mask does.
    w = solve("pc_background", flow + offset, torch.ones_like(x), order=2, weights=static)
    assert torch.allclose(w.outputs["corrected"], r.outputs["corrected"], atol=1e-4)

    for scale in (1e-6, 1.0, 1e6):
        w = solve(
            "pc_background", flow + offset, static, order=2, weights=scale * torch.ones_like(x)
        )
        assert torch.allclose(w.outputs["corrected"], r.outputs["corrected"], atol=1e-4), scale


def test_a_plane_with_an_empty_mask_is_no_signal():
    chi, mask = spheres()
    mask[[0, -1]] = 0
    data = torch.exp(30j * chi).to(torch.complex64)
    r = solvers.solve("unwrap_ls", data, mask=mask)
    one = solvers.solve("unwrap_ls", data[1:-1], mask=mask[1:-1])
    for out, got in r.outputs.items():
        if got.dim() == 3:
            assert not got[[0, -1]].any(), out
        assert torch.equal(got[1:-1], one.outputs[out]), out
    assert [r.status()[0], r.status()[-1]] == ["no_signal"] * 2


@pytest.mark.parametrize("name", ["pc_background", "pc_background_3d"])
def test_no_static_tissue_is_refused(name):
    """A zero velocity would lose the flow of a plane, or a volume, without static tissue."""
    chi, mask = spheres()
    data, mask = torch.stack([complex_of(chi)] * 2), torch.stack([mask, mask])
    # One whole item: a plane for pc_background, the second volume for the 3-D form.
    if name == "pc_background":
        mask[:, 0] = 0
    else:
        mask[1] = 0
    with pytest.raises(ValueError, match="has no sample"):
        solvers.solve(name, data, mask=mask, order=2)
