"""Virtual conjugate coils: ``solver:vcc`` and ``solver:vcc_maps`` against the conjugate image's own
transform in torch, then ``cg_sense`` and ``grappa`` on what they return, on M4Raw and on
synthetic data, and CUDA against the host.
"""

import math

import pytest

torch = pytest.importorskip("torch")
from _solver_problems import fft2c, m4raw, peak, rel, synthetic
from spectramr_io import gpu, solvers

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)


#: The statement ``vcc_maps`` asks of its caller.
SMOOTH = {"smooth_phase": True}


def columns(w, r, acs, h=None, offset=0):
    """Every ``r``-th column and ``acs`` columns from ``w // 2 - acs // 2``."""
    m = torch.zeros(h or w, w)
    m[:, offset::r] = 1
    m[:, w // 2 - acs // 2 : w // 2 - acs // 2 + acs] = 1
    return m


def virtual(k, mask):
    """The virtual coils' k-space by its meaning: that of the conjugate coil images, measured."""
    full = fft2c(fft2c(k, inverse=True).conj())
    return full * mask


def rss(k):
    return fft2c(k, inverse=True).abs().square().sum(-3).sqrt()


def sense_of(k, mask, maps, **kw):
    return solvers.solve("cg_sense", k, mask=mask, maps=maps, **kw).image


@pytest.mark.parametrize("shape", [(64, 48), (45, 39)])
def test_vcc_is_the_transform_of_the_conjugate_image(shape):
    k, _ = synthetic(items=2, h=shape[0], w=shape[1])
    # Whole-plane sampling is its own mirror on every grid.
    mask = torch.ones(shape)
    out = solvers.solve("vcc", k, mask=mask).outputs["kspace"]
    assert out.shape == (2, 8, *shape) and torch.equal(out[:, :4], k)
    err = rel(out[:, 4:], virtual(k, mask))
    print(f"vcc {shape}: {err:.2e}")
    assert err < 1e-6


def test_vcc_maps_on_m4raw():
    k, maps = m4raw((4, 8, 13))
    mask = columns(256, 2, 24)
    r = solvers.solve("vcc_maps", k * mask, mask=mask, maps=maps, **SMOOTH)
    y, s, phase = (r.outputs[n] for n in ("kspace", "maps", "phase"))
    assert torch.equal(y[:, :4], k * mask) and rel(y[:, 4:], virtual(k, mask)) < 1e-6
    assert rel(s[:, :4], maps * phase[:, None]) < 1e-6 and torch.equal(s[:, 4:], s[:, :4].conj())
    assert torch.allclose(phase.abs(), torch.ones_like(phase.real), atol=1e-5)
    truth = (maps.conj() * fft2c(k, inverse=True)).sum(-3).abs().to(torch.complex64)
    zero = (maps.conj() * fft2c(k * mask, inverse=True)).sum(-3).abs().to(torch.complex64)
    plain = sense_of(k * mask, mask, maps).abs().to(torch.complex64)
    doubled = sense_of(y, mask, s).abs().to(torch.complex64)
    e = [rel(x, truth) for x in (zero, plain, doubled)]
    print(
        f"M4Raw R=2 |x|: zero {e[0]:.3f}, cg_sense {e[1]:.3f}, with vcc {e[2]:.3f}; "
        f"phase residual {r.info['residual'].tolist()}"
    )
    # 50 CG iterations without a penalty amplify noise past zero filling; only the pair compares.
    assert e[2] < e[1]
    with pytest.raises(ValueError, match="max_phase_residual"):
        solvers.solve("vcc_maps", k * mask, mask=mask, maps=maps, phase="maps", **SMOOTH)
    # Forced past the limit with maps that lack the phase, virtual coils are worse than none.
    f = solvers.solve(
        "vcc_maps",
        k * mask,
        mask=mask,
        maps=maps,
        phase="maps",
        max_phase_residual=10.0,
        **SMOOTH,
    )
    forced = sense_of(f.outputs["kspace"], mask, f.outputs["maps"])
    bad = rel(forced.abs().to(torch.complex64), truth)
    print(f"  maps without the phase: {bad:.3f}, residual {f.info['residual'].tolist()}")
    assert bad > e[1]
    assert r.info["residual"].max() < 0.1 and f.info["residual"].min() > 0.5


def test_vcc_maps_does_not_see_phase_finer_than_the_calibration_block():
    """A known limit: the residual stays under the limit and SENSE gets worse with virtual coils."""
    k, maps = m4raw((4, 8, 13))
    mask = columns(256, 2, 24)
    x = torch.linspace(-0.5, 0.5, 256)
    turn = torch.polar(torch.ones(256), 2 * math.sin(1) * torch.sin(2 * math.pi * 32 * x))
    img = fft2c(k, inverse=True) * turn
    y = fft2c(img) * mask
    truth = (maps.conj() * img).sum(-3).abs().to(torch.complex64)
    r = solvers.solve("vcc_maps", y, mask=mask, maps=maps, **SMOOTH)
    plain = sense_of(y, mask, maps)
    doubled = sense_of(r.outputs["kspace"], mask, r.outputs["maps"])
    a, b = (rel(v.abs().to(torch.complex64), truth) for v in (plain, doubled))
    print(f"32-cycle phase: residual {r.info['residual'].tolist()}, {a:.3f} -> {b:.3f}")
    assert r.info["residual"].max() < 0.3 and b > 1.5 * a


def test_vcc_with_grappa_on_m4raw_is_no_worse():
    """With the measured phase and with a random one, which the virtual coils cannot use."""
    k, _ = m4raw()
    mask = columns(256, 2, 24)
    g = torch.Generator().manual_seed(0)
    turn = torch.polar(torch.ones(256, 256), 2 * torch.pi * torch.rand(256, 256, generator=g))
    for name, full in (("measured", k), ("random", fft2c(fft2c(k, inverse=True) * turn))):
        y = full * mask
        plain = solvers.solve("grappa", y, mask=mask).outputs["kspace"]
        both = solvers.solve("vcc", y, mask=mask).outputs["kspace"]
        doubled = solvers.solve("grappa", both, mask=mask).outputs["kspace"][:, :4]
        a, b = (rel(rss(x), rss(full)) for x in (plain, doubled))
        print(f"M4Raw R=2 RSS, {name} phase: grappa {a:.4f}, with vcc {b:.4f}")
        assert b < 1.02 * a


def test_a_slice_alone_and_in_a_batch_and_an_item_without_signal():
    k, maps = synthetic(items=3)
    k, mask = k.clone(), columns(48, 2, 12, h=64)
    k[1] = 0
    whole = solvers.solve(
        "vcc_maps", k * mask, mask=mask, maps=maps, max_phase_residual=10.0, **SMOOTH
    )
    assert whole.status() == ["converged", "no_signal", "converged"]
    assert not any(v[1].any() for v in whole.outputs.values())
    for i in (0, 2):
        one = solvers.solve(
            "vcc_maps", k[i] * mask, mask=mask, maps=maps[i], max_phase_residual=10.0, **SMOOTH
        )
        for name, v in one.outputs.items():
            assert torch.equal(v, whole.outputs[name][i])


def test_vcc_refusals():
    k, maps = synthetic()
    with pytest.raises(ValueError, match="vcc: requires mask"):
        solvers.solve("vcc", k)
    with pytest.raises(ValueError, match="vcc: does not read maps"):
        solvers.solve("vcc", k, mask=torch.ones(64, 48), maps=maps)
    with pytest.raises(ValueError, match="vcc_maps: requires maps"):
        solvers.solve("vcc_maps", k, mask=torch.ones(64, 48), **SMOOTH)
    for name, kw in (("vcc", {}), ("vcc_maps", {"maps": maps, **SMOOTH})):
        with pytest.raises(ValueError, match="mirrored mask"):
            solvers.solve(name, k, mask=columns(48, 4, 12, h=64, offset=1), **kw)
    with pytest.raises(ValueError, match="does not sample the k-space centre"):
        solvers.solve("vcc_maps", k, mask=columns(48, 2, 0, h=64, offset=1), maps=maps, **SMOOTH)
    with pytest.raises(ValueError, match="too few"):
        solvers.solve("vcc_maps", k, mask=columns(48, 2, 4, h=64), maps=maps, **SMOOTH)
    with pytest.raises(ValueError, match="no option"):
        solvers.solve("vcc_maps", k, mask=columns(48, 2, 12, h=64), maps=maps, iters=1, **SMOOTH)
    # The smooth image phase is never assumed: it is stated, or the call is refused.
    args = {"mask": columns(48, 2, 12, h=64), "maps": maps}
    with pytest.raises(ValueError, match="smooth_phase is required.*no default"):
        solvers.solve("vcc_maps", k, **args)
    with pytest.raises(ValueError, match="does not see finer phase"):
        solvers.solve("vcc_maps", k, smooth_phase=False, **args)


def test_a_pixel_without_signal_has_phase_one():
    """The synthetic image is zero outside its blobs; the phase there is defined, not round-off."""
    k, maps = synthetic(items=2, h=45, w=39)
    r = solvers.solve("vcc_maps", k, mask=torch.ones(45, 39), maps=maps, **SMOOTH)
    image = (maps.conj() * fft2c(k, inverse=True)).sum(-3).abs()
    empty = image < 1e-5 * image.amax((-2, -1), keepdim=True)
    assert empty.any() and (r.outputs["phase"][empty] == 1).all()


@pytest.mark.parametrize(
    "name", ["vcc", "vcc_maps", "grappa", "spirit", "pruno", "spirit_pocs", "l1_spirit"]
)
def test_a_mask_of_other_values_than_0_and_1_is_refused(name):
    k, maps = synthetic()
    given = {"maps": maps, **SMOOTH} if name == "vcc_maps" else {}
    with pytest.raises(ValueError, match="only 0 and 1"):
        solvers.solve(name, k, mask=torch.full((64, 48), 0.5), **given)


@CUDA
def test_cuda_agrees_with_the_host():
    k, maps = synthetic(items=3, coils=5, h=45, w=39)
    # Different items: one as made, one with its image phase turned by pi, one by pi / 2.
    k = k * torch.tensor([1, -1, 1j], dtype=torch.complex64)[:, None, None, None]
    mask = torch.ones(45, 39)
    for name, kw in (
        ("vcc", {}),
        ("vcc_maps", {"maps": maps, "max_phase_residual": 10.0, **SMOOTH}),
    ):
        host = solvers.solve(name, k, mask=mask, **kw)
        cuda = {n: v.cuda() if torch.is_tensor(v) else v for n, v in kw.items()}
        dev = solvers.solve(name, k.cuda(), mask=mask.cuda(), **cuda)
        for out, v in host.outputs.items():
            err = peak(dev.outputs[out].cpu(), v)
            print(f"{name} {out}: {err:.2e}")
            assert err < 1e-6 if name == "vcc" else err < 1e-4
        assert torch.allclose(
            dev.info["residual"].cpu(), host.info["residual"], rtol=1e-3, equal_nan=True
        )
