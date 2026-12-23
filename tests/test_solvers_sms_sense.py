"""``solver:sms_sense`` against the float64 normal equations solved densely in NumPy, on slices of
M4Raw collapsed with a known CAIPI shift and on planted slices, and CUDA against the host.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _slice_grappa_reference import shifted
from _solver_problems import VAL, fft2c, line_mask, m4raw, peak, rel, synthetic
from spectramr_io import gpu, solvers

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)


def slices(count, coils=4, h=32, w=24, seed=0):
    """``(images, maps)`` ``(S, h, w)`` and ``(S, C, h, w)``, both different in every slice."""
    k, maps = synthetic(items=count, coils=coils, h=h, w=w, seed=seed)
    img = fft2c(k, inverse=True)
    turn = torch.linspace(0, 1, count)[:, None, None, None]
    y = torch.linspace(-1, 1, h)[:, None]
    index = torch.arange(coils)[:, None, None]
    maps = maps * torch.polar(1 - 0.4 * turn * y.abs(), turn * index * y)
    top = maps.abs().square().sum(1, keepdim=True).sqrt().amax((-1, -2), keepdim=True)
    img = (img * maps.conj()).sum(1) / maps.abs().square().sum(1).clamp_min(1e-3)
    return img.contiguous(), (maps / top).contiguous()


def collapse(img, maps, shifts):
    """The coil k-space of the slices shifted by ``shifts`` of the field of view and summed."""
    coil = fft2c(maps * img[:, None]).numpy().astype(np.complex128)
    return torch.from_numpy(np.ascontiguousarray(shifted(coil, shifts).sum(0), np.complex64))


def solve(k, mask, maps, shifts, **kw):
    arrays = {"shifts": torch.tensor(shifts, dtype=torch.float32, device=k.device)}
    return solvers.solve("sms_sense", k, mask=mask, maps=maps, map_sets=True, arrays=arrays, **kw)


def dense(k, mask, maps, shifts, mu, x_ref=0.0):
    """The minimiser from the matrix of ``A``, one column for each unknown, in complex128."""
    maps, k = maps.numpy().astype(np.complex128), k.numpy().astype(np.complex128)
    count, coils, h, w = maps.shape
    centre = (np.arange(n) - n // 2 for n in (h, w))
    along_h, along_w = (np.exp(-2j * np.pi * np.outer(m, m) / m.size) / m.size**0.5 for m in centre)
    m = np.arange(w) - w // 2
    blocks = []
    for s in range(count):
        ramp = np.exp(-2j * np.pi * float(np.float32(shifts[s])) * m)
        f = np.kron(along_h, ramp[:, None] * along_w)
        blocks.append(np.concatenate([f * maps[s, c].ravel() for c in range(coils)]))
    a = np.concatenate(blocks, 1) * np.tile(mask.numpy().ravel(), coils)[:, None]
    normal = a.conj().T @ a + mu * np.eye(a.shape[1])
    b = a.conj().T @ k.ravel() + mu * np.broadcast_to(x_ref, (count, h, w)).ravel()
    return np.linalg.solve(normal, b).reshape(count, h, w), np.linalg.norm(a, 2) ** 2


SHIFTS = {
    "whole": [0.0, 0.5, 0.25],
    "fraction": [0.0, 1 / 3 + 0.01, -0.3],
}


@pytest.mark.parametrize("kind", SHIFTS)
@pytest.mark.parametrize("axis", ["w", "h"])
def test_sms_sense_is_the_dense_minimiser(kind, axis):
    """Three slices at in-plane R = 1.5, so a wrong sign of the shifts is another problem."""
    shifts = SHIFTS[kind]
    img, maps = slices(3, h=20, w=16)
    k = collapse(img, maps, shifts)
    mask = line_mask(16, 2, 6).expand(20, 16).contiguous()
    ref = (0.5 * img).contiguous()
    want, top = dense(k, mask, maps, shifts, 0.02, ref.numpy())
    given = [k, mask, maps]
    if axis == "h":
        given, ref = [t.mT.contiguous() for t in given], ref.mT.contiguous()
    kw = {"mu": 0.02, "lambda_scale": "absolute", "max_iter": 400, "tol": 1e-6, "pe_axis": axis}

    def image(shifts):
        r = solve(*given, shifts, x_ref=ref, **kw)
        return r, (r.image.mT if axis == "h" else r.image)

    r, got = image(shifts)
    err = rel(got, torch.from_numpy(want))
    fault = rel(image([-d for d in shifts])[1], torch.from_numpy(want))
    print(f"sms_sense {kind} {axis}: {err:.2e} against numpy, wrong sign {fault:.2e}")
    assert r.status() == ["converged"]
    assert err < 2e-5 < 1e-2 < fault
    assert top <= float(r.info["lipschitz"]) * (1 + 1e-6)


@pytest.mark.parametrize("kind", SHIFTS)
def test_the_reported_numbers_are_those_of_the_image(kind):
    shifts = SHIFTS[kind]
    img, maps = slices(3)
    k = collapse(img, maps, shifts)
    mask = line_mask(24, 2, 6).expand(32, 24).contiguous()
    r = solve(k, mask, maps, shifts, max_iter=8, tol=0)
    left = mask * (collapse(r.image, maps, shifts) - k)
    mu = float(r.info["lambda_absolute"])
    objective = 0.5 * float(left.norm()) ** 2 + 0.5 * mu * float(r.image.norm()) ** 2
    assert float(r.info["objective"]) == pytest.approx(objective, rel=1e-4)
    assert float(r.info["data_residual"]) == pytest.approx(
        float(left.norm() / (mask * k).norm()), rel=1e-3
    )


@pytest.mark.parametrize("kind", SHIFTS)
def test_planted_slices_come_back(kind):
    """Eight coils, two planted slices, no noise, no penalty: the data determine them."""
    shifts = SHIFTS[kind][:2]
    img, maps = slices(2, coils=8)
    k = collapse(img, maps, shifts)
    r = solve(k, torch.ones(32, 24), maps, shifts, mu=0.0, max_iter=300, tol=1e-6)
    seen = maps.abs().square().sum(1).sqrt() > 0.1
    err = rel(r.image * seen, img * seen)
    print(f"sms_sense planted, {kind}: {err:.2e}")
    assert err < 1e-2


def test_a_shift_just_off_the_samples_gives_the_same_image():
    """Whole shifts are folded into map sets, others are not; the objective and ``mu`` are the same."""
    img, maps = slices(3)
    k = collapse(img, maps, SHIFTS["whole"])
    mask = line_mask(24, 2, 6).expand(32, 24).contiguous()
    whole = solve(k, mask, maps, SHIFTS["whole"], max_iter=20, tol=0)
    near = solve(k, mask, maps, [0.0, 0.5 + 4e-7, 0.25], max_iter=20, tol=0)
    assert not torch.equal(near.image, whole.image)
    assert rel(near.image, whole.image) < 5e-5
    assert torch.equal(near.info["lipschitz"], whole.info["lipschitz"])


def test_one_slice_without_a_shift_is_cg_sense_and_a_batch_is_its_items():
    img, maps = slices(3)
    k = torch.stack(
        [collapse(img, maps, [0, 0.5, 0.25]), collapse(2 * img.flip(0), maps, [0, 0.5, 0.25])]
    )
    mask = line_mask(24, 2, 6).expand(32, 24).contiguous()
    kw = {"max_iter": 10, "tol": 0}
    both = solve(k, mask, maps, [0, 0.5, 0.25], **kw).image
    for i in range(2):
        assert torch.equal(both[i], solve(k[i], mask, maps, [0, 0.5, 0.25], **kw).image)
    one = solve(k, mask, maps[:1], [0.0], **kw).image[:, 0]
    plain = solvers.solve("cg_sense", k, mask=mask, maps=maps[0], **kw).image
    assert rel(one, plain) < 1e-5


def test_refusals():
    img, maps = slices(2)
    k, mask = collapse(img, maps, [0, 0.5]), torch.ones(32, 24)
    with pytest.raises(ValueError, match="shifts"):
        solve(k, mask, maps, [0.0, 0.5, 0.25])
    with pytest.raises(ValueError, match="requires the array shifts"):
        solvers.solve("sms_sense", k, mask=mask, maps=maps, map_sets=True)
    for pixels in ([0.0, 64.0], [0.0, 1.0], [-1.0, 0.0]):
        with pytest.raises(ValueError, match="sms_sense: shifts are fractions of the field"):
            solve(k, mask, maps, pixels)


@pytest.mark.skipif(not VAL.is_dir(), reason="needs M4Raw under $SPECTRAMR_DATABASES")
@pytest.mark.parametrize("shifts", [[0.0, 0.5], [0.0, 1 / 3]])
def test_m4raw_slices_folded_by_simulation(shifts):
    """Two slices four apart, collapsed in k-space with the noise of both. Separated, each is
    closer to the image of its own data than the collapsed one, and closer with the shift."""
    k, maps = m4raw(slices=(6, 10))
    truth = (maps.conj() * fft2c(k, inverse=True)).sum(1)
    mask = torch.ones(256, 256)

    def error(shifts):
        folded = shifted(k.numpy().astype(np.complex128), shifts).sum(0)
        y = torch.from_numpy(np.ascontiguousarray(folded, np.complex64))
        r = solve(y, mask, maps, shifts, mu=5e-3, max_iter=30)
        return rel(r.image, truth), y

    err, y = error(shifts)
    together, _ = error([0.0, 0.0])
    plain = (maps.conj() * fft2c(y, inverse=True)).sum(1)
    print(
        f"sms_sense M4Raw {shifts}: {err:.3f}, no shift {together:.3f}, folded {rel(plain, truth):.3f}"
    )
    assert err < together
    assert err < 0.5 * rel(plain, truth)


@CUDA
@pytest.mark.parametrize("kind", SHIFTS)
@pytest.mark.parametrize("count", [2, 3])
def test_cuda_matches_the_host(kind, count):
    shifts = SHIFTS[kind][:count]
    img, maps = slices(count, coils=8, h=64, w=48)
    k = torch.stack([collapse(img, maps, shifts), collapse(img.flip(0), maps, shifts)])
    mask = line_mask(48, 2, 8).expand(64, 48).contiguous()
    host = solve(k, mask, maps, shifts, max_iter=15, tol=0)
    device = solve(k.cuda(), mask.cuda(), maps.cuda(), shifts, max_iter=15, tol=0)
    err = peak(device.image.cpu(), host.image)
    print(f"sms_sense cuda {kind} {count}: {err:.2e}")
    assert err < 2e-5


@CUDA
@pytest.mark.parametrize("axis", ["w", "h"])
def test_cuda_in_one_pass_over_the_maps(axis):
    """Lengths with kernels of their own. The masks of the batch change along `axis`, along neither
    and along both: an item keeps its bits when another takes the longer way."""
    shifts = [0.0, 0.3, -0.45]
    img, maps = slices(3, coils=6, h=128, w=160)
    y, lines = collapse(img, maps, shifts), line_mask(160, 2, 16).expand(128, 160)
    if axis == "h":
        y = collapse(img.mT, maps.mT, shifts).mT.contiguous()
        lines = line_mask(128, 2, 16).reshape(128, 1).expand(128, 160)
    g = torch.Generator().manual_seed(3)
    spots = ((torch.rand(128, 160, generator=g) < 0.5) | lines.bool()).float()
    mask = torch.stack([lines, torch.ones(128, 160), spots])
    k = torch.stack([y, y, y])
    kw = {"max_iter": 15, "tol": 0, "pe_axis": axis}
    host = solve(k, mask, maps, shifts, **kw).image
    device = solve(k.cuda(), mask.cuda(), maps.cuda(), shifts, **kw).image
    for i in range(3):
        err = peak(device[i].cpu(), host[i])
        print(f"sms_sense cuda {axis} mask {i}: {err:.2e}")
        assert err < 2e-5
        own = solve(k[i].cuda(), mask[i].cuda(), maps.cuda(), shifts, **kw).image
        assert torch.equal(own.reshape(device[i].shape), device[i])
