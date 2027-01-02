"""``CoilWhitening``: noise of the given covariance comes out white, and what it refuses."""

from __future__ import annotations

import numpy as np
import pytest
from _mri_coil_cases import C, coil_subject, covariance, noise, sio, torch
from spectramr_io.coil_whitener import _Basis, zca_whitener


def _mix(m, z):
    return torch.einsum("ij,jhws->ihws", m.to(z.dtype), z)


@pytest.mark.parametrize("given", [covariance(), covariance().numpy(), covariance().cfloat()])
def test_a_given_covariance_whitens_every_coil_image(given):
    raw = coil_subject()
    stage = sio.CoilWhitening(given)
    out = stage(raw)
    whiten, unwhiten = zca_whitener(torch.as_tensor(given))
    for key in ("input", "target", "kspace"):
        torch.testing.assert_close(out[key].data, _mix(whiten, raw[key].data))
    torch.testing.assert_close(out["coil_unwhitener"], unwhiten)
    assert out["coil_whitening_record"] == "zca;source=committed;coils=4"
    record = stage.applied_record()
    w = np.linalg.eigvalsh(covariance().numpy())
    assert (record["source"], record["coils"]) == ("committed", "4")
    assert record["condition"] == f"{w[-1] / w[0]:.4g}"


def test_noise_of_the_covariance_comes_out_white():
    root = torch.linalg.cholesky(covariance())
    n = noise((C, 64, 64, 8), 2, torch.complex128) / 2**0.5
    subject = sio.Subject(input=sio.ScalarImage(tensor=_mix(root, n)))
    z = sio.CoilWhitening(covariance())(subject)["input"].data.flatten(1)
    torch.testing.assert_close(
        z @ z.conj().T / z.shape[1], torch.eye(C, dtype=z.dtype), atol=0.03, rtol=0
    )


def test_the_subjects_own_covariance_is_the_default():
    raw = coil_subject(cov=True)
    stage = sio.CoilWhitening()
    out = sio.Compose([stage])(raw)
    whiten, _ = zca_whitener(raw["noise_covariance"])
    torch.testing.assert_close(out["input"].data, _mix(whiten, raw["input"].data))
    torch.testing.assert_close(out["noise_covariance"], torch.eye(C, dtype=torch.complex64))
    assert stage.applied_record()["source"] == "scan"
    assert "condition" not in stage.applied_record()


@pytest.mark.parametrize(
    ("cov", "match"),
    [
        (torch.ones(3, 4), "square"),
        (torch.triu(torch.ones(3, 3)), "not Hermitian"),
        (-torch.eye(3), "not positive definite"),
        (torch.diag(torch.tensor([1.0, 1e-7])), "condition number"),
    ],
)
def test_a_bad_covariance_is_refused_at_construction(cov, match):
    with pytest.raises(ValueError, match=match):
        sio.CoilWhitening(cov)


def test_apply_time_refusals():
    with pytest.raises(ValueError, match="needs the scan's noise_covariance"):
        sio.CoilWhitening()(coil_subject())
    with pytest.raises(ValueError, match="is not 3 coils"):
        sio.CoilWhitening(torch.eye(3))(coil_subject(maps=False))


def test_the_basis_of_a_kept_block_is_zero_elsewhere():
    cov, keep = covariance(), torch.tensor([True, False, True, True])
    basis = _Basis(cov, keep)
    kept = keep.nonzero().flatten()
    torch.testing.assert_close(basis.whiten[kept][:, kept], zca_whitener(cov[kept][:, kept])[0])
    assert not basis.whiten[1].any() and not basis.unwhiten[:, 1].any()
    assert (basis.kept, basis.coils) == (3, C)
    assert torch.equal(basis.noise_covariance(torch.complex64).diagonal().real, keep.float())
