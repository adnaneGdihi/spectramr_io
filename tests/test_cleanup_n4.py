"""``cleanup.n4`` recovers a known field, about as well as SimpleITK's N4."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from _spatial_device import device
from _spatial_phantom import DEVICES, grid, head
from spectramr_io.cleanup import n4

AT = grid((64, 80, 64), (2.5, 2.5, 2.8))


def case():
    """The head phantom under a smooth field with about a factor of two across it."""
    image, _ = head(AT)
    index = np.stack(np.meshgrid(*[np.arange(n) for n in AT.size], indexing="ij"), -1)
    x, y, z = np.moveaxis(AT.points(index) / 80.0, -1, 0)
    field = torch.tensor(np.exp(0.35 * x - 0.25 * y * y + 0.2 * z), dtype=torch.float32)
    return image, field, image > 0.08


def error(field, truth, mask) -> float:
    """The spread of the field's log error over the mask: its scale is free."""
    return float((field.cpu() / truth)[mask].log().std())


@pytest.mark.parametrize("where", DEVICES)
def test_recovers_a_known_field_and_repeats(where) -> None:
    image, truth, mask = case()
    dev = device(where)
    got = n4((image * truth).to(dev), mask.to(dev), shrink=2)
    assert error(torch.ones_like(truth), truth, mask) > 0.18  # what there is to remove
    assert error(got.field, truth, mask) < 0.06
    assert abs(float(got.field.cpu()[mask].log().mean())) < 1e-5
    np.testing.assert_allclose(
        (got.image * got.field).cpu().numpy(), (image * truth).numpy(), rtol=1e-5
    )
    again = n4((image * truth).to(dev), mask.to(dev), shrink=2)
    assert torch.equal(got.field, again.field)


def test_close_to_simpleitk() -> None:
    sitk = pytest.importorskip("SimpleITK")
    image, truth, mask = case()
    seen = image * truth
    small = [sitk.Shrink(sitk.GetImageFromArray(a.numpy()), [2, 2, 2]) for a in (seen, mask.byte())]
    theirs = sitk.N4BiasFieldCorrectionImageFilter()
    theirs.Execute(*small)
    log = theirs.GetLogBiasFieldAsImage(sitk.GetImageFromArray(seen.numpy()))
    reference = torch.from_numpy(sitk.GetArrayFromImage(log)).exp()
    ours = n4(seen, mask, shrink=2).field
    assert error(ours, truth, mask) < 1.3 * error(reference, truth, mask)


def test_binary_weights_are_a_mask() -> None:
    image, truth, mask = case()
    keep = torch.ones_like(image)
    keep[20:30] = 0
    weighted = n4(image * truth, mask, keep, shrink=2).field
    masked = n4(image * truth, mask & (keep > 0), shrink=2).field
    assert float((weighted / masked)[mask].log().std()) < 1e-5


def test_refusals() -> None:
    image = torch.ones((16, 16, 16))
    with pytest.raises(ValueError, match="floating-point"):
        n4(image.long())
    with pytest.raises(ValueError, match="boolean"):
        n4(image, image)
    with pytest.raises(ValueError, match="shape"):
        n4(image, image[:8] > 0)
    with pytest.raises(ValueError, match="fewer than 8"):
        n4(image, image < 0)
    with pytest.raises(ValueError, match="finite"):
        n4(image / 0)
