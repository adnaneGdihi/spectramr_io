"""``PhysicsSynchronization``: the k-space is the image's own, as real and imaginary channels."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")

from _sampling_stages import image


def test_the_kspace_is_the_centred_transform_of_the_image():
    x = image((2, 16, 12, 1), torch.complex64)
    out = sio.PhysicsSynchronization(source_key="input")(sio.Subject(input=x))
    dims = (1, 2)
    want = torch.fft.fftshift(
        torch.fft.fftn(torch.fft.ifftshift(x.data, dims), dim=dims, norm="ortho"), dims
    )
    got = out["kspace"].data
    assert got.shape == (4, 16, 12, 1)
    torch.testing.assert_close(torch.complex(got[::2], got[1::2]), want, rtol=0, atol=1e-5)


def test_the_record_names_its_keys():
    record = sio.PhysicsSynchronization(source_key="a", kspace_key="b").applied_record()
    assert record == {
        "kspace_definition": "fft2c(input)/interleaved",
        "source_key": "a",
        "kspace_key": "b",
    }


def test_refusals():
    with pytest.raises(ValueError, match="explicit source_key"):
        sio.PhysicsSynchronization(source_key="")
    with pytest.raises(ValueError, match="must be 'ortho'"):
        sio.PhysicsSynchronization(source_key="input", fft_norm="backward")
    with pytest.raises(KeyError, match="'input' is not in the subject"):
        sio.PhysicsSynchronization(source_key="input")(sio.Subject(other=image()))
