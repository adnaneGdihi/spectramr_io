"""``ScoutAcquisitionTransform``: only the centre of k-space is left."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")

from _sampling_stages import image


def test_the_window_is_centred_and_the_rest_is_zero():
    x = image((2, 16, 12, 2), torch.complex64)
    out = sio.ScoutAcquisitionTransform((8, 6))(sio.Subject(input=x))
    want = torch.zeros_like(x.data)
    want[:, 4:12, 3:9] = x.data[:, 4:12, 3:9]
    assert torch.equal(out["scout"].data, want) and torch.equal(out["input"].data, x.data)


def test_a_full_window_returns_the_image():
    x = image()
    out = sio.ScoutAcquisitionTransform((16, 12), domain="image")(sio.Subject(input=x))
    torch.testing.assert_close(out["scout"].data.real, x.data, rtol=0, atol=1e-5)


def test_several_keys_name_their_scouts():
    stage = sio.ScoutAcquisitionTransform((8, 6), keys=("a", "b", "absent"))
    assert set(stage(sio.Subject(a=image(), b=image()))) == {"a", "b", "scout_a", "scout_b"}


def test_refusals():
    with pytest.raises(ValueError, match="domain"):
        sio.ScoutAcquisitionTransform(domain="x")
    with pytest.raises(ValueError, match="must be > 0"):
        sio.ScoutAcquisitionTransform((0, 3))
    with pytest.raises(ValueError, match="larger than input"):
        sio.ScoutAcquisitionTransform((99, 3))(sio.Subject(input=image()))
