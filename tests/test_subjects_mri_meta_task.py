"""``MetaTaskUndersample``: one task's input and target from the first image it finds."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")

from _sampling_stages import image


def test_the_input_is_undersampled_and_the_target_a_copy():
    x = image((1, 16, 12, 1))
    out = sio.MetaTaskUndersample(4.0)(sio.Subject(target=image(seed=1), hr=x))
    assert torch.equal(out["task_target"].data, x.data)
    assert not torch.allclose(out["task_input"].data, x.data.abs())
    plain = sio.MetaTaskUndersample()(sio.Subject(hr=x))
    assert torch.equal(plain["task_input"].data, x.data)


def test_refusals():
    with pytest.raises(ValueError, match="finite number or None"):
        sio.MetaTaskUndersample("x")
    with pytest.raises(KeyError, match="none of"):
        sio.MetaTaskUndersample()(sio.Subject(other=image()))
    with pytest.raises(KeyError, match="already holds"):
        sio.MetaTaskUndersample()(sio.Subject(hr=image(), task_input=image()))
