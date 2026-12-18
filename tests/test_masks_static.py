"""``masks.static_mask`` against ``MaskGenerator.generate_mask`` (radial, golden radial, spiral):
bitwise on CPU; on CUDA the same bytes as the host. CUDA cases skip without a GPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

masks = pytest.importorskip("spectramr_io.masks")

Z = np.load(Path(__file__).parent / "goldens" / "masks_static_golden.npz", allow_pickle=False)
N = len({k.split("_")[0] for k in Z.files})
CASES = [i for i in range(N) if f"{i}_mask" in Z.files]
REFUSED = [i for i in range(N) if f"{i}_error" in Z.files]
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


def _call(i, device="cpu", **kw):
    return masks.static_mask(
        str(Z[f"{i}_kind"]), tuple(Z[f"{i}_shape"]), float(Z[f"{i}_R"]),
        golden_angle=bool(Z[f"{i}_golden"]), device=device, **kw,
    )  # fmt: skip


def _id(i):
    return f"{Z[f'{i}_kind']}-g{int(Z[f'{i}_golden'])}-{tuple(Z[f'{i}_shape'])}-R{float(Z[f'{i}_R']):g}"


@pytest.mark.parametrize("i", CASES, ids=_id)
def test_the_mask_is_the_owners_bitwise(i):
    got = _call(i)
    assert got.dtype == torch.bool and got.device.type == "cpu"
    np.testing.assert_array_equal(got.numpy().astype(np.uint8), Z[f"{i}_mask"])


@pytest.mark.parametrize("i", REFUSED, ids=_id)
def test_a_request_the_owner_refuses_is_refused(i):
    with pytest.raises(ValueError):
        _call(i)


@GPU
@pytest.mark.parametrize("i", CASES, ids=_id)
def test_cuda_is_the_owners_bytes(i):
    got = _call(i, device="cuda")
    assert got.device.type == "cuda"
    np.testing.assert_array_equal(got.cpu().numpy().astype(np.uint8), Z[f"{i}_mask"])


def test_the_refusals_name_what_is_wrong():
    with pytest.raises(ValueError, match="Unknown static mask type"):
        masks.static_mask("poisson_disk", (32, 32), 2.0)
    with pytest.raises(ValueError, match="radial spokes only"):
        masks.static_mask("spiral", (32, 32), 2.0, golden_angle=True)
    with pytest.raises(ValueError, match="positive and finite"):
        masks.static_mask("radial", (32, 32), 0.0)
    with pytest.raises(ValueError, match="plane"):
        masks.static_mask("radial", (32,), 2.0)


def test_planted_a_golden_step_and_a_wrong_acceleration_are_seen():
    plain = masks.static_mask("radial", (33, 40), 2.0)
    assert not torch.equal(plain, masks.static_mask("radial", (33, 40), 2.0, golden_angle=True))
    assert not torch.equal(plain, masks.static_mask("radial", (33, 40), 3.0))
    assert masks.static_mask("radial", (33, 40), 2.0, dtype=torch.float32).dtype == torch.float32
