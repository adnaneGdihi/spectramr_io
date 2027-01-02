"""The default collate's batch holds what ``dataset[i]`` holds, whatever the stages wrote."""

from __future__ import annotations

import pytest
import spectramr_io as sio
import torch
from spectramr_io.subjects.transform import NativeStage, Transform


class _AddsImage(NativeStage, Transform):
    """A Rust stage that adds an image (``PhaseResidualTransform``)."""

    _plane_stage = "PhaseResidualTransform"

    def __init__(self):
        super().__init__()
        self.kernel_size, self.keys, self.output_key = 3, ("input",), "phase_residual"


def _dataset(transform, n=4):
    g = torch.Generator().manual_seed(0)
    return sio.SubjectsDataset(
        [
            sio.Subject(
                input=sio.ScalarImage(
                    tensor=torch.randn(1, 8, 8, 4, dtype=torch.complex64, generator=g)
                ),
                weight=torch.full((3,), float(i)),
                age=i,
                site="a",
                nested={"b": [i]},
            )
            for i in range(n)
        ],
        transform,
    )


_LAST = sio.Lambda(lambda x: x)


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("pin", [False, pytest.param(True, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="page-locking needs CUDA"))])  # fmt: skip
@pytest.mark.parametrize("chain", [_AddsImage(), sio.Compose([sio.Flip(0), _AddsImage()])])
def test_an_added_image_reaches_the_batch(chain, workers, pin):
    dataset = _dataset(chain)
    items = [dataset[i] for i in range(4)]
    loader = sio.SubjectsLoader(dataset, batch_size=2, num_workers=workers, pin_memory=pin)
    for at, batch in enumerate(loader):
        rows = items[2 * at : 2 * at + 2]
        assert list(batch) == list(rows[0])
        for key in ("input", "phase_residual"):
            assert torch.equal(batch[key]["data"], torch.stack([r[key].data for r in rows]))
        assert torch.equal(batch["weight"], torch.stack([r["weight"] for r in rows]))
        assert batch["age"].tolist() == [r["age"] for r in rows]


def test_the_batch_equals_the_one_after_a_python_step():
    """A Python last step hands the subject back, so it is the reference for the fast path."""
    for stage in (_AddsImage(), sio.Flip(0)):
        a = next(iter(sio.SubjectsLoader(_dataset(stage), batch_size=4)))
        b = next(iter(sio.SubjectsLoader(_dataset(sio.Compose([stage, _LAST])), batch_size=4)))
        assert list(a) == list(b)
        for key in a:
            x, y = (v[key]["data"] if "data" in v[key] else v[key] for v in (a, b)) if isinstance(a[key], dict) else (a[key], b[key])  # fmt: skip
            assert torch.equal(x, y) if torch.is_tensor(x) else x == y


def test_the_datasets_own_subjects_are_left_alone():
    dataset = _dataset(_AddsImage())
    before = [s["input"].data.clone() for s in dataset.dry_iter()]
    list(sio.SubjectsLoader(dataset, batch_size=2))
    for subject, data in zip(dataset.dry_iter(), before, strict=True):
        assert "phase_residual" not in subject
        assert torch.equal(subject["input"].data, data)


class _Whitens(NativeStage, Transform):
    """A Rust stage that rewrites a tensor entry and adds a tensor and a text entry."""

    _plane_stage = "CoilWhitening"

    def _plane_options(self):
        cov = torch.view_as_real(4 * torch.eye(2, dtype=torch.complex128))
        return {
            "source": "committed",
            "committed_cov": cov.reshape(-1).numpy(),
            "non_coil": ("mask",),
        }


def test_a_changed_entry_reaches_the_batch():
    subject = sio.Subject(
        input=sio.ScalarImage(tensor=torch.ones(2, 8, 8, 4, dtype=torch.complex64)),
        noise_covariance=4 * torch.eye(2, dtype=torch.complex64),
    )
    dataset = sio.SubjectsDataset([subject], _Whitens())
    item, batch = dataset[0], next(iter(sio.SubjectsLoader(dataset)))
    assert list(batch) == list(item)
    for key in ("noise_covariance", "coil_unwhitener"):
        assert torch.equal(batch[key][0], item[key])
    assert torch.equal(batch["noise_covariance"][0], torch.eye(2, dtype=torch.complex64))
