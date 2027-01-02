"""``ComplementaryRepMasking``: the two masks keep their relation, and a draw repeats by seed."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")

from _sampling_stages import image, kspace
from spectramr_io.subjects.mri.complementary_rep_masking import PATTERNS

HALF = {"name": "partial_fourier", "fraction": 0.75, "side": "positive"}


def _masks(seed=0, file_id="a", shape=(2, 32, 64, 2), **kw):
    subject = sio.Subject(input=kspace(shape), file_id=file_id)
    out = sio.ComplementaryRepMasking(seed=seed, **kw)(subject)
    return out["mask"].data.bool(), out["loss_mask"].data.bool()


def test_the_modes_relate_the_masks():
    first, second = _masks(mode="same")
    assert torch.equal(first, second)
    first, second = _masks(mode="full_target")
    assert second.all() and not first.all()
    first, second = _masks(mode="complementary")
    assert (first | second).all()


def test_a_draw_repeats_by_seed_and_file():
    (first, _), (again, _) = _masks(seed=3), _masks(seed=3)
    assert torch.equal(first, again)
    assert not torch.equal(first, _masks(seed=4)[0])
    assert not torch.equal(first, _masks(seed=3, file_id="b")[0])


@pytest.mark.parametrize("pattern", PATTERNS)
def test_every_pattern_draws(pattern):
    partial = pattern == "partial_fourier"
    first, _ = _masks(
        pattern=HALF if partial else pattern, acceleration=1.0 if partial else 2.0, mode="same"
    )
    assert 0 < int(first.sum()) < first.numel()


@pytest.mark.parametrize(
    ("options", "said"),
    [
        ({"mode": "x"}, "unknown mode 'x'"),
        ({"acceleration": 0.5}, "acceleration"),
        ({"center_fraction": 1.0}, "center_fraction"),
        ({"pattern": "nope"}, "'nope' is not one of"),
        ({"pattern": "partial_fourier"}, "the block"),
        ({"pattern": HALF, "mode": "same"}, "acceleration 1"),
    ],
)
def test_a_bad_option_is_refused(options, said):
    with pytest.raises(ValueError, match=said):
        sio.ComplementaryRepMasking(**options)


def test_a_subject_without_a_file_id_is_refused():
    with pytest.raises(ValueError, match="file_id"):
        sio.ComplementaryRepMasking()(sio.Subject(input=image()))
