"""Multiple sclerosis over years: onsets that go on, and a day that later days do not change."""

from __future__ import annotations

import pytest
from _patient import render

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.ms_course import PER_YEAR, YEAR, onsets
from spectramr_io.patient_course import course


def healthy(device="cpu"):
    return render(pt.PatientSpec("brain", "healthy", 0), matrix=112, oversample=1, device=device)


def test_new_lesions_come_every_year():
    late = [[day for day, _, _ in onsets(seed, 5 * YEAR)] for seed in range(40)]
    for days in late:
        per_year = [sum(k * YEAR <= d < (k + 1) * YEAR for d in days) for k in range(5)]
        assert all(PER_YEAR[0] <= n <= PER_YEAR[1] for n in per_year)
    mean = sum(map(len, late)) / 40 / 5
    assert mean == pytest.approx(sum(PER_YEAR) / 2, abs=0.4)


def test_a_longer_course_only_adds_lesions():
    long = onsets(3, 2000.0)
    assert onsets(3, 500.0) == [lesion for lesion in long if lesion[0] < 500]
    maps = healthy()
    alone = course(maps, [500], kind="multiple_sclerosis", seed=3)[0]
    first = course(maps, [500, 2000], kind="multiple_sclerosis", seed=3)[0]
    assert torch.equal(alone.t2_ms, first.t2_ms) and torch.equal(alone.labels, first.labels)


def test_lesions_enhance_after_the_first_year():
    maps = healthy()
    day = next(d for d, _, _ in onsets(2, 1500.0) if d > 800) + 14
    shown = course(maps, [day], kind="multiple_sclerosis", seed=2)[0]
    assert any(one["enhancing"] for one in shown.record["course"]["lesions"])
    assert (shown.labels == shown.label_names.index("ms_enhancing")).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matches_the_cpu():
    a, b = (
        course(healthy(d), [900], kind="multiple_sclerosis", seed=2)[0] for d in ("cpu", "cuda")
    )
    assert b.t2_ms.is_cuda
    assert float((a.labels != b.labels.cpu()).float().mean()) < 1e-3
