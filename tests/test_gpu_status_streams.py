"""The status record of a device that two streams report to. The consumer's stream may be far
behind the prefetcher's, so a clear queued on one must not reach what the other folded."""

from __future__ import annotations

import contextlib
import warnings

import pytest

pytest.importorskip("spectramr_io")
from spectramr_io import gpu

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
RESCALE = {"percentiles": (0.5, 99.5), "out_min_max": (0, 1), "in_min_max": None, "masked": False}


def _constant(name="flat"):
    """Folds a warning: the host rescales no constant image."""
    from spectramr_io import gpu_stage

    x = torch.full((1, 1, 6, 5, 4), 0.25, device="cuda")
    return gpu_stage.stage("RescaleIntensity", {"input": x, "file_id": [name]}, RESCALE)


def _bad(name="bad"):
    """Folds an error: a z-score of a constant image."""
    from spectramr_io import gpu_stage

    x = torch.full((1, 1, 6, 5, 4), 0.25, device="cuda")
    opts = {"masked": False, "zero_std": "refuse"}
    return gpu_stage.stage("ZNormalization", {"input": x, "file_id": [name]}, opts)


def _backlog():
    """About a second of work on the current stream."""
    a = torch.randn(4096, 4096, device="cuda")
    for _ in range(60):
        a = a @ a * 1e-4
    return a


@pytest.fixture(autouse=True)
def _clean():
    torch.cuda.synchronize()
    with warnings.catch_warnings(), contextlib.suppress(ValueError):
        warnings.simplefilter("ignore")
        gpu.check()
    yield
    torch.cuda.synchronize()


def test_a_late_clear_does_not_erase_the_other_streams_error():
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        _constant()
    side.synchronize()
    held = _backlog()
    with pytest.warns(RuntimeWarning, match="not possible"):
        gpu.check()
    assert not torch.cuda.current_stream().query(), "the consumer must still be behind"
    with torch.cuda.stream(side):
        _bad()
    side.synchronize()
    del held
    torch.cuda.synchronize()
    with torch.cuda.stream(side):  # the next copy is what a poll reads
        _constant("again")
    with pytest.raises(ValueError, match="bad"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gpu.check()


def test_a_warning_already_shown_is_not_shown_again():
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        _constant()
    side.synchronize()
    held = _backlog()
    with pytest.warns(RuntimeWarning):
        gpu.check()
    from spectramr_io import gpu_stage

    with torch.cuda.stream(side):
        x = torch.rand((1, 1, 6, 5, 4), device="cuda")
        gpu_stage.stage("RescaleIntensity", {"input": x, "file_id": ["fine"]}, RESCALE)
    side.synchronize()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gpu.check()
    del held


def test_a_result_checked_elsewhere_is_forgotten_on_its_own_stream():
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        first = _bad("first")
    side.synchronize()
    held = _backlog()
    with pytest.raises(ValueError, match="first"):
        first.check()
    with torch.cuda.stream(side):
        _bad("second")
    side.synchronize()
    with pytest.raises(ValueError, match="second"):
        gpu.check()
    del held


def test_errors_of_two_streams_are_raised_together_in_call_order():
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        _bad("one")
    _bad("two")
    with pytest.raises(ValueError, match="one.*two"):
        gpu.check()
    gpu.check()
