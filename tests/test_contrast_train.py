"""The fast spin echo of ``contrast_signal`` against the spin echo and the closed form's train."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spectramr_io")

from spectramr_io.contrast_signal import Contrast, signal
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_closed_echo import echo_amplitudes, read_echo_train
from spectramr_io.sequence_library import write_sequence

T1 = torch.tensor([400.0, 900.0, 4000.0], dtype=torch.float64)
T2 = torch.tensor([60.0, 120.0, 1500.0], dtype=torch.float64)


def test_one_echo_is_the_spin_echo() -> None:
    train = Contrast("fast_spin_echo", 3000, 40, etl=1, esp_ms=40)
    torch.testing.assert_close(
        signal(train, T1, T2), signal(Contrast("spin_echo", 3000, 40), T1, T2)
    )


def test_a_train_is_the_one_of_the_written_sequence() -> None:
    text = write_sequence(
        "fast_spin_echo", matrix=(32, 32), fov_mm=(224.0, 224.0), slice_mm=5.0, tr_ms=3000.0,
        te_ms=48.0, echo_train=8, echo_spacing_ms=12.0, dummies=3, refocus_deg=150.0,
    )  # fmt: skip
    a = read_echo_train(read_pulseq(text.encode()), 0.3, 5.0)
    a["first"] = 100  # the steady state, however few the file's dummy repetitions

    class Maps:
        pd = torch.ones(1, 3, dtype=torch.float64)
        t1_ms, t2_ms = T1[None], T2[None]

    want = echo_amplitudes(a, False, True)(0, Maps, torch.ones(1, 3, dtype=torch.float64))
    got = signal(Contrast("fast_spin_echo", 3000, 48, refocus_deg=150, etl=8, esp_ms=12), T1, T2)
    torch.testing.assert_close(got, want[3, 0].abs(), rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize(
    "bad",
    [
        {"family": "fast_spin_echo", "etl": 8},
        {"family": "fast_spin_echo", "etl": 2, "esp_ms": 12},
        {"family": "spin_echo", "etl": 8, "esp_ms": 12},
    ],
)
def test_refusals(bad: dict) -> None:
    with pytest.raises(ValueError, match="etl|echo of the train"):
        Contrast(tr_ms=3000, te_ms=48, **bad)
