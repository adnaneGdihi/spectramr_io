"""The pulse that turns the last echo of a fast spin echo back to z: played, in closed form and as a contrast."""

import dataclasses
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from _error_problems import blob_maps, relative
from _twin_helpers import uniform_maps
from spectramr_io.contrast_signal import Contrast, signal
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_closed_echo import read_echo_train
from spectramr_io.scanner_errors import Motion, ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_library import parsed_sequence, write_sequence

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
N, NZ, DUMMIES = 16, 4, 8
SLICE: Any = {
    "matrix": (N, N), "fov_mm": (224.0, 224.0), "slice_mm": 5.0, "tr_ms": 2000.0, "te_ms": 48.0,
    "echo_train": 8, "echo_spacing_ms": 12.0, "dummies": DUMMIES,
}  # fmt: skip
STACK: Any = {**SLICE, "slice_mm": 16.0, "partitions": NZ}
#: A fluid that reaches its steady state within the dummies.
FLUID, WHITE = (1500.0, 1000.0), (832.0, 79.6)


def scanner(**kw):
    return ScannerCondition(3.0, 1, coil_seed=None, **kw)


def centre(tissue, device="cpu", *, b1=1.0, method="cells", **kw):
    """The largest sample of a uniform object, which is that of the k-space centre."""
    maps = uniform_maps(N, N, t1=tissue[0], t2=tissue[1], adc=0.0)
    for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
        setattr(maps, name, getattr(maps, name).to(device))
    seq = parsed_sequence("fast_spin_echo", ideal_spoiling=True, **(SLICE | kw))
    out = play(seq, maps, scanner(b1_scale=b1), matrix=(N, N), noise_seed=None, method=method)
    return float(out.signal.abs().max())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["cells", "tissues"])
@pytest.mark.parametrize(("refocus", "bound"), [(180.0, 2e-3), (130.0, 1e-2)])
def test_a_played_pulse_restores_what_the_closed_form_says(device, method, refocus, bound):
    # Below 180 degrees some z magnetisation is left dephased, which the closed form drops.
    on, off = (
        centre(FLUID, device, method=method, restore=r, refocus_deg=refocus) for r in (True, False)
    )
    c = Contrast(
        "fast_spin_echo", 2000.0, 48.0, refocus_deg=refocus, etl=8, esp_ms=12.0, restore=True
    )
    t1, t2 = (torch.tensor([v]) for v in FLUID)
    want = float(signal(c, t1, t2) / signal(dataclasses.replace(c, restore=False), t1, t2))
    assert want > 1.25
    assert on / off == pytest.approx(want, rel=bound)


@pytest.mark.parametrize("device", DEVICES)
def test_a_slice_profile_weakens_the_pulse_and_keeps_it(device):
    maps = uniform_maps(N, N, t1=FLUID[0], t2=FLUID[1], adc=0.0)
    for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
        setattr(maps, name, getattr(maps, name).to(device))
    held = scanner(errors=ScannerErrors(slice_profile="bloch", slice_bins=9))
    level = {}
    for r in (True, False):
        seq = parsed_sequence("fast_spin_echo", ideal_spoiling=True, restore=r, **SLICE)
        out = play(seq, maps, held, matrix=(N, N), noise_seed=None)
        level[r] = float(out.signal.abs().max())
    assert 1.1 < level[True] / level[False] < 1.33


def test_white_matter_changes_little():
    assert centre(WHITE, restore=True) / centre(WHITE) == pytest.approx(1.0, abs=0.04)


def test_ideal_pulses_give_the_textbook_steady_state():
    # Mz = 1 - E1' + E1' Mxy with Mxy = Mz E2^n at the pulse, for refocusing that keeps no z.
    t1, t2, span, tr = 4.3, 2.0, 9 * 0.012, 2.0
    e1, e2 = (torch.tensor(-v).exp() for v in ((tr - span) / t1, span / t2))
    want = (1 - e1) / (1 - e1 * e2) * torch.tensor(-0.048 / t2).exp()
    c = Contrast("fast_spin_echo", 2000.0, 48.0, etl=8, esp_ms=12.0, restore=True)
    got = signal(c, torch.tensor([4300.0]), torch.tensor([2000.0]))
    assert float(got) == pytest.approx(float(want), rel=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "errors",
    [
        None,
        ScannerErrors(gradient_delay_us=(4.0, 0.0, 0.0)),
        "motion",
    ],
)
def test_the_closed_form_of_a_volume_is_the_play(device, errors):
    layers = []
    for i in range(NZ):
        m = blob_maps(N, d=(i * 0.004, 0.0), t1=1500.0 - 200.0 * i, t2=1000.0 - 200.0 * i)
        m.slice_mm = 4.0
        for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
            setattr(m, name, getattr(m, name).to(device))
        layers.append(m)
    seq = parsed_sequence("fast_spin_echo", **STACK, restore=True, ti_ms=600.0, ideal_spoiling=True)
    if errors == "motion":
        shots = DUMMIES + N * NZ // 8
        still = [(0.0, 0.0, 0.0)] * shots
        errors = ScannerErrors(motion=Motion([(1.0, 0.0, 0.0)] * shots, still))
    held = scanner(errors=errors, b1_scale=0.9)
    kw = {"matrix": (NZ, N, N), "slab_mm": 16.0, "noise_seed": None}
    want = play_volume(seq, layers, held, **kw).signal.cpu()
    assert relative(scan_volume(seq, layers, held, **kw).signal.cpu(), want) < 5e-3


def test_the_file_without_it_is_the_old_one_and_with_it_has_two_pulses_more_a_shot():
    assert write_sequence("fast_spin_echo", **SLICE, restore=False) == write_sequence(
        "fast_spin_echo", **SLICE
    )
    a = read_echo_train(parsed_sequence("fast_spin_echo", **SLICE, restore=True), 3.0, 5.0)
    assert a["restore"] == pytest.approx(90.0) and len(a["refocus"]) == 9 and len(a["b_echo"]) == 8


def test_a_last_pulse_of_the_wrong_phase_is_refused():
    text = write_sequence("fast_spin_echo", **SLICE, restore=True).split("[SIGNATURE]")[0]
    # The turning pulse with the phase of the excitation would invert what it should restore.
    rows = [r for r in text.splitlines() if r.endswith(" o")]
    assert len(rows) == 1
    wrong = rows[0].rsplit(" ", 2)[0] + " 0.0 o"
    seq = read_pulseq(text.replace(rows[0], wrong).encode())
    with pytest.raises(ValueError, match="back to z"):
        read_echo_train(seq, 3.0, 5.0)


@pytest.mark.parametrize("bad", [1, "yes", None])
def test_the_option_is_a_bool(bad):
    with pytest.raises(ValueError, match="restore"):
        write_sequence("fast_spin_echo", **SLICE, restore=bad)
    with pytest.raises(ValueError, match="restore"):
        Contrast("fast_spin_echo", 2000.0, 48.0, etl=8, esp_ms=12.0, restore=bad)


def test_only_a_train_takes_it():
    with pytest.raises(ValueError, match="fast_spin_echo"):
        Contrast("spin_echo", 2000.0, 48.0, restore=True)
