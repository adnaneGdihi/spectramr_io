"""The Dixon family: its echo times, and water and fat told apart from what the twin plays. SIMULATED data."""

import numpy as np
import pytest
import torch
from _family_helpers import FOV, N, T2, scan, tissue, written
from _twin_helpers import image
from spectramr_io.sequence_encoding import encode, played_images
from spectramr_io.sequence_multi_echo import FAT_PPM, dixon_echo_times

FAT_HZ = FAT_PPM * 42.577 * 3.0
OPTIONS = {"tr_ms": 30.0, "flip_deg": 20.0, "dwell_us": 8.0, "dummies": 40}
TIMES = {
    "flyback": dixon_echo_times(3.0, 2, earliest_ms=3.0)[:1] + (6.91,),
    "bipolar": dixon_echo_times(3.0, 3, earliest_ms=3.0),
}


def test_the_echo_times_turn_fat_by_half_a_turn_each():
    for field in (0.55, 1.5, 3.0):
        for echoes in (2, 3):
            times = np.array(dixon_echo_times(field, echoes, earliest_ms=2.0))
            turns = times * 1e-3 * abs(FAT_PPM) * 42.577 * field
            want = np.exp(2j * np.pi * turns)
            np.testing.assert_allclose(want, [-1, 1, -1][:echoes], atol=0.05)
            assert times[0] >= 2.0
    with pytest.raises(ValueError, match="echoes"):
        dixon_echo_times(3.0, 4)


@pytest.mark.parametrize("readout", ["flyback", "bipolar"])
def test_every_echo_is_read_at_its_time_and_fills_the_grid(readout):
    te = TIMES[readout]
    code = encode(written("dixon", te_ms=te, readout=readout, **OPTIONS))
    events = code.sequence.timeline()
    assert code.labels["ECO"].tolist() == list(range(len(te))) * N
    for event, want in zip(events[: len(te)], te, strict=True):
        middle = int(np.abs(event.k[:, 0]).argmin())
        got = (event.sample_times_s[middle] - event.t_excitation_s) * 1e3
        assert got == pytest.approx(want, abs=0.011)
    k = np.zeros((1, len(code.k)), np.complex64)
    for _, sampled in played_images(torch.from_numpy(k), code, (N, N), FOV, "ECO").values():
        assert sampled.all()


def test_echoes_turn_and_decay_as_the_chemical_shift_and_t2_say():
    te = TIMES["bipolar"]
    code, signal = scan("dixon", tissue(ppm=FAT_PPM), te_ms=te, readout="bipolar", **OPTIONS)
    echoes = played_images(signal, code, (N, N), FOV, "ECO")
    got = [complex(echoes[e][0][0, N // 2, N // 2]) for e in range(3)]
    for later in (1, 2):
        gap = (te[later] - te[0]) * 1e-3
        want = np.exp(-gap * 1e3 / T2 - 2j * np.pi * FAT_HZ * gap)
        assert got[later] / got[0] == pytest.approx(want, abs=0.03)


def test_two_echoes_separate_water_from_fat():
    maps = tissue()
    maps.pd[:] = 0.0
    maps.pd[8:16, 6:14] = 1.0  # water: rows 4 to 7, columns 3 to 6
    maps.pd[18:26, 18:26] = 0.7  # fat: rows and columns 9 to 12
    maps.ppm[18:26, 18:26] = FAT_PPM
    te = TIMES["flyback"]
    code, signal = scan("dixon", maps, te_ms=te, **OPTIONS)
    echoes = played_images(signal, code, (N, N), FOV, "ECO")
    against, along = (image(echoes[e][0][0].numpy()) for e in (0, 1))
    against = against * np.exp((te[0] - te[1]) / T2)
    phase = np.exp(-1j * np.angle(along))
    water, fat = (((along + s * against) * phase).real / 2 for s in (1, -1))
    assert water[5, 4] > 10 * abs(fat[5, 4]) and fat[10, 10] > 10 * abs(water[10, 10])


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"te_ms": (4.0,)}, "two or three"),
        ({"te_ms": (6.0, 4.0)}, "rising"),
        ({"te_ms": (4.0, 4.2)}, "te_ms"),
        ({"te_ms": (4.0, 7.0), "readout": "zigzag"}, "unknown readout 'zigzag'"),
    ],
)
def test_refusals(options, match):
    with pytest.raises(ValueError, match=match):
        written("dixon", **{**OPTIONS, **options})
