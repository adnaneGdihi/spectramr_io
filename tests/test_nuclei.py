"""Nuclei other than protons: one owner of the gyromagnetic ratio, and sodium through every engine."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gpu, nuclei
from spectramr_io import patient_twin as pt
from spectramr_io import sequence_library as sl
from spectramr_io import sodium as na
from spectramr_io.nuclei import GAMMA_MHZ_T, NUCLEI, PROTON, SODIUM
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_twin import ScannerCondition, play, scan
from spectramr_io.scanner_volume import play_volume

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
ROOT = Path(__file__).parents[1]
#: Written once in each language: the owners, and the sources a CUDA compiler reads.
OWNERS = {"python/spectramr_io/nuclei.py", "crates/spectramr_io/src/kernels/mod.rs"}


def brain(device="cpu", disease="healthy", matrix=32):
    spec = pt.PatientSpec("brain", disease, 1, tissue_cv=0.0)
    return pt.render_patient(spec, matrix=matrix, fov_mm=224.0, field_t=3.0, device=device)


def echo(**more: Any):
    options: dict[str, Any] = {"matrix": (32, 32), "fov_mm": (224.0, 224.0), "slice_mm": 10.0, "tr_ms": 60.0, "te_ms": 8.0,
               "flip_deg": 60.0, "dwell_us": 40.0, "dummies": 6}  # fmt: skip
    return sl.parsed_sequence("gradient_echo", **{**options, **more})


SCANNER = ScannerCondition(3.0, 1, coil_seed=None)
PLAY: Any = {"matrix": (32, 32), "noise_seed": None}


def test_the_proton_ratio_is_written_once():
    if not (ROOT / "crates").is_dir():
        pytest.skip("needs the sources")
    found = {}
    for path in [
        *ROOT.glob("python/**/*.py"),
        *ROOT.glob("crates/**/*.rs"),
        *ROOT.glob("crates/**/*.cu"),
    ]:
        for value in re.findall(r"(?<![\d.])42\.57\d*", path.read_text().replace("_", "")):
            found.setdefault(value, set()).add(str(path.relative_to(ROOT)))
    engine = {p for p in found["42.577"] if not p.endswith(".cu")}
    assert engine == OWNERS
    # The Pulseq and CODATA constants of a Rust module are its own reference's.
    assert set(found) == {"42.577", "42.576", "42.577478518"}
    assert GAMMA_MHZ_T == 42.577 and nuclei.GAMMA_HZ_PER_T == 42.576e6


def test_a_proton_is_left_alone():
    assert PROTON.scanner(SCANNER) is SCANNER
    assert PROTON.ratio == PROTON.strength == 1.0
    assert PROTON.limits() == {"max_grad_mt_m": 40.0, "max_slew_t_m_s": 150.0}


@pytest.mark.parametrize("name", [n for n in NUCLEI if n != "1H"])
def test_frequencies_signal_and_noise_follow_the_ratio(name):
    """Against protons: ppm to Hz and the concomitant field by the Larmor frequency, the signal over the noise as
    gamma^2 I (I + 1) B0 times the gain of the receiver at that frequency."""
    from spectramr_io import _native

    n = NUCLEI[name]
    maps = brain()
    b0 = torch.full_like(maps.pd, 37.0)
    seen = n.maps(replace(maps, b0_hz=b0), maps.pd * 0 + 1.0)
    on = n.scanner(replace(SCANNER, b0_hz=10.0))
    larmor = n.gamma_mhz_t * 3.0
    assert GAMMA_MHZ_T * seen.field_t == pytest.approx(larmor, rel=1e-12)
    assert float(seen.b0_hz.mean()) == pytest.approx(37.0 * n.gamma_mhz_t / GAMMA_MHZ_T)
    assert on.b0_hz == pytest.approx(10.0 * n.gamma_mhz_t / GAMMA_MHZ_T)
    # Curie magnetisation times the induction in the coil, over that of protons at the same frequency.
    curie = lambda g, spin, b: g**2 * spin * (spin + 1) * b  # noqa: E731
    want = curie(n.gamma_mhz_t, n.spin, 3.0) / curie(GAMMA_MHZ_T, 0.5, larmor / GAMMA_MHZ_T)
    assert float(seen.pd.mean()) == pytest.approx(want, rel=1e-6)
    assert on.snr0_at_3t == SCANNER.snr0_at_3t
    # Where the body makes the noise, the SNR of equal densities goes as gamma^3 B0 / gamma: gamma^2 I (I + 1).
    gain = _native.scanner_snr_gain(on.field_t, 0.0) / _native.scanner_snr_gain(3.0, 0.0)
    assert gain * n.strength == pytest.approx(
        (n.gamma_mhz_t / GAMMA_MHZ_T) ** 2 * n.spin * (n.spin + 1) / 0.75
    )


def test_the_gradients_of_a_sequence_are_those_of_the_nucleus():
    """40 mT/m drive 3.8 times less k-space with sodium: a readout that protons allow is refused."""
    limits = SODIUM.limits()
    fast: Any = {
        "dwell_us": 4.0,
        "te_ms": 12.0,
        "matrix": (32, 32),
        "fov_mm": (192.0, 192.0),
    }
    echo(**fast)
    with pytest.raises(ValueError, match="readout gradient"):
        echo(**{**fast, **limits})
    slow = echo(dwell_us=20.0, te_ms=12.0, **limits)
    peak = (
        np.abs(slow.gradients(duration_s=0.06)).max()
        * nuclei.GAMMA_HZ_PER_T
        / 1e6
        / SODIUM.gamma_mhz_t
    )
    assert 0.005 < peak <= 0.0402


@pytest.mark.parametrize("device", DEVICES)
def test_two_pools_decay_as_two_exponentials(device):
    """White matter alone, against a play of one pool of unit density with T2 = T1 = 25 ms."""
    maps = brain(device)
    white = maps.labels == maps.label_names.index("white_matter")
    maps = replace(maps, pd=torch.where(white, 1.0, 0.0))
    seen = na.VALUES["white_matter"]
    for te in (6.0, 20.0):
        seq = echo(te_ms=te, rf_spoil_deg=117.0, dummies=20, **SODIUM.limits())
        got = na.acquire_sodium(play, seq, maps, SCANNER, **PLAY).signal[0]
        one = play(seq, replace(maps, t1_ms=maps.t1_ms * 0 + seen.t1_ms, t2_ms=maps.t2_ms * 0 + seen.t1_ms, ppm=maps.ppm * 0,
                                adc=maps.adc * 0, r2_prime=None), SCANNER, **PLAY).signal[0]  # fmt: skip
        assert seen.t2_fast_ms is not None
        decay = 0.6 * math.exp(-te / seen.t2_fast_ms) + 0.4 * math.exp(-te / seen.t2_ms)
        level = seen.mm / nuclei.WATER_PROTONS_MM * SODIUM.strength
        i = int(one.abs().argmax())
        assert float(got[i].abs() / one[i].abs()) == pytest.approx(
            decay * level * math.exp(te / seen.t1_ms), rel=0.005
        )


def test_the_values_come_with_their_sources():
    for name, s in na.VALUES.items():
        assert s.status in ("source", "derived", "assumption") and s.doi and s.note, name
        assert s.t2_fast_ms is None or s.t2_fast_ms < s.t2_ms
    assert not set(na.VALUES) & set(na.EMPTY)
    fast, slow = na.sodium_pools(brain(disease="multiple_sclerosis", matrix=128))
    note = fast.record["sodium"]
    assert note["white_matter"]["mm"] == 38.15 and fast.record["nucleus"] == "23Na"
    csf = fast.labels == fast.label_names.index("csf")
    assert torch.allclose(fast.t2_ms[csf], slow.t2_ms[csf])
    total = (fast.pd + slow.pd)[csf].mean()
    assert float(total) == pytest.approx(145 / 110e3 * SODIUM.strength, rel=1e-5)


def test_the_noise_is_added_once_and_follows_its_seed():
    maps, seq = brain(), echo(**SODIUM.limits())
    run = lambda seed: na.acquire_sodium(play, seq, maps, SCANNER, matrix=(32, 32), noise_seed=seed)  # noqa: E731
    clean, a, b = run(None), run(3), run(3)
    assert torch.equal(a.signal, b.signal) and not torch.equal(a.signal, run(4).signal)
    std = (a.signal - clean.signal).real.std()
    assert float(std) == pytest.approx(float(np.mean(a.noise_std)), rel=0.1)


def test_correlated_coils_receive_both_pools_once():
    maps, seq = brain(), echo(**SODIUM.limits())
    scanner = replace(SCANNER, n_coils=2, coil_seed=1, noise_covariance=np.eye(2) * 0.5 + 0.5)
    clean, noisy = (na.acquire_sodium(play, seq, maps, scanner, matrix=(32, 32), noise_seed=s).signal for s in (None, 3))
    assert float(torch.corrcoef(noisy - clean).abs()[0, 1]) == pytest.approx(0.5, abs=0.1)


def test_a_spin_echo_scan_and_a_volume():
    limits: Any = SODIUM.limits()
    seq = sl.parsed_sequence("spin_echo", matrix=(32, 32), fov_mm=(224.0, 224.0), slice_mm=10.0, tr_ms=200.0,
                             te_ms=20.0, dwell_us=40.0, **limits)  # fmt: skip
    maps = replace(brain(), slice_mm=10.0)
    got = na.acquire_sodium(scan, seq, maps, SCANNER, noise_seed=None)
    parts = [
        scan(seq, m, SODIUM.scanner(SCANNER), noise_seed=None).kspace for m in na.sodium_pools(maps)
    ]
    assert torch.equal(got.kspace, parts[0] + parts[1])
    layers = render_volume(pt.PatientSpec("brain", "healthy", 1), matrix=16, fov_mm=224.0, slices=2, slice_mm=5.0,
                           field_t=3.0)  # fmt: skip
    some = echo(matrix=(16, 16), partitions=2, slice_mm=10.0, dummies=2, **SODIUM.limits())
    out = na.acquire_sodium(
        play_volume, some, layers, SCANNER, matrix=(2, 16, 16), slab_mm=10.0, noise_seed=None
    )
    assert float(out.signal.abs().max()) > 0


@pytest.mark.skipif(len(DEVICES) < 2, reason="no CUDA device")
def test_cuda_plays_the_same_sodium():
    seq = echo(**SODIUM.limits())
    a, b = (
        na.acquire_sodium(play, seq, brain(d), SCANNER, **PLAY).signal.cpu()
        for d in ("cpu", "cuda")
    )
    assert torch.allclose(a, b, atol=1e-4 * float(a.abs().max()))


def test_refusals():
    maps, body = (
        brain(),
        pt.render_patient(
            pt.PatientSpec("abdomen", "healthy", 1), matrix=32, fov_mm=340.0, field_t=3.0
        ),
    )
    from spectramr_io.fat_pulse import FatPulse
    from spectramr_io.scanner_errors import ScannerErrors

    for make, match in (
        (lambda: na.sodium_pools(body), "liver"),
        (lambda: na.sodium_pools(maps, concentrations={"x": 1.0}), "no tissue"),
        (lambda: na.sodium_pools(maps, concentrations={"csf": -1.0}), "not negative"),
        (lambda: na.sodium_pools(na.sodium_pools(maps)[0]), "already"),
        (
            lambda: SODIUM.scanner(
                replace(SCANNER, errors=ScannerErrors(fat_suppression=FatPulse()))
            ),
            "FatPulse",
        ),
        (lambda: play(echo(), na.sodium_pools(maps)[0], SCANNER, **PLAY), "field_t"),
    ):
        with pytest.raises(ValueError, match=match):
            make()
    given = dict.fromkeys(
        ("liver", "spleen", "renal_cortex", "renal_medulla", "bowel", "urine"), 30.0
    )
    given = {
        k: v for k, v in given.items() if bool((body.labels == body.label_names.index(k)).any())
    }
    assert float(na.sodium_pools(body, concentrations=given)[0].pd.max()) > 0
