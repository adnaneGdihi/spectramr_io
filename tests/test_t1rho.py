"""The spin-lock in closed form against the Bloch equations of its rotating frame, and scans that carry it."""

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io import sequence_library as sl
from spectramr_io import t1rho as tr
from spectramr_io.scanner_twin import play, scan
from spectramr_io.t1rho import SpinLock
from test_nuclei import DEVICES, PLAY, SCANNER, brain, echo


def cell(x):
    return torch.tensor([float(x)], dtype=torch.float64)


def bloch(lock, t1rho, t1, t2, offset, b1, steps=20_000):
    """The preparation in small steps of a 3 x 3 generator, relaxation along and across the effective field."""
    tip = math.pi / 2 * b1
    m = np.array([math.sin(tip), 0.0, math.cos(tip)])
    dt = lock.lock_ms * 1e-3 / steps
    signs = [1] if lock.kind == "simple" else [1, -1]
    for sign in signs:
        w = 2 * math.pi * np.array([sign * lock.lock_hz * b1, 0.0, offset])
        n = w / np.linalg.norm(w)
        cross = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        rate = (n[0] ** 2 / t1rho + n[2] ** 2 / t1) * 1e3
        a = cross - rate * np.outer(n, n) - 1e3 / t2 * (np.eye(3) - np.outer(n, n))
        rest = n * n[2] * 1e3 / t1
        # Runge-Kutta over the part of this sign.
        for _ in range(steps // len(signs)):
            f = lambda v: a @ v + rest  # noqa: E731
            k1 = f(m)
            k2 = f(m + dt / 2 * k1)
            k3 = f(m + dt / 2 * k2)
            m = m + dt / 6 * (k1 + 2 * k2 + 2 * k3 + f(m + dt * k3))
    return m[2] * math.cos(tip) + m[0] * math.sin(tip)


def test_on_resonance_it_is_one_exponential():
    for kind in tr.KINDS:
        got = tr.lock_weight(
            SpinLock(40.0, kind=kind), cell(70), cell(900), cell(60), cell(0), cell(1)
        )
        assert float(got) == pytest.approx(math.exp(-40 / 70), rel=1e-12)
    none = tr.lock_weight(SpinLock(0.0), cell(70), cell(900), cell(60), cell(200), cell(0.8))
    assert float(none) == pytest.approx(1.0)


@pytest.mark.parametrize("kind", sorted(tr.KINDS))
@pytest.mark.parametrize(("offset", "b1"), [(80.0, 1.0), (0.0, 0.85), (-150.0, 1.1), (900.0, 0.95)])
def test_errors_of_the_fields_follow_the_bloch_equations(kind, offset, b1):
    lock = SpinLock(17.3, kind=kind)
    got = float(tr.lock_weight(lock, cell(70), cell(900), cell(60), cell(offset), cell(b1)))
    assert got == pytest.approx(bloch(lock, 70, 900, 60, offset, b1), abs=1e-6)


def test_the_rotary_echo_undoes_an_error_of_b1():
    b1 = torch.linspace(0.8, 1.2, 41, dtype=torch.float64)
    spread = [
        float(
            tr.lock_weight(SpinLock(30.0, kind=k), cell(70), cell(900), cell(60), cell(0), b1).std()
        )
        for k in ("simple", "rotary_echo")
    ]
    assert spread[1] < 0.2 * spread[0]


@pytest.mark.parametrize("device", DEVICES)
def test_a_scan_carries_the_weight_of_its_tissue(device):
    """White matter alone: the ratio of two scans is the exponential of T1rho, and no lock at all is no change."""
    maps = brain(device)
    white = maps.labels == maps.label_names.index("white_matter")
    maps = replace(maps, pd=torch.where(white, maps.pd, 0.0))
    seq = sl.parsed_sequence("spin_echo", matrix=(32, 32), fov_mm=(224.0, 224.0), slice_mm=5.0, tr_ms=500.0, te_ms=20.0,
                             dwell_us=20.0)  # fmt: skip
    maps = replace(maps, slice_mm=5.0)
    plain = scan(seq, maps, SCANNER, noise_seed=None).kspace
    got = tr.locked(scan, seq, maps, SCANNER, SpinLock(50.0), noise_seed=None).kspace
    assert torch.allclose(got, plain * math.exp(-50 / 67.43), atol=1e-5 * float(plain.abs().max()))
    assert torch.equal(
        tr.locked(scan, seq, maps, SCANNER, SpinLock(0.0), noise_seed=None).kspace, plain
    )


def test_an_inverted_cell_is_played_with_its_sign():
    """A field off by half the lock turns the magnetisation over in part of the plane; both signs come out in one play."""
    maps, seq = brain(), echo()
    off = replace(SCANNER, b0_hz=torch.linspace(-600, 600, 64)[:, None].expand(64, 64).contiguous())
    lock = SpinLock(20.0)
    got = tr.locked(play, seq, maps, off, lock, noise_seed=None, matrix=(32, 32)).signal
    alive = maps.pd > 0
    t1rho, _ = tr._t1rho(maps, lock, {})
    ms = [torch.where(alive, x, 1.0) for x in (t1rho, maps.t1_ms, maps.t2_ms)]
    w = (
        tr.lock_weight(lock, *ms, off.b0_hz + maps.ppm * 42.577 * 3.0, torch.tensor(1.0)).float()
        * alive
    )
    assert float(w.min()) < -0.05
    parts = [
        play(seq, replace(maps, pd=maps.pd * p), off, **PLAY).signal
        for p in (w.clamp(min=0), (-w).clamp(min=0))
    ]
    assert torch.allclose(got, parts[0] - parts[1], atol=1e-5 * float(got.abs().max()))


def test_refusals_and_record():
    maps, seq = brain(), echo()

    def run(lock=None, m=maps, **k):
        return tr.locked(play, seq, m, SCANNER, lock or SpinLock(10.0), **PLAY, **k)

    body = pt.render_patient(
        pt.PatientSpec("brain", "stroke", 1), matrix=128, fov_mm=224.0, field_t=3.0
    )
    for make, match in (
        (lambda: run(SpinLock(10.0, 1000.0)), "white_matter .500 Hz at 3 T."),
        (lambda: run(m=body), "stroke"),
        (lambda: run(t1rho_ms={"cheese": 4.0}), "no tissue"),
        (lambda: run(t1rho_ms={"csf": 0.0}), "must be positive"),
        (lambda: SpinLock(10.0, kind="adiabatic"), "kind must be one of"),
        (lambda: SpinLock(-1.0), "lock_ms"),
    ):
        with pytest.raises(ValueError, match=match):
            make()
    given = dict.fromkeys(
        ("cortical_grey", "deep_grey", "white_matter", "cerebellum_brainstem"), 90.0
    )
    values, note = tr._t1rho(maps, SpinLock(10.0, 1000.0), given)
    assert note["white_matter"] == {"ms": 90.0, "status": "given"} and float(values.max()) >= 90.0
    for name, m in tr.T1RHO.items():
        assert m.doi and m.status in ("source", "derived", "assumption"), name
