"""T1, T2 and density from several contrasts: determinability, recovery, ambiguity, refusals."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spectramr_io")

from _measured_helpers import KW
from spectramr_io.contrast_signal import Contrast, signal
from spectramr_io.measured_fit import determinable, fit_contrasts

#: Two echo times at a short and a long TR: T1, T2 and density, each once.
SPIN = [
    Contrast("spin_echo", 600, 15),
    Contrast("spin_echo", 2000, 15),
    Contrast("spin_echo", 5000, 100),
    Contrast("spin_echo", 5000, 40),
]
RANGES = {"t1_ms": (200.0, 2500.0), "t2_ms": (20.0, 400.0)}


def _case(protocols, noise=0.0, n=24):
    g = torch.Generator().manual_seed(1)
    u = lambda lo, hi: torch.rand(n, n, generator=g, dtype=torch.float64) * (hi - lo) + lo  # noqa: E731
    t1, t2, rho = u(300, 1500), u(40, 200), u(50, 100)
    images = [rho * signal(c, t1, t2) for c in protocols]
    images = [
        (i + noise * torch.randn(n, n, generator=g, dtype=torch.float64)).abs() for i in images
    ]
    return images, {"t1_ms": t1, "t2_ms": t2, "pd": rho}


def _fit(images, protocols, noise, **extra):
    return fit_contrasts(
        images, protocols, field_t=0.3, noise_std=noise, unit=1.0, ranges=RANGES,
        max_density=200.0, **KW, **extra,
    )  # fmt: skip


def _relative(fit, known, name):
    value = getattr(fit.maps, name).double()
    return ((value - known[name]).abs() / known[name])[~fit.undetermined]


def test_determinable_parameters() -> None:
    assert determinable(SPIN, 0.3) == {"t1_ms": True, "t2_ms": True, "pd": True}
    echoes = [Contrast("gradient_echo", 3000, t, flip_deg=60) for t in (10, 60)]
    assert determinable(echoes, 0.3) == {"t1_ms": False, "t2_ms": True, "pd": False}
    assert not any(determinable(SPIN[:1], 0.3).values())
    assert determinable(echoes, 0.3, ("t1_ms",)) == {"t1_ms": False, "t2_ms": True, "pd": True}


def test_recovery_without_noise() -> None:
    images, known = _case(SPIN)
    fit = _fit(images, SPIN, 1e-4)
    assert float(fit.undetermined.double().mean()) < 0.02
    for name in ("t1_ms", "t2_ms", "pd"):
        assert float(_relative(fit, known, name).max()) < 1e-4


def test_recovery_with_noise_is_within_the_bound() -> None:
    images, known = _case(SPIN, noise=0.3)
    fit = _fit(images, SPIN, 0.3)
    ok = ~fit.undetermined
    assert float(ok.double().mean()) > 0.9
    assert float(_relative(fit, known, "t2_ms").median()) < 0.03
    pulls = (fit.maps.t2_ms.double() - known["t2_ms"]) / fit.t2_std_ms
    assert 0.7 < float(pulls[ok].pow(2).median().sqrt()) / 0.6745 < 1.4
    assert torch.isinf(fit.t2_std_ms[~ok]).all()


def test_two_contrasts_with_an_assumed_parameter() -> None:
    images, known = _case(SPIN[::2])
    fit = _fit(images, SPIN[::2], 1e-4, assume={"t1_ms": known["t1_ms"]})
    assert float(_relative(fit, known, "t2_ms").max()) < 1e-4
    assert torch.isnan(fit.t1_std_ms).all()
    assert torch.equal(fit.maps.t1_ms, known["t1_ms"].float())


def test_a_second_solution_is_flagged() -> None:
    three = [
        Contrast("spin_echo", 500, 18.4),
        Contrast("spin_echo", 5500, 128),
        Contrast("inversion_recovery", 7500, 98, ti_ms=1655),
    ]
    t1 = torch.tensor([[1340.5, 4300.0]], dtype=torch.float64)
    t2 = torch.tensor([[140.0, 1791.0]], dtype=torch.float64)
    images = [100 * signal(c, t1, t2) for c in three]
    fit = fit_contrasts(images, three, field_t=0.3, noise_std=1e-4, unit=1.0, **KW)
    assert bool(fit.ambiguous[0, 0]) and bool(fit.undetermined[0, 0])


def test_dead_voxels_are_undetermined() -> None:
    images, _ = _case(SPIN)
    for image in images:
        image[:4] = 0
    fit = _fit(images, SPIN, 1e-4)
    assert fit.undetermined[:4].all() and fit.maps.pd[:4].abs().max() == 0


def test_refusals() -> None:
    images, _ = _case(SPIN)
    with pytest.raises(ValueError, match="determine none"):
        _fit(images[:1], SPIN[:1], 1.0)
    with pytest.raises(ValueError, match=r"do not determine \['t1_ms'"):
        echoes = [Contrast("gradient_echo", 3000, t, flip_deg=60) for t in (10, 60)]
        _fit(images[:2], echoes, 1.0)
    with pytest.raises(ValueError, match="only t1_ms and t2_ms"):
        _fit(images, SPIN, 1.0, assume={"pd": 1.0})
    with pytest.raises(ValueError, match="noise_std"):
        _fit(images, SPIN, 0.0)
    with pytest.raises(ValueError, match="images and"):
        _fit(images[:2], SPIN, 1.0)
    with pytest.raises(ValueError, match="diffusion"):
        determinable([Contrast("spin_echo", 3000, 80, b_value=800)], 0.3)
    with pytest.raises(ValueError, match="ranges"):
        fit_contrasts(images, SPIN, field_t=0.3, noise_std=1.0, ranges={"t3_ms": (1, 2)}, **KW)


def test_data_the_model_cannot_explain_are_undetermined() -> None:
    images, known = _case(SPIN[::2])
    wrong = known["t1_ms"].clone()
    images[1] = images[1] * 20  # more signal at the long TE than any T2 in range allows
    fit = _fit(images, SPIN[::2], 1e-2, assume={"t1_ms": wrong})
    assert fit.undetermined.all()


#: A long TE spin echo and an inversion recovery: T2 and density with T1 assumed, no spare.
TWO = [
    Contrast("spin_echo", 5500, 128),
    Contrast("inversion_recovery", 7500, 98, ti_ms=1655),
]


@pytest.mark.parametrize("wrong", [900.0, 2200.0])
def test_a_wrong_assumption_without_a_spare_image_is_never_checked(wrong: float) -> None:
    t1, t2 = (torch.full((4, 4), v, dtype=torch.float64) for v in (600.0, 90.0))
    images = [signal(c, t1, t2) for c in TWO]  # a density of 1
    fit = fit_contrasts(
        images, TWO, field_t=0.3, noise_std=1e-4, unit=1.0, assume={"t1_ms": wrong}, **KW
    )
    assert not fit.checked.any() and fit.maps.record["checkable"] is False
    ok = ~fit.undetermined
    assert not (ok & (fit.maps.pd > 2.0)).any()
    assert not (ok & (fit.maps.t2_ms < 20.0)).any()
    if wrong == 2200.0:  # near the inversion's null: the density would be a division by nothing
        assert fit.undetermined.all()


def test_a_spare_image_is_marked_checked() -> None:
    images, _ = _case(SPIN)
    fit = _fit(images, SPIN, 1e-4)
    assert torch.equal(fit.checked, ~fit.undetermined)


def test_an_implausible_density_is_undetermined() -> None:
    images, _ = _case(SPIN)
    fit = fit_contrasts(
        images, SPIN, field_t=0.3, noise_std=1e-4, unit=1.0, ranges=RANGES, **KW
    )  # densities of 50 to 100 where 1 is given as CSF's
    assert fit.undetermined.all() and not fit.checked.any()
