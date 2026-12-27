"""The measured-object builders on CUDA against the CPU."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spectramr_io")

from _measured_helpers import KW, NAMES, N, labels, replay, spin_echo
from spectramr_io import gpu
from spectramr_io.contrast_signal import Contrast, signal
from spectramr_io.measured_fit import fit_contrasts
from spectramr_io.measured_labels import object_from_labels
from spectramr_io.measured_noise import add_missing_noise
from spectramr_io.measured_object import object_from_image

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()), reason="needs the CUDA backend"
)


def _image():
    return torch.rand(N, N, generator=torch.Generator().manual_seed(0)) * 100 + 10


def _close(a, b, rel=1e-5):
    assert a.is_cuda
    assert float((a.cpu() - b).abs().max()) <= rel * float(b.abs().max())


def test_objects_and_their_replays_agree() -> None:
    seq = spin_echo(500.0, 18.4)
    made = {}
    for device in ("cpu", "cuda"):
        image = _image().to(device)
        made[device] = (
            object_from_image(image, contrast=seq, field_t=0.3, noise_std=1.0, **KW),
            object_from_labels(
                image,
                labels(device),
                label_names=NAMES,
                contrast=seq,
                field_t=0.3,
                target_field_t=3.0,
                **KW,
            ),
        )
    for host, dev in zip(made["cpu"], made["cuda"], strict=True):
        for name in ("t1_ms", "t2_ms", "pd", "adc"):
            _close(getattr(dev.maps, name), getattr(host.maps, name))
        assert torch.equal(dev.ill_conditioned.cpu(), host.ill_conditioned)
        _close(replay(seq, dev.maps, dev.maps.field_t), replay(seq, host.maps, host.maps.field_t))
    obj = made["cuda"][0]
    clean = torch.zeros(N, N, dtype=torch.complex64, device="cuda")
    noisy = add_missing_noise(clean, obj, 2.0 / obj.unit, seed=5)
    want = add_missing_noise(clean.cpu(), made["cpu"][0], 2.0 / obj.unit, seed=5)
    _close(noisy, want)


def test_fits_agree() -> None:
    protocols = [
        Contrast("spin_echo", 600, 15),
        Contrast("spin_echo", 2000, 15),
        Contrast("spin_echo", 5000, 100),
    ]
    t1 = torch.linspace(300, 1500, N, dtype=torch.float64).expand(N, N)
    t2 = torch.linspace(40, 200, N, dtype=torch.float64)[:, None].expand(N, N)
    images = [80 * signal(c, t1, t2) for c in protocols]
    fits = [
        fit_contrasts(
            [i.to(d) for i in images],
            protocols,
            field_t=0.3,
            noise_std=1e-3,
            unit=1.0,
            max_density=200.0,
            **KW,
        )
        for d in ("cpu", "cuda")
    ]
    ok = ~fits[0].undetermined
    assert ok.any()
    assert torch.equal(ok, ~fits[1].undetermined.cpu())
    for name in ("t1_ms", "t2_ms", "pd"):
        host, dev = getattr(fits[0].maps, name)[ok], getattr(fits[1].maps, name).cpu()[ok]
        assert float(((dev - host).abs() / host).max()) < 1e-4
