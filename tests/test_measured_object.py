"""A measured image as the object: replay identity, change of sequence and field, refusals, noise."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spectramr_io")

from _measured_helpers import KW, NAMES, N, error, image_of, labels, replay, spin_echo, truth
from spectramr_io.contrast_signal import Contrast, contrast_of
from spectramr_io.measured_labels import class_values, object_from_labels
from spectramr_io.measured_noise import add_missing_noise, missing_noise, present_noise
from spectramr_io.measured_object import object_from_image
from spectramr_io.patient_twin import PatientSpec, render_patient
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_twin import ScannerCondition, play, scan
from spectramr_io.sequence_library import write_sequence

T1W, T2W = (500.0, 18.4), (4000.0, 90.0)


def _image(seed=0):
    return torch.rand(N, N, generator=torch.Generator().manual_seed(seed)) * 100 + 10


def _labelled(image, seq, field_t=0.3, target=0.3, **extra):
    return object_from_labels(
        image, extra.pop("labels", labels()), label_names=NAMES, contrast=seq, field_t=field_t,
        target_field_t=target, **KW, **extra,
    )  # fmt: skip


def test_frozen_object_replays_the_image() -> None:
    seq, image = spin_echo(*T1W), _image()
    obj = object_from_image(image, contrast=seq, field_t=0.3, **KW)
    assert error(replay(seq, obj.maps, 0.3).abs() * obj.unit, image) < 2e-4
    assert not obj.ill_conditioned.any()
    assert obj.maps.record["input_resolution_mm"] == [7.0, 7.0, 5.0]


def test_phase_and_shading_come_back() -> None:
    seq, image = spin_echo(*T1W), _image()
    phase = torch.linspace(-2, 2, N).expand(N, N)
    shading = torch.linspace(0.5, 2.0, N).expand(N, N)
    obj = object_from_image(
        image * shading, contrast=seq, field_t=0.3, phase=phase, shading=shading, **KW
    )
    got = replay(seq, obj.maps, 0.3, coil_maps=obj.coil_maps()) * obj.unit
    assert error(got, torch.polar(image, phase)) < 5e-4
    with pytest.raises(ValueError, match="without a phase"):
        object_from_image(image, contrast=seq, field_t=0.3, **KW).coil_maps()


def test_finer_grid_adds_no_detail() -> None:
    seq, image = spin_echo(*T1W), _image()
    obj = object_from_image(image, contrast=seq, field_t=0.3, oversample=2, **KW)
    assert obj.maps.pd.shape == (2 * N, 2 * N)
    assert torch.equal(obj.maps.pd[::2, ::2], obj.maps.pd[1::2, 1::2])
    assert obj.maps.record["input_matrix"] == [N, N]
    # Repeated voxels have a wider aperture than the input's samples: a blur, not new detail.
    low = torch.full((N, N), 50.0)
    flat = object_from_image(low, contrast=seq, field_t=0.3, oversample=2, **KW)
    assert error(replay(seq, flat.maps, 0.3).abs() * flat.unit, low) < 2e-4


def test_frozen_object_refuses_another_sequence() -> None:
    seq, other = spin_echo(*T1W), spin_echo(*T2W)
    obj = object_from_image(_image(), contrast=seq, field_t=0.3, **KW)
    with pytest.raises(ValueError, match="frozen contrast"):
        scan(other, obj.maps, ScannerCondition(0.3, 1, coil_seed=None), noise_seed=None)
    with pytest.raises(ValueError, match="frozen contrast"):
        play(other, obj.maps, ScannerCondition(0.3, 1, coil_seed=None), matrix=(N, N),
             noise_seed=None)  # fmt: skip
    opted = object_from_image(_image(), contrast=seq, field_t=0.3, other_sequences="frozen", **KW)
    got = replay(other, opted.maps, 0.3).abs() * opted.unit
    # The same contrast: only one level for the whole image changes, with TE.
    scale = (got * _image()).sum() / (got * got).sum()
    assert error(got * scale, _image()) < 0.02
    with pytest.raises(ValueError, match="other_sequences"):
        object_from_image(_image(), contrast=seq, field_t=0.3, other_sequences="yes", **KW)
    with pytest.raises(ValueError, match="field_t"):
        replay(seq, obj.maps, 3.0)


def test_labelled_object_replays_the_image_and_flags_the_background() -> None:
    seq = spin_echo(*T1W)
    image = _image() * (labels() > 0)
    obj = _labelled(image, seq)
    ok = ~obj.ill_conditioned
    assert torch.equal(ok, labels() > 0)
    assert error(replay(seq, obj.maps, 0.3).abs() * obj.unit, image, ok) < 2e-4
    assert obj.maps.pd[~ok].abs().max() == 0


def test_the_labels_of_a_patient_with_a_tumour_are_known_at_every_field() -> None:
    own = render_patient(PatientSpec("brain", "tumour", 3), matrix=64, fov_mm=224.0, field_t=0.3)
    for name in ("oedema", "tumour_rim", "tumour_core", "cerebellum_brainstem"):
        here = own.labels == own.label_names.index(name)
        want = [float(getattr(own, k)[here].mean()) for k in ("t1_ms", "t2_ms", "pd", "adc")]
        got = class_values(name, 0.3)
        # Each patient has values of its own.
        close = 0.25 if name == "cerebellum_brainstem" else 0.12
        assert [got[k] for k in ("t1", "t2", "pd", "adc")] == pytest.approx(want, rel=close), name
    names = ("background", "white_matter", "cerebellum_brainstem", "oedema", "tumour_rim")
    shown = torch.zeros_like(own.labels)
    for i, name in enumerate(names[1:], 1):
        shown[own.labels == own.label_names.index(name)] = i
    image = torch.where(shown > 0, 50.0, 0.0)
    kw = {"field_t": 0.3, "target_field_t": 3.0, "fov_mm": (224.0, 224.0), "slice_mm": 5.0}
    seq = Contrast("spin_echo", tr_ms=500.0, te_ms=18.0)
    obj = object_from_labels(image, shown, label_names=names, contrast=seq, **kw).maps
    rim = shown == names.index("tumour_rim")
    assert float(obj.t1_ms[rim][0]) == pytest.approx(832.0 * 1.87)
    with pytest.raises(ValueError, match="no .* of 'stroke'"):
        class_values("stroke", 0.3)


def test_probabilities_replay_the_image() -> None:
    seq = spin_echo(*T1W)
    p = torch.nn.functional.one_hot(labels().long(), 4).movedim(-1, 0).float()
    p = torch.nn.functional.avg_pool2d(p, 3, 1, 1, count_include_pad=False)
    p = p / p.sum(0)
    image = _image() * (p[0] < 0.5)
    obj = _labelled(image, seq, labels=p)
    assert len(obj.maps.layers) == 3
    got = replay(seq, obj.maps, 0.3).abs() * obj.unit
    assert error(got, image, ~obj.ill_conditioned) < 2e-4


@pytest.mark.parametrize("target", [0.3, 3.0])
def test_new_sequence_and_field_match_the_known_maps(target) -> None:
    old, new = spin_echo(*T1W), spin_echo(*T2W)
    known = truth(0.3)
    image = replay(old, known, 0.3).abs()
    obj = _labelled(image, old, target=target)
    assert obj.maps.field_t == target
    want = replay(new, truth(target), target).abs()
    got = replay(new, obj.maps, target).abs() * obj.unit
    # ``unit`` is CSF's density, 1 in the known maps up to the readout's decay.
    assert error(got, want, ~obj.ill_conditioned) < 0.02


def test_nulled_signal_is_flagged_and_not_clamped() -> None:
    csf = 4300.0
    ir = Contrast("inversion_recovery", 30000, 10, ti_ms=csf * 0.6931)
    obj = _labelled(_image() * (labels() > 0), ir)
    assert obj.ill_conditioned[labels() == 3].all()
    assert obj.maps.pd[labels() == 3].abs().max() == 0
    filled = _labelled(_image() * (labels() > 0), ir, unresolved="tissue_pd")
    assert torch.equal(filled.ill_conditioned, obj.ill_conditioned)
    assert torch.allclose(filled.maps.pd[labels() == 3], torch.tensor(1.0))


@pytest.mark.parametrize(
    ("family", "options"),
    [
        ("inversion_recovery", {"tr_ms": 4000, "te_ms": 12, "ti_ms": 900}),
        ("fast_spin_echo", {"tr_ms": 5500, "te_ms": 96, "echo_train": 8, "echo_spacing_ms": 12}),
    ],
)
def test_engine_replay_of_an_inversion_and_an_echo_train(family, options) -> None:
    text = write_sequence(family, matrix=(N, N), dwell_us=4, **KW, **options)
    seq = read_pulseq(text.encode())
    protocol = Contrast(
        "inversion_recovery" if family == "inversion_recovery" else "spin_echo",
        options["tr_ms"], options["te_ms"], ti_ms=options.get("ti_ms"),
    )  # fmt: skip
    image = _image()
    obj = object_from_image(image, contrast=protocol, original=seq, field_t=0.3, **KW)
    out = play(seq, obj.maps, ScannerCondition(0.3, 1, coil_seed=None), matrix=(N, N),
               noise_seed=None)  # fmt: skip
    # One readout per line, samples in kx order; ky says which line it is.
    row = torch.as_tensor(out.k[::N, 1] * KW["fov_mm"][0] * 1e-3).round().long() + N // 2
    k = torch.zeros(N, N, dtype=torch.complex64)
    k[row] = out.signal[0].reshape(-1, N)
    assert error(image_of(k).abs() * obj.unit, image) < 0.05


def test_refusals() -> None:
    seq, image = spin_echo(*T1W), _image()
    with pytest.raises(ValueError, match="negative"):
        object_from_image(-image, contrast=seq, field_t=0.3, **KW)
    with pytest.raises(ValueError, match="oversample"):
        object_from_image(image, contrast=seq, field_t=0.3, oversample=0, **KW)
    with pytest.raises(ValueError, match="family"):
        Contrast("steady_state", 500, 20)
    with pytest.raises(ValueError, match="ti_ms"):
        Contrast("spin_echo", 500, 20, ti_ms=100)
    with pytest.raises(ValueError, match="unresolved"):
        _labelled(image, seq, unresolved="clamp")
    with pytest.raises(ValueError, match="tissue table"):
        object_from_labels(
            image, labels(), label_names=("background", "a", "b", "c"), contrast=seq,
            field_t=0.3, target_field_t=0.3, **KW,
        )  # fmt: skip
    with pytest.raises(ValueError, match="sum to 1"):
        _labelled(image, seq, labels=torch.ones(4, N, N))
    assert contrast_of(seq, 0.3).family == "spin_echo"


def test_noise_already_in_the_input_is_counted() -> None:
    seq = spin_echo(*T1W)
    obj = object_from_image(_image(), contrast=seq, field_t=0.3, noise_std=2.0, **KW)
    present = present_noise(obj)
    assert present == pytest.approx(2.0 / obj.unit, rel=1e-6)
    assert missing_noise(obj, present) == pytest.approx(0.0, abs=present * 1e-3)
    assert missing_noise(obj, 2 * present) == pytest.approx(3**0.5 * present, rel=1e-6)
    with pytest.raises(ValueError, match="already carries"):
        missing_noise(obj, 0.5 * present)
    clean = scan(seq, obj.maps, ScannerCondition(0.3, 1, coil_seed=None), noise_seed=None).kspace
    noisy = add_missing_noise(clean, obj, 2 * present, seed=3)
    measured = float((noisy - clean).real.std())
    assert measured == pytest.approx(3**0.5 * present, rel=0.1)
    with pytest.raises(ValueError, match="one coil"):
        add_missing_noise(clean.expand(2, -1, -1), obj, 2 * present, seed=3)
    silent = object_from_image(_image(), contrast=seq, field_t=0.3, **KW)
    with pytest.raises(ValueError, match="noise_std"):
        missing_noise(silent, 1.0)


def test_noise_grows_with_the_signal_of_a_weaker_original() -> None:
    old, new = spin_echo(*T1W), spin_echo(*T2W)
    image = replay(old, truth(0.3), 0.3).abs()
    obj = _labelled(image, old, noise_std=0.01)
    ratio = present_noise(obj, contrast_of(new, 0.3)) / present_noise(obj)
    assert ratio != pytest.approx(1.0, abs=0.05)


def test_noise_of_a_voxel_partly_background_is_that_of_its_signal() -> None:
    seq = spin_echo(*T1W)
    p = torch.zeros(4, N, N)
    p[0], p[1] = 0.25, 0.75
    obj = _labelled(_image(), seq, labels=p, noise_std=0.5)
    assert present_noise(obj) == pytest.approx(0.5 / obj.unit, rel=1e-4)


def test_effective_values_replace_the_table_at_one_field() -> None:
    seq, image = spin_echo(*T1W), _image()
    values = {n: {"t1_ms": 800.0, "t2_ms": 90.0} for n in NAMES if n != "background"}
    obj = _labelled(image, seq, tissue_values=values)
    assert set(obj.maps.t1_ms[obj.maps.pd > 0].tolist()) == {800.0}
    assert "effective" in obj.maps.record["assumed"][1]
    with pytest.raises(ValueError, match="one field|field_t only"):
        _labelled(image, seq, target=3.0, tissue_values=values)
    with pytest.raises(ValueError, match="exactly"):
        _labelled(image, seq, tissue_values=dict(list(values.items())[:1]))
