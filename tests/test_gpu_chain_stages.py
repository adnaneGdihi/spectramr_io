"""Every device stage through ``run_chain`` against the host chain, two images over one buffer.

The host's collated output is the reference for every entry: data, dtype, affine, type and
metadata. So a stage whose host body changes metadata that its device plan leaves alone fails here,
as does one whose images share a buffer but not their draws. A stage with no case, and that no
device chain refuses, fails ``test_every_stage_has_a_case_or_is_refused``."""

from __future__ import annotations

import warnings

import pytest

pytest.importorskip("spectramr_io")
import _heads_cases as H
from spectramr_io import _native, gpu
from spectramr_io.transfer import to_device

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)
import test_stage_cuda_contract as C
from _device_parity import assert_bitwise, assert_close

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
B, IDS, ROOT = C.B, C.IDS, 13
#: The device's largest error, relative to the image's largest value.
TOL = 1e-3
#: Host stages a chain never holds: a dataset head runs each on options it computes per item.
DATASET_LEVEL = C.DATASET_LEVEL | {"UnitRange"}
#: Stages whose class is a Python step around the native one, which a chain refuses.
PYTHON_STEP = {"DigitalTwinDegradation", "Sim2RankDegradationTransform"}
#: Stages the host runs only when each image is declared to them: no second image is added.
ONE_IMAGE = {"OperatorConsistentAugmentation"}
#: Stages that refuse an image on a second grid, which the host moves on its own.
ONE_GRID = {"RandomAnisotropy", "_EnsureMinimumSpatialSize"}
#: No device plan yet; `run_chain` refuses each by name.
REFUSED = {
    "PhaseShiftTransform", "TemporalFlipTransform", "FrameDropoutTransform", "RandomMotionBlur",
}  # fmt: skip
PAIR = {"input": 0.5, "target": 1.5}
MINMAX = {
    "strategy": "minmax", "eps": 1e-8, "out_range": (0.0, 1.0), "percentile": None, "clamp": None,
    "min_scale": None, "source": "test", "zero_std": "add_eps", "magnitude": "owner_layouts",
}  # fmt: skip


def _project():
    import spectramr.data.plane.project as P

    return P


def _augment(name, *args):
    from spectramr.data.plane.project import intensity_augmentation as A

    return getattr(A, name)(*args)


#: The per-image stages: random ones draw each image's own values.
SINGLE = {
    "RandomNoise": lambda: T.RandomNoise(),
    "RandomGamma": lambda: T.RandomGamma(),
    "RandomBlur": lambda: T.RandomBlur(),
    "RandomBiasField": lambda: T.RandomBiasField(),
    "RandomGhosting": lambda: T.RandomGhosting(),
    "RandomSpike": lambda: T.RandomSpike(),
    "RandomFlip": lambda: T.RandomFlip(axes=(0, 1), flip_probability=0.7),
    "RandomRicianNoise": lambda: _augment("RandomRicianNoise", 0.05),
    "RandomBrightness": lambda: _augment("RandomBrightness", (0.8, 1.2)),
    "RandomContrast": lambda: _augment("RandomContrast", (0.8, 1.2)),
    "Noise": lambda: T.Noise(mean=0.0, std=PAIR, seed={"input": 1, "target": 2}),
    "Gamma": lambda: T.Gamma(PAIR),
    "Blur": lambda: T.Blur({k: (v, v, v) for k, v in PAIR.items()}),
    "BiasField": lambda: T.BiasField({k: [v, 0.1, 0.2, 0.3] for k, v in PAIR.items()}, order=1),
    "Ghosting": lambda: T.Ghosting(num_ghosts=3, axis=0, intensity=PAIR, restore=0.1),
    "Spike": lambda: T.Spike(
        {k: torch.tensor([[0.2, 0.1, 0.3]]) for k in PAIR}, intensity=PAIR
    ),
    "Flip": lambda: T.Flip((0,)),
    "Affine": lambda: T.Affine((1.1, 0.9, 1.0), (5, 0, 8), (1, 0, 0)),
    "RandomAffine": lambda: T.RandomAffine(0.1, 10, 2),
    "ElasticDeformation": lambda: T.ElasticDeformation(
        torch.rand((6, 5, 5, 3), generator=torch.Generator().manual_seed(2)).numpy() - 0.5,
        (0.5, 0.5, 0.5),
    ),
    "RandomElasticDeformation": lambda: T.RandomElasticDeformation(5, 0.5),
    "RandomAnisotropy": lambda: T.RandomAnisotropy(),
    "SyntheticLesionTransform": lambda: _project().SyntheticLesionTransform(
        n_lesions=2, run_seed=7
    ),
    "RescaleIntensity": lambda: T.RescaleIntensity((0, 1)),
    "ImageNormalizationTransform": lambda: C._shell("ImageNormalizationTransform", MINMAX),
    "StampAcquiredExtent": lambda: _project().StampAcquiredExtent(),
    "EnsureSpatialConsistency": lambda: _project().EnsureSpatialConsistency(),
    "_NoOpTransform": lambda: C._shell("_NoOpTransform", {}),
    "_SyncSubjectAttributes": lambda: C._shell("_SyncSubjectAttributes", {}),
}
NAMES = sorted(({*C.CASES} - DATASET_LEVEL) | {*SINGLE})


def _case(name):
    """The stage, its entries with ``target`` over the first image's buffer, the arrays, that image."""
    if name in SINGLE:
        c = 1 if name == "SyntheticLesionTransform" else 2
        x = torch.rand((B, c, 12, 10, 6), generator=torch.Generator().manual_seed(4)) + 0.05
        stage, entries, arrays, image = SINGLE[name](), {"input": x}, (), "input"
    else:
        stage, entries, _, arrays, image = C.CASES[name]()
        entries = dict(entries)
        if name == "ESPIRiTSensitivityTransform":  # random k-space leaves its eigenvectors undefined
            from test_stage_cuda_coil_combine_espirit import _espirit_input

            entries = {"kspace": _espirit_input(3, "c64", 1)}
        if image in arrays or image not in entries:
            image = next(k for k in entries if k not in arrays)
    twin = {} if name in ONE_IMAGE else {"target": entries[image]}
    return stage, {**entries, **twin}, arrays, image


def _gate_splits():
    """A pass in which a gate of 0.5 lets one of the two items through."""
    gate = T.Compose([_project().StampAcquiredExtent()], p=0.5)
    for n in range(64):
        passed = 0
        for sample in IDS:
            s = T.Subject(input=T.ScalarImage(tensor=torch.ones(1, 2, 2, 2)))
            with T.draw_scope(sample, pass_index=n, seed=ROOT):
                passed += "acquired_extent" in gate(s)
        if passed == 1:
            return n
    raise AssertionError("no pass splits the batch")


def _same(name, key, d, w):
    if isinstance(w, dict) and "data" in w:
        assert set(d) == set(w), (key, sorted(d), sorted(w))
        for field in set(w) - {"data"}:
            C._same(f"{key}.{field}", d[field], w[field], exact=field == "affine")
        d, w = d["data"], w["data"]
    else:
        C._same(key, d, w)
    if not torch.is_tensor(w):
        return
    assert (d.shape, d.dtype) == (w.shape, w.dtype), key
    if name in {*H.BITWISE, *H.TOLERANCE, *H.ATOL}:
        H.compare(name, key, d, w)
    elif w.is_floating_point() or w.is_complex():
        assert_close(d, w, TOL, key, fft_specials=True)
    else:
        assert_bitwise(d, w, key)


@GPU
def test_every_stage_has_a_case_or_is_refused():
    from spectramr_io import gpu_stage

    assert set(gpu_stage.stage_ops()) - {*NAMES} - DATASET_LEVEL == REFUSED


@GPU
@pytest.mark.parametrize("also", [None, "bare", "wide"])
@pytest.mark.parametrize("p", [1.0, 0.5])
@pytest.mark.parametrize("name", NAMES)
def test_a_stage_in_a_chain_gives_the_hosts_batch(name, p, also):
    """``also``: beside the case's images, a tensor of an image's rank that is none, or an image
    on another grid, which the device may refuse but not leave otherwise than the host."""
    from spectramr_io.gpu_chain import PlaneKey, chain_input, run_chain

    stage, entries, arrays, image = _case(name)
    if not isinstance(stage, T.Transform):
        pytest.skip("the case's host side is a function, not a stage")
    if also and p < 1:
        pytest.skip("the gate is covered without it")
    if also:
        x = entries[image]
        grid = [n * (1 if also == "bare" else 2) for n in x.shape[2:4]]
        shape = (B, 1 if also == "bare" else x.shape[1], *grid, *x.shape[4:])
        extra = torch.rand(shape, generator=torch.Generator().manual_seed(8)) + 0.05
        extra = extra.to(x.dtype) if also == "wide" and x.is_floating_point() else extra
        entries = {**entries, "extra": extra + 0j if also == "wide" and x.is_complex() else extra}
        arrays = (*arrays, "extra") if also == "bare" else arrays
    chain, n = T.Compose([stage], p=p), 0 if p == 1.0 else _gate_splits()
    stamps = H.STAMPS.get(name, [{}] * B)
    if any("slice_index" in s for s in stamps):  # a collated batch has it on every item
        stamps = [{"slice_index": 2, **s} for s in stamps]

    def subjects():
        return [C._subject(entries, arrays, k, name, stamps[k]) for k in range(B)]

    done, draws = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sample, s in zip(IDS, subjects(), strict=True):
            with T.draw_scope(sample, pass_index=n, seed=ROOT):
                try:
                    done.append(chain(s))
                except Exception as e:
                    if also != "wide":
                        raise
                    pytest.skip(f"the host refuses the second grid: {e}")
            draws.append(done[-1]._plane_next_draw())
        given = _native.plane_collate([dict(s) for s in subjects()])
        batch = chain_input(to_device(given, "cuda"), given)
        batch |= {k: given[k] for k in given if k in {x for s in stamps for x in s}}
        if "target" in entries and "target" not in arrays:
            batch["target"] = {**batch["target"], "data": batch[image]["data"]}
        key = PlaneKey(ROOT, n, IDS)
        if name in PYTHON_STEP:
            with pytest.raises(NotImplementedError, match="runs no Python step"):
                run_chain(chain, batch, key=key)
            return
        try:
            want = _native.plane_collate([dict(s) for s in done])
            uneven = {k for s in done for k in s} != set(done[0]) or set(done[0]) != set(done[1])
        except Exception:
            uneven = True
        if uneven:  # the host's own items no longer form a batch
            with pytest.raises(ValueError, match="only some items"):
                run_chain(chain, batch, key=key)
            return
        try:
            got = run_chain(chain, batch, key=key)
        except (NotImplementedError, ValueError):
            if also != "wide":
                raise
            assert name in ONE_GRID
            return
        gpu.check()
    assert name not in ONE_GRID or also != "wide"
    assert got.draws == draws
    assert set(got) == set(want), sorted(set(got) ^ set(want))
    for k, w in want.items():
        _same(name, k, got[k], w)


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_a_stage_without_a_device_plan_is_refused(name):
    """The refusals are the plan's, so a stage that gains one must gain a case above."""
    build = {
        "PhaseShiftTransform": lambda: _project().PhaseShiftTransform(2),
        "TemporalFlipTransform": lambda: _project().TemporalFlipTransform(),
        "FrameDropoutTransform": lambda: _project().FrameDropoutTransform(0.4),
        "RandomMotionBlur": lambda: _augment("RandomMotionBlur", 0.5, 3),
    }
    stage = build[name]()
    with pytest.raises(NotImplementedError, match="has no place in a device chain"):
        _native.ChainCursor(T.Compose([stage]), ROOT, 0, IDS, [0] * B)
