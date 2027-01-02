"""``sio`` transforms and ``SubjectsLoader(device=...)`` on a CUDA device against the same calls on
the CPU, by the public names alone."""

from __future__ import annotations

import numpy as np
import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _device_parity import assert_bitwise, assert_close
from spectramr_io import gpu

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
SHAPE = (1, 20, 24, 16)
RANDOM = [
    "RandomFlip", "RandomNoise", "RandomGamma", "RandomBlur", "RandomBiasField", "RandomAffine",
    "RandomElasticDeformation", "RandomGhosting", "RandomSpike", "RandomAnisotropy",
]  # fmt: skip


def _subject(seed=0, shape=SHAPE, **extra):
    g = torch.Generator().manual_seed(seed)
    data = torch.rand(shape, generator=g) + 0.05
    affine = torch.diag(torch.tensor([2.0, 1.0, 3.0, 1.0], dtype=torch.float64))
    return sio.Subject(
        t1=sio.ScalarImage(tensor=data, affine=affine, site="a"),
        seg=sio.LabelMap(tensor=(data > 0.5).float(), affine=affine),
        name=f"s{seed}",
        age=40 + seed,
        **extra,
    )


def _same(got, want, tol=2e-5):
    assert got.is_cuda and got.shape == want.shape and got.dtype == want.dtype
    if tol:
        assert_close(got, want, tol, fft_specials=True)
    else:
        assert_bitwise(got, want)


def _both(transform, subject):
    with sio.draw_scope("x", pass_index=2, seed=5):
        want = transform(subject)
    with sio.draw_scope("x", pass_index=2, seed=5):
        got = transform(subject.to("cuda"))
    return got, want


@GPU
@pytest.mark.parametrize("name", RANDOM)
def test_a_random_transform_draws_and_computes_what_the_cpu_does(name):
    got, want = _both(getattr(sio, name)(), _subject())
    for key in ("t1", "seg"):
        _same(got[key].data, want[key].data)
        assert (got[key].affine == want[key].affine).all()
        assert type(got[key]) is type(want[key])
    assert (got["name"], got["age"], got["t1"]["site"]) == ("s0", 40, "a")
    assert got._plane_draws == want._plane_draws


@GPU
def test_a_pipeline_with_gates_and_a_choice():
    chain = sio.Compose(
        [
            sio.CropOrPad((16, 20, 12)),
            sio.OneOf({sio.RandomNoise(): 0.5, sio.RandomGamma(): 0.5}, p=0.8),
            sio.RandomBlur(p=0.5),
            sio.ZNormalization(),
        ]
    )
    got, want = _both(chain, _subject())
    _same(got["t1"].data, want["t1"].data)
    _same(got["seg"].data, want["seg"].data, 0.0)


@GPU
def test_the_input_is_left_alone_and_shares_no_buffer():
    subject = _subject().to("cuda")
    before = subject["t1"].data.clone()
    with sio.draw_scope("x", seed=1):
        out = sio.RandomNoise(std=(0.1, 0.2))(subject)
    assert torch.equal(subject["t1"].data, before)
    assert out["seg"].data.data_ptr() != subject["seg"].data.data_ptr()


@GPU
def test_an_image_and_a_tensor_come_back_as_their_kind():
    data = _subject()["t1"].data
    want = sio.ZNormalization()(data)
    got = sio.ZNormalization()(data.cuda())
    assert isinstance(got, torch.Tensor)
    _same(got, want)
    image = sio.ZNormalization()(sio.ScalarImage(tensor=data.cuda()))
    assert isinstance(image, sio.ScalarImage)
    _same(image.data, want)


@GPU
def test_a_random_transform_without_a_seed_raises_as_on_the_cpu():
    sio.seed(None)
    for device in ("cpu", "cuda"):
        with pytest.raises(RuntimeError, match=r"spectramr_io\.(seed|draw_scope)"):
            sio.RandomNoise()(_subject().to(device))


@GPU
def test_bad_data_and_host_only_steps_raise():
    flat = sio.Subject(t1=sio.ScalarImage(tensor=torch.ones(SHAPE)))
    for device in ("cpu", "cuda"):
        with pytest.raises((RuntimeError, ValueError)):
            sio.ZNormalization()(flat.to(device))
    with pytest.raises(NotImplementedError, match="Lambda"):
        sio.Lambda(lambda x: x + 1)(_subject().to("cuda"))
    mixed = _subject()
    mixed["t1"] = mixed["t1"].to("cuda")
    with pytest.raises(ValueError, match="one device"):
        sio.ZNormalization()(mixed)


@GPU
def test_the_history_of_a_device_call_refuses_to_be_replayed():
    got, want = _both(sio.RandomGamma(), _subject())
    assert len(want.history) == 1
    with pytest.raises(RuntimeError, match="no parameters to replay"):
        got.get_applied_transforms()


def _loaders(subjects, transform, **kwargs):
    for device in (None, "cuda"):
        data = sio.SubjectsDataset(subjects, transform=transform)
        yield sio.SubjectsLoader(data, device=device, **kwargs)


def _passes(loader, n=2):
    sio.seed(11)
    try:
        return [b for _ in range(n) for b in loader]
    finally:
        sio.seed(None)


@GPU
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("gate", [1.0, 0.5])
def test_the_device_loader_serves_the_cpu_loaders_batches(workers, gate):
    chain = sio.Compose([sio.RandomFlip(axes=(0, 1)), sio.RandomAffine(p=gate), sio.RandomNoise()])
    cpu, device = _loaders(
        [_subject(k) for k in range(5)], chain, batch_size=2, shuffle=True, num_workers=workers
    )
    want, got = _passes(cpu), _passes(device)
    assert len(got) == len(want) == 6
    for g, w in zip(got, want, strict=True):
        assert list(g) == list(w)
        assert list(g["name"]) == list(w["name"])
        assert torch.equal(g["age"].cpu(), w["age"])
        for key in ("t1", "seg"):
            _same(g[key]["data"], w[key]["data"])
            assert (g[key]["affine"] == w[key]["affine"]).all()


@GPU
def test_subjects_of_different_sizes_are_stacked_after_the_transform():
    subjects = [_subject(0), _subject(1, (1, 28, 18, 16)), _subject(2)]
    cpu, device = _loaders(subjects, sio.CropOrPad((16, 16, 16)), batch_size=3)
    (want,), (got,) = _passes(cpu, 1), _passes(device, 1)
    _same(got["t1"]["data"], want["t1"]["data"], 0.0)
    assert (got["t1"]["affine"] == want["t1"]["affine"]).all()
    _, device = _loaders(subjects, None, batch_size=3)
    with pytest.raises(RuntimeError, match="CropOrPad"):
        _passes(device, 1)


@GPU
def test_a_bad_subject_raises_with_its_own_batch():
    subjects = [_subject(0), sio.Subject(dict(_subject(1)))]
    subjects[1]["t1"] = sio.ScalarImage(tensor=torch.ones(SHAPE))
    _, device = _loaders(subjects, sio.ZNormalization(), batch_size=1)
    live = iter(device)
    assert next(live)["t1"]["data"].is_cuda
    with pytest.raises(ValueError):
        next(live)


@GPU
def test_the_device_loader_refuses_what_it_does_not_serve():
    subjects = [_subject()]
    with pytest.raises(NotImplementedError, match="CUDA form"):
        list(_loaders(subjects, lambda s: s))
    data = sio.SubjectsDataset(subjects)
    with pytest.raises(NotImplementedError, match="collate_fn"):
        sio.SubjectsLoader(data, collate_fn=list, device="cuda")
    sio.seed(0)
    queue = sio.Queue(data, max_length=2, samples_per_volume=1, sampler=sio.UniformSampler(8))
    with pytest.raises(NotImplementedError, match="Queue"):
        sio.SubjectsLoader(queue, device="cuda")
    sio.seed(None)


def test_the_cpu_is_the_default_and_other_devices_raise():
    data = sio.SubjectsDataset([_subject()])
    for device in (None, "cpu"):
        (batch,) = sio.SubjectsLoader(data, device=device)
        assert batch["t1"]["data"].device.type == "cpu"
    with pytest.raises(NotImplementedError, match="no meta backend"):
        sio.SubjectsLoader(data, device="meta")


def _from_file(tmp_path):
    path = str(tmp_path / "t1.nii.gz")
    sio.save(path, _subject()["t1"].data[0].numpy(), affine=np.diag([2.0, 1.0, 3.0, 1.0]))
    return sio.Subject(t1=sio.ScalarImage(path))


def test_to_reads_a_lazy_image_with_its_affine(tmp_path):
    moved = _from_file(tmp_path).to("cpu")
    assert moved["t1"]["affine"].diagonal().tolist() == [2.0, 1.0, 3.0, 1.0]


@GPU
def test_an_image_read_from_a_file_runs_on_the_device(tmp_path):
    got, want = _both(sio.RandomAffine(), _from_file(tmp_path))
    _same(got["t1"].data, want["t1"].data)
    assert (got["t1"].affine == want["t1"].affine).all()
    assert got["t1"].path == want["t1"].path


@GPU
def test_images_over_one_buffer_still_share_it_on_the_device():
    data = _subject()["t1"].data
    subject = sio.Subject(a=sio.ScalarImage(tensor=data), b=sio.ScalarImage(tensor=data))
    moved = subject.to("cuda")
    assert moved["a"].data.data_ptr() == moved["b"].data.data_ptr()


@GPU
def test_passes_reuse_the_side_stream_and_its_memory():
    from spectramr_io.subjects import device_loader

    _, device = _loaders([_subject(k) for k in range(4)], sio.RandomNoise(), batch_size=2)
    _passes(device, 2)
    sio.seed(1)
    next(iter(device))  # a pass left early gives its stream back too
    sio.seed(None)
    assert len(device_loader._IDLE[device.device]) == 1


@GPU
def test_a_loader_with_a_host_chain_and_a_device_raises():
    loader = sio.SubjectsLoader(sio.SubjectsDataset([_subject()]), device="cuda")
    loader.device_chain = object()
    for serve in (iter, type(loader).device_pass):
        with pytest.raises(ValueError, match="not both"):
            next(iter(serve(loader)))


def test_to_copies_and_keeps_the_fields():
    subject = _subject()
    moved = subject.to("cpu")
    assert moved["t1"] is not subject["t1"]
    assert torch.equal(moved["t1"].data, subject["t1"].data)
    assert (moved["t1"]["site"], moved["name"], moved.age) == ("a", "s0", 40)
