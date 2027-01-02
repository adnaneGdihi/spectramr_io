"""The torch datasets and the torchio-style API as a program without spectramr uses them."""

import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sio = pytest.importorskip("spectramr_io")

from spectramr_io import hooks


@pytest.fixture(autouse=True)
def _unseeded():
    yield
    sio.seed(None)


def _subject():
    data = torch.arange(1, 8 * 8 * 8 + 1, dtype=torch.float32).reshape(1, 8, 8, 8)
    label = (data > 256).to(torch.uint8)
    return sio.Subject(t1=sio.ScalarImage(tensor=data), seg=sio.LabelMap(tensor=label))


def test_the_layer_imports_no_spectramr():
    assert sio.Subject is sio.subjects.Subject
    assert not [m for m in sys.modules if m == "spectramr" or m.startswith("spectramr.")]


def test_a_random_transform_without_a_seed_raises():
    with pytest.raises(RuntimeError, match="draw_scope"):
        sio.RandomNoise(std=(0.5, 0.6))(_subject())


def test_seed_serves_direct_calls_and_each_call_draws_anew():
    noise = sio.RandomNoise(std=(0.5, 0.6))
    sio.seed(3)
    first, second = noise(_subject()).t1.data, noise(_subject()).t1.data
    assert not torch.equal(first, second)


def test_a_seeded_loader_is_the_same_at_any_worker_count():
    sio.seed(11)
    chain = sio.Compose([sio.RandomFlip(axes=(0, 1, 2)), sio.RandomNoise(std=0.1)])
    dataset = sio.SubjectsDataset([_subject() for _ in range(4)], transform=chain)
    passes = [
        torch.cat(
            [b["t1"]["data"] for b in sio.SubjectsLoader(dataset, batch_size=2, num_workers=n)]
        )
        for n in (0, 3)
    ]
    assert torch.equal(*passes)


def test_grid_sampling_reassembles_the_volume():
    subject = _subject()
    sampler = sio.GridSampler(subject, patch_size=4, patch_overlap=0)
    aggregator = sio.GridAggregator(sampler)
    for batch in sio.SubjectsLoader(sampler, batch_size=3):
        aggregator.add_batch(batch["t1"]["data"], batch["location"])
    assert torch.equal(aggregator.get_output_tensor(), subject.t1.data)


def test_queue_serves_seeded_patches():
    sio.seed(5)
    dataset = sio.SubjectsDataset([_subject() for _ in range(2)])
    queue = sio.Queue(dataset, max_length=4, samples_per_volume=2, sampler=sio.UniformSampler(4))
    shapes = [b["t1"]["data"].shape for b in sio.SubjectsLoader(queue, batch_size=2, num_workers=0)]
    assert shapes == [(2, 1, 4, 4, 4)] * 2


def test_nifti_images_round_trip(tmp_path):
    affine = np.diag([2.0, 3.0, 4.0, 1.0])
    image = sio.ScalarImage(tensor=_subject().t1.data, affine=affine)
    image.save(tmp_path / "a.nii.gz")
    back = sio.ScalarImage(tmp_path / "a.nii.gz")
    assert back.shape == (1, 8, 8, 8)  # from the header, before the voxels are read
    assert torch.equal(back.data, image.data)
    np.testing.assert_array_equal(back.affine, affine)


def test_a_host_plan_root_overrides_the_user_seed():
    sio.seed(1)
    hooks.register(plan_root=lambda: 99)
    try:
        assert hooks.plan_root() == 99
    finally:
        hooks.register(plan_root=lambda: None)
    assert hooks.plan_root() == 1
    with pytest.raises(ValueError, match="unknown"):
        hooks.register(plan_rot=lambda: 1)


def test_volume_and_slice_datasets(tmp_path):
    volumes = [np.full((n, 4, 5), n, np.float32) for n in (2, 3)]
    paths = []
    for i, volume in enumerate(volumes):
        paths.append(tmp_path / f"{i}.nii")
        sio.save(paths[-1], volume, affine=np.eye(4))
        sio.write_h5(str(tmp_path / f"{i}.h5"), {"k": volume})

    whole = sio.VolumeDataset(paths)
    assert len(whole) == 2 and torch.equal(whole[1]["image"], torch.from_numpy(volumes[1]))

    for files, options in ((paths, {}), ([tmp_path / f"{i}.h5" for i in range(2)], {"key": "k"})):
        slices = sio.SliceDataset(files, **options)
        assert len(slices) == 5
        assert torch.equal(slices[2]["image"], torch.from_numpy(volumes[1][0]))
        assert torch.equal(slices[-1]["image"], torch.from_numpy(volumes[1][2]))
        with pytest.raises(IndexError):
            slices[5]

    last = sio.SliceDataset(paths[:1], axis=-1)
    assert len(last) == 5 and last[0]["image"].shape == (2, 4)


def test_slice_dataset_refuses_what_it_cannot_probe(tmp_path):
    np.savez(tmp_path / "a.npz", a=np.zeros(3))
    with pytest.raises(ValueError, match="header"):
        sio.SliceDataset([tmp_path / "a.npz"])


@pytest.mark.parametrize("shape", [(21, 34, 19), (3, 21, 34, 19), (2, 2, 5, 6, 7)])
@pytest.mark.parametrize("dtype", ["uint8", "int16", "float32", "complex128"])
def test_c_contiguous_matches_numpy_on_file_ordered_volumes(shape, dtype):
    from spectramr_io.reorient import c_contiguous

    k = len(shape) - 3
    stored = shape[:k] + shape[k:][::-1]
    base = (np.arange(np.prod(shape)) % 251).astype(dtype).reshape(stored)
    x = base.transpose(*range(k), k + 2, k + 1, k)
    got = c_contiguous(x)
    assert got.flags.c_contiguous and got.shape == shape
    np.testing.assert_array_equal(got, x)
    np.testing.assert_array_equal(c_contiguous(x[..., ::2]), x[..., ::2])


def test_a_loader_worker_reorders_the_same_volume(tmp_path):
    volume = np.random.default_rng(0).random((70, 66, 68), dtype=np.float32)
    sio.save(str(tmp_path / "v.nii"), volume, affine=np.eye(4))
    data = sio.VolumeDataset([str(tmp_path / "v.nii")])
    for batch in torch.utils.data.DataLoader(data, num_workers=1):
        np.testing.assert_array_equal(batch["image"][0].numpy(), volume)


def test_saving_to_another_suffix_raises(tmp_path):
    with pytest.raises(ValueError, match="NIfTI"):
        _subject().t1.save(tmp_path / "x.png")
    assert not list(tmp_path.iterdir())
