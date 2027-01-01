"""``gpu_chain.run_chain``: a plane ``Compose`` tree on a device batch against the host chain on
each item: outputs within each stage's device bound, the same draw counters and host metadata."""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io")
from spectramr_io import _native, gpu
from spectramr_io.transfer import to_device

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)
from _device_parity import assert_bitwise, assert_close

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
ROOT, PASS, B = 13, 2, 6
SAMPLES = [f"s{k}" for k in range(B)]
COUNTERS = [0, 3, 1, 7, 2, 5]
if gpu.available():
    from spectramr_io.gpu_chain import PlaneKey, UnevenBatchError, chain_input, run_chain


def _items(shape=(2, 18, 16, 6), label=torch.float32):
    g = torch.Generator().manual_seed(5)
    affine = torch.diag(torch.tensor([2.0, 1.0, 3.0, 1.0], dtype=torch.float64))
    out = []
    for k in range(B):
        data = torch.rand((2, *shape), generator=g) + 0.05
        out.append(
            T.Subject(
                input=T.ScalarImage(tensor=data[0], affine=affine),
                target=T.ScalarImage(tensor=data[1][:1], affine=affine),
                seg=T.LabelMap(tensor=(data[1][:1] > 0.5).to(label), affine=affine),
                file_id=f"f{k}",
                slice_index=k,
            )
        )
    return out


def _host(chain, items):
    done, draws = [], []
    for s, sample, start in zip(items, SAMPLES, COUNTERS, strict=True):
        for _ in range(start):
            s._plane_next_draw()
        with T.draw_scope(sample, pass_index=PASS, seed=ROOT):
            done.append(chain(s))
        draws.append(done[-1]._plane_next_draw())
    return done, draws


def _moved(items):
    """The host collate's batch moved to the device, its metadata kept on the host."""
    batch = _native.plane_collate([dict(s) for s in items])
    return chain_input(to_device(batch, "cuda"), batch)


def _key():
    return PlaneKey(ROOT, PASS, SAMPLES, COUNTERS)


def _compare(chain, tol, items=None):
    items = items or _items()
    batch = _moved(items)
    got = run_chain(chain, batch, key=_key())
    gpu.check()
    done, draws = _host(chain, items)
    want = _native.plane_collate([dict(s) for s in done])
    assert set(got) == set(want)
    assert got.draws == draws
    for k, w in want.items():
        if isinstance(w, dict):
            assert type(got[k]["affine"]) is type(w["affine"]), k
            assert (got[k]["affine"] == w["affine"]).all(), k
            assert list(got[k]["type"]) == list(w["type"]), k
            g, w = got[k]["data"], w["data"]
            assert g.is_cuda and g.shape == w.shape and g.dtype == w.dtype, k
            if tol and w.is_floating_point():
                assert_close(g, w, tol, k, fft_specials=True)
            else:
                assert_bitwise(g, w, k)
        elif torch.is_tensor(w):
            assert torch.equal(got[k].cpu(), w), k
        else:
            assert list(got[k]) == list(w), k
    return got


def _spatial():
    from spectramr.data.plane.project import StampAcquiredExtent

    return T.Compose(
        [
            StampAcquiredExtent(),
            T.RandomFlip(axes=(0, 1), flip_probability=0.6, p=0.5),
            T.CropOrPad((16, 16, 6)),
            T.RandomNoise(std=(0.1, 0.3), p=0.5),
        ]
    )


@GPU
def test_gates_flips_and_noise_are_bitwise_with_the_host_metadata():
    got = _compare(_spatial(), 0.0)
    assert got["acquired_extent"].tolist() == [[0, 0, 0, 18, 16, 6]] * B


@GPU
def test_one_of_and_every_twin_match_the_host_within_their_bounds():
    chain = T.Compose(
        [
            T.OneOf({T.RandomNoise(): 0.5, T.RandomGamma(): 0.3, T.RandomBlur(): 0.2}, p=0.8),
            T.RandomBiasField(p=0.5),
            T.RandomGhosting(p=0.5),
            T.RandomSpike(p=0.5),
        ]
    )
    _compare(chain, 2e-5)


@GPU
def test_a_random_crop_reads_the_items_stream_key():
    _compare(T.Compose([T.CropOrPad((12, 10, 6), location="random"), T.RandomNoise()]), 0.0)


@GPU
def test_the_new_affine_reaches_the_batch_and_the_next_stage():
    from spectramr.data.plane.project import EnsureSpatialConsistency

    chain = T.Compose([EnsureSpatialConsistency(), T.RandomBlur(std=(0.5, 1.5))])
    got = _compare(chain, 0.0)
    assert (got["input"]["affine"][0] != _items()[0]["input"].affine).any()


@GPU
def test_the_input_batch_is_left_as_it_was_and_on_stage_sees_each_stage():
    batch = _moved(_items())
    before = {k: v["data"].clone() for k, v in batch.items() if isinstance(v, dict)}
    seen = []
    run_chain(_spatial(), batch, key=_key(), on_stage=lambda n, b: seen.append((n, set(b))))
    assert [n for n, _ in seen] == ["StampAcquiredExtent", "Flip", "CropOrPad", "Noise"]
    assert all("acquired_extent" in keys for _, keys in seen)
    for k, v in before.items():
        assert_bitwise(batch[k]["data"], v, k)


@GPU
def test_no_stage_of_a_split_batch_waits_for_the_device():
    batch, chain = _moved(_items()), _spatial()
    run_chain(chain, batch, key=_key())
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        run_chain(chain, batch, key=_key())
    finally:
        torch.cuda.set_sync_debug_mode("default")


@GPU
def test_a_gate_that_leaves_two_shapes_in_one_batch_raises():
    chain = T.Compose([T.CropOrPad((12, 10, 6), p=0.5)])
    with pytest.raises(UnevenBatchError, match="only some items") as refusal:
        run_chain(chain, _moved(_items()), key=_key())
    # A caller that falls back on what the device refuses catches this one too.
    assert isinstance(refusal.value, NotImplementedError) and isinstance(refusal.value, ValueError)


@GPU
def test_a_dtype_the_device_stage_does_not_take_raises_by_name():
    chain, items = T.Compose([T.RandomNoise()]), _items()
    for s in items:
        s["input"].set_data(s["input"].data.double())
    with pytest.raises(NotImplementedError, match="Noise on the device takes a float32 image"):
        run_chain(chain, _moved(items), key=_key())


def test_a_step_without_a_device_form_is_refused_by_name():
    from spectramr.data.plane.project.intensity_augmentation import RandomMotionBlur

    args = (ROOT, PASS, SAMPLES, COUNTERS)
    with pytest.raises(NotImplementedError, match="Lambda"):
        _native.ChainCursor(T.Compose([T.RandomFlip(), T.Lambda(lambda x: x)]), *args)
    with pytest.raises(NotImplementedError, match="RandomMotionBlur has no place in a device chain"):
        _native.ChainCursor(T.Compose([RandomMotionBlur(0.5, 3)]), *args)


@GPU
def test_the_prefetcher_runs_the_chain_on_its_side_stream():
    from spectramr_io.prefetch import DevicePrefetcher

    chain = _spatial()
    hosts = [_native.plane_collate([dict(s) for s in _items()]) for _ in range(3)]
    want = run_chain(chain, _moved(_items()), key=_key())

    def on_device(batch, host):
        return run_chain(chain, chain_input(batch, host), key=_key())

    n = 0
    for got in DevicePrefetcher(hosts, "cuda", depth=2, on_device=on_device):
        for k in ("input", "target", "seg"):
            assert_bitwise(got[k]["data"], want[k]["data"], k)
        n += 1
    assert n == 3


@GPU
@pytest.mark.parametrize("p", [1.0, 0.5])
def test_images_over_one_buffer_run_once_and_still_match_the_host(p, monkeypatch):
    from spectramr_io import gpu_stage

    ran, stage = [], gpu_stage.stage

    def counted(name, batch, *args, **kw):
        ran.append((name, kw.get("image"), sorted(k for k in batch if k in ("input", "target"))))
        return stage(name, batch, *args, **kw)

    monkeypatch.setattr(gpu_stage, "stage", counted)
    items = _items()
    for s in items:
        s["target"].set_data(s["input"].data.clone())
    chain = T.Compose(
        [T.CropOrPad((16, 16, 6)), T.RandomFlip(axes=(0,), p=p), T.RandomNoise(include=["input"])]
    )
    batch = _moved(items)
    batch["target"] = {**batch["target"], "data": batch["input"]["data"]}
    got = run_chain(chain, batch, key=_key())
    gpu.check()
    done, draws = _host(chain, items)
    want = _native.plane_collate([dict(s) for s in done])
    assert got.draws == draws
    for k in ("input", "target", "seg"):
        assert_bitwise(got[k]["data"], want[k]["data"], k)
        assert (got[k]["affine"] == want[k]["affine"]).all()
    assert [r for r in ran if r[0] == "CropOrPad"] == [("CropOrPad", None, ["input"])]
    assert [r[1] for r in ran if r[0] == "Flip"] == ["input", "seg"]
    assert got["input"]["data"].data_ptr() != got["target"]["data"].data_ptr()


class _Keeps(T.Lambda):
    def _plane_keeps(self, images):
        return all(shape[1] == 18 for shape, _ in images.values())


@GPU
def test_a_python_step_that_keeps_every_item_is_skipped_and_one_that_does_not_raises():
    keeps = _Keeps(lambda x: x)
    assert run_chain(T.Compose([keeps]), _moved(_items()), key=_key()).draws == COUNTERS
    with pytest.raises(NotImplementedError, match="_Keeps changes item 0"):
        run_chain(T.Compose([T.CropOrPad((16, 16, 6)), keeps]), _moved(_items()), key=_key())


def _one_buffer(items, keys):
    """``items`` with each image of ``keys`` equal to ``input``, and their batch over one buffer."""
    batch = _moved(items)
    for k in keys:
        batch[k] = {**batch[k], "data": batch["input"]["data"]}
    return batch


@GPU
@pytest.mark.parametrize("stage", ["CropOrPad", "_EnsureMinimumSpatialSize"])
def test_a_grid_stage_keeps_input_when_another_image_holds_the_buffer_first(stage):
    from spectramr_io.subjects.transform import NativeStage, Transform

    class Least(NativeStage, Transform):
        _plane_stage = "_EnsureMinimumSpatialSize"

        def _plane_options(self):
            return {"min_size": [20, 20, 1]}

    items = [
        T.Subject({k: T.ScalarImage(tensor=s["input"].data.clone(), affine=s["input"].affine)
                   for k in ("kspace", "input", "target")})
        for s in _items()
    ]  # fmt: skip
    batch = _one_buffer(items, ("kspace", "target"))
    assert next(iter(batch)) == "kspace"
    chain = T.Compose([Least() if stage != "CropOrPad" else T.CropOrPad((12, 20, 6))])
    got = run_chain(chain, batch, key=_key())
    want = _native.plane_collate([dict(s) for s in _host(chain, items)[0]])
    for k in ("kspace", "input", "target"):
        assert_bitwise(got[k]["data"], want[k]["data"], k)
        assert (got[k]["affine"] == want[k]["affine"]).all(), k
    assert len({got[k]["data"].data_ptr() for k in ("kspace", "input", "target")}) == 1


@GPU
def test_an_array_on_the_image_grid_is_no_image():
    from spectramr_io.subjects.transform import NativeStage, Transform

    class Grid(NativeStage, Transform):
        _plane_stage = "CoordinateGridTransform"

        def _plane_options(self):
            return {"enabled": True, "normalize": True, "include_batch_dim": False}

    got = _compare(T.Compose([Grid(), T.CropOrPad((12, 20, 6))]), 0.0)
    assert got["coords"].shape[2:] == (18, 16, 6) and got["input"]["data"].shape[2:] == (12, 20, 6)


@GPU
def test_a_split_batchs_error_names_the_item_of_the_whole_batch():
    from spectramr.data.plane.project import StampAcquiredExtent

    items = _items()
    for s in items:
        s["input"].set_data(torch.ones_like(s["input"].data))
    batch = _moved(items)
    del batch["file_id"]
    probe = T.Compose([StampAcquiredExtent()], p=0.5)
    for n in range(64):
        passed = []
        for r, sample in enumerate(SAMPLES):
            with T.draw_scope(sample, pass_index=n, seed=ROOT):
                passed.append("acquired_extent" in probe(_items()[r]))
        if not passed[0] and any(passed):
            break
    run_chain(
        T.Compose([T.ZNormalization(include=["input"])], p=0.5), batch,
        key=PlaneKey(ROOT, n, SAMPLES),
    )  # fmt: skip
    with pytest.raises(ValueError, match=f"item {passed.index(True)}"):
        gpu.check()


@GPU
def test_a_taken_status_belongs_to_its_batch_and_leaves_the_record_clear():
    chain = T.Compose([T.ZNormalization(include=["input"])])

    def issued(constant):
        items = _items()
        if constant:
            items[3]["input"].set_data(torch.ones_like(items[3]["input"].data))
        run_chain(chain, _moved(items), key=_key())
        return gpu.take("cuda")

    gpu.take("cuda")  # start clean
    with torch.cuda.stream(torch.cuda.Stream()):
        before, bad, after = issued(False), issued(True), issued(False)
    gpu.check()  # nothing is left for a later batch or a later run
    after.check()
    before.check()
    with pytest.raises(ValueError, match="f3"):
        bad.check()
    assert bad.ready()


@GPU
def test_taking_the_status_does_not_wait_for_the_device():
    gpu.take("cuda")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        gpu.take("cuda")
    finally:
        torch.cuda.set_sync_debug_mode("default")
