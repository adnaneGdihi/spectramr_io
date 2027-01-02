"""MRI stages that gained a CUDA form, against the host on the same draws: the frame moves, motion
blur, the scanner errors, the resample to a reference and the fixed normalisation."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _device_chain import GPU, SEED, assert_batches, assert_same_on_device
from spectramr_io import _native
from spectramr_io.gpu_chain import PlaneKey, UnevenBatchError, chain_input, run_chain
from spectramr_io.subjects.batch_steps import is_batch_step, run_with_batch_steps
from spectramr_io.transfer import to_device

#: The twin's stages in float32 on both sides, one FFT round trip apart (``test_stage_cuda_sim.py``).
TWIN_TOL = 5e-5
CINE = (8, 5, 4, 2)


def _rand(shape, seed, dtype=torch.float32):
    x = torch.rand(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    if dtype.is_complex:
        return torch.complex(x, -x).to(dtype)
    return (x * 200).to(dtype) if not dtype.is_floating_point else x.to(dtype)


def _pair(k, shape=CINE, dtype=torch.float32, **entries):
    """Sample ``k``: two intensity images and a label map, on a grid of its own spacing."""
    affine = torch.diag(torch.tensor([1.0 + k, 2.0, 3.0, 1.0], dtype=torch.float64))
    return sio.Subject(
        input=sio.ScalarImage(tensor=_rand(shape, k, dtype), affine=affine),
        target=sio.ScalarImage(tensor=_rand(shape, 50 + k, dtype), affine=affine),
        seg=sio.LabelMap(tensor=(_rand(shape, 90 + k) > 0.5).float(), affine=affine),
        file_id=f"f{k}",
        **entries,
    )


FRAME_MOVES = {
    "shift": lambda: sio.PhaseShiftTransform(3),
    "shift 0 or 1": lambda: sio.PhaseShiftTransform(1),
    "never shift 0": lambda: sio.PhaseShiftTransform(1, include_zero=False),
    "max_shift 0": lambda: sio.PhaseShiftTransform(0),
    "a label and a missing key": lambda: sio.PhaseShiftTransform(3, ("seg", "input", "none")),
    "no image": lambda: sio.PhaseShiftTransform(3, ("none",)),
    "one image twice": lambda: sio.PhaseShiftTransform(3, ("input", "input")),
    "flip always": lambda: sio.TemporalFlipTransform(1.0),
    "flip never": lambda: sio.TemporalFlipTransform(0.0),
    "flip some": lambda: sio.TemporalFlipTransform(0.5),
    "drop": lambda: sio.FrameDropoutTransform(0.4),
    "drop both": lambda: sio.FrameDropoutTransform(0.4, only_input=False),
    "drop most": lambda: sio.FrameDropoutTransform(0.95),
    "drop all but the fallback": lambda: sio.FrameDropoutTransform(1.0),
    "drop none": lambda: sio.FrameDropoutTransform(0.0),
}


@GPU
@pytest.mark.parametrize("name", FRAME_MOVES)
def test_frame_moves_are_the_hosts_to_the_bit(name):
    """Each is one ``FrameGather`` call per image on the device."""
    assert_same_on_device(FRAME_MOVES[name](), [_pair(k) for k in range(5)])


@GPU
@pytest.mark.parametrize(
    "dtype", [torch.uint8, torch.int16, torch.float16, torch.float64, torch.complex64,
              torch.complex128], ids=str,
)  # fmt: skip
def test_frames_of_any_dtype_move(dtype):
    for stage in (sio.PhaseShiftTransform(3), sio.FrameDropoutTransform(0.5)):
        assert_batches(stage, [_pair(k, dtype=dtype) for k in range(4)])


@GPU
def test_the_loaders_samples_draw_their_own_shift_and_mask():
    subjects = [_pair(k) for k in range(8)]
    shifts = assert_batches(sio.PhaseShiftTransform(3), subjects)["phase_shift_applied"]
    masks = assert_batches(sio.FrameDropoutTransform(1.0), subjects)["frame_dropout_mask"]
    assert len(set(shifts.tolist())) > 1
    assert all(sum(m) == 1 for m in masks) and len(set(map(tuple, masks))) > 1


@GPU
def test_images_over_one_buffer_move_once_each():
    s = _pair(0)
    s["target"].set_data(s["input"].data)
    both = sio.PhaseShiftTransform(3, ("input", "target", "input"), include_zero=False)
    assert_same_on_device(both, [s])


@GPU
def test_images_of_unlike_frame_counts_are_refused_as_on_the_host():
    s = _pair(0)
    s["target"].set_data(s["target"].data[:5])
    for given in (s, s.to("cuda")):
        with sio.draw_scope("s", seed=1), pytest.raises(IndexError, match="mask \\[8\\]"):
            sio.FrameDropoutTransform(0.4, only_input=False)(given)


@GPU
@pytest.mark.parametrize("intensity", [0.8, 0.0])
def test_motion_blur_keeps_the_instances_direction(intensity):
    subjects = [_pair(k, (2, 9, 8, 6)) for k in range(4)]
    assert_same_on_device(sio.RandomMotionBlur(intensity, 3), subjects)
    assert_same_on_device(sio.RandomMotionBlur(intensity, 3, exclude=["target"]), subjects)
    two = sio.Compose([sio.RandomMotionBlur(0.8, 3), sio.RandomFlip(0), sio.RandomMotionBlur(2, 5)])
    assert_batches(two, subjects)


@GPU
def test_motion_blur_refuses_what_the_host_refuses():
    for given in (_pair(0), _pair(0).to("cuda")):
        for intensity in (0.5, 0.0):
            with sio.draw_scope("s", seed=1), pytest.raises(ValueError, match="blur_kernel_size=9"):
                sio.RandomMotionBlur(intensity, 9)(given)
        with pytest.raises(RuntimeError, match=r"RandomMotionBlur|spectramr_io\.(seed|draw_scope)"):
            sio.RandomMotionBlur(0.5, 1)(given)
    with sio.draw_scope("s", seed=1), pytest.raises(NotImplementedError, match="float32"):
        sio.RandomMotionBlur(0.5, 1)(_pair(0, dtype=torch.float64).to("cuda"))


def _acquired(k, voxel=True, extent=None, slices=2):
    """Re/Im k-space of two coils with the voxel size of sample ``k``; ``input`` and ``target`` keep
    the entries of a batch alike where a gate passes some samples."""
    image = {n: sio.ScalarImage(tensor=_rand((4, 16, 12, slices), 7 * k + i) - 0.5)
             for i, n in enumerate(("kspace", "input", "target"))}  # fmt: skip
    stamps = {"voxel_spacing_mm": torch.tensor([0.5 + 0.4 * k, 1.0])} if voxel else {}
    if extent is not None:
        stamps["acquired_extent"] = torch.tensor(extent)
    return sio.Subject(**image, file_id=f"f{k}", slice_index=k, **stamps)


def _twin(*plan, **levels):
    plan = plan or (("motion", 0.5), ("b0", 0.3), ("noise", 0.4))
    levels = {"max_translation_mm": 5.0, "snr_min": 5.0, **levels}
    return sio.DigitalTwinDegradation(plan, levels, pe_axis="W", run_seed=7)


@GPU
def test_the_scanner_errors_use_each_samples_voxel_size():
    subjects = [_acquired(k) for k in range(4)]
    stage = _twin()
    assert_same_on_device(stage, subjects, TWIN_TOL)
    own = assert_batches(stage, subjects, TWIN_TOL)["input"]["data"]
    one = assert_batches(_twin(motion_voxel_mm=0.75), subjects, TWIN_TOL)["input"]["data"]
    assert torch.allclose(own[0], one[0]) and not torch.allclose(own[3], one[3])


@GPU
def test_the_scanner_errors_without_motion_need_no_voxel_size():
    assert_same_on_device(
        _twin(("noise", 0.4)), [_acquired(k, voxel=False) for k in range(2)], TWIN_TOL
    )
    for given in (_acquired(0, voxel=False), _acquired(0, voxel=False).to("cuda")):
        with sio.draw_scope("s", seed=1), pytest.raises(ValueError, match="voxel size is unknown"):
            _twin()(given)


@GPU
def test_the_scanner_errors_run_on_the_stamped_extent():
    extents = [(0, 0, 0, 16, 12, 2), (2, 1, 0, 12, 10, 2), (3, 2, 0, 8, 8, 2)]
    subjects = [_acquired(k, extent=e) for k, e in enumerate(extents)]
    assert_same_on_device(_twin(), subjects, TWIN_TOL)
    stamped = sio.Compose([sio.StampAcquiredExtent(), _twin()])
    assert_batches(stamped, [_acquired(k) for k in range(2)], TWIN_TOL)


def _by_affine(reference, name, grids):
    same = (grids[reference][1] == grids[name][1]).all() and grids[reference][0] == grids[name][0]
    return "keep" if same else "resample"


def _grids(k, moved=True):
    """``coarse`` lies on a grid of its own, or on ``input``'s when not ``moved``."""
    s = _pair(k, (1, 9, 8, 7))
    affine = s["input"].affine.copy()
    if moved:
        affine[:3, 3] += 0.4 + 0.1 * k
    s["target"] = sio.ScalarImage(tensor=_rand((1, 9, 8, 7), k), affine=affine)
    s["seg"] = sio.LabelMap(tensor=(_rand((1, 6, 8, 5), k) > 0.5).float(), affine=affine)
    return s


@GPU
def test_images_resampled_to_the_reference_are_the_hosts_to_the_bit():
    step = sio._ResampleToReferenceTransform(_by_affine)
    assert_same_on_device(step, [_grids(k) for k in range(3)])
    assert_same_on_device(step, [_grids(k, moved=k != 1) for k in range(3)])
    assert_same_on_device(step, [_pair(k) for k in range(2)])


@GPU
def test_fixed_normalisation_is_the_hosts_to_the_bit():
    for dtype in (torch.float32, torch.float64, torch.int16):
        subjects = [_pair(k, dtype=dtype) for k in range(3)]
        for options in ({}, {"include": ["input"]}, {"exclude": ["input"]}):
            stage = sio.NormalizeTransform(0.3, 1.7, **options)
            if dtype == torch.int16:  # a gate would leave int16 and float32 items in one batch
                assert_batches(stage, subjects)
            else:
                assert_same_on_device(stage, subjects)


@GPU
def test_steps_in_torch_take_their_place_between_planned_stages():
    chain = sio.Compose([
        sio.RandomFlip(0, p=0.5),
        sio.OneOf([sio.NormalizeTransform(0.1, 2.0), sio.RandomNoise(std=0.1), sio.RandomMotionBlur(0.8, 3)]),
        sio.NormalizeTransform(0.2, 0.7, p=0.5),
        sio.PhaseShiftTransform(2),
        sio.RandomNoise(std=0.1),
    ])  # fmt: skip
    for seed in range(4):
        assert_batches(chain, [_pair(k, (2, 9, 8, 7)) for k in range(6)], 1e-6, seed)


@GPU
def test_no_step_waits_for_the_device():
    """The stamps the twin reads come from the host batch, so nothing is copied back."""
    subjects = [_acquired(k, extent=(1, 0, 0, 14, 12, 2)) for k in range(3)]
    host = _native.plane_collate([dict(s) for s in subjects], pin=True)
    moved = chain_input(to_device(host, "cuda"), host)
    chain = sio.Compose([
        sio.PhaseShiftTransform(2, ("input",)),
        _twin(),
        sio.RandomMotionBlur(0.8, 1, p=0.5),
        sio._ResampleToReferenceTransform(lambda ref, name, grids: "resample"),
        sio.NormalizeTransform(0.3, 1.7),
    ])  # fmt: skip
    key = PlaneKey(SEED, 0, ["a", "b", "c"])
    run_chain(chain, moved, key=key, host=host)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        run_chain(chain, moved, key=key, host=host)
    finally:
        torch.cuda.set_sync_debug_mode("default")


class _Renamed(sio.NormalizeTransform):
    def apply_transform(self, subject):
        return subject


def test_a_subclass_with_its_own_host_body_has_no_inherited_device_form():
    assert is_batch_step(sio.NormalizeTransform(0, 1)) and not is_batch_step(_Renamed(0, 1))
    with pytest.raises(NotImplementedError, match="_Renamed"):
        _native.ChainCursor(sio.Compose([_Renamed(0, 1)]), 1, 0, ["a"], [0])
    kept = sio.NormalizeTransform(0, 1, keep={"input": "raw"})
    with pytest.raises(NotImplementedError, match="NormalizeTransform"):
        _native.ChainCursor(sio.Compose([kept]), 1, 0, ["a"], [0])


def _cpu_batch(n):
    [batch] = sio.SubjectsLoader(sio.SubjectsDataset([_pair(k) for k in range(n)]), batch_size=n)
    return batch


def test_gates_and_choices_of_torch_steps_are_the_hosts():
    """The walk of a chain that holds torch steps only needs no device."""
    ids = [f"s{k}" for k in range(6)]
    chain = sio.Compose([
        sio.NormalizeTransform(0.1, 2.0, p=0.5),
        sio.OneOf([sio.NormalizeTransform(0.3, 1.5), sio.NormalizeTransform(0.9, 0.5)], p=0.7),
    ])  # fmt: skip
    got = run_with_batch_steps(chain, _cpu_batch(6), key=PlaneKey(SEED, 0, ids))
    for k, sample in enumerate(ids):
        with sio.draw_scope(sample, seed=SEED):
            want = chain(_pair(k))
        assert got.draws[k] == want._plane_draws
        for name in ("input", "target", "seg"):
            assert torch.equal(got[name]["data"][k], want[name].data), (k, name)


def test_a_chain_that_draws_needs_a_seed_and_a_native_stage_needs_cuda():
    key, batch = PlaneKey(None, 0, ["a"]), _cpu_batch(1)
    with pytest.raises(RuntimeError, match=r"spectramr_io\.seed"):
        run_with_batch_steps(sio.NormalizeTransform(0, 1, p=0.5), batch, key=key)
    assert run_with_batch_steps(sio.NormalizeTransform(0, 1), batch, key=key).draws == [0]
    with pytest.raises(ValueError, match="no image dict with CUDA data"):
        run_with_batch_steps(sio.Flip(0), batch, key=key)


def test_items_that_need_unlike_resamples_are_left_to_a_run_item_by_item():
    step = sio._ResampleToReferenceTransform(_by_affine)
    subjects = [_grids(0), _grids(1, moved=False)]
    for s in subjects:
        s["seg"] = s["input"]
    [batch] = sio.SubjectsLoader(sio.SubjectsDataset(subjects), batch_size=2)
    with pytest.raises(UnevenBatchError, match="unlike resamples"):
        step.apply_device_batch(batch, batch)
