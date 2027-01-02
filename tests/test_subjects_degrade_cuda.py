"""``sio.Degrade`` on a CUDA device: every axis against the CPU at the same draws, an input image
in the device loader, and what the device refuses.

A slice axis and a volume axis run the device kernels of ``degrade/``, whose own tests hold each
to its bound; here the stage is held to those kernels byte for byte, and to the CPU within
``STAGE_RTOL`` of the image's peak.
"""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _degrade_subjects import (
    GEOMETRY,
    ROWS,
    direct,
    image,
    maps,
    subject,
    transform,
    voxels,
)
from _device_parity import assert_bitwise, assert_close
from spectramr_io import gpu

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
IDS = ["-".join(r) for r in ROWS]
STAGE_RTOL = 1e-4


def _loader(subjects, chain, device):
    sio.seed(11)
    try:
        loader = sio.SubjectsLoader(
            sio.SubjectsDataset(subjects, transform=chain),
            batch_size=2,
            num_workers=2,
            device=device,
        )
        return list(loader)
    finally:
        sio.seed(None)


@GPU
@pytest.mark.parametrize("row", ROWS, ids=IDS)
@pytest.mark.parametrize("real", [False, True], ids=["complex", "magnitude"])
def test_every_axis_draws_and_computes_what_the_cpu_does(row, real):
    subjects = [subject(i, real=real) for i in range(3)]
    change = transform(*row, theta=(0.4, 0.9))
    if real and "complex" in sio.degradations()[row[0]][row[1]][row[2]]["requires"]:
        with pytest.raises(ValueError, match="moves only phase"):
            _loader(subjects, change, "cuda")
        return
    want = _loader(subjects, change, None)
    got = _loader(subjects, change, "cuda")
    gpu.check()
    assert [len(b["name"]) for b in got] == [2, 1]
    for g, w in zip(got, want, strict=True):
        assert g["scan"]["data"].is_cuda and g["name"] == w["name"]
        assert_close(g["scan"]["data"], w["scan"]["data"], STAGE_RTOL, str(row))


@GPU
@pytest.mark.parametrize("mode", ["multislice_2d", "volume_3d"])
def test_a_volume_axis_is_the_direct_device_call(mode):
    from spectramr_io.gpu_volume import degrade_volume

    sub, axis = subject(), "nyquist_ghost"

    def run(x, options, inputs, voxel):
        geometry = {"mode": mode, "voxel_mm": voxel, **GEOMETRY[mode]}
        x = torch.from_numpy(x).cuda()
        return degrade_volume(axis, x, 0.7, 9, geometry, options=options, inputs=inputs)

    row = ("physics_registry", axis, mode)
    got = transform(*row, theta=0.7, seed=9)(sub.to("cuda"))["scan"].data
    assert got.is_cuda
    assert_bitwise(got, direct(*row, sub, 0.7, 9, run=run))


@GPU
def test_a_subject_call_and_a_pipeline_draw_the_cpu_s_values():
    chain = sio.Compose(
        [
            sio.RandomFlip(axes=(0, 1)),
            sio.Degrade("rician", (0.2, 0.9), phase_encode_axis=-1, include=["scan"]),
            sio.Degrade("slice_crosstalk", (0.2, 0.9), phase_encode_axis=-2, include=["scan"],
                        mode="multislice_2d", geometry=GEOMETRY["multislice_2d"]),
        ]
    )  # fmt: skip
    sub = sio.Subject(scan=image(voxels()))
    with sio.draw_scope("x", seed=5):
        want = chain(sub)["scan"].data
    with sio.draw_scope("x", seed=5):
        got = chain(sub.to("cuda"))["scan"].data
    assert got.is_cuda
    assert_close(got, want, STAGE_RTOL)


@GPU
def test_an_input_image_the_device_changed_is_refused():
    row = ("physics_registry", "imperfect_inversion", "slice")
    change = transform(*row, seed=1)
    with pytest.raises(NotImplementedError, match="plans from the values of image 't1_map'"):
        change(subject().to("cuda"))
    scaled = sio.Compose([sio.RescaleIntensity((0, 1), include=["t1_map"]), change])
    with pytest.raises(NotImplementedError, match="no transform changing it first"):
        _loader([subject()], scaled, "cuda")
    held = {k: v.permute(3, 0, 2, 1).contiguous() for k, v in maps().items()}
    arrays = {"qmaps": {"t1": held["t1_map"], "t2": held["t2_map"], "pd": held["pd_map"]}}
    got = transform(*row, seed=1, inputs=arrays)(subject().to("cuda"))["scan"].data
    assert_close(got, change(subject())["scan"].data, STAGE_RTOL)


@GPU
def test_an_input_image_not_in_the_batch_is_refused_by_name():
    change = transform("physics_registry", "imperfect_inversion", "slice", seed=1)
    with pytest.raises(KeyError, match="t1_map"):
        _loader([sio.Subject(scan=image(voxels()))], change, "cuda")


@GPU
@pytest.mark.parametrize("mode", ["slice", "volume_3d"])
def test_a_singular_solve_raises_as_on_the_cpu(mode):
    lead = (7, 2) if mode == "slice" else (1, 2, 7)
    singular = {
        "coil_maps": torch.ones((*lead, 20, 24), dtype=torch.complex64),
        "coil_covariance": torch.zeros((2, 2), dtype=torch.float64),
    }
    change = transform("physics_registry", "gfactor_noise", mode, seed=1, inputs=singular)
    with pytest.raises(ValueError, match="singular"):
        change(subject())
    gpu.check()
    with pytest.raises(ValueError, match="singular"):
        _loader([subject()], change, "cuda")
        gpu.check()


@GPU
def test_the_status_record_keeps_no_input_array():
    from spectramr_io import gpu_status

    row = ("physics_registry", "imperfect_inversion", "slice")
    _loader([subject()], transform(*row, seed=1), "cuda")
    _, items, _ = next(reversed(gpu_status._CALLS.values()))
    assert items[0]["axis"] == "imperfect_inversion"
    assert not {"image_arrays", "input_arrays"} & set(items[0])
