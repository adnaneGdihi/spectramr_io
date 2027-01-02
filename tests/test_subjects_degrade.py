"""``sio.Degrade`` on the CPU: every axis of the native tables against the direct native call, its
draws and history, its inputs, and what it refuses."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _degrade_subjects import (
    GEOMETRY,
    QMAPS,
    ROWS,
    TABLE,
    applied,
    direct,
    image,
    subject,
    transform,
    voxels,
)
from _device_parity import assert_bitwise

IDS = ["-".join(r) for r in ROWS]


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_every_axis_equals_the_direct_call_at_the_recorded_draw(row):
    sub = subject()
    with sio.draw_scope("x", seed=3):
        out = transform(*row, theta=(0.4, 0.9))(sub)
    theta, seed = applied(out)
    assert 0.4 <= theta <= 0.9
    assert_bitwise(out["scan"].data, direct(*row, sub, theta, seed), str(row))
    assert not torch.equal(out["scan"].data, sub["scan"].data)
    for name in QMAPS["qmaps"].values():
        assert torch.equal(out[name].data, sub[name].data)


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_a_magnitude_image_is_degraded_or_refused_when_only_its_phase_would_move(row):
    sub = subject(real=True)
    change = transform(*row, theta=0.8, seed=5)
    if "complex" in TABLE[row[0]][row[1]][row[2]]["requires"]:
        with pytest.raises(ValueError, match="moves only phase"):
            change(sub)
        return
    out = change(sub)["scan"].data
    assert out.dtype == torch.float32
    assert_bitwise(out, direct(*row, sub, 0.8, 5), str(row))
    assert not torch.allclose(out, sub["scan"].data, rtol=1e-6, atol=0)


@pytest.mark.parametrize("mode", ["slice", "multislice_2d", "volume_3d"])
def test_the_first_spatial_axis_can_be_the_phase_encode_axis(mode):
    sub, axis = subject(), "nyquist_ghost"
    row = ("physics_registry", axis, mode)
    out = {pe: transform(*row, theta=0.7, seed=9, pe=pe)(sub)["scan"].data for pe in (-2, -1)}
    for pe, got in out.items():
        assert_bitwise(got, direct(*row, sub, 0.7, 9, pe=pe))
    assert not torch.equal(out[-2], out[-1])


def test_every_axis_runs_in_a_process_that_never_imports_spectramr():
    # A process of its own: this one's conftest already told the extension torch's quantile rule.
    code = (
        "import sys; from _degrade_subjects import ROWS, TABLE, subject, transform\n"
        "for s, a, m in ROWS:\n"
        "    real = 'complex' not in TABLE[s][a][m]['requires']\n"
        "    transform(s, a, m, seed=1)(subject(real=real))\n"
        "assert 'spectramr' not in sys.modules"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).parent, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr[-2000:]


def test_the_list_is_the_native_tables():
    assert list(TABLE) == ["physics_registry", "core_library", "twin_native"]
    volume = [a for a, modes in TABLE["physics_registry"].items() if set(modes) - {"slice"}]
    assert sorted(volume) == sorted(sio._native.degrade_volume_table()[0])
    row = TABLE["physics_registry"]["imperfect_inversion"]["slice"]
    assert row["requires"] == ("qmaps",) and "qmaps.t1" in row["inputs"]


def test_every_listed_option_is_taken_and_no_other():
    for source, axis, mode in ROWS:
        options = TABLE[source][axis][mode]["options"]
        with pytest.raises(TypeError, match="takes no option 'bogus'|takes no option \"bogus\""):
            transform(source, axis, mode, axis_kwargs={"bogus": 1})
        for name in options:
            transform(source, axis, mode, axis_kwargs={name: None})


def test_an_option_and_an_array_input_reach_the_kernel():
    sub, row = subject(), ("physics_registry", "chemical_shift", "slice")
    option = TABLE[row[0]][row[1]][row[2]]["options"][0]
    fat = np.full((7, 1, 20, 24), 0.25, np.float32)
    for kind in (fat, torch.from_numpy(fat)):
        out = transform(*row, seed=1, inputs={"fat_fraction_map": kind})(sub)["scan"].data
        assert_bitwise(out, direct(*row, sub, 0.6, 1, arrays={"fat_fraction_map": fat}))
        assert not torch.equal(out, transform(*row, seed=1)(sub)["scan"].data), option
    with pytest.raises(TypeError, match="reads no input"):
        transform(*row, inputs={"kappa": fat})


def test_a_named_image_is_read_on_the_target_s_grid_and_not_degraded():
    row = ("physics_registry", "chemical_shift", "slice")
    fat = torch.rand((1, 24, 20, 7), generator=torch.Generator().manual_seed(1))
    sub = subject(fat=fat)
    change = sio.Degrade("chemical_shift", 0.5, phase_encode_axis=-1, seed=2, exclude=[
        "t1_map", "t2_map", "pd_map"], inputs={"fat_fraction_map": "fat"})  # fmt: skip
    out = change(sub)
    array = fat.permute(3, 0, 2, 1).contiguous().numpy()
    assert_bitwise(out["scan"].data, direct(*row, sub, 0.5, 2, arrays={"fat_fraction_map": array}))
    assert torch.equal(out["fat"].data, fat)
    with pytest.raises(KeyError, match="read from image .fat., which the subject does not hold"):
        change(subject())
    with pytest.raises(ValueError, match=r"not the \(W, H, D\)"):
        change(subject(fat=fat[:, :8]))


def test_each_image_draws_its_own_and_the_history_replays_it():
    sub = sio.Subject(
        a=image(voxels(0)), b=image(voxels(1)), seg=sio.LabelMap(tensor=torch.ones(1, 24, 20, 7))
    )
    with sio.draw_scope("x", seed=4):
        out = sio.Degrade("rician", (0.2, 0.9), phase_encode_axis=-1)(sub)
    assert applied(out, "a") != applied(out, "b")
    assert len(out.get_applied_transforms()) == 1
    again = out.get_composed_history()(sub)
    for name in ("a", "b", "seg"):
        assert torch.equal(again[name].data, out[name].data)
    fixed = sio.Degrade("rician", 0.5, phase_encode_axis=-1, seed=8)(sub)
    entry = fixed.get_applied_transforms()[-1]
    assert (entry.theta, entry.seed) == (0.5, 8)
    assert torch.equal(fixed.get_composed_history()(sub)["a"].data, fixed["a"].data)


def test_an_image_alone_and_p_zero():
    with sio.draw_scope("x", seed=1):
        out = sio.Degrade("gibbs", 0.5, phase_encode_axis=-1)(voxels())
        assert isinstance(out, torch.Tensor) and not torch.equal(out, voxels())
        kept = sio.Degrade("gibbs", 0.5, phase_encode_axis=-1, p=0)(subject())
    assert torch.equal(kept["scan"].data, voxels())


def _batches(workers):
    chain = sio.Compose([
        transform("physics_registry", "rician", "slice", theta=(0.1, 0.9)),
        transform("physics_registry", "slice_crosstalk", "multislice_2d", theta=(0.1, 0.9)),
    ])  # fmt: skip
    sio.seed(11)
    data = sio.SubjectsDataset([subject(i) for i in range(5)], transform=chain)
    try:
        return [
            b["scan"]["data"] for b in sio.SubjectsLoader(data, batch_size=2, num_workers=workers)
        ]
    finally:
        sio.seed(None)


def test_a_loader_gives_the_same_batches_for_any_number_of_workers():
    want = _batches(0)
    for got in (_batches(0), _batches(3)):
        assert len(got) == len(want) == 3
        assert all(torch.equal(g, w) for g, w in zip(got, want, strict=True))


def test_a_draw_needs_a_seed():
    sio.seed(None)
    with pytest.raises(RuntimeError, match=r"spectramr_io\.(seed|draw_scope)"):
        sio.Degrade("rician", 0.5, phase_encode_axis=-1)(voxels())


@pytest.mark.parametrize(
    "kw, err, match",
    [
        ({"axis": "nope"}, KeyError, "Unknown degradation"),
        ({"source": "elsewhere"}, ValueError, "unknown source"),
        ({"mode": "stack"}, ValueError, "mode"),
        ({"phase_encode_axis": 0}, ValueError, "phase_encode_axis"),
        ({"theta": 1.5}, ValueError, r"in \[0, 1\]"),
        ({"theta": (0.9, 0.1)}, ValueError, "range"),
        ({"theta": (0.1, 0.9), "seed": 3}, ValueError, "takes no seed"),
        ({"axis": "slice_crosstalk"}, ValueError, "does not run in mode .slice."),
        ({"source": "core_library", "axis": "contrast", "mode": "volume_3d"}, ValueError,
         "does not run in mode"),
        ({"geometry": GEOMETRY["multislice_2d"]}, ValueError, "takes none"),
        ({"mode": "volume_3d", "geometry": {"gap": 1}}, TypeError, "no field"),
        ({"axis": "imperfect_inversion"}, ValueError, "requires input qmaps"),
        (
            {"axis": "imperfect_inversion", "inputs": {"voxel_mm": [3.0, 1.0, 1.0]}},
            ValueError,
            "requires input qmaps",
        ),
        ({"axis": "imperfect_inversion", "inputs": QMAPS, "include": ["t1_map"]}, ValueError,
         "cannot also be degraded"),
    ],
)  # fmt: skip
def test_a_bad_construction_is_refused_by_name(kw, err, match):
    kw = {"axis": "rician", "theta": 0.5, "phase_encode_axis": -1, **kw}
    with pytest.raises(err, match=match):
        sio.Degrade(**kw)


def test_an_image_the_kernels_do_not_take_is_refused():
    change = sio.Degrade("rician", 0.5, phase_encode_axis=-1, seed=1)
    with pytest.raises((TypeError, ValueError), match="float32|complex64"):
        change(image(torch.ones(1, 8, 8, 2, dtype=torch.float64)))
    coil = sio.Degrade("coil_dropout", 0.5, phase_encode_axis=-1, seed=1)
    with pytest.raises(ValueError, match="coil"):
        coil(image(voxels(shape=(1, 24, 20, 2))))
