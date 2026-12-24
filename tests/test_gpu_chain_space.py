"""The spatial stages of ``run_chain`` where images differ: spaced affines, label maps, dtypes the
device kernels do not read, images over one buffer, and what stays refused."""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io")
from spectramr_io import _native, gpu

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)
import test_gpu_chain as G
from test_gpu_chain import GPU, _compare, _items, _key, _moved

if gpu.available():
    from spectramr_io.gpu_chain import run_chain


def _project():
    import spectramr.data.plane.project as P

    return P


WARPS = {
    "affine": lambda p: T.RandomAffine(0.2, 20, 3, p=p),
    "affine-mean": lambda p: T.RandomAffine(0.2, 20, default_pad_value="mean", p=p),
    "affine-otsu": lambda p: T.RandomAffine(0.2, 20, default_pad_value="otsu", p=p),
    "affine-bspline": lambda p: T.RandomAffine(
        0.2, 20, image_interpolation="bspline", default_pad_label=4, p=p
    ),
    "elastic": lambda p: T.RandomElasticDeformation(7, 1.0, p=p),
    "anisotropy": lambda p: T.RandomAnisotropy(p=p),
    "flip": lambda p: T.RandomFlip(axes=(0, 1, 2), flip_probability=0.6, p=p),
}


@GPU
@pytest.mark.parametrize("p", [1.0, 0.5])
@pytest.mark.parametrize("label", [torch.float32, torch.uint8, torch.int16])
@pytest.mark.parametrize("name", WARPS)
def test_a_warp_moves_images_and_label_maps_as_the_host(name, label, p):
    if p < 1 and label != torch.float32 and name.startswith(("affine", "elastic")):
        pytest.skip("the host turns these labels to float32, so its items form no batch")
    _compare(T.Compose([WARPS[name](p)]), 0.0, _items(label=label))


@GPU
def test_a_gate_that_changes_a_label_dtype_on_some_items_is_refused():
    chain = T.Compose([T.RandomAffine(p=0.5)])
    with pytest.raises(ValueError, match="only some items"):
        run_chain(chain, _moved(_items(label=torch.uint8)), key=_key())


@GPU
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128, torch.uint8, torch.float64])
@pytest.mark.parametrize("shape", [(2, 9, 7, 5), (3, 8, 11, 1)])
def test_a_flip_moves_any_dtype(dtype, shape):
    items = _items(shape)
    for s in items:
        x = s["input"].data * 200
        s["input"].set_data((x + 1j * x.flip(1) if dtype.is_complex else x).to(dtype))
    _compare(T.Compose([T.Flip((0, 2)), T.RandomFlip(axes=(0, 1, 2), p=0.5)]), 0.0, items)


GRIDS = {
    "crop": lambda: T.Crop((1, 2, 0, 3, 1, 0)),
    "pad": lambda: T.Pad((1, 2, 0, 3, 1, 0)),
    "resample": lambda: T.Resample((1.5, 1.5, 2.0)),
    "resample-onto": lambda: T.Resample("target"),
    "resize": lambda: T.Resize((16, 20, 8)),
    "anisotropy": lambda: T.RandomAnisotropy(),
}


@GPU
@pytest.mark.parametrize("name", GRIDS)
def test_the_stage_after_a_new_grid_reads_its_affine(name):
    """The blur's sigmas and the warp's map are in mm: each needs the affine the grid stage left."""
    chain = [GRIDS[name](), T.RandomBlur(std=(0.5, 1.5)), T.RandomAffine(0.1, 10, 1)]
    _compare(T.Compose(chain), 0.0)


@GPU
@pytest.mark.parametrize("name", [*GRIDS, "affine", "elastic", "flip"])
def test_images_over_one_buffer_run_once(name, monkeypatch):
    make = GRIDS.get(name) or (lambda: WARPS[name](1.0))
    if name == "resample-onto":
        pytest.skip("the target is the image the others move onto")
    items = _items((1, 18, 16, 6))
    for s in items:
        s["target"].set_data(s["input"].data.clone())
    batch = _moved(items)
    batch["target"] = {**batch["target"], "data": batch["input"]["data"]}
    got = run_chain(T.Compose([make()]), batch, key=_key())
    assert got["target"]["data"] is got["input"]["data"]
    monkeypatch.setattr(G, "_moved", lambda _: batch)
    _compare(T.Compose([make()]), 0.0, items)


@GPU
@pytest.mark.parametrize("coils", [4, 70])
def test_svd_compression_stamps_what_it_saw_in_a_chain(coils):
    """The stamp gan_mri's Python step adds by hand, from the stage itself."""
    from test_stage_cuda_contract import _shell

    x = torch.randn((G.B, coils, 14, 12, 2), dtype=torch.complex64)
    options = {
        "num_virtual_coils": 3, "calibration_lines": None, "basis_solver": "svd", "non_coil": (),
        "observed": True,
    }  # fmt: skip
    items = [
        T.Subject(input=T.ScalarImage(tensor=x[k]), mask=torch.ones(1, 14, 12, 2), file_id=f"f{k}")
        for k in range(G.B)
    ]
    chain = T.Compose([_shell("SVDCoilCompressionOnInput", options)])
    got = _compare(chain, 0.0, items)
    want = f"num_virtual_coils=3;calibration_lines=full_fov;fit_key=input;physical_coils={coils}"
    assert got["coil_compression"] == [f"svd_on_input;{want};identity=false"] * G.B


def _lesion(**kwargs):
    return T.Compose([_project().SyntheticLesionTransform(n_lesions=3, **kwargs)])


@GPU
@pytest.mark.parametrize("seed", [{"run_seed": 11}, {"seed": 4}])
def test_lesions_are_drawn_from_each_samples_own_stream(seed):
    _compare(_lesion(**seed), 2.5e-7, _items((1, 18, 16, 6)))


@GPU
def test_what_a_warp_or_a_lesion_cannot_do_is_refused_by_name():
    items = _items((1, 18, 16, 6))
    for s in items:
        s["brain_mask"] = T.LabelMap(tensor=torch.ones(1, 18, 16, 6), affine=s["input"].affine)
    with pytest.raises(NotImplementedError, match="no brain_mask"):
        run_chain(_lesion(run_seed=1), _moved(items), key=_key())
    batch = _moved(_items((1, 18, 16, 6)))
    batch["acquisition_params"] = ["a"] * G.B
    with pytest.raises(NotImplementedError, match="acquisition_params"):
        run_chain(_lesion(run_seed=1), batch, key=_key())
    items = _items()
    for s in items:
        s["input"].set_data(s["input"].data.double())
    with pytest.raises(NotImplementedError, match="takes a float32 image, got float64"):
        run_chain(T.Compose([T.RandomAffine()]), _moved(items), key=_key())
    for stage in (T.RandomElasticDeformation, T.RandomAnisotropy):
        chain = T.Compose([stage(image_interpolation="bspline")])
        with pytest.raises(NotImplementedError, match="B-spline"):
            _native.ChainCursor(chain, 1, 0, ["a"], [0])


@GPU
def test_a_warp_warns_as_the_host_does():
    chain = T.Compose([T.RandomElasticDeformation(7, 30.0)])
    with pytest.warns(RuntimeWarning, match="folding may occur"):
        run_chain(chain, _moved(_items()), key=_key())
