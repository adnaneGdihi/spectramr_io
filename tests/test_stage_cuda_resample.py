"""The CUDA `Resample` body, launched directly while unregistered (`_piece=True`, parity builds):
data, type and affine of every image bitwise the host stage's, over targets, dtypes, kinds and
interpolations."""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
T = pytest.importorskip("spectramr.data.plane")
GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage
B = 3


def _affine(k):
    a = np.diag([0.9, 1.1 + 0.25 * k, 2.0, 1.0])
    a[:3, 3] = [k, 2.0, -1.0]
    return a


def _subjects(dtype, shape=(9, 7, 5)):
    g = torch.Generator().manual_seed(3)
    out = []
    for k in range(B):
        x = (torch.rand((1, *shape), generator=g) * 50 - 10).to(dtype)
        s = torch.randint(0, 5, (1, *shape), generator=g).to(dtype)
        ref = torch.rand((1, 4, 6, 3), generator=g)
        out.append(T.Subject(t1=T.ScalarImage(tensor=x, affine=_affine(k)),
                             seg=T.LabelMap(tensor=s, affine=_affine(k)),
                             ref=T.ScalarImage(tensor=ref, affine=np.diag([2.0, 1.2, 1.5, 1.0])),
                             file_id=f"f{k}"))  # fmt: skip
    return out


def _run(stage, dtype, shape=(9, 7, 5)):
    want = nat.plane_collate([stage(s) for s in _subjects(dtype, shape)])
    given = nat.plane_collate(_subjects(dtype, shape))
    batch = {k: ({**v, "data": v["data"].cuda()} if isinstance(v, dict) else v)
             for k, v in given.items()}  # fmt: skip
    dev = gpu_stage.stage("Resample", batch, stage._plane_options(), image="t1", _piece=True)
    for key in ("t1", "seg", "ref"):
        d, w = dev[key], want[key]
        assert d["type"] == w["type"], key
        assert (tuple(d["data"].shape), d["data"].dtype) == (tuple(w["data"].shape), w["data"].dtype)
        assert torch.equal(d["data"].cpu(), w["data"]), key
        a = d["affine"].cpu().numpy() if torch.is_tensor(d["affine"]) else np.asarray(d["affine"])
        assert np.array_equal(a.view(np.int64), np.asarray(w["affine"]).view(np.int64)), key


DTYPES = [torch.float32, torch.float64, torch.int8, torch.uint8, torch.int16, torch.int32,
          torch.int64]  # fmt: skip


@GPU
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("interp", ["nearest", "linear"])
@pytest.mark.parametrize("target", [1.5, (0.7, 1.3, 2.5), "ref"])
def test_resample_is_the_hosts(dtype, interp, target) -> None:
    _run(T.Resample(target, image_interpolation=interp), dtype)


@GPU
def test_a_grid_target_and_scalars_only() -> None:
    grid = ((5, 6, 4), np.diag([1.7, 1.1, 2.2, 1.0]))
    _run(T.Resample(grid, image_interpolation="linear"), torch.float32)
    _run(T.Resample(1.25, scalars_only=True), torch.int16)


@GPU
def test_include_exclude_and_a_flat_axis() -> None:
    _run(T.Resample(1.5, include=["seg"]), torch.float32)
    _run(T.Resample(1.5, exclude=["seg"]), torch.float32)
    _run(T.Resample((1.0, 0.8, 1.0)), torch.float32, shape=(9, 7, 1))


@GPU
def test_the_host_refusals_raise_the_hosts_text() -> None:
    subs = _subjects(torch.float16)
    with pytest.raises(TypeError) as host:
        T.Resample(1.5)(subs[0])
    given = nat.plane_collate(_subjects(torch.float16))
    batch = {k: ({**v, "data": v["data"].cuda()} if isinstance(v, dict) else v)
             for k, v in given.items()}  # fmt: skip
    with pytest.raises(TypeError) as dev:
        gpu_stage.stage("Resample", batch, T.Resample(1.5)._plane_options(), image="t1",
                        _piece=True)  # fmt: skip
    assert str(dev.value) == str(host.value)
