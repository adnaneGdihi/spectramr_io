"""Every layout stage by its public name: alone against a chain, without spectramr, and on CUDA
against the host, on a subject and in a loader."""

from __future__ import annotations

import subprocess
import sys

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _layout_stage_cases import CASES, by_shape, image, pair, same, same_values, scoped
from spectramr_io import gpu
from spectramr_io._stage_names import STAGES

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
each = pytest.mark.parametrize("name", CASES)


@each
def test_a_chain_of_one_gives_what_the_stage_gives(name):
    make, subject, _ = CASES[name]
    got, want = scoped(sio.Compose([make()]), subject()), scoped(make(), subject())
    same(got, want)
    assert [n for n, _ in got.applied_transforms] == [n for n, _ in want.applied_transforms]
    assert got.applied_transforms[-1][0] == name


def test_the_stages_load_without_spectramr():
    names = [n for m in ("multi_echo", "resample_to_reference") for n in STAGES[m]] + list(CASES)
    code = f"import sys; sys.modules['spectramr'] = None; import spectramr_io as s; [getattr(s, n) for n in {names}]"
    subprocess.run([sys.executable, "-c", code], check=True)


@GPU
@each
@pytest.mark.parametrize("chained", [False, True])
def test_a_subject_on_cuda_gives_what_the_host_gives(name, chained):
    make, subject, bound = CASES[name]
    t = sio.Compose([make()]) if chained else make()
    got = scoped(t, subject().to("cuda"))
    assert all(v.data.is_cuda for v in got.values() if isinstance(v, sio.Image))
    same(got, scoped(t, subject()), bound)


def _data(name):
    make, subject, _ = CASES[name]
    return sio.SubjectsDataset([subject() for _ in range(3)], transform=sio.Compose([make()]))


@pytest.mark.xfail(strict=True, reason="the host loader drops the entries a Rust stage adds")
def test_a_host_loader_keeps_what_a_stage_adds():
    data = _data("SliceProfileTransform")
    assert set(next(iter(sio.SubjectsLoader(data, batch_size=3)))) == set(data[0])


@GPU
@each
def test_a_loader_on_cuda_gives_the_batches_of_the_host(name):
    def batch(**kw):
        sio.seed(3)
        return next(iter(sio.SubjectsLoader(_data(name), batch_size=3, **kw)))

    got, want = batch(device="cuda"), batch()
    assert set(got) >= set(want)  # the host loader may lack what a stage added, see above
    for key, w in want.items():
        if isinstance(w, dict):
            assert got[key]["data"].is_cuda
            same_values(got[key]["data"], w["data"], CASES[name][2], key)
        elif torch.is_tensor(w):
            same_values(got[key], w, CASES[name][2], key)
        else:
            assert list(got[key]) == list(w), key


@GPU
def test_a_walk_that_keeps_every_image_runs_on_cuda_and_another_is_refused():
    t = sio._ResampleToReferenceTransform(by_shape)
    s = pair()
    got = t(s.to("cuda"))
    assert got["target"].data.is_cuda and torch.equal(got["target"].data.cpu(), s["target"].data)
    uneven = sio.Subject(input=image(), target=image((1, 6, 8, 6)))
    with pytest.raises(NotImplementedError, match="_ResampleToReferenceTransform"):
        t(uneven.to("cuda"))


@GPU
def test_the_file_reading_step_is_refused_on_cuda_by_name():
    with pytest.raises(NotImplementedError, match="BundleMultiEcho"):
        sio.BundleMultiEcho()(pair().to("cuda"))
