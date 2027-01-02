"""Every coil stage on a CUDA subject and in a CUDA loader against the same call on the host."""

from __future__ import annotations

import pytest
from _device_parity import assert_close
from _mri_coil_cases import CASES, image_subject, images, run, sio, torch
from spectramr_io import gpu

pytestmark = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)

#: Relative to the peak of each output; ESPIRiT's maps end an eigenproblem and a virtual coil is
#: defined up to a phase.
TOLERANCE = {"espirit": 2e-3}


def _comparable(case, outputs):
    if case != "compress":
        return outputs
    return {k: v.abs() if v.is_complex() else v for k, v in outputs.items()}


@pytest.mark.parametrize("case", CASES)
def test_a_subject_on_cuda_gives_the_hosts_output(case, tmp_path):
    make, subject = CASES[case]
    want = _comparable(case, images(run(make(tmp_path), subject())))
    done = run(make(tmp_path), subject().to("cuda"))
    got = _comparable(case, images(done))
    assert got.keys() == want.keys()
    assert all(v.data.is_cuda for v in done.values() if isinstance(v, sio.Image))
    for key, v in want.items():
        assert got[key].dtype == v.dtype, key
        assert_close(got[key], v, TOLERANCE.get(case, 2e-5), key)


@pytest.mark.parametrize("case", CASES)
def test_a_cuda_loader_gives_what_the_calls_on_the_host_give(case, tmp_path):
    make, subject = CASES[case]
    subjects = [subject(), subject()]
    for i, s in enumerate(subjects):
        s["file_id"] = f"f{i}"
    stage = make(tmp_path)
    loader = sio.SubjectsLoader(
        sio.SubjectsDataset(subjects, transform=stage), batch_size=2, device="cuda"
    )
    sio.seed(4)
    try:
        batch = {k: v["data"] for k, v in next(iter(loader)).items() if isinstance(v, dict)}
    finally:
        sio.seed(None)
    items = []
    for i, s in enumerate(subjects):
        with sio.draw_scope(str(i), pass_index=0, seed=4):
            items.append(stage(s))
    want = {
        k: torch.stack([s[k].data for s in items])
        for k, v in items[0].items()
        if isinstance(v, sio.Image)
    }
    got, want = _comparable(case, batch), _comparable(case, want)
    assert got.keys() == want.keys()
    for key, v in want.items():
        assert got[key].is_cuda
        assert_close(got[key], v, TOLERANCE.get(case, 2e-5), key)


def test_the_foreground_mask_reads_files_and_is_refused_on_cuda():
    with pytest.raises(NotImplementedError, match="ForegroundMaskExtractor"):
        sio.ForegroundMaskExtractor()(image_subject().to("cuda"))
