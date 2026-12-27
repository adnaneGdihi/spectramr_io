"""Truncated, corrupt and hostile ParaVision files raise in bounded memory, each read in a child."""

import contextlib
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("spectramr_io", reason="build it first")

from spectramr_io.testing import bruker as synth
from spectramr_io.testing.bruker import Raw

CAP_KB = 300 * 1024
_PROBE = """
import sys, spectramr_io as n
try:
    getattr(n, sys.argv[1])(sys.argv[2])
except Exception as e:
    print("RAISED", type(e).__name__, str(e)[:200])
else:
    print("RETURNED")
print("RSS", next(l.split()[1] for l in open("/proc/self/status") if l.startswith("VmHWM")))
"""


def _run(path, fn="read_bruker"):
    r = subprocess.run(
        [sys.executable, "-c", _PROBE, fn, str(path)], capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 0, r.stderr[-800:]
    out, rss = r.stdout.strip().splitlines()
    assert int(rss.split()[1]) < CAP_KB, rss
    return out


DATA = np.ones((4, 2, 16), np.complex64)


@pytest.mark.parametrize(
    "acqp",
    [
        {"ACQ_size": [32, 2**62]},
        {"ACQ_size": [2**62, 4]},
        {"NR": 2**63 - 1, "NI": 2**63 - 1},
        {"NR": 2**64},
        {"NI": -1},
        {"ACQ_size": Raw("( 2 )\n@999999999999*(32)")},
        {"ACQ_size": Raw("( 2 )\n32 (4")},
        {"ACQ_size": Raw("( 2 )\n<32 4")},
        {"ACQ_obj_order": Raw("( 9 )\n" + "@4000*(" * 30 + "1" + ")" * 30)},
        {"ACQ_phase_factor": 0},
        {"GRPDLY": "fast"},
    ],
)
def test_hostile_acqp(tmp_path, acqp):
    assert _run(synth.write_fid(tmp_path / "5", DATA, acqp=acqp)).startswith("RAISED ValueError")


def test_hostile_job_records(tmp_path):
    for i, job in enumerate(
        [
            "(32, 1, 0, 4, 1, 1, 9223372036854775807, 1, <job0>)",
            "(32, 1, <job0>)",
            "(x, 1, 0, 4, 1, 1, 4, 1, <job0>)",
        ]
    ):
        path = synth.write_rawdata(tmp_path / str(i), DATA, acqp={"ACQ_jobs": Raw(f"( 1 )\n{job}")})
        assert _run(path).startswith("RAISED")


def test_every_truncation_raises(tmp_path):
    path = synth.write_fid(tmp_path / "5", DATA)
    whole = path.read_bytes()
    for n in (0, 1, 1024, len(whole) - 1024, len(whole) - 1):
        path.write_bytes(whole[:n])
        assert "truncated" in _run(path)
    image = synth.write_2dseq(tmp_path / "5", np.ones((8, 6, 3)))
    image.write_bytes(image.read_bytes()[:-1])
    assert _run(image, "read_bruker_2dseq").startswith("RAISED ValueError")


def test_parameter_files_cut_anywhere_never_kill_the_reader(tmp_path):
    import spectramr_io as sio

    path = synth.write_fid(tmp_path / "5", DATA, method={"PVM_EncSteps1": [-2, -1, 0, 1]})
    for name in ("acqp", "method"):
        text = (path.parent / name).read_bytes()
        for n in range(0, len(text), 3):
            (path.parent / name).write_bytes(text[:n])
            with contextlib.suppress(ValueError, NotImplementedError):
                sio.read_bruker(path)
        (path.parent / name).write_bytes(bytes(range(256)) * 20)
        with pytest.raises(ValueError, match="JCAMP"):
            sio.read_bruker(path)
        (path.parent / name).write_bytes(text)


@pytest.mark.parametrize(
    "visu",
    [
        {"VisuCoreSize": [2**40, 2**40]},
        {"VisuCoreSize": [0, 6]},
        {"VisuCoreFrameCount": -3},
        {"VisuCoreDataSlope": [1.0, 2.0]},
        {"VisuCorePosition": [1.0, 2.0]},
        {"VisuFGOrderDesc": Raw("( 1 )\n(99, <FG_SLICE>, <>, 0, 1)")},
    ],
)
def test_hostile_visu_pars(tmp_path, visu):
    if "VisuCorePosition" in visu:
        visu = {**visu, "VisuCoreOrientation": np.eye(3).reshape(1, 9)}
    path = synth.write_2dseq(tmp_path / "5", np.ones((8, 6, 3)), visu=visu)
    assert _run(path, "read_bruker_2dseq").startswith("RAISED ValueError")
