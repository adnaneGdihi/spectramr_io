"""The native resampler against the SimpleITK owners: ``Resample``, ``Affine``, ``ElasticDeformation``.

Goldens (``goldens/gen_interp_golden.py``) are the owners' outputs. Measured: every case on an
axis-aligned grid is bitwise (nearest, linear, B-spline; float32, float64, int16 labels; affine
and elastic transforms; a depth-1 slice). On an oblique grid ITK inverts the index-to-point
matrix with vnl's SVD and this kernel with a cofactor formula, so continuous indices differ by
ulps: linear/B-spline stay within 1e-6 relative (measured 9.4e-8), and a nearest voxel can only
differ where its index sits on a half-integer tie, which the oblique test asserts.
"""

import os
import signal
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

GOLDENS = Path(__file__).parent / "goldens"
NAMES = {0: "nearest", 1: "linear", 2: "bspline"}


def _cases():
    with np.load(GOLDENS / "interp_golden.npz") as z:
        ids = sorted({int(k.split("_")[0]) for k in z.files})
        return [{k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}_")} for i in ids]


def _oblique(grid):
    d = np.abs(np.asarray(grid[9:18]).reshape(3, 3))
    return not np.all((d == 0) | (d == 1))


def _run(c):
    kind, interp = int(c["kind"]), NAMES[int(c["interp"])]
    want = c["out"]
    x = c["x"].astype(want.dtype) if kind else c["x"]  # Affine and Elastic write float32
    src, dst = [float(v) for v in c["src"]], [float(v) for v in c["dst"]]
    out = np.empty((x.shape[0], *(int(v) for v in dst[:3])), x.dtype)
    if kind == 0:
        native.resample_into(x, out, src, dst, interp, float(c["default"]))
    elif kind == 1:
        a = [float(v) for v in c["affine"]]
        chain = [native.affine_py_inverse(a[0:3], a[3:6], a[6:9], a[9:12])]
        native.resample_into(x, out, src, dst, interp, float(c["default"]), chain=chain)
    else:
        mesh = [n - 3 for n in c["cp"].shape[:3]]
        control = native.bspline_control_grid(src, mesh)
        assert control == [float(v) for v in c["fixed"]], "initializer fixed parameters"
        coef = np.ascontiguousarray(c["cp"], np.float64)
        native.warp_bspline_into(x, out, src, control, coef, interp, float(c["default"]))
    return out, want


def _ids(c):
    kind = ("resample", "affine", "elastic")[int(c["kind"])]
    return f"{kind}-{NAMES[int(c['interp'])]}-{c['x'].dtype}-{c['x'].shape[1:]}"


ALIGNED = [c for c in _cases() if not _oblique(c["src"])]
OBLIQUE = [c for c in _cases() if _oblique(c["src"])]


@pytest.mark.parametrize("case", ALIGNED, ids=_ids)
def test_axis_aligned_grids_are_bitwise_the_owner(case):
    out, want = _run(case)
    assert out.dtype == want.dtype and out.tobytes() == want.tobytes()


@pytest.mark.parametrize("case", OBLIQUE, ids=_ids)
def test_oblique_grids_differ_only_by_index_rounding(case):
    out, want = _run(case)
    if NAMES[int(case["interp"])] != "nearest":
        assert np.max(np.abs(out - want)) <= 1e-6 * np.max(np.abs(want))
        return
    src, dst = np.asarray(case["src"]), np.asarray(case["dst"])
    to_index = np.linalg.inv(src[9:18].reshape(3, 3) * src[6:9])
    to_point = dst[9:18].reshape(3, 3) * dst[6:9]
    for _, i, j, k in np.argwhere(out != want):
        ci = to_index @ (dst[3:6] + to_point @ [i, j, k] - src[3:6])
        assert np.any(np.abs(ci - np.floor(ci) - 0.5) < 1e-9), (
            f"voxel {(i, j, k)} at {ci} is not a tie"
        )


def test_affine_map_matches_simpleitk_transform_point():
    for c in (c for c in _cases() if int(c["kind"]) == 1):
        a = [float(v) for v in c["affine"]]
        m = np.asarray(native.affine_py_inverse(a[0:3], a[3:6], a[6:9], a[9:12]))
        mapped = c["points"] @ m[:9].reshape(3, 3).T + m[9:]
        np.testing.assert_allclose(mapped, c["mapped"], rtol=0, atol=1e-12)


def test_thread_count_does_not_change_a_bit():
    c = next(c for c in _cases() if int(c["kind"]) == 2 and int(c["interp"]) == 2)
    x, src = c["x"].astype(np.float32), [float(v) for v in c["src"]]
    control = native.bspline_control_grid(src, [4, 4, 1])
    coef = np.ascontiguousarray(c["cp"], np.float64)
    outs = []
    for t in (1, 3, 8):
        out = np.empty_like(x)
        native.warp_bspline_into(x, out, src, control, coef, "bspline", 0.0, threads=t)
        outs.append(out.tobytes())
    assert outs[0] == outs[1] == outs[2]


def test_refusals():
    g = [4, 5, 6, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1]
    x = np.zeros((1, 4, 5, 6), np.float32)
    for name in ("lanczos", "gaussian", "label_gaussian"):
        with pytest.raises(ValueError, match="not implemented"):
            native.resample_into(x, np.empty_like(x), g, g, name)
    with pytest.raises(ValueError, match="not one of"):
        native.resample_into(x, np.empty_like(x), g, g, "Linear")
    with pytest.raises(ValueError, match="overlap"):
        native.resample_into(x, x, g, g, "linear")
    with pytest.raises(ValueError, match="float32 or float64"):
        lab = np.zeros((1, 4, 5, 6), np.int16)
        native.resample_into(lab, np.empty_like(lab), g, g, "linear")
    with pytest.raises(ValueError, match="src size"):
        native.resample_into(x, np.empty((1, 4, 5, 5), np.float32), g, g, "linear")
    with pytest.raises(ValueError, match="spacing"):
        bad = list(g)
        bad[6] = 0.0
        native.resample_into(x, np.empty_like(x), bad, g, "linear")


def test_runs_in_a_forked_child_after_the_parent_ran_it():
    c = ALIGNED[0]
    want, _ = _run(c)
    pid = os.fork()
    if pid == 0:
        signal.alarm(30)
        ok = False
        try:
            ok = _run(c)[0].tobytes() == want.tobytes()
        finally:
            os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child status {status}"
