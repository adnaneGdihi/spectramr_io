"""Device trajectories and analytic densities against the host builder and the owners' golden
(``goldens/mask_traj_golden.npz``). The device bytes equal the host's bit for bit on every
kind; the golden's SLEEF ``cos``/``sin`` differ from the shared ``sincos`` by an ulp, so against it
the coordinates agree to 1e-5 rad and the raster bins to the host test's 0.995. The CUDA cases
skip without a GPU or a ``--features cuda`` wheel."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
from spectramr_io import masks as tj

GOLDEN = Path(__file__).parent / "goldens" / "mask_traj_golden.npz"
BUILT_CUDA = hasattr(getattr(native, "_masks", None), "traj_cuda_build")
HAVE_CUDA = BUILT_CUDA and torch.cuda.is_available()
GPU = pytest.mark.skipif(not HAVE_CUDA, reason="needs --features cuda and a CUDA device")

#: kind, (h, w), params: every trajectory kind the owner builds, with the shapes that matter
#: (odd counts, one sample per spoke, a transition longer than the arm, accelerated EPI).
CASES = [
    ("radial", (40, 36), {}),
    ("radial", (40, 36), {"num_spokes": 16}),
    ("radial", (33, 50), {"num_spokes": 33, "samples_per_spoke": 50, "golden_angle": True}),
    ("radial", (8, 8), {"num_spokes": 3, "samples_per_spoke": 1}),
    ("radial", (8, 8), {"num_spokes": 5, "samples_per_spoke": 7}),
    ("golden_angle", (32, 48), {"num_spokes": 20}),
    ("golden_angle", (64, 64), {"num_spokes": 4096, "samples_per_spoke": 64}),
    ("spiral", (40, 36), {"num_arms": 6}),
    ("spiral", (40, 36), {"num_arms": 5, "num_turns": 3.5, "samples_per_arm": 90}),
    ("spiral", (32, 32), {"num_arms": 7, "samples_per_arm": 64, "golden_angle": True}),
    ("spiral", (8, 8), {"num_arms": 2, "samples_per_arm": 3}),
    ("epi", (40, 36), {}),
    ("epi", (40, 36), {"acceleration": 3}),
    ("epi", (7, 5), {"acceleration": 2}),
]


def _golden():
    with np.load(GOLDEN) as z:
        ids = sorted({int(k.split("_")[0]) for k in z.files})
        cases = [{k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}_")} for i in ids]
    out = []
    for c in cases:
        kind, (h, w) = str(c["kind"]), (int(c["h"]), int(c["w"]))
        p = json.loads(str(c["params"]))
        if kind == "golden_radial":
            side = max(h, w)
            req = ("golden_angle", {"num_spokes": 4 * side, "samples_per_spoke": side})
        elif kind == "golden_spiral":
            per = int(p["samples_per_arm"])
            arms = max(1, math.ceil(8 * h * w / per))
            req = ("spiral", {**p, "num_arms": arms, "golden_angle": True})
        elif kind in ("radial", "spiral"):
            req = (kind, {**p, "golden_angle": p.get("golden_angle", True)})
        else:
            continue
        out.append(pytest.param(req[0], (h, w), req[1], c, id=f"{kind}-{h}x{w}"))
    return out


def _bytes(t: torch.Tensor) -> bytes:
    return t.cpu().numpy().tobytes()


def test_the_backend_names_cpu_and_refuses_the_rest() -> None:
    assert tj.backend("cpu", op="trajectory") == "cpu"
    with pytest.raises(ValueError, match="no trajectory backend"):
        tj.backend("meta", op="trajectory")
    if not BUILT_CUDA:
        with pytest.raises(NotImplementedError, match="--features cuda"):
            tj.backend("cuda", op="trajectory")


def test_the_cpu_request_is_the_native_builder() -> None:
    k, d = tj.trajectory("radial", (16, 16), {"num_spokes": 5})
    want_k, want_d = native.masks.nufft_trajectory("radial", 16, 16, {"num_spokes": 5})
    assert k.numpy().tobytes() == want_k.tobytes() and d.numpy().tobytes() == want_d.tobytes()


@GPU
@pytest.mark.parametrize(("kind", "im", "params"), CASES)
def test_device_equals_host_bitwise(kind, im, params) -> None:
    dev = torch.device("cuda", torch.cuda.current_device())
    k, d = tj.trajectory(kind, im, params, device=dev)
    hk, hd = tj.trajectory(kind, im, params)
    assert k.shape == hk.shape and k.dtype == torch.float32 and k.device == dev
    assert _bytes(k) == hk.numpy().tobytes()
    assert _bytes(d) == hd.numpy().tobytes()


@GPU
@pytest.mark.parametrize(("kind", "im", "params", "gold"), _golden())
def test_device_matches_the_golden_trajectory(kind, im, params, gold) -> None:
    dev = torch.device("cuda", torch.cuda.current_device())
    k, _ = tj.trajectory(kind, im, params, device=dev)
    want = gold["traj"]
    assert tuple(k.shape) == want.shape
    assert np.abs(k.cpu().numpy() - want).max() <= 1e-5
    traj = np.ascontiguousarray(k.cpu().numpy())
    rows, cols, _ = native.masks.trajectory_bins("", *im, traj=traj)
    agree = np.mean((rows == gold["rows"]) & (cols == gold["cols"]))
    assert agree > 0.995, f"{agree:.4f} of the bins agree"


@GPU
def test_a_request_past_the_device_sincos_range_raises() -> None:
    dev = torch.device("cuda", torch.cuda.current_device())
    with pytest.raises(ValueError, match="2\\^19"):
        tj.trajectory("spiral", (16, 16), {"num_arms": 2, "num_turns": 1.0e6}, device=dev)
    with pytest.raises(ValueError, match="Unknown trajectory type"):
        tj.trajectory("cartesian", (8, 8), device=dev)


@GPU
def test_a_large_golden_radial_stays_bitwise() -> None:
    dev = torch.device("cuda", torch.cuda.current_device())
    p = {"num_spokes": 20_000, "samples_per_spoke": 96}
    k, d = tj.trajectory("golden_angle", (96, 96), p, device=dev)
    hk, hd = tj.trajectory("golden_angle", (96, 96), p)
    assert _bytes(k) == hk.numpy().tobytes() and _bytes(d) == hd.numpy().tobytes()
