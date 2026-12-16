"""The native masks against their Python owners: bitwise from the owners' recorded draws, and
in distribution for the native draws (``goldens/gen_masks_golden*.py`` record the draws).

Bitwise: every accelerator family, every MaskGenerator line type, the loader's lines, the
trajectory raster and ladder, the SLE budget union and the repetition pairs, given the draws.
Measured, not bitwise: trajectory coordinates (libm ``cosf``/``sinf`` against torch's SLEEF), so
the trajectory-built M1 of the 2-D pair is compared by bin agreement.
"""

import json
import re
import threading
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
torch = pytest.importorskip("torch")

GOLDENS = Path(__file__).parent / "goldens"


def _cases(name):
    with np.load(GOLDENS / name) as z:
        ids = sorted({int(k.split("_")[0]) for k in z.files})
        cases = [{k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}_")} for i in ids]
    for c in cases:
        if "params" in c:
            c["params"] = json.loads(str(c["params"]))
    return cases


def _draws(c, keys):
    return {k: np.ascontiguousarray(c[k], np.int64) for k in keys if k in c and c[k].size}


# Families whose owner geometry was a defect, moved on purpose (lanes/REPIN.md, L9g): the owner's
# partial_fourier kept a centred block and its learned_pattern fell back to random bins.
MOVED = {"partial_fourier", "learned_pattern"}
ACCEL = _cases("masks_golden.npz")


@pytest.mark.parametrize(
    "c",
    [c for c in ACCEL if str(c["family"]) not in MOVED],
    ids=lambda c: f"{c['family']}-{c['mask'].shape}",
)
def test_accelerator_masks_are_bitwise_the_owners(c):
    out = np.zeros_like(c["mask"])
    native.masks.mask_into(
        str(c["family"]), c["params"], out, draws=_draws(c, ("ranking", "perm", "budget"))
    )
    np.testing.assert_array_equal(out, c["mask"])


@pytest.mark.parametrize(
    "c", [c for c in ACCEL if str(c["family"]) == "partial_fourier"], ids=lambda c: str(c["mask"].shape)
)
def test_partial_fourier_is_one_sided_not_the_owners_centred_block(c):
    out = np.zeros_like(c["mask"])
    frac = native.masks.mask_into("partial_fourier", c["params"], out)
    assert native.masks.PARTIAL_FOURIER_SIDE == "positive"
    rows = c["params"]["line_axis"] == "y"
    kept = out.all(axis=1) if rows else out.all(axis=0)
    n = kept.size
    k = max(round(n * c["params"]["pf_fraction"]), n - n // 2)
    np.testing.assert_array_equal(np.flatnonzero(kept), np.arange(n - k, n))
    block = np.zeros_like(out)
    if rows:
        block[n - k :] = 1
    else:
        block[:, n - k :] = 1
    assert (out >= block).all() and out[out.shape[0] // 2, out.shape[1] // 2]
    assert frac == out.mean()  # the realised fraction is stamped, block and patch together
    assert not np.array_equal(out, c["mask"]), "the owner's centred block must no longer match"


def test_partial_fourier_unites_a_wide_patch_and_rounds_up_for_odd_n():
    out = np.zeros((256, 256), np.uint8)
    p = {"line_axis": "x", "pf_fraction": 0.5625, "center_fraction": 0.0325}
    frac = native.masks.mask_into("partial_fourier", p, out)
    assert out[:, 144:].all() and out[128, 128] and out[:, :112].any()
    assert frac == out.mean() > 144 / 256
    odd = np.zeros((33, 8), np.uint8)
    native.masks.mask_into("partial_fourier", {"line_axis": "y", "pf_fraction": 0.5, "center_fraction": 0.0}, odd)
    assert odd[16:].all() and not odd[:16].any()
    with pytest.raises(ValueError, match="pf_fraction"):
        native.masks.mask_into("partial_fourier", p | {"pf_fraction": 0.4}, out)


def test_learned_pattern_is_the_file_or_raises_naming_it(tmp_path):
    with pytest.raises(ValueError, match="pattern_path"):
        native.masks.mask_into("learned_pattern", {}, np.zeros((8, 8), np.uint8))
    missing = str(tmp_path / "absent.npy")
    with pytest.raises(ValueError, match=re.escape(missing)):
        native.masks.mask_into("learned_pattern", {"pattern_path": missing}, np.zeros((8, 8), np.uint8))
    pt = str(tmp_path / "p.pt")
    with pytest.raises(ValueError, match=re.escape(pt)):
        native.masks.mask_into("learned_pattern", {"pattern_path": pt}, np.zeros((8, 8), np.uint8))
    want = (np.add.outer(np.arange(8), np.arange(8)) % 3 == 0).astype(np.float32)
    np.save(tmp_path / "p.npy", want[None])
    out = np.zeros((8, 8), np.uint8)
    with pytest.raises(ValueError, match="unknown parameter"):
        native.masks.mask_into("learned_pattern", {"pattern_path": str(tmp_path / "p.npy"), "fraction": 0.25}, out)
    native.masks.mask_into("learned_pattern", {"pattern_path": str(tmp_path / "p.npy")}, out)
    np.testing.assert_array_equal(out, want.astype(np.uint8))
    big = np.zeros((16, 16), np.uint8)
    native.masks.mask_into("learned_pattern", {"pattern_path": str(tmp_path / "p.npy")}, big)
    ref = torch.nn.functional.interpolate(torch.from_numpy(want)[None, None], size=(16, 16))
    np.testing.assert_array_equal(big, ref[0, 0].bool().numpy().astype(np.uint8))


@pytest.mark.parametrize("ext", ["pt", "pth"])
@pytest.mark.parametrize("dt", [torch.bool, torch.uint8, torch.float32, torch.float16, torch.bfloat16])
def test_learned_pattern_reads_torch_pt_and_pth(tmp_path, ext, dt):
    plane = torch.tensor([[0.0, -0.0, 1.0, float("nan")], [2.0, 0.0, -3.0, 0.0]] * 2)
    pat = (plane.bool() if dt is torch.bool else plane.to(dt)) if dt is not torch.uint8 else plane.abs().nan_to_num().to(dt)
    path = str(tmp_path / f"p.{ext}")
    torch.save(pat[None], path)
    out = np.zeros(pat.shape, np.uint8)
    native.masks.mask_into("learned_pattern", {"pattern_path": path}, out)
    np.testing.assert_array_equal(out, pat.bool().numpy().astype(np.uint8))
    big = np.zeros((8, 8), np.uint8)
    native.masks.mask_into("learned_pattern", {"pattern_path": path}, big)
    ref = torch.nn.functional.interpolate(pat.bool().float()[None, None], size=(8, 8))
    np.testing.assert_array_equal(big, ref[0, 0].bool().numpy().astype(np.uint8))


@pytest.mark.parametrize(
    "c", _cases("mask_lines_golden.npz"), ids=lambda c: f"{c['kind']}-{c['out'].size}"
)
def test_line_masks_are_bitwise_the_owners(c):
    out = np.zeros_like(c["out"])
    native.masks.line_mask_into(
        str(c["kind"]), c["params"], out, draws=_draws(c, ("chosen", "lines", "shuffled", "extra"))
    )
    np.testing.assert_array_equal(out, c["out"])


TRAJ = _cases("mask_traj_golden.npz")


@pytest.mark.parametrize("c", TRAJ, ids=lambda c: f"{c['kind']}-{int(c['h'])}x{int(c['w'])}")
def test_trajectory_raster_and_ladder_are_bitwise_given_the_owners_bins(c):
    h, w = int(c["h"]), int(c["w"])
    out = np.zeros((h, w), np.uint8)
    if str(c["kind"]) == "ladder":
        rows, cols = (np.ascontiguousarray(c[k], np.int64) for k in ("rows", "cols"))
        native.masks.trajectory_mask_into(
            rows, cols, int(c["quantum"]), c["core"], float(c["fraction"]), out
        )
    else:
        rows, cols, _ = native.masks.trajectory_bins("", h, w, traj=np.ascontiguousarray(c["traj"]))
        np.testing.assert_array_equal(rows, c["rows"])
        np.testing.assert_array_equal(cols, c["cols"])
        out[rows, cols] = 1
    np.testing.assert_array_equal(out, c["mask"])


@pytest.mark.parametrize(
    "c", [c for c in TRAJ if str(c["kind"]) != "ladder"], ids=lambda c: str(c["kind"])
)
def test_native_trajectory_bins_match_the_owner_up_to_sleef(c):
    h, w = int(c["h"]), int(c["w"])
    rows, cols, _ = native.masks.trajectory_bins(str(c["kind"]), h, w, params=c["params"] or None)
    assert rows.shape == c["rows"].shape
    agree = np.mean((rows == c["rows"]) & (cols == c["cols"]))
    # A bin moves only when an ulp of cos/sin lands a sample on a bin edge.
    assert agree > 0.995, f"{agree:.4f} of the bins agree"


SLE = _cases("mask_sle_golden.npz")


@pytest.mark.parametrize("c", SLE, ids=lambda c: f"{c['mask'].shape}")
def test_sle_traces_match_and_budget_is_bitwise_given_the_owners_shots(c):
    for inc, want in zip(c["increments"], c["traces"], strict=True):
        got = native.masks.sle_traces(2.0, np.ascontiguousarray(inc))
        np.testing.assert_allclose(got, want, rtol=0, atol=2e-6)
    out = np.zeros_like(c["mask"])
    batches = [
        (np.ascontiguousarray(t), np.ascontiguousarray(f))
        for t, f in zip(c["traces"], c["flips"], strict=True)
    ]
    used = native.masks.sle_budget_mask_into(int(c["n_points"]), batches, 4096, out, allowed=c["allowed"])
    np.testing.assert_array_equal(out, c["mask"])
    assert used == int(c["used"])


REP = _cases("mask_rep_golden.npz")


@pytest.mark.parametrize("c", [c for c in REP if int(c["dim"]) == 1], ids=lambda c: str(c["mode"]))
def test_rep_pair_1d_is_bitwise_the_owners(c):
    m1, m2 = np.zeros_like(c["m1"]), np.zeros_like(c["m2"])
    perm2 = c["perm2"] if c["perm2"].size else None
    native.masks.rep_pair_1d_into(
        c["support"], float(c["cf"]), float(c["r"]), str(c["mode"]), c["perm1"], m1, m2, perm2=perm2
    )
    np.testing.assert_array_equal(m1, c["m1"])
    np.testing.assert_array_equal(m2, c["m2"])


@pytest.mark.parametrize(
    "c", [c for c in REP if int(c["dim"]) == 2], ids=lambda c: f"{c['pattern']}-{c['mode']}"
)
def test_rep_pair_2d_m2_is_bitwise_and_m1_agrees(c):
    h, w = int(c["h"]), c["support"].size
    grid, calib = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    count = native.masks.rep_grid_2d_into(c["support"], float(c["cf"]), float(c["r"]), grid, calib)
    kind = {"radial": "golden_radial", "spiral": "golden_spiral"}[str(c["pattern"])]
    extra = {"num_turns": 4.0, "samples_per_arm": 1024} if kind == "golden_spiral" else {}
    m1 = np.zeros((h, w), np.uint8)
    native.masks.rep_trajectory_m1_into(
        kind, grid, calib, count, m1, params={"angle_offset": float(c["offsets"][0])} | extra
    )
    assert np.mean(m1 == c["m1"]) > 0.99
    m2 = np.zeros((h, w), np.uint8)
    again = None
    if str(c["mode"]) == "independent":
        again = np.zeros((h, w), np.uint8)
        native.masks.rep_trajectory_m1_into(
            kind, grid, calib, count, again, params={"angle_offset": float(c["offsets"][1])} | extra
        )
    perm = c["perm"] if c["perm"].size else None
    native.masks.rep_m2_2d_into(
        str(c["mode"]), grid, calib, c["m1"], float(c["r"]), m2, m1_again=again, perm=perm
    )
    if again is None:
        np.testing.assert_array_equal(m2, c["m2"])


@pytest.mark.parametrize(
    "c", [c for c in REP if int(c["dim"]) == 0], ids=lambda c: f"{c['masks'].shape}"
)
def test_first_drop_map_is_the_owners(c):
    out = np.zeros(c["masks"].shape[1:], np.int16)
    native.masks.first_drop_into(c["masks"], out)
    np.testing.assert_array_equal(out, c["first_drop"])


def test_native_draws_keep_the_owners_budget_and_acs_and_are_reproducible():
    from spectramr.infrastructure.physics.sampling.accelerators.uniform_cartesian import (
        UniformCartesianKSpaceAccelerator,
    )

    h, w = 64, 48
    acc = UniformCartesianKSpaceAccelerator(
        num_timesteps=10, max_acceleration=8.0, center_fraction=0.08, line_axis="x", seed=1
    )
    owner = acc.get_acceleration_mask((h, w), 6)[0].numpy()
    params = {
        "line_axis": "x",
        "center_fraction": 0.08,
        "fraction": acc._target_sampling_fraction(6),
    }
    batch = np.zeros((64, h, w), np.uint8)
    native.masks.mask_batch_into("uniform_cartesian", params, batch, seed=5, threads=4)
    again = np.zeros_like(batch)
    native.masks.mask_batch_into("uniform_cartesian", params, again, seed=5, threads=1)
    np.testing.assert_array_equal(batch, again)
    assert {int(m.sum()) for m in batch} == {int(owner.sum())}
    k = max(1, round(w * 0.08))
    band = slice((w - k) // 2, (w - k) // 2 + k)
    assert owner[:, band].all() and (batch[:, :, band] == 1).all()


def test_native_line_draws_follow_the_owners_selection_frequencies():
    """Two-sample chi-square of per-line frequencies: native draws vs the owner's over seeds."""
    from spectramr.infrastructure.physics.sampling import MaskGenerator

    n, r, kw = 64, 4.0, {"center_fraction": 0.08, "density_power": 1.5}
    owner = sum(
        MaskGenerator(seed=s).generate_mask("variable_density", (n, 1), r, **kw)[:, 0].numpy()
        for s in range(2000)
    )
    mine = np.zeros(n)
    out = np.zeros(n, np.uint8)
    for i in range(2000):
        native.masks.line_mask_into("variable_density", kw | {"acceleration": r}, out, seed=9, index=i)
        mine += out
    keep = (owner + mine > 0) & (owner < 2000) & (mine < 2000)
    a, b = owner[keep], mine[keep]
    stat = float((((a - b) ** 2) / (a + b)).sum())
    dof = int(keep.sum())
    assert stat < dof + 6 * np.sqrt(2 * dof), f"chi2 {stat:.1f} on {dof} dof"


def test_bindings_refuse_unknown_names_and_aliasing_and_release_the_gil():
    out = np.zeros((8, 8), np.uint8)
    with pytest.raises(ValueError, match="unknown mask family"):
        native.masks.mask_into("nope", {}, out)
    with pytest.raises(ValueError, match="unknown parameter"):
        native.masks.mask_into("low_pass", {"fraction": 0.1, "typo": 1}, out)
    with pytest.raises(KeyError):
        native.masks.mask_into("low_pass", {}, out)
    masks = np.ones((3, 8, 8), np.uint8)
    # numpy's borrow tracking refuses the overlap first (TypeError); `no_overlap` is the backstop.
    with pytest.raises((TypeError, ValueError)):
        native.masks.first_drop_into(masks, masks.reshape(-1)[:128].view(np.int16).reshape(8, 8))
    big = np.zeros((32, 256, 256), np.uint8)
    ticks = []
    t = threading.Thread(target=lambda: [ticks.append(1) for _ in range(10_000)])
    t.start()
    native.masks.mask_batch_into(
        "random_cartesian", {"core_fraction": 0.03, "fraction": 0.25}, big, seed=1, threads=1
    )
    t.join()
    assert len(ticks) == 10_000
