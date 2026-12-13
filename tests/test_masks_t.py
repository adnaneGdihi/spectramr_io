"""The timestep masks against their Python owners and on every device.

Bitwise: every accelerator family at every timestep of five ladders, given the owner's recorded
draws (``goldens/gen_masks_golden_t.py``), and the ladder's ``R(t)``. In distribution: the native
``(seed, index)`` draws, whose budgets are exact for the families that draw a fixed number of bins.
Planted violations at the end show that the nesting, direction and rounding checks can fail.
"""

import json
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
torch = pytest.importorskip("torch")
smasks = pytest.importorskip("spectramr_io.masks")

GOLDENS = Path(__file__).parent / "goldens"
KINDS = ("ranking", "perm", "budget")
# Families whose owner geometry was a defect, moved on purpose (lanes/REPIN.md, L9g), as in
# test_masks.py: the owner's partial_fourier kept a centred block and its learned_pattern fell
# back to random bins.
MOVED = {"partial_fourier", "learned_pattern"}


def _cases():
    with np.load(GOLDENS / "masks_t_golden.npz") as z:
        ids = sorted({int(k.split("_")[0]) for k in z.files})
        out = []
        for i in ids:
            c = {k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}_")}
            for j in ("params", "sched"):
                c[j] = json.loads(str(c[j]))
            out.append(c)
    return out


CASES = _cases()


def _per_item_draws(c):
    out = []
    for t in range(len(c["R"])):
        d = {}
        for k in KINDS:
            n = c[f"{k}_len"]
            flat = c[k][int(n[:t].sum()) : int(n[: t + 1].sum())]
            if flat.size:
                d[k] = np.ascontiguousarray(flat, np.int64)
        out.append(d)
    return out


def _id(c):
    return f"{c['family']}-{c['sched']['acceleration_schedule']}-{c['masks'].shape[1:]}"


@pytest.mark.parametrize("c", [c for c in CASES if str(c["family"]) not in MOVED], ids=_id)
def test_the_ladder_and_masks_are_bitwise_the_owners(c):
    steps = np.arange(len(c["R"]), dtype=np.int64)
    r, fraction = smasks.schedule_factors(c["sched"], steps)
    np.testing.assert_array_equal(r, c["R"])
    np.testing.assert_array_equal(fraction, 1.0 / np.maximum(1.0, r))
    out = np.zeros(c["masks"].shape, np.uint8)
    smasks.timestep_masks_into(
        str(c["family"]),
        c["params"],
        c["sched"],
        steps,
        np.zeros_like(steps),
        out,
        0,
        draws=_per_item_draws(c),
    )
    np.testing.assert_array_equal(out, c["masks"])


def _nested(masks):
    m = masks.flatten(1) > 0
    return bool((m[1:] <= m[:-1]).all())


NEST_SCHED = {"num_timesteps": 10, "max_acceleration": 8.0}
NEST_PARAMS = {"core_fraction": 0.03}


def test_a_cascade_nests_and_a_batch_item_is_the_cascade_rung():
    cas = smasks.cascade("nested", NEST_PARAMS, NEST_SCHED, seed=3, shape=(33, 40))
    assert cas.shape == (10, 1, 33, 40) and cas.dtype == torch.float32 and cas.device.type == "cpu"
    assert _nested(cas)
    steps = torch.tensor([9, 0, 4, 4])
    got = smasks.timestep_masks(
        "nested", NEST_PARAMS, NEST_SCHED, steps, seed=3, indices=[0] * 4, shape=(33, 40)
    )
    assert torch.equal(got, cas[steps])


@pytest.mark.parametrize("family", ["nested", "random_cartesian", "variable_density"])
def test_native_draws_keep_the_owners_budget_at_every_rung(family):
    owner = [c for c in CASES if c["family"] == family and c["masks"].shape[1:] == (33, 40)]
    assert owner
    for c in owner:
        if c["sched"]["min_center_fraction"] is not None:
            continue  # the floor moves the core the budget is counted from
        cas = smasks.cascade(
            family, c["params"], c["sched"], seed=11, shape=(33, 40), dtype=torch.uint8
        )
        np.testing.assert_array_equal(
            cas.flatten(1).sum(1).numpy(), (c["masks"].reshape(10, -1) > 0).sum(1)
        )


def test_enforcing_nesting_is_the_owners_first_drop_map():
    params = {"center_fraction": 0.1, "line_axis": "x"}
    sched = NEST_SCHED | {"min_center_fraction": 0.02, "max_acceleration": 16.0}
    raw = smasks.cascade("uniform_cartesian", params, sched, seed=2, shape=(33, 40))
    assert not _nested(raw)
    kept = smasks.cascade(
        "uniform_cartesian", params, sched, seed=2, shape=(33, 40), nested_tolerance=1e-6
    )
    assert _nested(kept)
    fd = np.zeros((33, 40), np.int16)
    smasks.first_drop_into(np.ascontiguousarray(raw[:, 0].numpy(), np.uint8), fd)
    want = fd[None] > np.arange(10, dtype=np.int16)[:, None, None]
    np.testing.assert_array_equal(kept[:, 0].numpy() > 0, want)
    with pytest.raises(ValueError, match="collapsed"):
        smasks.cascade(
            "uniform_cartesian", params, sched, seed=2, shape=(33, 40), nested_tolerance=1.0
        )


def test_the_native_draw_is_a_function_of_seed_and_index_across_threads():
    kw = {"shape": (33, 40), "seed": 4, "indices": [5, 5, 6]}
    one = smasks.timestep_masks(
        "variable_density",
        {"core_fraction": 0.03, "density_power": 2.0},
        NEST_SCHED,
        [2, 2, 2],
        threads=1,
        **kw,
    )
    many = smasks.timestep_masks(
        "variable_density",
        {"core_fraction": 0.03, "density_power": 2.0},
        NEST_SCHED,
        [2, 2, 2],
        threads=4,
        **kw,
    )
    assert (
        torch.equal(one, many) and torch.equal(one[0], one[1]) and not torch.equal(one[0], one[2])
    )


def test_refusals():
    ok = {"shape": (33, 40), "seed": 0, "indices": [0]}
    with pytest.raises(ValueError, match="unknown mask family"):
        smasks.timestep_masks("radial_blob", {}, NEST_SCHED, [1], **ok)
    with pytest.raises(ValueError, match="Supported"):
        smasks.timestep_masks(
            "nested", NEST_PARAMS, NEST_SCHED | {"acceleration_schedule": "cosine"}, [1], **ok
        )
    with pytest.raises(ValueError, match="resolved from the schedule"):
        smasks.timestep_masks("nested", NEST_PARAMS | {"fraction": 0.5}, NEST_SCHED, [1], **ok)
    with pytest.raises(ValueError, match="unknown parameter"):
        smasks.timestep_masks("nested", NEST_PARAMS | {"sparkle": 1}, NEST_SCHED, [1], **ok)
    with pytest.raises(ValueError, match="outside the schedule"):
        smasks.timestep_masks("nested", NEST_PARAMS, NEST_SCHED, [10], **ok)
    with pytest.raises(ValueError, match="outside the schedule"):
        smasks.timestep_masks("nested", NEST_PARAMS, NEST_SCHED, [-1], **ok)
    with pytest.raises(ValueError, match="negative draw index"):
        smasks.timestep_masks("nested", NEST_PARAMS, NEST_SCHED, [1], **(ok | {"indices": [-1]}))
    with pytest.raises(TypeError, match="integers"):
        smasks.timestep_masks("nested", NEST_PARAMS, NEST_SCHED, [1.5], **ok)
    with pytest.raises(ValueError, match="nested_tolerance"):
        smasks.cascade(
            "nested", NEST_PARAMS, NEST_SCHED, seed=0, shape=(8, 8), nested_tolerance=0.0
        )
    with pytest.raises(ValueError, match="no timestep-mask backend"):
        smasks.backend("meta", op="timestep")


def test_cpu_serves_a_cpu_timestep_tensor():
    got = smasks.timestep_masks(
        "nested",
        NEST_PARAMS,
        NEST_SCHED,
        torch.tensor([3, 4]),
        seed=0,
        indices=[0, 0],
        shape=(16, 16),
        dtype=torch.bool,
    )
    assert (
        got.dtype == torch.bool
        and got.device.type == "cpu"
        and smasks.backend(got.device, op="timestep") == "cpu"
    )


def test_cuda_selects_the_device_backend():
    if not hasattr(smasks._masks(), "gpu_masks_family"):
        with pytest.raises(NotImplementedError, match="timestep masks on CUDA"):
            smasks.backend(torch.device("cuda"), op="timestep")
    elif torch.cuda.is_available():
        assert smasks.backend(torch.device("cuda"), op="timestep") == "cuda"
    assert smasks.backend("cpu", op="timestep") == "cpu"


def test_learned_pattern_runs_on_the_timestep_path(tmp_path):
    # The schedule's `fraction` is not a learned_pattern parameter: it raised "unknown parameter".
    pat = (np.arange(35).reshape(5, 7) % 3 == 0).astype(np.float32)
    np.save(tmp_path / "pat.npy", pat)
    got = smasks.timestep_masks(
        "learned_pattern", {"pattern_path": str(tmp_path / "pat.npy")}, NEST_SCHED, [0, 2],
        seed=0, indices=[0, 0], shape=(5, 7),
    )  # fmt: skip
    assert got.shape == (2, 1, 5, 7) and torch.equal(got[0, 0], got[1, 0])


def test_a_device_torch_cannot_use_raises_not_falls_back():
    with pytest.raises(ValueError, match="no timestep-mask backend"):
        smasks.cascade("nested", NEST_PARAMS, NEST_SCHED, seed=0, shape=(8, 8), device="meta")


# Planted violations: the checks above must fail on each of these.


def test_planted_a_fresh_draw_per_timestep_is_not_nested():
    cas = smasks.timestep_masks(
        "nested",
        NEST_PARAMS,
        NEST_SCHED,
        list(range(10)),
        seed=3,
        indices=list(range(10)),
        shape=(33, 40),
    )
    assert not _nested(cas)


def test_planted_a_reversed_ladder_is_not_the_owners():
    cas = smasks.cascade("nested", NEST_PARAMS, NEST_SCHED, seed=3, shape=(33, 40))
    kept = cas.flatten(1).sum(1)
    assert bool((kept[1:] <= kept[:-1]).all())
    flipped = cas.flip(0).flatten(1).sum(1)
    assert not bool((flipped[1:] <= flipped[:-1]).all()) and not _nested(cas.flip(0))
    down = smasks.schedule_factors(
        {**NEST_SCHED, "base_acceleration": 8.0, "max_acceleration": 1.0}, np.arange(10)
    )
    assert (
        down[0] == 8.0
    ).all()  # the owner floors the span at zero; a descending ladder stays flat


def test_planted_a_truncating_budget_is_not_the_owners_rounding():
    cas = smasks.cascade(
        "nested", NEST_PARAMS, NEST_SCHED, seed=3, shape=(33, 40), dtype=torch.uint8
    )
    got = cas.flatten(1).sum(1).numpy()
    _, fraction = smasks.schedule_factors(NEST_SCHED, np.arange(10))
    assert np.array_equal(got, np.maximum(1, np.round(33 * 40 * fraction)).astype(int))
    assert not np.array_equal(got, np.floor(33 * 40 * fraction).astype(int))
