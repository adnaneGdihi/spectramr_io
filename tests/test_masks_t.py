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
masks_t = pytest.importorskip("spectramr_io.masks_t")

GOLDENS = Path(__file__).parent / "goldens"
KINDS = ("ranking", "perm", "budget")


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


@pytest.mark.parametrize("c", CASES, ids=_id)
def test_the_ladder_and_masks_are_bitwise_the_owners(c):
    steps = np.arange(len(c["R"]), dtype=np.int64)
    r, fraction = native.schedule_factors(c["sched"], steps)
    np.testing.assert_array_equal(r, c["R"])
    np.testing.assert_array_equal(fraction, 1.0 / np.maximum(1.0, r))
    out = np.zeros(c["masks"].shape, np.uint8)
    native.timestep_masks_into(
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
    cas = masks_t.cascade("nested", NEST_PARAMS, NEST_SCHED, seed=3, shape=(33, 40))
    assert cas.shape == (10, 1, 33, 40) and cas.dtype == torch.float32 and cas.device.type == "cpu"
    assert _nested(cas)
    steps = torch.tensor([9, 0, 4, 4])
    got = masks_t.timestep_masks(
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
        cas = masks_t.cascade(
            family, c["params"], c["sched"], seed=11, shape=(33, 40), dtype=torch.uint8
        )
        np.testing.assert_array_equal(
            cas.flatten(1).sum(1).numpy(), (c["masks"].reshape(10, -1) > 0).sum(1)
        )


def test_enforcing_nesting_is_the_owners_first_drop_map():
    params = {"center_fraction": 0.1, "line_axis": "x"}
    sched = NEST_SCHED | {"min_center_fraction": 0.02, "max_acceleration": 16.0}
    raw = masks_t.cascade("uniform_cartesian", params, sched, seed=2, shape=(33, 40))
    assert not _nested(raw)
    kept = masks_t.cascade(
        "uniform_cartesian", params, sched, seed=2, shape=(33, 40), nested_tolerance=1e-6
    )
    assert _nested(kept)
    fd = np.zeros((33, 40), np.int16)
    native.first_drop_into(np.ascontiguousarray(raw[:, 0].numpy(), np.uint8), fd)
    want = fd[None] > np.arange(10, dtype=np.int16)[:, None, None]
    np.testing.assert_array_equal(kept[:, 0].numpy() > 0, want)
    with pytest.raises(ValueError, match="collapsed"):
        masks_t.cascade(
            "uniform_cartesian", params, sched, seed=2, shape=(33, 40), nested_tolerance=1.0
        )


def test_the_native_draw_is_a_function_of_seed_and_index_across_threads():
    kw = {"shape": (33, 40), "seed": 4, "indices": [5, 5, 6]}
    one = masks_t.timestep_masks(
        "variable_density",
        {"core_fraction": 0.03, "density_power": 2.0},
        NEST_SCHED,
        [2, 2, 2],
        threads=1,
        **kw,
    )
    many = masks_t.timestep_masks(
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
        masks_t.timestep_masks("radial_blob", {}, NEST_SCHED, [1], **ok)
    with pytest.raises(ValueError, match="Supported"):
        masks_t.timestep_masks(
            "nested", NEST_PARAMS, NEST_SCHED | {"acceleration_schedule": "cosine"}, [1], **ok
        )
    with pytest.raises(ValueError, match="resolved from the schedule"):
        masks_t.timestep_masks("nested", NEST_PARAMS | {"fraction": 0.5}, NEST_SCHED, [1], **ok)
    with pytest.raises(ValueError, match="unknown parameter"):
        masks_t.timestep_masks("nested", NEST_PARAMS | {"sparkle": 1}, NEST_SCHED, [1], **ok)
    with pytest.raises(ValueError, match="outside the schedule"):
        masks_t.timestep_masks("nested", NEST_PARAMS, NEST_SCHED, [10], **ok)
    with pytest.raises(ValueError, match="outside the schedule"):
        masks_t.timestep_masks("nested", NEST_PARAMS, NEST_SCHED, [-1], **ok)
    with pytest.raises(ValueError, match="negative draw index"):
        masks_t.timestep_masks("nested", NEST_PARAMS, NEST_SCHED, [1], **(ok | {"indices": [-1]}))
    with pytest.raises(TypeError, match="integers"):
        masks_t.timestep_masks("nested", NEST_PARAMS, NEST_SCHED, [1.5], **ok)
    with pytest.raises(ValueError, match="nested_tolerance"):
        masks_t.cascade(
            "nested", NEST_PARAMS, NEST_SCHED, seed=0, shape=(8, 8), nested_tolerance=0.0
        )
    with pytest.raises(ValueError, match="no timestep-mask backend"):
        masks_t.backend("meta")


def test_cpu_serves_a_cpu_timestep_tensor():
    got = masks_t.timestep_masks(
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
        and masks_t.backend(got.device) == "cpu"
    )


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@needs_cuda
def test_cuda_is_the_cpu_batch_on_the_device_without_a_cpu_timestep():
    steps = torch.randint(0, 10, (16,))
    kw = {"seed": 8, "indices": list(range(16)), "shape": (33, 40)}
    params = {"core_fraction": 0.03, "density_power": 2.0}
    cpu = masks_t.timestep_masks("variable_density", params, NEST_SCHED, steps, **kw)
    dev = masks_t.timestep_masks("variable_density", params, NEST_SCHED, steps.cuda(), **kw)
    assert dev.device.type == "cuda" and masks_t.backend(dev.device) == "cuda"
    assert torch.equal(dev.cpu(), cpu)
    table = masks_t.cascade(
        "nested", NEST_PARAMS, NEST_SCHED, seed=1, shape=(33, 40), device="cuda"
    )
    assert table.device.type == "cuda" and _nested(table.cpu())
    cpu_table = masks_t.cascade("nested", NEST_PARAMS, NEST_SCHED, seed=1, shape=(33, 40))
    assert torch.equal(table.cpu(), cpu_table)
    # The one gather the training step needs, with the timesteps still on the device.
    t = torch.tensor([9, 0, 4], device="cuda")
    assert torch.equal(table.index_select(0, t).cpu(), cpu_table[t.cpu()])


@needs_cuda
def test_a_cuda_device_without_the_build_or_a_bad_device_raises_not_falls_back():
    with pytest.raises(ValueError, match="no timestep-mask backend"):
        masks_t.cascade("nested", NEST_PARAMS, NEST_SCHED, seed=0, shape=(8, 8), device="meta")


# Planted violations: the checks above must fail on each of these.


def test_planted_a_fresh_draw_per_timestep_is_not_nested():
    cas = masks_t.timestep_masks(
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
    cas = masks_t.cascade("nested", NEST_PARAMS, NEST_SCHED, seed=3, shape=(33, 40))
    kept = cas.flatten(1).sum(1)
    assert bool((kept[1:] <= kept[:-1]).all())
    flipped = cas.flip(0).flatten(1).sum(1)
    assert not bool((flipped[1:] <= flipped[:-1]).all()) and not _nested(cas.flip(0))
    down = native.schedule_factors(
        {**NEST_SCHED, "base_acceleration": 8.0, "max_acceleration": 1.0}, np.arange(10)
    )
    assert (
        down[0] == 8.0
    ).all()  # the owner floors the span at zero; a descending ladder stays flat


def test_planted_a_truncating_budget_is_not_the_owners_rounding():
    cas = masks_t.cascade(
        "nested", NEST_PARAMS, NEST_SCHED, seed=3, shape=(33, 40), dtype=torch.uint8
    )
    got = cas.flatten(1).sum(1).numpy()
    _, fraction = native.schedule_factors(NEST_SCHED, np.arange(10))
    assert np.array_equal(got, np.maximum(1, np.round(33 * 40 * fraction)).astype(int))
    assert not np.array_equal(got, np.floor(33 * 40 * fraction).astype(int))
