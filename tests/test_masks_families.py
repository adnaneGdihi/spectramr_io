"""The radial, golden_angle, spiral, poisson_disk and multi_mask timestep families on the host.

Bitwise: every family at every timestep of five ladders, given the owner's draws (the owner's
sample ordering for the trajectories, its master pattern and top-up permutation for poisson_disk,
the sub-accelerator's permutations for multi_mask; ``goldens/gen_masks_golden_families.py``), and
the ladders the owner refuses at build time. In distribution: the native draws (poisson_disk's
candidates, multi_mask's permutations) and, for the trajectories, the native ordering whose
``sin``/``cos`` come from the crate's libm where the owner's torch uses SLEEF. Planted violations
at the end show that the nesting, axis and rounding checks can fail.
"""

import json
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
torch = pytest.importorskip("torch")
smasks = pytest.importorskip("spectramr_io.masks")

GOLDENS = Path(__file__).parent / "goldens"
TRAJ = ("radial", "golden_angle", "spiral")
#: Measured over the 32 radial/golden_angle/spiral golden cases: the native ordering equals the owner's.
NATIVE_AGREEMENT = 1.0


def _cases():
    with np.load(GOLDENS / "masks_families_golden.npz") as z:
        ids = sorted({int(k.split("_")[0]) for k in z.files})
        out = []
        for i in ids:
            c = {k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}_")}
            for j in ("params", "sched"):
                c[j] = json.loads(str(c[j]))
            c["family"], c["shape"] = str(c["family"]), tuple(int(v) for v in c["shape"])
            out.append(c)
    return out


CASES = _cases()
OWNED = [c for c in CASES if "refused" not in c]
REFUSED = [c for c in CASES if "refused" in c]


def _id(c):
    return f"{c['family']}-{c['sched']['acceleration_schedule']}-{c['shape']}-{c['params']}"


def _draws(c):
    """The owner's draws of every timestep, as ``timestep_masks_into`` takes them."""
    out = []
    for t in range(len(c["R"])):
        d = {}
        if "ranking" in c:
            d["ranking"] = np.ascontiguousarray(c["ranking"], np.int64)
        for k in ("perm", "budget"):
            if k in c:
                n = c[f"{k}_len"]
                flat = c[k][int(n[:t].sum()) : int(n[: t + 1].sum())]
                if flat.size:
                    d[k] = np.ascontiguousarray(flat, np.int64)
        out.append(d)
    return out


def _into(c, draws=None, seed=0):
    steps = np.arange(int(c["sched"]["num_timesteps"]), dtype=np.int64)
    out = np.zeros((len(steps), *c["shape"]), np.uint8)
    smasks.timestep_masks_into(
        c["family"], c["params"], c["sched"], steps, np.zeros_like(steps), out, seed, draws=draws
    )
    return out


@pytest.mark.parametrize("c", OWNED, ids=_id)
def test_the_ladder_and_masks_are_bitwise_the_owners_given_its_draws(c):
    steps = np.arange(len(c["R"]), dtype=np.int64)
    r, _ = smasks.schedule_factors(c["sched"], steps)
    np.testing.assert_array_equal(r, c["R"])
    np.testing.assert_array_equal(_into(c, _draws(c)), c["masks"])


@pytest.mark.parametrize("c", REFUSED, ids=_id)
def test_a_ladder_the_owner_refuses_at_build_time_is_refused_by_name(c):
    with pytest.raises(ValueError, match=c["family"].replace("golden_angle", "radial")):
        _into(c)


def _nested(masks):
    m = masks.reshape(masks.shape[0], -1) > 0
    return bool((m[1:] <= m[:-1]).all())


@pytest.mark.parametrize("c", [c for c in OWNED if c["family"] in TRAJ], ids=_id)
def test_the_native_ordering_nests_and_agrees_with_the_owners_masks(c):
    got = _into(c)
    assert _nested(got)
    agree = (got == c["masks"]).mean(axis=(1, 2))
    assert agree.min() >= NATIVE_AGREEMENT, agree
    np.testing.assert_array_equal(got, _into(c, seed=99))  # no draw: any seed


@pytest.mark.parametrize("c", [c for c in OWNED if c["family"] == "poisson_disk"], ids=_id)
def test_native_poisson_disk_nests_keeps_the_owners_budget_and_is_a_function_of_seed(c):
    got = _into(c, seed=3)
    assert _nested(got)
    np.testing.assert_array_equal(got.reshape(len(got), -1).sum(1), c["masks"].reshape(len(got), -1).sum(1))
    np.testing.assert_array_equal(got, _into(c, seed=3))
    assert not np.array_equal(got, _into(c, seed=4))


@pytest.mark.parametrize("c", [c for c in OWNED if c["family"] == "multi_mask"], ids=_id)
def test_native_multi_mask_alternates_axes_and_keeps_the_owners_budget(c):
    got = _into(c, seed=3)
    for t, m in enumerate(got):
        lines = m if t % 2 == 0 else m.T  # lines along y at even t, along x at odd t
        whole = (lines == lines[:, :1]).all(axis=1)
        assert (~whole).sum() <= 1, f"t={t}"  # at most the one top-up point of the budget
    want = c["masks"].reshape(len(got), -1).sum(1).astype(np.int64)
    assert np.abs(got.reshape(len(got), -1).sum(1).astype(np.int64) - want).max() <= 2


SCHED = {"num_timesteps": 10, "max_acceleration": 8.0, "base_acceleration": 2.0}
SHAPE = (33, 40)


def test_a_cascade_nests_and_a_batch_item_is_the_cascade_rung():
    for family, params in (
        ("radial", {"center_fraction": 0.04}),
        ("poisson_disk", {"center_fraction": 0.04, "min_radius": 2, "max_density": 1.0}),
    ):
        cas = smasks.cascade(family, params, SCHED, seed=3, shape=SHAPE)
        assert cas.shape == (10, 1, *SHAPE) and cas.dtype == torch.float32 and cas.device.type == "cpu"
        assert _nested(cas.numpy())
        steps = torch.tensor([9, 0, 4, 4])
        got = smasks.timestep_masks(family, params, SCHED, steps, seed=3, indices=[0] * 4, shape=SHAPE)
        assert torch.equal(got, cas[steps])


def test_golden_angle_is_the_radial_family_under_its_other_name():
    p = {"center_fraction": 0.04}
    a = smasks.cascade("radial", p, SCHED, seed=1, shape=SHAPE)
    b = smasks.cascade("golden_angle", p, SCHED, seed=1, shape=SHAPE)
    assert torch.equal(a, b)


def test_a_poisson_disk_folds_min_density_into_max_density_as_the_owner_does():
    p = {"center_fraction": 0.04, "min_radius": 2}
    low = smasks.cascade("poisson_disk", p | {"max_density": 0.1, "min_density": 0.3}, SCHED, seed=2, shape=SHAPE)
    same = smasks.cascade("poisson_disk", p | {"max_density": 0.3}, SCHED, seed=2, shape=SHAPE)
    assert torch.equal(low, same)


@pytest.mark.parametrize(
    ("family", "params", "text"),
    [
        ("poisson_disk", {"center_fraction": 0.04, "min_radius": 2, "max_density": 1.0, "max_radius_fraction": 0.1}, "no mask reads it"),
        ("multi_mask", {"center_fraction": 0.08, "line_axis": "y"}, "cannot honour"),
        ("multi_mask", {"center_fraction": 0.08, "mask_direction": "x"}, "cannot honour"),
        ("radial", {"center_fraction": 0.04, "num_spokes": 4}, "unknown parameter"),
        ("spiral", {"center_fraction": 0.04, "num_turns": -1.0, "samples_per_arm": 256}, "positive"),
        ("spiral", {"center_fraction": 0.04, "num_turns": 4.0, "samples_per_arm": 0}, "positive"),
        ("radial", {}, "center_fraction"),
    ],
)
def test_what_an_owner_accepts_and_never_reads_is_refused_by_name(family, params, text):
    with pytest.raises((ValueError, KeyError), match=text):
        smasks.cascade(family, params, SCHED, seed=1, shape=SHAPE)


def test_planted_a_fresh_ordering_per_timestep_is_not_nested():
    rng = np.random.default_rng(0)
    shuffled = np.stack([rng.permutation(64) < 40 - 3 * t for t in range(10)]).reshape(10, 8, 8)
    assert not _nested(shuffled)


def test_planted_the_wrong_axis_at_an_even_step_is_not_multi_masks():
    got = _into(next(c for c in OWNED if c["family"] == "multi_mask"), seed=3)
    m = got[2]
    assert bool((m == m[:, :1]).all()) and not bool((m == m[:1, :]).all())
    assert not bool((got[3] == got[3][:, :1]).all()), "planted: an odd step along rows"


def test_planted_a_truncating_budget_is_not_the_owners_rounding():
    c = next(c for c in OWNED if c["family"] == "poisson_disk")
    n = c["masks"].reshape(len(c["masks"]), -1).sum(1)
    total = c["shape"][0] * c["shape"][1]
    frac = 1.0 / np.maximum(1.0, c["R"])
    assert (n == np.maximum(1, np.round(total * frac))).all()
    assert not (n == np.maximum(1, np.floor(total * frac))).all()
