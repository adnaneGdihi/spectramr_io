"""`few_shot_subjects` against the CPython shuffle prefix, `torch_randperm` against torch."""

import random

import pytest

native = pytest.importorskip("spectramr_io", reason="build it first")
torch = pytest.importorskip("torch")
few_shot = pytest.importorskip("spectramr.data.splits.few_shot", reason="needs the owner tree")

POOL = [
    {"subject_id": f"sub{i:02d}", "primary_path": f"sub{i:02d}_{k}.h5"}
    for i in range(24)
    for k in range(3 if i % 3 == 0 else 1)
]
SEEDS = [
    0,
    1,
    7,
    99999,
    2**31,
    2**32 - 1,
    2**32,
    2**32 + 5,
    2**63 - 1,
    2**63,
    2**64 - 1,
    -1,
    -(2**63),
]
SIZES = [0, 1, 2, 3, 10, 623, 624, 625, 1247, 1248, 5000, 100003]


def owner(records, n, seed):
    """The ruled draw: the first n of random.Random(seed).shuffle over the sorted unique ids."""
    ids = sorted({r["subject_id"] for r in records})
    random.Random(seed).shuffle(ids)
    return sorted(ids[:n])


def rust(records, n, seed):
    return native.few_shot_subjects([r["subject_id"] for r in records], n, seed)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("n", SIZES)
def test_torch_randperm_is_bitwise(n, seed):
    want = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    got = native.torch_randperm(n, seed)
    assert got.dtype.name == "int64"
    assert got.tolist() == want.tolist()


def test_torch_randperm_refuses_what_it_does_not_serve():
    limit = 2**32 // 20
    with pytest.raises(ValueError, match=str(limit)):
        native.torch_randperm(limit, 0)
    with pytest.raises(ValueError):
        native.torch_randperm(limit + 1000, 0)
    for seed in (2**64, -(2**63) - 1):
        with pytest.raises(ValueError, match="Overflow"):
            torch.Generator().manual_seed(seed)
        with pytest.raises(OverflowError):
            native.torch_randperm(5, seed)
    with pytest.raises(OverflowError):
        native.torch_randperm(-1, 0)


@pytest.mark.parametrize("seed", [0, 3, 7, 11, 2**40 + 9, 2**64 - 1])
@pytest.mark.parametrize("n", [1, 5, 20, 24])
def test_few_shot_matches_the_ruled_draw(n, seed):
    assert rust(POOL, n, seed) == owner(POOL, n, seed)


def test_the_draw_no_longer_truncates_the_seed_to_32_bits():
    assert rust(POOL, 5, 3) != rust(POOL, 5, 3 + 2**32)


def test_the_draw_differs_from_the_retired_torch_draw_by_design():
    old = few_shot.select_few_shot(list(POOL), 5, 3)[1]
    assert rust(POOL, 5, 3) != old


def test_owner_cases():
    for n in (0, 25):
        with pytest.raises(few_shot.FewShotError):
            few_shot.select_few_shot(list(POOL), n, 0)
        with pytest.raises(ValueError, match=str(n)):
            rust(POOL, n, 0)
    one, five, twenty = (rust(POOL, n, 3) for n in (1, 5, 20))
    assert set(one) <= set(five) <= set(twenty)
    shuffled = list(POOL)
    random.Random(0).shuffle(shuffled)
    assert rust(shuffled, 5, 11) == rust(POOL, 5, 11) == owner(POOL, 5, 11)
    assert rust(POOL, 1, 11)[0] in rust(POOL, 5, 11)
    assert rust(POOL, 24, 0) == sorted({r["subject_id"] for r in POOL})


@pytest.mark.parametrize("seed", range(30))
def test_random_pools_agree_with_the_owner(seed):
    rng = random.Random(seed)
    for _ in range(40):
        count = rng.randint(1, 60)
        recs = [
            {"subject_id": f"s{rng.randint(0, count)}_{rng.choice('aßΩ')}"} for _ in range(count)
        ]
        subjects = len({r["subject_id"] for r in recs})
        n, s = rng.randint(1, subjects), rng.choice([rng.randint(0, 2**64 - 1), rng.randint(0, 99)])
        assert rust(recs, n, s) == owner(recs, n, s)


# --- planted violations ---


def test_planted_a_wrong_seed_fails_the_parity_check():
    with pytest.raises(AssertionError):
        assert rust(POOL, 5, 8) == owner(POOL, 5, 7)


def test_planted_a_shifted_permutation_fails_the_bitwise_check():
    want = torch.randperm(1000, generator=torch.Generator().manual_seed(1)).tolist()
    with pytest.raises(AssertionError):
        assert native.torch_randperm(1000, 2).tolist() == want
