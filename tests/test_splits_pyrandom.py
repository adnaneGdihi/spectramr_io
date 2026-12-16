"""`pyrandom_permutation` against CPython's `random.Random(seed).shuffle`."""

import random

import pytest

native = pytest.importorskip("spectramr_io", reason="build it first")

SEEDS = [0, 1, 42, 99999, 2**31, 2**32 - 1, 2**32, 2**32 + 5, 2**40 + 9, 2**63, 2**64 - 1]
SIZES = [0, 1, 2, 3, 10, 100, 623, 624, 625, 1000, 5000]


def owner(n, seed):
    x = list(range(n))
    random.Random(seed).shuffle(x)
    return x


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("n", SIZES)
def test_shuffle_is_bitwise(n, seed):
    got = native.pyrandom_permutation(n, seed)
    assert got.dtype.name == "int64"
    assert got.tolist() == owner(n, seed)


@pytest.mark.parametrize("seed", range(20))
def test_random_seeds_and_lengths_agree(seed):
    rng = random.Random(seed)
    for _ in range(25):
        n, s = rng.randint(0, 300), rng.randint(0, 2**64 - 1)
        assert native.pyrandom_permutation(n, s).tolist() == owner(n, s)


def test_seeds_outside_the_served_range_raise():
    for seed in (-1, 2**64):
        with pytest.raises(OverflowError):
            native.pyrandom_permutation(5, seed)
    with pytest.raises(TypeError):
        native.pyrandom_permutation(5)


# --- planted violations ---


def test_planted_a_wrong_seed_fails_the_parity_check():
    with pytest.raises(AssertionError):
        assert native.pyrandom_permutation(50, 43).tolist() == owner(50, 42)


def test_planted_an_ascending_fisher_yates_fails_the_parity_check():
    r, x = random.Random(42), list(range(50))
    for i in range(len(x) - 1):
        j = r.randrange(i, len(x))
        x[i], x[j] = x[j], x[i]
    with pytest.raises(AssertionError):
        assert native.pyrandom_permutation(50, 42).tolist() == x


def test_planted_a_truncated_seed_fails_the_parity_check():
    with pytest.raises(AssertionError):
        assert native.pyrandom_permutation(50, 2**32 + 5).tolist() == owner(50, 5)
