"""The site arm of `split_records` against partition_by_site + validate_test_sites + drop_test_sites."""

import random

import pytest
from _split_oracle import assert_parity, native, python_split, rust_split

# The owner tests' TRAIN + VAL sites, in order (t0, t1, t2, v0, v1).
OWNER = ["hosp_a", "TEST_X", "site_10", "hosp_b", "test_x"]

CASES = [  # (holdout, train_sites, test_sites): every case of the owner test_site_split.py
    ("Test_X", None, None),  # partition keeps order and matches exactly
    ("site_1", None, None),  # holdout matching no record
    ("Test_X", ["hosp_a", "Nowhere"], None),  # train_sites entry matching no record
    (None, None, ["test_x"]),  # no test site survives
    (None, None, ["site_1"]),  # substring does not select site_10
    (None, None, ["nowhere"]),  # declared site matching no record
    (None, None, []),  # no test sites: unchanged
    ("Hosp_B", None, ["hosp_b"]),  # test site equal to holdout
    (["hosp_b", "hosp_c"], None, ["hosp_c"]),  # list holdout, entry by entry
    (["hosp_b", "hosp_c"], None, ["hosp_d"]),
    (None, ["hosp_a", "hosp_b"], ["hosp_a"]),  # test site in train_sites
    (None, ["hosp_a", "hosp_b"], None),
    ("hosp_b", ["hosp_a"], ["test_x"]),
]


@pytest.mark.parametrize(("holdout", "train_sites", "test_sites"), CASES)
def test_owner_cases(holdout, train_sites, test_sites):
    assert_parity(OWNER, holdout, train_sites, test_sites)


@pytest.mark.parametrize(
    "flags", [{"require_holdout_match": False}, {"require_train_sites_match": False}]
)
def test_the_match_requirements_can_be_lifted_like_the_owner(flags):
    assert_parity(OWNER, "nowhere", ["nope"], None, **flags)


def test_errors_name_the_offending_site():
    for holdout, train, test, site in [
        ("zz", None, None, "zz"),
        (None, ["qq"], None, "qq"),
        (None, None, ["yy"], "yy"),
        ("a", None, ["a"], "a"),
    ]:
        kind, msg = rust_split(["a", "b"], holdout, train, test)
        assert kind == "raises"
        assert site in msg


def test_test_idx_is_trains_drops_then_vals():
    got = rust_split(["a", "b", "a", "b"], None, None, ["b"])
    assert got == ([0, 2], [0, 2], [1, 3, 1, 3])
    assert got == python_split(["a", "b", "a", "b"], None, None, ["b"])


def test_an_unfolded_string_is_refused_not_silently_unmatched():
    for args in [
        (["A"], [], [], []),
        (["a"], ["A"], [], []),
        (["a"], [], [" a"], []),
        (["a"], [], [], ["B"]),
    ]:
        with pytest.raises(ValueError, match="case-folded"):
            native.split_by_site(*args)


def test_a_record_without_a_site_is_refused():
    with pytest.raises(ValueError, match="record 1 has no site"):
        native.split_by_site(["a", ""])


def test_arguments_default_to_absent():
    tr, va, te = native.split_by_site(["a", "b"])
    assert (tr.tolist(), va.tolist(), te.tolist()) == ([0, 1], [0, 1], [])
    assert tr.dtype.name == "int64"


ALPHABET = ["a", "b", "site_1", "site_10", "ß", "straße", "ǅ", "x y", "k"]


def _pick(rng, pool, cap):
    n = rng.randint(0, cap)
    return rng.sample(pool, min(n, len(pool))) if rng.random() < 0.7 else None


@pytest.mark.parametrize("seed", range(40))
def test_random_site_lists_agree_with_the_owners(seed):
    rng = random.Random(seed)
    for _ in range(60):
        sites = [
            rng.choice(ALPHABET).upper() if rng.random() < 0.3 else rng.choice(ALPHABET)
            for _ in range(rng.randint(1, 14))
        ]
        pool = ALPHABET + ["ghost"]
        flags = {
            "require_holdout_match": rng.random() < 0.8,
            "require_train_sites_match": rng.random() < 0.8,
        }
        assert_parity(sites, _pick(rng, pool, 2), _pick(rng, pool, 4), _pick(rng, pool, 2), **flags)


# --- planted violations: the parity check must be able to fail ---


def test_planted_a_wrong_holdout_fails_the_parity_check():
    with pytest.raises(AssertionError):
        assert_parity(OWNER, "hosp_a", None, None, rust_holdout="hosp_b")


def test_planted_a_wrong_holdout_in_a_random_case_is_caught():
    rng = random.Random(1)
    caught = 0
    for _ in range(50):
        sites = [rng.choice(["a", "b", "c"]) for _ in range(8)]
        h, wrong = rng.sample(["a", "b", "c"], 2)
        try:
            assert_parity(sites, h, None, None, rust_holdout=wrong)
        except AssertionError:
            caught += 1
    assert caught >= 40
