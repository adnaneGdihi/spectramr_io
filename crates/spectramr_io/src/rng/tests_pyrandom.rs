use super::pyrandom::{PyRandom, shuffled_range};

/// First four `random.Random(seed).getrandbits(32)`, CPython 3.12.
const WORDS: [(u64, [u64; 4]); 4] = [
    (0, [3626764237, 1654615998, 3255389356, 3823568514]),
    (42, [2746317213, 478163327, 107420369, 3184935163]),
    (4294967301, [675479763, 2085189291, 1213270837, 3822202474]),
    (u64::MAX, [93740670, 1068495656, 1452108352, 2657516307]),
];

#[test]
fn words_match_cpython_for_one_and_two_word_seeds() {
    for (seed, want) in WORDS {
        let mut r = PyRandom::new(seed);
        let got: Vec<u64> = (0..4).map(|_| r.getrandbits(32)).collect();
        assert_eq!(got, want, "seed {seed}");
    }
}

#[test]
fn wide_draws_take_two_words_low_first() {
    let mut r = PyRandom::new(7);
    assert_eq!(r.getrandbits(40), 1040772936760);
    assert_eq!(r.getrandbits(40), 434439589175);
    assert_eq!(r.getrandbits(64), 890727360438182992);
    assert_eq!(r.getrandbits(0), 0);
}

#[test]
fn shuffle_matches_cpython() {
    assert_eq!(shuffled_range(10, 42), [7, 3, 2, 8, 5, 6, 9, 4, 0, 1]);
    assert_eq!(
        shuffled_range(10, (1 << 40) + 9),
        [0, 3, 9, 6, 2, 7, 8, 4, 5, 1]
    );
}

#[test]
fn shuffle_is_a_permutation_and_trivial_lengths_are_fixed() {
    let mut p = shuffled_range(1000, 3);
    p.sort_unstable();
    assert!(p.iter().enumerate().all(|(i, &v)| v == i));
    assert_eq!(shuffled_range(0, 3), Vec::<usize>::new());
    assert_eq!(shuffled_range(1, 3), [0]);
}

#[test]
fn a_wrong_seed_changes_the_shuffle() {
    assert_ne!(shuffled_range(50, 42), shuffled_range(50, 43));
}
