//! `ShiftMemo` (`rep_estimate`): an estimate runs once per route and loaded tuple and again for a
//! rewritten file (a new token), whatever order threads ask in; an `Err` is not kept; a `None`
//! token is not keyed. The registration onto the input is pinned against the single route in
//! `plan/heads_cross_tests.rs`.

use super::super::super::super::core::error::{Error, Result};
use super::ShiftMemo;

fn tok(v: &[&str]) -> Vec<Option<String>> {
    v.iter().map(|t| Some((*t).to_owned())).collect()
}

fn shifts(seed: f64) -> Result<Vec<(f64, f64)>> {
    Ok(vec![(0.0, 0.0), (seed, -seed)])
}

#[test]
fn estimates_once_per_group_and_route_and_again_for_a_rewritten_file() {
    let m = ShiftMemo::default();
    let a = m
        .get_or(false, tok(&["1:1", "1:2"]), || shifts(0.5))
        .unwrap();
    let b = m
        .get_or(false, tok(&["1:1", "1:2"]), || shifts(9.0))
        .unwrap();
    assert_eq!(
        (a.clone(), m.estimates()),
        (b, 1),
        "a kept estimate is served again"
    );
    m.get_or(true, tok(&["1:1", "1:2"]), || shifts(0.5))
        .unwrap();
    assert_eq!(m.estimates(), 2, "the slice route is its own key");
    let c = m
        .get_or(false, tok(&["1:1", "1:3"]), || shifts(2.0))
        .unwrap();
    assert_eq!(
        (c[1], m.estimates()),
        ((2.0, -2.0), 3),
        "a rewritten file is estimated again"
    );
    let d = m
        .get_or(false, tok(&["1:2", "1:1"]), || shifts(4.0))
        .unwrap();
    assert_eq!(
        (d[1], m.estimates()),
        ((4.0, -4.0), 4),
        "load order is part of the key"
    );
}

#[test]
fn an_error_is_not_kept_and_a_missing_token_is_not_keyed() {
    let m = ShiftMemo::default();
    let err = m.get_or(false, tok(&["a", "b"]), || Err(Error::Value("no".into())));
    assert!(err.is_err());
    m.get_or(false, tok(&["a", "b"]), || shifts(1.0)).unwrap();
    assert_eq!(m.estimates(), 2, "the failed estimate left no entry");
    let unkeyed = vec![Some("a".to_owned()), None];
    m.get_or(false, unkeyed.clone(), || shifts(1.0)).unwrap();
    m.get_or(false, unkeyed, || shifts(1.0)).unwrap();
    assert_eq!(
        m.estimates(),
        4,
        "a file without a token is estimated every time"
    );
}

#[test]
fn racing_threads_all_get_the_first_kept_estimate() {
    let m = ShiftMemo::default();
    let got: Vec<Vec<(f64, f64)>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..4)
            .map(|_| {
                let m = &m;
                sc.spawn(move || {
                    m.get_or(false, tok(&["x", "y"]), || shifts(0.25))
                        .unwrap()
                        .to_vec()
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(got.iter().all(|g| *g == got[0]));
    assert!((1..=4).contains(&m.estimates()));
    m.get_or(false, tok(&["x", "y"]), || shifts(7.0)).unwrap();
    assert!(
        (1..=4).contains(&m.estimates()),
        "later lookups hit the kept entry"
    );
}
