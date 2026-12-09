//! The replay store: one planted violation per refusal shape, and the draw counter under replay.

use super::super::core::error::Error;
use super::super::core::meta::Meta;
use super::super::core::refusal::{Class, Refusal};
use super::super::core::refusal_replay::ReplayFault;
use super::replay::{Legal, REPLAYABLE, Replay};
use super::scope::{DrawKey, DrawScope, Missing};

const LEGAL: Legal = &[("Noise", &["sigma", "seed"]), ("Flip", &["axes"])];

fn strs(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| (*s).to_owned()).collect()
}

fn key() -> std::result::Result<DrawKey, Missing> {
    Ok(DrawKey {
        root: "7".into(),
        pass: 1,
        sample: "s3".into(),
    })
}

fn injected(values: &[(&str, &str)]) -> Replay {
    let mut r = Replay::new(LEGAL);
    for (op, role) in values {
        r.inject(op, role, Meta::Float(0.5)).unwrap();
    }
    r
}

#[test]
fn an_injected_value_nobody_consumed_is_refused_by_name() {
    let mut s =
        DrawScope::new(key(), 0).with_replay(injected(&[("Noise", "sigma"), ("Noise", "seed")]));
    assert_eq!(
        s.replayed("Noise", "sigma").unwrap(),
        Some(&Meta::Float(0.5))
    );
    let want = Refusal::Replay(ReplayFault::Unconsumed {
        names: vec![("Noise".into(), "seed".into())],
    });
    assert_eq!(s.replay.check_consumed().unwrap_err(), want);
    match s.finish() {
        Err(Error::Value(t)) => {
            assert_eq!(t, "injected draw(s) Noise.seed not consumed by the call")
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(
        s.replayed("Noise", "seed").unwrap(),
        Some(&Meta::Float(0.5))
    );
    s.finish().unwrap();
}

#[test]
fn a_value_for_an_unknown_op_or_role_is_refused_at_injection() {
    let mut r = Replay::new(LEGAL);
    let op = r.inject("Nope", "sigma", Meta::None).unwrap_err();
    let legal = strs(&["Noise", "Flip"]);
    let want = ReplayFault::UnknownOp {
        op: "Nope".into(),
        role: "sigma".into(),
        legal,
    };
    assert_eq!(op, Refusal::Replay(want));
    let role = r.inject("Noise", "bogus", Meta::None).unwrap_err();
    let want = ReplayFault::UnknownRole {
        op: "Noise".into(),
        role: "bogus".into(),
        legal: strs(&["sigma", "seed"]),
    };
    assert_eq!(role, Refusal::Replay(want));
    assert_eq!(role.class(), Class::Value);
    assert!(r.check_consumed().is_ok(), "a refused value is not stored");
}

#[test]
fn nothing_is_replayable_until_a_stage_reads_the_store() {
    let mut r = Replay::new(REPLAYABLE);
    assert!(matches!(
        r.inject("Noise", "sigma", Meta::None),
        Err(Refusal::Replay(ReplayFault::UnknownOp { .. }))
    ));
}

#[test]
fn a_duplicate_injection_is_refused() {
    let mut r = injected(&[("Noise", "sigma")]);
    let dup = r.inject("Noise", "sigma", Meta::Float(0.9)).unwrap_err();
    let want = ReplayFault::Duplicate {
        op: "Noise".into(),
        role: "sigma".into(),
    };
    assert_eq!(dup, Refusal::Replay(want));
    assert_eq!(dup.to_string(), "injected draw Noise.sigma is given twice");
}

#[test]
fn asking_again_for_a_consumed_value_is_refused_not_answered_with_none() {
    let mut s = DrawScope::new(key(), 0).with_replay(injected(&[("Noise", "sigma")]));
    assert!(s.replayed("Noise", "sigma").unwrap().is_some());
    let want = ReplayFault::Reused {
        op: "Noise".into(),
        role: "sigma".into(),
    };
    match s.replayed("Noise", "sigma") {
        Err(Error::Value(t)) => {
            assert_eq!(t, Refusal::Replay(want).to_string());
            assert_eq!(
                t,
                "injected draw Noise.sigma was already consumed by the call"
            );
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(s.draws, 1);
}

#[test]
fn consuming_a_replayed_value_leaves_the_counter_where_a_fresh_draw_does() {
    let mut fresh = DrawScope::new(key(), 0);
    let (a0, a1) = (fresh.seed("Noise").unwrap(), fresh.seed("Noise").unwrap());
    assert_eq!(fresh.draws, 2);

    // replayed first, fresh second: the fresh draw is the all-fresh run's second.
    let mut s = DrawScope::new(key(), 0).with_replay(injected(&[("Noise", "sigma")]));
    assert!(s.replayed("Noise", "sigma").unwrap().is_some());
    assert_eq!(s.draws, 1);
    assert_eq!(s.seed("Noise").unwrap(), a1);
    assert_eq!(s.draws, fresh.draws);

    // fresh first, replayed second: the fresh draw is the all-fresh run's first.
    let mut s = DrawScope::new(key(), 0).with_replay(injected(&[("Noise", "sigma")]));
    assert_eq!(s.seed("Noise").unwrap(), a0);
    assert!(s.replayed("Noise", "sigma").unwrap().is_some());
    assert_eq!(s.draws, fresh.draws);
}

#[test]
fn a_draw_that_is_not_injected_stays_fresh_and_advances_once() {
    let mut s = DrawScope::new(key(), 4).with_replay(injected(&[("Noise", "sigma")]));
    assert!(s.replayed("Noise", "seed").unwrap().is_none());
    assert_eq!(s.draws, 4);
    s.seed("Noise").unwrap();
    assert_eq!(s.draws, 5);
}

#[test]
fn a_replayed_value_needs_no_scope() {
    let mut s = DrawScope::new(Err(Missing::Scope), 0).with_replay(injected(&[("Flip", "axes")]));
    assert!(s.replayed("Flip", "axes").unwrap().is_some());
    assert_eq!(s.draws, 1);
    assert!(s.seed("Flip").is_err());
}
