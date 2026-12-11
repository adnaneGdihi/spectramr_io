//! Replayed draws of the project stages: every replayable `(op, role)` is consumed by its stage,
//! a replayed call leaves the draw counter where the fresh call leaves it and gives the same bytes
//! at one and four threads, and each refusal of the store is planted on a real stage.

use super::super::super::core::error::Error;
use super::super::super::core::meta::Meta;
use super::super::super::rng::replay::{REPLAYABLE, Replay};
use super::super::stage::{Stage, StageCtx};
use super::super::testkit::ctx;
use super::temporal::PhaseShift;
use super::tests_replay_cases::{Case, cases, real};

fn replaying(c: &mut StageCtx, op: &str, role: &str, value: Meta) {
    let mut r = Replay::new(REPLAYABLE);
    r.inject(op, role, value).unwrap();
    c.scope.replay = r;
}

/// `c`'s value (or `value` in its place) and the roles replayed with it.
fn replaying_case(cx: &mut StageCtx, c: &Case, value: Meta) {
    replaying(cx, c.op, c.role, value);
    for (role, v) in &c.others {
        cx.scope.replay.inject(c.op, role, v.clone()).unwrap();
    }
}

/// The bytes of `c.out` after `stage`, and the counter it leaves.
fn run(c: &Case, value: Option<&Meta>, threads: usize) -> (Vec<u8>, u64) {
    let mut s = (c.subject)();
    let mut cx = ctx(true, threads);
    if let Some(v) = value {
        replaying_case(&mut cx, c, v.clone());
    }
    c.stage.apply(&mut s, &mut cx).unwrap();
    cx.scope.finish().unwrap();
    let bytes = s.image(c.out).unwrap().data().bytes().to_vec();
    (bytes, cx.draws)
}

#[test]
fn every_replayable_draw_is_consumed_by_its_stage() {
    let all = cases();
    for (op, roles) in REPLAYABLE {
        for role in *roles {
            let c = all.iter().find(|c| c.op == *op && c.role == *role);
            let c = c.unwrap_or_else(|| panic!("{op}.{role} has no planted case"));
            run(c, Some(&c.value), 1);
        }
    }
}

#[test]
fn a_replayed_call_leaves_the_counter_where_the_fresh_call_does() {
    for c in cases() {
        let (_, fresh) = run(&c, None, 1);
        let (_, replayed) = run(&c, Some(&c.value), 1);
        assert_eq!(replayed, fresh, "{}.{}", c.op, c.role);
    }
}

#[test]
fn a_replayed_call_gives_the_same_bytes_at_one_and_four_threads() {
    for c in cases() {
        let one = run(&c, Some(&c.value), 1);
        assert!(one == run(&c, Some(&c.value), 4), "{}.{}", c.op, c.role);
    }
}

fn refused(c: &Case, value: Meta) -> String {
    let mut s = (c.subject)();
    let mut cx = ctx(true, 1);
    replaying_case(&mut cx, c, value);
    let r = c
        .stage
        .apply(&mut s, &mut cx)
        .and_then(|()| cx.scope.finish());
    match r {
        Err(Error::Value(t)) => t,
        other => panic!("{}.{}: {other:?}", c.op, c.role),
    }
}

#[test]
fn a_value_of_the_wrong_type_is_refused_by_name_and_never_panics() {
    for c in cases() {
        let t = refused(&c, Meta::Str("x".into()));
        assert!(
            t.starts_with(&format!("injected draw {}.{} is not ", c.op, c.role)),
            "{t}"
        );
    }
    let dropout = cases().remove(0);
    let short = Meta::List(vec![Meta::Bool(true)]);
    assert_eq!(
        refused(&dropout, short),
        "a given keep set of 1 coils for 4 served coils"
    );
}

#[test]
fn an_unknown_role_of_a_replayable_op_is_refused_at_injection() {
    let mut r = Replay::new(REPLAYABLE);
    let e = r.inject("CoilDropout", "probability", Meta::Float(0.5));
    assert_eq!(
        e.unwrap_err().to_string(),
        "injected draw CoilDropout.probability: \"probability\" is not a replayable draw of \
         CoilDropout (legal: ['keep'])"
    );
}

#[test]
fn a_value_the_stage_never_draws_is_refused_at_the_end_of_the_call() {
    let stage = PhaseShift {
        max_shift: 0,
        keys: vec!["input".into()],
        include_zero: true,
    };
    let mut s = real(&[6, 4, 3, 2]);
    let mut cx = ctx(true, 1);
    replaying(&mut cx, "PhaseShiftTransform", "shift", Meta::Int(1));
    stage.apply(&mut s, &mut cx).unwrap();
    assert_eq!(
        cx.scope.finish().unwrap_err().to_string(),
        "injected draw(s) PhaseShiftTransform.shift not consumed by the call"
    );
}

#[test]
fn a_value_replayed_twice_in_one_call_is_refused() {
    let c = cases().remove(2);
    let mut s = (c.subject)();
    let mut cx = ctx(true, 1);
    replaying(&mut cx, c.op, c.role, c.value.clone());
    c.stage.apply(&mut s, &mut cx).unwrap();
    let e = c.stage.apply(&mut s, &mut cx).unwrap_err();
    assert_eq!(
        e.to_string(),
        "injected draw PhaseShiftTransform.shift was already consumed by the call"
    );
    let mut r = Replay::new(REPLAYABLE);
    r.inject(c.op, c.role, Meta::Int(1)).unwrap();
    let dup = r.inject(c.op, c.role, Meta::Int(1)).unwrap_err();
    assert_eq!(
        dup.to_string(),
        "injected draw PhaseShiftTransform.shift is given twice"
    );
}
