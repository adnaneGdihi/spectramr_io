//! Replayed draws of the project stages: every replayable `(op, role)` is consumed by its stage,
//! a replayed call leaves the draw counter where the fresh call leaves it and gives the same bytes
//! at one and four threads, and each refusal of the store is planted on a real stage.

use super::super::super::core::error::Error;
use super::super::super::core::meta::Meta;
use super::super::super::rng::replay::{REPLAYABLE, Replay};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::stage::{Select, Stage, StageCtx};
use super::super::testkit::ctx;
use super::coils::{CoilKeep, Rule};
use super::coils_spec::CoilDropoutStage;
use super::intensity_aug::{Brightness, Contrast, Kind as Scale, RicianNoise, ScaleAug};
use super::temporal::{FrameDropout, PhaseShift, TemporalFlip};
use super::undersample::ImageUndersampling;
use num_complex::Complex;

const EYE: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn image(a: Array<'static>) -> Entry<'static> {
    Entry::Image(Image::held(a, EYE, Kind::Scalar, Domain::Image).unwrap())
}

fn real(shape: &[usize]) -> Subject<'static> {
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n).map(|i| 1.0 + (i % 7) as f32).collect();
    Subject::new(vec![(
        "input".into(),
        image(Array::owned(shape, v).unwrap()),
    )])
    .unwrap()
}

fn coils(c: usize) -> Subject<'static> {
    let v: Vec<Complex<f32>> = (0..c * 8).map(|i| Complex::new(i as f32, 1.0)).collect();
    let a = Array::owned(&[c, 2, 4, 1], v).unwrap();
    Subject::new(vec![("input".into(), image(a))]).unwrap()
}

fn all() -> Select {
    Select {
        include: None,
        exclude: None,
    }
}

fn floats(shape: &[usize], x: f64) -> Meta {
    Meta::Floats {
        shape: shape.to_vec(),
        values: vec![x; shape.iter().product()],
        f32: false,
    }
}

/// One replayable draw: its key, its stage, a subject it draws on and a value to replay.
struct Case {
    op: &'static str,
    role: &'static str,
    stage: Box<dyn Stage>,
    subject: fn() -> Subject<'static>,
    value: Meta,
}

fn cases() -> Vec<Case> {
    let scale = |kind| ScaleAug {
        kind,
        range: (0.5, 1.5),
        select: all(),
    };
    let keys = vec!["input".to_owned()];
    vec![
        Case {
            op: "CoilDropout",
            role: "keep",
            stage: Box::new(CoilDropoutStage(CoilKeep {
                rule: Rule::Dropout {
                    probability: 0.5,
                    min_coils: 2,
                },
                full_reference: false,
                non_coil: vec![],
            })),
            subject: || coils(4),
            value: Meta::List([true, false, true, true].map(Meta::Bool).to_vec()),
        },
        Case {
            op: "FrameDropoutTransform",
            role: "keep",
            stage: Box::new(FrameDropout {
                rate: 0.1,
                keys: keys.clone(),
                only_input: true,
            }),
            subject: || real(&[6, 4, 3, 2]),
            value: Meta::List(
                [true, false, true, true, true, true]
                    .map(Meta::Bool)
                    .to_vec(),
            ),
        },
        Case {
            op: "PhaseShiftTransform",
            role: "shift",
            stage: Box::new(PhaseShift {
                max_shift: 2,
                keys: keys.clone(),
                include_zero: true,
            }),
            subject: || real(&[6, 4, 3, 2]),
            value: Meta::Int(-1),
        },
        Case {
            op: "TemporalFlipTransform",
            role: "u",
            stage: Box::new(TemporalFlip { p: 0.5, keys }),
            subject: || real(&[6, 4, 3, 2]),
            value: Meta::Float(0.25),
        },
        Case {
            op: "RandomBrightness",
            role: "factors",
            stage: Box::new(Brightness(scale(Scale::Brightness))),
            subject: || real(&[1, 4, 3, 2]),
            value: Meta::List(vec![Meta::Float(1.25)]),
        },
        Case {
            op: "RandomContrast",
            role: "factors",
            stage: Box::new(Contrast(scale(Scale::Contrast))),
            subject: || real(&[1, 4, 3, 2]),
            value: Meta::List(vec![Meta::Float(0.75)]),
        },
        Case {
            op: "RandomRicianNoise",
            role: "fields",
            stage: Box::new(RicianNoise {
                sigma: 0.3,
                select: all(),
            }),
            subject: || real(&[1, 4, 3, 2]),
            value: Meta::List(vec![Meta::List(vec![
                floats(&[1, 4, 3, 2], 0.5),
                floats(&[1, 4, 3, 2], -0.5),
            ])]),
        },
        Case {
            op: "RetrospectiveImageUndersampling",
            role: "mask",
            stage: Box::new(ImageUndersampling {
                acceleration: 4.0,
                center_fraction: 0.08,
                mask_type: "radial".into(),
                image_key: "input".into(),
            }),
            subject: || real(&[1, 8, 6, 1]),
            value: floats(&[8, 6], 1.0),
        },
    ]
}

fn replaying(c: &mut StageCtx, op: &str, role: &str, value: Meta) {
    let mut r = Replay::new(REPLAYABLE);
    r.inject(op, role, value).unwrap();
    c.scope.replay = r;
}

/// The subject's image bytes after `stage`, and the counter it leaves.
fn run(c: &Case, value: Option<&Meta>, threads: usize) -> (Vec<u8>, u64) {
    let mut s = (c.subject)();
    let mut cx = ctx(true, threads);
    if let Some(v) = value {
        replaying(&mut cx, c.op, c.role, v.clone());
    }
    c.stage.apply(&mut s, &mut cx).unwrap();
    cx.scope.finish().unwrap();
    let bytes = s.image("input").unwrap().data().bytes().to_vec();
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
    replaying(&mut cx, c.op, c.role, value);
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
