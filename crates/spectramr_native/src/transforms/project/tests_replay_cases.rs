//! The planted cases of `tests_replay`: one per replayable `(op, role)`, on a real stage.

use super::super::super::core::meta::Meta;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::stage::{Select, Stage};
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

pub(super) fn image(a: Array<'static>) -> Entry<'static> {
    Entry::Image(Image::held(a, EYE, Kind::Scalar, Domain::Image).unwrap())
}

pub(super) fn real(shape: &[usize]) -> Subject<'static> {
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n).map(|i| 1.0 + (i % 7) as f32).collect();
    Subject::new(vec![(
        "input".into(),
        image(Array::owned(shape, v).unwrap()),
    )])
    .unwrap()
}

pub(super) fn coils(c: usize) -> Subject<'static> {
    let v: Vec<Complex<f32>> = (0..c * 8).map(|i| Complex::new(i as f32, 1.0)).collect();
    let a = Array::owned(&[c, 2, 4, 1], v).unwrap();
    Subject::new(vec![("input".into(), image(a))]).unwrap()
}

pub(super) fn all() -> Select {
    Select {
        include: None,
        exclude: None,
    }
}

pub(super) fn floats(shape: &[usize], x: f64) -> Meta {
    values(shape, &vec![x; shape.iter().product()])
}

/// One replayable draw: its key, its stage, a subject it draws on, a value to replay, the roles
/// replayed with it (a draw injected as several values) and the key whose bytes it changes.
pub(super) struct Case {
    pub(super) op: &'static str,
    pub(super) role: &'static str,
    pub(super) stage: Box<dyn Stage>,
    pub(super) subject: fn() -> Subject<'static>,
    pub(super) value: Meta,
    pub(super) others: Vec<(&'static str, Meta)>,
    pub(super) out: &'static str,
}

pub(super) fn case(
    op: &'static str,
    role: &'static str,
    stage: Box<dyn Stage>,
    subject: fn() -> Subject<'static>,
    value: Meta,
) -> Case {
    Case {
        op,
        role,
        stage,
        subject,
        value,
        others: vec![],
        out: "input",
    }
}

/// A real subject with a `file_id`, for the stages keyed per sample.
pub(super) fn sample(shape: &[usize]) -> Subject<'static> {
    let mut s = real(shape);
    s.insert("file_id".into(), Entry::Meta(Meta::Str("scan".into())));
    s
}

pub(super) fn values(shape: &[usize], v: &[f64]) -> Meta {
    Meta::Floats {
        shape: shape.to_vec(),
        values: v.to_vec(),
        f32: false,
    }
}

pub(super) fn cases() -> Vec<Case> {
    let mut v = family_one();
    v.extend(super::tests_replay_cases_b::family_two());
    v.extend(super::tests_replay_cases_c::family_three());
    v.extend(super::tests_replay_cases_d::family_four());
    v.extend(super::tests_replay_cases_e::family_five());
    v
}

pub(super) fn family_one() -> Vec<Case> {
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
            others: vec![],
            out: "input",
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
            others: vec![],
            out: "input",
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
            others: vec![],
            out: "input",
        },
        Case {
            op: "TemporalFlipTransform",
            role: "u",
            stage: Box::new(TemporalFlip { p: 0.5, keys }),
            subject: || real(&[6, 4, 3, 2]),
            value: Meta::Float(0.25),
            others: vec![],
            out: "input",
        },
        Case {
            op: "RandomBrightness",
            role: "factors",
            stage: Box::new(Brightness(scale(Scale::Brightness))),
            subject: || real(&[1, 4, 3, 2]),
            value: Meta::List(vec![Meta::Float(1.25)]),
            others: vec![],
            out: "input",
        },
        Case {
            op: "RandomContrast",
            role: "factors",
            stage: Box::new(Contrast(scale(Scale::Contrast))),
            subject: || real(&[1, 4, 3, 2]),
            value: Meta::List(vec![Meta::Float(0.75)]),
            others: vec![],
            out: "input",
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
            others: vec![],
            out: "input",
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
            others: vec![],
            out: "input",
        },
    ]
}
