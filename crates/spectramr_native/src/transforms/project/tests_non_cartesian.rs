//! `non_cartesian.rs`: the draw scope, thread bytes, the refusals (parity is in Python).

use super::super::super::core::error::Error;
use super::super::super::sample::Kind;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::Subject;
use super::super::stage::Stage;
use super::super::testkit::ctx;
use super::non_cartesian::{Acquisitions, NonCartesian, Pattern};
use super::tests_joint_rotation::{subject, values};
use std::sync::Arc;

pub(super) fn image([c, h, w, d]: [usize; 4]) -> Subject<'static> {
    let v: Vec<f32> = values(c * h * w * d, 3).iter().map(|x| x.abs()).collect();
    subject(vec![(
        "input",
        Array::owned(&[c, h, w, d], v).unwrap(),
        Kind::Scalar,
    )])
}

pub(super) fn stage(pattern: Pattern, acceleration: f64, noise: bool) -> NonCartesian {
    NonCartesian {
        acquisitions: Arc::new(Acquisitions::new(pattern, acceleration)),
        im_size: None,
        enable_noise: noise,
        noise_level: 0.1,
    }
}

#[test]
fn noise_outside_a_draw_scope_raises() {
    let err =
        stage(Pattern::Spiral, 4.0, true).apply(&mut image([1, 16, 12, 1]), &mut ctx(false, 1));
    assert!(matches!(err, Err(Error::Runtime(m)) if m.contains("draw_scope")));
    stage(Pattern::Spiral, 4.0, false)
        .apply(&mut image([1, 16, 12, 1]), &mut ctx(false, 1))
        .unwrap();
}

#[test]
fn bytes_do_not_depend_on_the_thread_count() {
    let run = |t: usize| {
        let mut s = image([2, 64, 48, 2]);
        stage(Pattern::Radial, 1.0, true)
            .apply(&mut s, &mut ctx(true, t))
            .unwrap();
        let k = match s.get("measured_kspace") {
            Some(super::super::super::sample::subject::Entry::Array { data, .. }) => {
                data.bytes().to_vec()
            }
            _ => panic!("no measured_kspace"),
        };
        (s.image("input").unwrap().data().bytes().to_vec(), k)
    };
    assert_eq!(run(1), run(4));
}

#[test]
fn an_acceleration_without_samples_is_refused() {
    for (p, a) in [
        (Pattern::Radial, 64.0),
        (Pattern::GoldenAngle, 0.0),
        (Pattern::Epi, f64::NAN),
    ] {
        let err = stage(p, a, false).apply(&mut image([1, 16, 12, 1]), &mut ctx(true, 1));
        assert!(
            matches!(err, Err(Error::Value(m)) if m.contains("acceleration")),
            "{p:?} {a}"
        );
    }
    assert!(Pattern::parse("rosette").is_err());
}
