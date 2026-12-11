//! `MetaTaskUndersample`: the ladder and fraction tables, the served outputs, the keys it reads and
//! refuses. Parity with the owner's tensors is in `tests/unit/data/plane/test_meta_task.py`.

use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::stage::Stage;
use super::super::testkit::ctx;
use super::meta_task::{MetaTaskUndersample, fraction, timestep};
use num_complex::Complex;

const EYE: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn image(data: Array<'static>) -> Entry<'static> {
    Entry::Image(Image::held(data, EYE, Kind::Scalar, Domain::Image).unwrap())
}

fn plane(h: usize, w: usize, seed: u32) -> Vec<f32> {
    (0..h * w)
        .map(|i| {
            ((i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(1_000_003))
                >> 8) as f32
                / 1e7
        })
        .collect()
}

fn subject(keys: &[(&str, usize, Vec<f32>)]) -> Subject<'static> {
    let entries = keys.iter().map(|(k, h, v)| {
        let w = v.len() / h.max(&1);
        (
            k.to_string(),
            image(Array::owned(&[1, *h, w, 1], v.clone()).unwrap()),
        )
    });
    Subject::new(entries.collect()).unwrap()
}

fn run(acc: Option<f64>, s: &mut Subject<'static>) -> String {
    let stage = MetaTaskUndersample::new(acc).unwrap();
    match stage.apply(s, &mut ctx(true, 1)) {
        Ok(()) => String::new(),
        Err(e) => e.to_string(),
    }
}

fn view(s: &Subject<'_>, key: &str) -> Vec<f32> {
    s.image(key).unwrap().data().view::<f32>().unwrap().to_vec()
}

#[test]
fn the_ladder_and_the_fraction_are_the_owners() {
    assert_eq!(
        (
            timestep(1.0),
            timestep(0.2),
            timestep(64.0),
            timestep(900.0)
        ),
        (0, 0, 999, 999)
    );
    assert_eq!((timestep(4.0), timestep(2.0)), (47, 15));
    assert_eq!(fraction(0), 1.0);
    assert_eq!(fraction(999), 1.0 / 64.0);
    assert!(fraction(15) > fraction(47));
}

#[test]
fn without_an_acceleration_the_input_is_a_copy_of_the_source() {
    let mut s = subject(&[("target", 8, plane(8, 8, 1))]);
    assert_eq!(run(None, &mut s), "");
    assert_eq!(view(&s, "task_input"), view(&s, "target"));
    assert_eq!(view(&s, "task_target"), view(&s, "target"));
}

#[test]
fn a_full_budget_returns_the_source_and_a_tight_one_changes_it() {
    let x = plane(32, 32, 2);
    let mut full = subject(&[("target", 32, x.clone())]);
    assert_eq!(run(Some(1.0), &mut full), "");
    let (a, b) = (view(&full, "task_input"), view(&full, "target"));
    assert!(a.iter().zip(&b).all(|(p, q)| (p - q).abs() < 1e-6));
    let mut tight = subject(&[("target", 32, x)]);
    assert_eq!(run(Some(16.0), &mut tight), "");
    let (a, b) = (view(&tight, "task_input"), view(&tight, "target"));
    assert!(a.iter().zip(&b).any(|(p, q)| (p - q).abs() > 1e-3));
    assert!(a.iter().all(|v| *v >= 0.0), "a magnitude is not negative");
}

#[test]
fn the_source_is_hr_then_target_then_kspace() {
    let mut s = subject(&[("target", 8, plane(8, 8, 4)), ("hr", 8, plane(8, 8, 3))]);
    run(None, &mut s);
    assert_ne!(view(&s, "task_target"), view(&s, "target"));
    assert_eq!(view(&s, "task_target"), view(&s, "hr"));
    let mut s = subject(&[("kspace", 8, plane(8, 8, 5)), ("target", 8, plane(8, 8, 4))]);
    run(None, &mut s);
    assert_eq!(view(&s, "task_target"), view(&s, "target"));
}

#[test]
fn a_subject_with_no_source_or_a_foreign_dtype_is_refused_by_name() {
    let mut s = subject(&[("input", 8, plane(8, 8, 6))]);
    let e = run(Some(4.0), &mut s);
    assert!(
        e.contains(r#"none of ['hr', 'target', 'kspace'] (keys: ['input'])"#),
        "{e}"
    );
    let z = Array::owned(&[1, 4, 4, 1], vec![Complex::new(1f32, 0.0); 16]).unwrap();
    let mut s = Subject::new(vec![("target".to_string(), image(z))]).unwrap();
    let e = run(Some(4.0), &mut s);
    assert!(e.contains("float32 or float64 image, not"), "{e}");
}

#[test]
fn an_existing_output_key_a_bad_acceleration_and_an_empty_plane_are_refused() {
    let mut s = subject(&[("target", 8, plane(8, 8, 7))]);
    run(None, &mut s);
    assert!(run(None, &mut s).contains("already holds 'task_input'"));
    for bad in [f64::NAN, f64::INFINITY] {
        let e = MetaTaskUndersample::new(Some(bad))
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("must be finite"), "{e}");
    }
    let empty = Array::owned::<f32>(&[1, 0, 4, 1], vec![]).unwrap();
    let mut s = Subject::new(vec![("target".to_string(), image(empty))]).unwrap();
    let e = run(Some(4.0), &mut s);
    assert!(e.contains("non-empty (H, W) plane"), "{e}");
}
