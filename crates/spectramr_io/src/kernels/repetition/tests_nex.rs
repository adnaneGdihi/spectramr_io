//! The registered NEX average against what it must differ from: each planted violation (no phase
//! alignment, no registration, the wrong repetition count, the wrong shift sign) moves the result
//! by far more than the tolerance, so the assertions below can fail.

use super::nex::{Registration, average, check};
use super::{aligned_mean_reference as phase_aligned_mean, mean};
use crate::kernels::shift::shift_kspace;
use num_complex::Complex;

const SHAPE: [usize; 4] = [6, 2, 16, 12];

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
}

fn volume(seed: u64) -> Vec<Complex<f64>> {
    let mut st = seed;
    (0..SHAPE.iter().product::<usize>())
        .map(|_| Complex::new(lcg(&mut st), lcg(&mut st)))
        .collect()
}

/// `base` scaled by `gain`, translated by `(dy, dx)` and rotated by a global phase.
fn moved(base: &[Complex<f64>], (dy, dx): (f64, f64), phase: f64, gain: f64) -> Vec<Complex<f64>> {
    let mut v = base.to_vec();
    shift_kspace(&mut v, (SHAPE[2], SHAPE[3]), dy, dx).unwrap();
    let r = Complex::from_polar(gain, phase);
    v.iter().map(|z| z * r).collect()
}

fn dist(a: &[Complex<f64>], b: &[Complex<f64>]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| (x - y).norm_sqr()).sum();
    let den: f64 = b.iter().map(|x| x.norm_sqr()).sum();
    (num / den).sqrt()
}

fn scaled(a: &[Complex<f64>], g: f64) -> Vec<Complex<f64>> {
    a.iter().map(|z| z * g).collect()
}

/// Three repetitions of one volume at gains 1, 2, 3, displaced and rotated against the first.
fn group(a: &[Complex<f64>]) -> [Vec<Complex<f64>>; 3] {
    [
        a.to_vec(),
        moved(a, (1.5, -2.0), 0.9, 2.0),
        moved(a, (-0.5, 1.0), -2.1, 3.0),
    ]
}

#[test]
fn a_shifted_and_rotated_group_averages_back_to_its_anchor() {
    let a = volume(5);
    let reps = group(&a);
    let views: Vec<&[Complex<f64>]> = reps.iter().map(Vec::as_slice).collect();
    let got = average(&views, SHAPE, Registration::Translation, 1).unwrap();
    for (g, w) in got
        .shifts
        .iter()
        .zip([(0.0, 0.0), (1.5, -2.0), (-0.5, 1.0)])
    {
        assert!(
            (g.0 - w.0).abs() < 1e-12 && (g.1 - w.1).abs() < 1e-12,
            "{g:?} vs {w:?}"
        );
    }
    assert_eq!(got.window, Some((1, 5)));
    // the mean of gains 1, 2 and 3 is 2
    let want = scaled(&a, 2.0);
    assert!(
        dist(&got.kspace, &want) < 1e-9,
        "{}",
        dist(&got.kspace, &want)
    );
}

#[test]
fn dropping_a_stage_is_far_from_the_average() {
    let a = volume(6);
    let reps = group(&a);
    let views: Vec<&[Complex<f64>]> = reps.iter().map(Vec::as_slice).collect();
    let want = scaled(&a, 2.0);
    let plane = SHAPE[2] * SHAPE[3];
    // no registration: the shifted copies superpose
    let unregistered = phase_aligned_mean(&views, plane).unwrap();
    assert!(dist(&unregistered, &want) > 0.05);
    let none = average(&views, SHAPE, Registration::None, 1).unwrap();
    assert!(dist(&none.kspace, &want) > 0.05);
    assert_eq!(none.shifts, vec![(0.0, 0.0); 3]);
    // no phase alignment: a plain mean of the registered copies cancels under the phase drift
    let plain = mean(&views).unwrap();
    assert!(dist(&plain, &want) > 0.2);
    // the wrong repetition count: the mean over two of the three
    let two = average(&views[..2], SHAPE, Registration::Translation, 1).unwrap();
    assert_eq!(two.shifts.len(), 2);
    assert!(dist(&two.kspace, &want) > 0.1);
    assert!(dist(&two.kspace, &scaled(&a, 1.5)) < 1e-9);
}

#[test]
fn the_wrong_shift_sign_does_not_register() {
    let a = volume(7);
    let reps = group(&a);
    let (h, w) = (SHAPE[2], SHAPE[3]);
    let mut flipped = reps[1].clone();
    shift_kspace(&mut flipped, (h, w), 1.5, -2.0).unwrap();
    let views: Vec<&[Complex<f64>]> = vec![&reps[0], &flipped];
    let wrong = phase_aligned_mean(&views, h * w).unwrap();
    assert!(dist(&wrong, &scaled(&a, 1.5)) > 0.05);
}

#[test]
fn one_repetition_is_its_own_average() {
    let a = volume(8);
    let got = average(&[a.as_slice()], SHAPE, Registration::Translation, 1).unwrap();
    assert_eq!(got.shifts, vec![(0.0, 0.0)]);
    assert!(dist(&got.kspace, &a) < 1e-12);
}

#[test]
fn bad_input_is_refused() {
    let a = volume(9);
    assert!(average::<f64>(&[], SHAPE, Registration::Translation, 1).is_err());
    assert!(average(&[&a[..10]], SHAPE, Registration::Translation, 1).is_err());
    assert!(check(2, [0, 2, 3, 4]).is_err());
    assert!(Registration::parse("rigid").is_err());
    assert_eq!(Registration::parse("none").unwrap(), Registration::None);
}
