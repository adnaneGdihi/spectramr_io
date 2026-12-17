//! The combine step against the arithmetic it is made of, and against what it must differ from:
//! each planted violation (the wrong anchor, a dropped exclusion, the wrong shift sign, a split
//! across threads) moves the result, so the assertions can fail.

use super::combine::{Combine, Mode, combine, plan};
use super::{mean, phase_align};
use crate::kernels::shift::shift_kspace;
use num_complex::Complex;

const SHAPE: [usize; 4] = [3, 2, 8, 6];

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
}

fn volume(seed: u64, shape: [usize; 4]) -> Vec<Complex<f32>> {
    let mut st = seed;
    (0..shape.iter().product::<usize>())
        .map(|_| Complex::new(lcg(&mut st) as f32, lcg(&mut st) as f32))
        .collect()
}

/// Four repetitions: noise draws each rotated by its own global phase.
fn group(shape: [usize; 4]) -> Vec<Vec<Complex<f32>>> {
    (0..4)
        .map(|j| {
            let r = Complex::from_polar(1.0f32, 0.7 * j as f32);
            volume(10 + j as u64, shape).iter().map(|z| z * r).collect()
        })
        .collect()
}

fn views(reps: &[Vec<Complex<f32>>]) -> Vec<&[Complex<f32>]> {
    reps.iter().map(Vec::as_slice).collect()
}

fn run(reps: &[Vec<Complex<f32>>], spec: &Combine<'_>, threads: usize) -> Vec<Complex<f32>> {
    let v = views(reps);
    combine(
        &v,
        SHAPE,
        spec,
        &plan(v.len(), spec, false).unwrap(),
        threads,
    )
    .unwrap()
}

fn spec(mode: Mode, exclude: Option<usize>) -> Combine<'static> {
    Combine {
        mode,
        exclude,
        ..Combine::default()
    }
}

fn dist(a: &[Complex<f32>], b: &[Complex<f32>]) -> f32 {
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y).norm_sqr()).sum();
    (num / b.iter().map(|x| x.norm_sqr()).sum::<f32>()).sqrt()
}

#[test]
fn plan_resolves_the_anchor_and_the_kept_repetitions() {
    let p = plan(4, &spec(Mode::PhaseAlignedMean, None), false).unwrap();
    assert_eq!((p.anchor, p.kept), (0, vec![0, 1, 2, 3]));
    let p = plan(4, &spec(Mode::ComplexMean, Some(2)), false).unwrap();
    assert_eq!((p.anchor, p.kept), (2, vec![0, 1, 3]));
    let pair = Combine {
        pair_position: 1,
        ..spec(Mode::RepPair, Some(1))
    };
    let p = plan(4, &pair, false).unwrap();
    assert_eq!((p.anchor, p.kept), (1, vec![2]));
}

#[test]
fn plan_refuses_what_the_owner_refuses_and_what_it_degrades() {
    let bad = |n, s: Combine<'_>| plan(n, &s, false).unwrap_err().to_string();
    assert!(bad(0, spec(Mode::ComplexMean, None)).contains("no repetitions"));
    assert!(bad(2, spec(Mode::RepPair, None)).contains("exclude_index"));
    assert!(bad(1, spec(Mode::RepPair, Some(0))).contains("besides the input"));
    assert!(bad(1, spec(Mode::ComplexMean, Some(0))).contains("no repetitions"));
    assert!(bad(3, spec(Mode::ComplexMean, Some(3))).contains("outside"));
    let far = Combine {
        pair_position: 2,
        ..spec(Mode::RepPair, Some(0))
    };
    assert!(bad(3, far).contains("position 2"));
    let two = [(0.0, 0.0); 2];
    let short = Combine {
        shifts: Some(&two),
        ..spec(Mode::ComplexMean, None)
    };
    assert!(bad(3, short).contains("3 repetitions but 2"));
    let nan = [(0.0, 0.0), (f64::NAN, 0.0)];
    let non_finite = Combine {
        shifts: Some(&nan),
        ..spec(Mode::ComplexMean, None)
    };
    assert!(bad(2, non_finite).contains("finite"));
    let given = [(0.0, 0.0); 2];
    let supplied = Combine {
        shifts: Some(&given),
        ..spec(Mode::ComplexMean, None)
    };
    let err = plan(2, &supplied, true).unwrap_err().to_string();
    assert!(err.contains("registration must be 'none'"), "{err}");
    let ok = plan(2, &supplied, false).unwrap();
    assert!(ok.register && !ok.estimate);
    assert!(
        plan(2, &spec(Mode::ComplexMean, None), true)
            .unwrap()
            .estimate
    );
    assert!(Mode::parse("r2r").is_err() && Mode::parse("median").is_err());
}

#[test]
fn complex_mean_without_the_excluded_repetition_is_the_plain_mean() {
    let reps = group(SHAPE);
    let kept = [&reps[0][..], &reps[1][..], &reps[3][..]];
    let got = run(&reps, &spec(Mode::ComplexMean, Some(2)), 1);
    assert_eq!(got, mean(&kept).unwrap());
    let one = run(&reps[..2], &spec(Mode::ComplexMean, Some(1)), 1);
    assert_eq!(one, reps[0]);
}

#[test]
fn aligned_modes_align_onto_the_excluded_repetition() {
    let reps = group(SHAPE);
    let plane = SHAPE[2] * SHAPE[3];
    let aligned: Vec<_> = [0, 1, 3]
        .iter()
        .map(|&j| phase_align(&reps[j], &reps[2], plane).unwrap())
        .collect();
    let want = mean(&aligned.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
    let got = run(&reps, &spec(Mode::PhaseAlignedMean, Some(2)), 1);
    assert_eq!(got, want);
    let pair = Combine {
        pair_position: 2,
        ..spec(Mode::RepPair, Some(2))
    };
    assert_eq!(run(&reps, &pair, 1), aligned[2]);
    let to_first = run(&reps, &spec(Mode::PhaseAlignedMean, None), 1);
    assert!(dist(&got, &to_first) > 0.1, "the anchor frame must matter");
}

#[test]
fn supplied_shifts_translate_each_repetition_onto_the_anchor() {
    let reps = group(SHAPE);
    let shifts = [(0.5, -1.0), (1.5, 2.0), (-0.25, 0.75), (2.0, -0.5)];
    let plane = SHAPE[2] * SHAPE[3];
    let moved = |sign: f64| -> Vec<Vec<Complex<f32>>> {
        (0..4)
            .map(|j| {
                let mut v = reps[j].clone();
                let (ay, ax) = shifts[2];
                let (dy, dx) = shifts[j];
                if j != 2 {
                    shift_kspace(
                        &mut v,
                        (SHAPE[2], SHAPE[3]),
                        sign * (ay - dy),
                        sign * (ax - dx),
                    )
                    .unwrap();
                }
                v
            })
            .collect()
    };
    let want = |m: &[Vec<Complex<f32>>]| {
        let aligned: Vec<_> = [0, 1, 3]
            .iter()
            .map(|&j| phase_align(&m[j], &m[2], plane).unwrap())
            .collect();
        mean(&aligned.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap()
    };
    let with = Combine {
        shifts: Some(&shifts),
        ..spec(Mode::PhaseAlignedMean, Some(2))
    };
    let got = run(&reps, &with, 1);
    assert_eq!(got, want(&moved(1.0)));
    assert!(
        dist(&got, &want(&moved(-1.0))) > 0.05,
        "the shift sign must matter"
    );
    let none = run(&reps, &spec(Mode::PhaseAlignedMean, Some(2)), 1);
    assert!(dist(&got, &none) > 0.05, "dropped registration must show");
}

#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let shape = [4, 4, 128, 128];
    let reps = group(shape);
    let shifts = [(0.0, 0.0), (1.25, -0.5), (-0.75, 2.0), (0.5, 0.5)];
    let v = views(&reps);
    for mode in [Mode::ComplexMean, Mode::PhaseAlignedMean, Mode::RepPair] {
        let s = Combine {
            shifts: Some(&shifts),
            ..spec(mode, Some(1))
        };
        let p = plan(4, &s, false).unwrap();
        let one = combine(&v, shape, &s, &p, 1).unwrap();
        for t in [2, 3, 8] {
            assert_eq!(
                combine(&v, shape, &s, &p, t).unwrap(),
                one,
                "{mode:?} t={t}"
            );
        }
    }
}

#[test]
fn the_default_combine_is_the_aligned_mean_composition_bitwise() {
    let reps = group(SHAPE);
    let v = views(&reps);
    let want = super::aligned_mean_reference(&v, SHAPE[2] * SHAPE[3]).unwrap();
    assert_eq!(run(&reps, &Combine::default(), 1), want);
}
