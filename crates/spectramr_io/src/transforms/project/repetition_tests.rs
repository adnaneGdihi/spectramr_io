//! `RepetitionAverage`: built from its row, it merges to the kernels' bytes in both modes and in
//! both complex widths; each refusal (unknown mode, missing count, uneven stack, image domain,
//! real dtype, a stack not of rank 4) has a planted violation.

use super::super::super::super::core::dtype::as_bytes;
use super::super::super::super::kernels::math::Real;
use super::super::super::super::kernels::repetition::{
    aligned_mean_reference as phase_aligned_mean, mean,
};
use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::super::sample::{Array, Domain, Image, Kind};
use super::super::super::stage::{Missing, Stage, StageCtx};
use super::super::super::stage_kinds::row;
use num_complex::Complex;

const SHAPE: [usize; 4] = [2, 1, 3, 2];

fn reps<T: Real>(n: usize) -> Vec<Vec<Complex<T>>> {
    let len: usize = SHAPE.iter().product();
    (0..n)
        .map(|r| {
            (0..len)
                .map(|i| {
                    let z = Complex::new(i as f64 + 1.0, 0.3 * i as f64 - 0.5)
                        * Complex::from_polar(1.0, 0.7 * r as f64)
                        + Complex::new(0.05 * r as f64, 0.0);
                    Complex::new(T::from_f64(z.re), T::from_f64(z.im))
                })
                .collect()
        })
        .collect()
}

fn built(mode: &str) -> Result<Box<dyn Stage>, String> {
    let r = row("RepetitionAverage").expect("the stage has a row");
    let given = vec![
        ("mode".to_owned(), Meta::Str(mode.into())),
        ("key".to_owned(), Meta::Str("kspace".into())),
        ("count".to_owned(), Meta::Str("n_reps".into())),
    ];
    let a = Args::new(r.build.spec, &given).map_err(|e| e.to_string())?;
    let s = (r.build.make)(&a).map_err(|e| e.to_string())?;
    a.finish().map_err(|e| e.to_string())?;
    Ok(s)
}

fn subject(stack: Array<'static>, domain: Domain, n: Meta) -> Subject<'static> {
    Subject::new(vec![
        (
            "kspace".into(),
            Entry::Image(Image::held(stack, [[0.0; 4]; 4], Kind::Scalar, domain).unwrap()),
        ),
        ("n_reps".into(), Entry::Meta(n)),
    ])
    .unwrap()
}

fn stack<T>(r: &[Vec<Complex<T>>]) -> Array<'static>
where
    Complex<T>: super::super::super::super::sample::array::PlaneElem + Clone,
{
    let all: Vec<Complex<T>> = r.iter().flatten().cloned().collect();
    let shape = [r.len() * SHAPE[0], SHAPE[1], SHAPE[2], SHAPE[3]];
    Array::owned(&shape, all).unwrap()
}

fn run(stage: &dyn Stage, s: &mut Subject<'static>) -> Result<(), String> {
    let mut ctx = StageCtx::new(Err(Missing::Scope), 0, 1);
    stage.apply(s, &mut ctx).map_err(|e| e.to_string())
}

fn kspace_bytes(s: &Subject<'_>) -> (Vec<usize>, Vec<u8>) {
    let im = s.image("kspace").unwrap();
    (im.data().shape().to_vec(), im.data().bytes().to_vec())
}

#[test]
fn both_modes_merge_to_the_kernels_bytes_in_both_widths() {
    let plane = SHAPE[2] * SHAPE[3];
    let r32 = reps::<f32>(3);
    let v32: Vec<&[Complex<f32>]> = r32.iter().map(Vec::as_slice).collect();
    let r64 = reps::<f64>(3);
    let v64: Vec<&[Complex<f64>]> = r64.iter().map(Vec::as_slice).collect();
    let cases: [(&str, Array<'static>, Vec<u8>); 4] = [
        (
            "phase_aligned",
            stack(&r32),
            as_bytes(&phase_aligned_mean(&v32, plane).unwrap()).to_vec(),
        ),
        ("mean", stack(&r32), as_bytes(&mean(&v32).unwrap()).to_vec()),
        (
            "phase_aligned",
            stack(&r64),
            as_bytes(&phase_aligned_mean(&v64, plane).unwrap()).to_vec(),
        ),
        ("mean", stack(&r64), as_bytes(&mean(&v64).unwrap()).to_vec()),
    ];
    for (mode, x, want) in cases {
        let mut s = subject(x, Domain::KSpace, Meta::Int(3));
        run(&*built(mode).unwrap(), &mut s).unwrap();
        let (shape, got) = kspace_bytes(&s);
        assert_eq!(shape, SHAPE.to_vec(), "{mode}");
        assert_eq!(got, want, "{mode}");
        assert_eq!(s.image("kspace").unwrap().domain, Domain::KSpace);
    }
}

#[test]
fn an_unknown_mode_is_refused_at_build() {
    let err = built("median").err().expect("an unknown mode is refused");
    assert!(
        err.contains("mode must be 'phase_aligned' or 'mean', got \"median\""),
        "{err}"
    );
}

#[test]
fn each_unservable_subject_raises() {
    let stage = built("phase_aligned").unwrap();
    let r = reps::<f32>(3);
    let cases = [
        (
            subject(stack(&r), Domain::KSpace, Meta::None),
            "must be a positive int stamp",
        ),
        (
            subject(stack(&r), Domain::KSpace, Meta::Int(0)),
            "must be a positive int stamp",
        ),
        (
            subject(stack(&r), Domain::KSpace, Meta::Int(4)),
            "equal non-empty repetitions",
        ),
        (
            subject(stack(&r), Domain::Image, Meta::Int(3)),
            "is not a k-space image",
        ),
    ];
    for (mut s, text) in cases {
        let err = run(&*stage, &mut s).expect_err(text);
        assert!(err.contains(text), "{err}");
    }
    let real = Array::owned(&[6, 1, 3, 2], vec![0f32; 36]).unwrap();
    let mut s = subject(real, Domain::KSpace, Meta::Int(3));
    let err = run(&*stage, &mut s).expect_err("a real stack is refused");
    assert!(err.contains("held as float32"), "{err}");
}

#[test]
fn a_stack_that_is_not_rank_four_is_refused() {
    // An image is always 4-D, so the plant goes to the merge itself.
    let flat: Vec<Complex<f32>> = reps::<f32>(3).concat();
    let x = Array::owned(&[6, 3, 2], flat).unwrap();
    let err = super::merged::<f32>(&x, 3, super::Merge::PhaseAligned).expect_err("rank 3");
    assert!(
        err.to_string().contains("needs a (N*S, C, H, W) k-space"),
        "{err}"
    );
}
