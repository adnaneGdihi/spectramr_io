//! `phase_reference_rss` at the head: every block of a key combined with the reference key's
//! coils and laid out `(2N, H, W, S)`, a real (already combined) item passing, and the refusals.

use super::super::super::super::coils::kspace::{phase_reference_rss, reference_coils};
use super::super::super::super::core::dtype::DType;
use super::super::super::super::core::error::Error;
use super::super::super::super::sample::precision::{Mode, PrecisionPlan};
use super::super::super::super::sample::subject::Entry;
use super::super::super::super::sample::{Array, Domain, Image, Kind, Subject};
use super::{apply, combined};
use num_complex::Complex;

type C = Complex<f32>;
const S4: [usize; 4] = [2, 3, 4, 5];

fn single() -> PrecisionPlan {
    PrecisionPlan::new(Mode::parse("single").unwrap(), None).unwrap()
}

/// `(n S, C, H, W)` complex64, distinct per `seed`.
fn kspace(n: usize, seed: f32) -> Array<'static> {
    let [s, c, h, w] = S4;
    let v: Vec<C> = (0..n * s * c * h * w)
        .map(|i| {
            C::new(
                (i as f32 * 0.37 + seed).sin(),
                (i as f32 * 0.11 - seed).cos(),
            )
        })
        .collect();
    Array::owned(&[n * s, c, h, w], v).unwrap()
}

fn subject(keys: Vec<(&str, Array<'static>)>) -> Subject<'static> {
    let slot = |a| Entry::Image(Image::new(a, None, Kind::Scalar, Domain::Image).unwrap());
    Subject::new(keys.into_iter().map(|(k, a)| (k.into(), slot(a))).collect()).unwrap()
}

fn keys() -> Vec<String> {
    ["input", "target", "kspace_reps"]
        .map(String::from)
        .to_vec()
}

#[test]
fn every_block_takes_the_references_coils_and_is_laid_out_channel_first() {
    let [s, _, h, w] = S4;
    let (input, stack) = (kspace(1, 0.0), kspace(3, 1.5));
    let refs = reference_coils(input.view::<C>().unwrap(), S4).unwrap();
    let mut sub = subject(vec![("input", input), ("kspace_reps", stack.clone())]);
    apply(&mut sub, &keys(), "input", &single()).unwrap();
    let out = sub.image("kspace_reps").unwrap().data();
    assert_eq!((out.dtype(), out.shape()), (DType::F32, &[6, h, w, s][..]));
    let got = out.view::<f32>().unwrap();
    let blocks = stack.view::<C>().unwrap();
    for (b, block) in blocks.chunks_exact(s * 3 * h * w).enumerate() {
        let k = phase_reference_rss(block, S4, &refs, 1).unwrap();
        for (i, z) in k.iter().enumerate() {
            let (sl, px) = (i / (h * w), i % (h * w));
            let at = |part: usize| ((2 * b + part) * h * w + px) * s + sl;
            assert_eq!(
                (got[at(0)], got[at(1)]),
                (z.re, z.im),
                "block {b} value {i}"
            );
        }
    }
    assert_eq!(sub.image("input").unwrap().data().shape(), &[2, h, w, s]);
    assert_eq!(sub.image("input").unwrap().domain, Domain::Image);
}

#[test]
fn a_combined_item_passes_and_a_complex_key_beside_it_refuses() {
    let real = Array::owned(&[2, 4, 5, 2], vec![0.5f32; 80]).unwrap();
    let mut sub = subject(vec![("input", real.clone()), ("target", real.clone())]);
    apply(&mut sub, &keys(), "input", &single()).unwrap();
    assert_eq!(
        sub.image("target").unwrap().data().view::<f32>().unwrap(),
        real.view::<f32>().unwrap()
    );
    let mut mixed = subject(vec![("input", real), ("target", kspace(1, 0.0))]);
    let e = apply(&mut mixed, &keys(), "input", &single()).unwrap_err();
    assert!(
        matches!(e, Error::Value(ref m) if m.contains("already combined")),
        "{e}"
    );
}

#[test]
fn a_key_that_is_not_whole_blocks_of_the_reference_refuses() {
    let refs = vec![0usize; 2];
    let odd = Array::owned(&[3, 3, 4, 5], vec![C::new(1.0, 0.0); 180]).unwrap();
    let e = combined::<f32>(&odd, S4, &refs, &single()).unwrap_err();
    assert!(
        matches!(e, Error::Value(ref m) if m.contains("not whole blocks")),
        "{e}"
    );
    let coils = Array::owned(&[2, 2, 4, 5], vec![C::new(1.0, 0.0); 80]).unwrap();
    assert!(combined::<f32>(&coils, S4, &refs, &single()).is_err());
}
