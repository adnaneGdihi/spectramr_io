//! `phase_reference_rss` at the head: every block of a key combined with the reference key's
//! coils and laid out `(2N, H, W, S)`, a real (already combined) item passing, and the refusals;
//! the split, self-referenced and phase-encode-support options.

use super::super::super::super::coils::kspace::{phase_reference_rss, reference_coils};
use super::super::super::super::core::dtype::DType;
use super::super::super::super::core::error::Error;
use super::super::super::super::sample::precision::{Mode, PrecisionPlan};
use super::super::super::super::sample::subject::{Entry, Meta};
use super::super::super::super::sample::{Array, Domain, Image, Kind, Subject};
use super::super::acquired;
use super::{PhaseRef, SUPPORT, apply, combined};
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

fn pr() -> PhaseRef {
    PhaseRef {
        reference: "input".into(),
        split_key: Some("_split".into()),
        self_referenced: vec!["kspace_source".into()],
        pe_last: None,
    }
}

/// `a` and `b` `(S, C, H, W)` concatenated on the coil axis.
fn coil_cat(a: &Array<'_>, b: &Array<'_>) -> Array<'static> {
    let [s, c, h, w] = S4;
    let (a, b) = (a.view::<C>().unwrap(), b.view::<C>().unwrap());
    let n = c * h * w;
    let mut v = Vec::new();
    for sl in 0..s {
        v.extend_from_slice(&a[sl * n..(sl + 1) * n]);
        v.extend_from_slice(&b[sl * n..(sl + 1) * n]);
    }
    Array::owned(&[s, 2 * c, h, w], v).unwrap()
}

fn with_split(mut sub: Subject<'static>, n: Meta) -> Subject<'static> {
    sub.insert("_split".into(), Entry::Meta(n));
    sub
}

#[test]
fn a_split_key_combines_each_coil_block_with_its_own_reference_and_is_removed() {
    let (src, tgt) = (kspace(1, 0.0), kspace(1, 2.5));
    let both = coil_cat(&src, &tgt);
    let mut sub = with_split(subject(vec![("input", both)]), Meta::Int(3));
    apply(&mut sub, &keys(), &pr(), &single()).unwrap();
    assert!(!sub.contains("_split"), "the private stamp is consumed");
    let refs = |a: &Array<'_>| reference_coils(a.view::<C>().unwrap(), S4).unwrap();
    let side = |a: &Array<'_>| combined::<f32>(a, S4, &refs(a), &single()).unwrap();
    let (a, b) = (side(&src), side(&tgt));
    let want: Vec<f32> = [a.view::<f32>().unwrap(), b.view::<f32>().unwrap()].concat();
    let out = sub.image("input").unwrap().data();
    let [s, _, h, w] = S4;
    assert_eq!(out.shape(), &[4, h, w, s]);
    assert_eq!(out.view::<f32>().unwrap(), &want[..]);
    for bad in [Meta::Int(0), Meta::Int(6), Meta::Str("3".into())] {
        let both = coil_cat(&src, &tgt);
        let mut sub = with_split(subject(vec![("input", both)]), bad.clone());
        let e = apply(&mut sub, &keys(), &pr(), &single()).unwrap_err();
        assert!(matches!(e, Error::Value(_)), "{bad:?}: {e}");
    }
}

/// Planted swap: a self-referenced key read with the reference key's coils is a different value.
#[test]
fn a_self_referenced_key_takes_its_own_coils_not_the_references() {
    let (input, source) = (kspace(1, 0.0), kspace(1, 4.0));
    let (ri, rs) = (
        reference_coils(input.view::<C>().unwrap(), S4).unwrap(),
        reference_coils(source.view::<C>().unwrap(), S4).unwrap(),
    );
    assert_ne!(ri, rs, "the planted references must differ");
    let mut sub = subject(vec![("input", input), ("kspace_source", source.clone())]);
    apply(&mut sub, &keys(), &pr(), &single()).unwrap();
    let got = sub.image("kspace_source").unwrap().data();
    let own = combined::<f32>(&source, S4, &rs, &single()).unwrap();
    let swapped = combined::<f32>(&source, S4, &ri, &single()).unwrap();
    assert_eq!(got.view::<f32>().unwrap(), own.view::<f32>().unwrap());
    assert_ne!(got.view::<f32>().unwrap(), swapped.view::<f32>().unwrap());
}

/// The support is read off the reference before its combine: lines zeroed in the k-space are
/// unacquired in the label, which the combined (real) reference could not show.
#[test]
fn the_phase_encode_support_is_the_references_lines_before_the_combine() {
    let [s, c, h, w] = S4;
    let mut v = kspace(1, 0.0).view::<C>().unwrap().to_vec();
    for coil in 0..c {
        for i in 0..h {
            v[(coil * h + i) * w + 1] = C::new(0.0, 0.0);
        }
    }
    let input = Array::owned(&S4, v.clone()).unwrap();
    let p = PhaseRef {
        pe_last: Some(true),
        ..pr()
    };
    let mut sub = subject(vec![("input", input)]);
    apply(&mut sub, &keys(), &p, &single()).unwrap();
    let label = sub.image(SUPPORT).unwrap();
    assert_eq!(
        (label.kind, label.data().shape()),
        (Kind::Label, &[1, h, w, s][..])
    );
    let lines = acquired::lines_slice_major(&v, S4, true);
    let want = acquired::support_plane(&lines, [h, w, s], true, 1u8, 0u8);
    assert_eq!(label.data().view::<u8>().unwrap(), &want[..]);
    assert!(
        want.contains(&0) && want.contains(&1),
        "the planted gap shows"
    );
}

#[test]
fn every_block_takes_the_references_coils_and_is_laid_out_channel_first() {
    let [s, _, h, w] = S4;
    let (input, stack) = (kspace(1, 0.0), kspace(3, 1.5));
    let refs = reference_coils(input.view::<C>().unwrap(), S4).unwrap();
    let mut sub = subject(vec![("input", input), ("kspace_reps", stack.clone())]);
    apply(&mut sub, &keys(), &pr(), &single()).unwrap();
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
    apply(&mut sub, &keys(), &pr(), &single()).unwrap();
    assert_eq!(
        sub.image("target").unwrap().data().view::<f32>().unwrap(),
        real.view::<f32>().unwrap()
    );
    let mut mixed = subject(vec![("input", real), ("target", kspace(1, 0.0))]);
    let e = apply(&mut mixed, &keys(), &pr(), &single()).unwrap_err();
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
