//! `CentredFit`, each rule with a planted violation: the fit of a served (permuted) array equals the
//! fit before the permutation, no `shape` leaves the field as it is, and an `order` that is not a
//! permutation, a `shape` of another length, a field that is not an array and an array of another
//! rank are refused.

use super::super::super::core::error::Error;
use super::super::super::sample::Meta;
use super::super::super::sample::args::Args;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::centred_fit::CentredFit;
use super::{Missing, Stage, StageCtx, StageSpec};

fn options(order: &[i64], shape: Option<&[i64]>) -> Vec<(String, Meta)> {
    let ints = |v: &[i64]| Meta::List(v.iter().map(|i| Meta::Int(*i)).collect());
    let mut o = vec![
        ("key".to_owned(), Meta::Str("image".into())),
        ("order".to_owned(), ints(order)),
    ];
    if let Some(s) = shape {
        o.push(("shape".to_owned(), ints(s)));
    }
    o
}

fn build(order: &[i64], shape: Option<&[i64]>) -> Result<CentredFit, String> {
    let given = options(order, shape);
    let a = Args::new(&CentredFit::SPEC, &given).map_err(|e| e.to_string())?;
    let s = CentredFit::build(&a).map_err(|e| e.to_string())?;
    a.finish().map_err(|e| e.to_string())?;
    Ok(s)
}

fn subject(shape: &[usize], f: impl Fn(&[usize]) -> f32) -> Subject<'static> {
    let n: usize = shape.iter().product();
    let mut v = Vec::with_capacity(n);
    for flat in 0..n {
        let mut idx = vec![0; shape.len()];
        let mut r = flat;
        for a in (0..shape.len()).rev() {
            idx[a] = r % shape[a];
            r /= shape[a];
        }
        v.push(f(&idx));
    }
    let data = Array::owned(shape, v).unwrap();
    Subject::fields(vec![("image".into(), Entry::Array { data, bool: false })])
}

fn run(stage: &CentredFit, s: &mut Subject<'static>) -> Result<(), Error> {
    stage.apply(s, &mut StageCtx::new(Err(Missing::Scope), 0, 1))
}

fn image(s: &Subject<'static>) -> (Vec<usize>, Vec<f32>) {
    let (a, _) = s.array("image").unwrap();
    (a.shape().to_vec(), a.view::<f32>().unwrap().to_vec())
}

/// Source index `j` of output position `j` of one axis fitted from `s` to `d`, odd voxel after.
fn src_of(s: usize, d: usize, j: usize) -> Option<usize> {
    if s >= d {
        Some(j + (s - d) / 2)
    } else {
        j.checked_sub((d - s) / 2).filter(|&k| k < s)
    }
}

#[test]
fn the_fit_of_the_served_array_is_the_fit_before_the_permutation() {
    // Source order (a, b, c, t) = (3, 5, 2, 4), served frames first (t, a, b, c).
    let val =
        |a: usize, b: usize, c: usize, t: usize| (1000 * a + 100 * b + 10 * c + t) as f32 + 1.0;
    let mut s = subject(&[4, 3, 5, 2], |i| val(i[1], i[2], i[3], i[0]));
    let fit = [4i64, 4, 3, 7];
    run(&build(&[3, 0, 1, 2], Some(&fit)).unwrap(), &mut s).unwrap();
    let (shape, got) = image(&s);
    assert_eq!(shape, [7, 4, 4, 3]);
    let src = [3usize, 5, 2, 4];
    let mut want = Vec::new();
    for t in 0..7 {
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..3 {
                    let o = [a, b, c, t];
                    let k: Option<Vec<usize>> = (0..4)
                        .map(|x| src_of(src[x], fit[x] as usize, o[x]))
                        .collect();
                    want.push(k.map_or(0.0, |k| val(k[0], k[1], k[2], k[3])));
                }
            }
        }
    }
    assert_eq!(got, want);
}

#[test]
fn no_shape_leaves_the_field_as_it_is() {
    let mut s = subject(&[2, 3], |i| (i[0] * 3 + i[1]) as f32);
    let before = image(&s);
    run(&build(&[0, 1], None).unwrap(), &mut s).unwrap();
    assert_eq!(image(&s), before);
}

#[test]
fn a_bad_order_or_shape_is_refused_at_build() {
    for (order, shape) in [
        (&[0i64, 0][..], None),
        (&[0, 2][..], None),
        (&[-1, 0][..], None),
        (&[0, 1][..], Some(&[2i64][..])),
        (&[0, 1][..], Some(&[2, -1][..])),
    ] {
        let err = build(order, shape).err().expect("refused");
        assert!(err.contains("order") || err.contains("shape"), "{err}");
    }
}

#[test]
fn a_field_that_is_not_an_array_of_that_rank_is_refused() {
    let stage = build(&[0, 1, 2], Some(&[1, 1, 1])).unwrap();
    let mut s = subject(&[2, 3], |_| 0.0);
    assert!(matches!(run(&stage, &mut s), Err(Error::Value(_))));
    let mut m = Subject::fields(vec![("image".into(), Entry::Meta(Meta::Int(1)))]);
    assert!(matches!(run(&stage, &mut m), Err(Error::Type(_))));
}
