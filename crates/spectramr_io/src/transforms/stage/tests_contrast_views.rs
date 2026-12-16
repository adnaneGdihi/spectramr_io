//! `ContrastViews`: the owner's `x[a, ..., 0].unsqueeze(0).clone()` byte for byte, the pair stamp
//! removed, an item without one passed, and each refusal planted.

use super::super::super::super::core::error::Error;
use super::super::super::super::core::half::F16;
use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::array::Array;
use super::super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::super::sample::{Domain, Image, Kind};
use super::super::{Missing, Stage, StageCtx, StageSpec};
use super::ContrastViews;

fn built(pair: &str, into: &[&str]) -> Result<ContrastViews, String> {
    let given = vec![
        ("key".to_owned(), Meta::Str("input".into())),
        ("pair".to_owned(), Meta::Str(pair.into())),
        (
            "into".to_owned(),
            Meta::List(into.iter().map(|t| Meta::Str((*t).into())).collect()),
        ),
    ];
    let a = Args::new(&ContrastViews::SPEC, &given).map_err(|e| e.to_string())?;
    let s = ContrastViews::build(&a).map_err(|e| e.to_string())?;
    a.finish().map_err(|e| e.to_string())?;
    Ok(s)
}

fn stage() -> ContrastViews {
    built("_view_pair", &["view_a", "view_b"]).unwrap()
}

fn item(x: Array<'static>, pair: Option<(i64, i64)>) -> Subject<'static> {
    let mut e = vec![(
        "input".to_owned(),
        Entry::Image(Image::new(x, None, Kind::Scalar, Domain::Image).unwrap()),
    )];
    if let Some((a, b)) = pair {
        let m = Meta::List(vec![Meta::Int(a), Meta::Int(b)]);
        e.push(("_view_pair".into(), Entry::Meta(m)));
    }
    Subject::new(e).unwrap()
}

fn run(s: &mut Subject<'static>) -> Result<(), Error> {
    stage().apply(s, &mut StageCtx::new(Err(Missing::Scope), 0, 1))
}

fn stack() -> Array<'static> {
    let v: Vec<f32> = (0..3 * 4 * 5).map(|i| i as f32 * 0.25 - 3.0).collect();
    Array::owned(&[3, 4, 5, 1], v).unwrap()
}

#[test]
fn the_views_are_the_pairs_channels_and_the_stamp_is_removed() {
    for (a, b) in [(0, 1), (2, 0), (1, 2)] {
        let x = stack();
        let want: Vec<Vec<f32>> = [a, b]
            .iter()
            .map(|&c| x.view::<f32>().unwrap()[c * 20..(c + 1) * 20].to_vec())
            .collect();
        let mut s = item(x, Some((a as i64, b as i64)));
        run(&mut s).unwrap();
        for (name, w) in ["view_a", "view_b"].iter().zip(&want) {
            let (v, is_bool) = s.array(name).unwrap();
            assert!(!is_bool);
            assert_eq!(v.shape(), &[1, 4, 5]);
            assert_eq!(v.view::<f32>().unwrap(), w.as_slice());
        }
        assert!(!s.contains("_view_pair"));
        assert_eq!(s.image("input").unwrap().data().shape(), &[3, 4, 5, 1]);
    }
}

#[test]
fn a_half_stack_is_copied_byte_for_byte() {
    let v: Vec<F16> = (0..12).map(|i| F16::from_f32(i as f32 / 3.0)).collect();
    let x = Array::owned(&[3, 2, 2, 1], v).unwrap();
    // Four float16 values per channel: channel 2 is bytes 16..24.
    let want = x.bytes()[16..24].to_vec();
    let mut s = item(x, Some((2, 1)));
    run(&mut s).unwrap();
    assert_eq!(s.array("view_a").unwrap().0.bytes(), want.as_slice());
}

#[test]
fn an_item_without_a_pair_passes() {
    let mut s = item(stack(), None);
    run(&mut s).unwrap();
    assert!(!s.contains("view_a") && !s.contains("view_b"));
}

#[test]
fn each_refusal_is_planted() {
    let text = built("view_pair", &["view_a", "view_b"]).err().unwrap();
    assert!(text.contains("must be a private stamp"), "{text}");
    assert!(built("_view_pair", &["view_a"]).is_err());
    assert!(built("_view_pair", &["a", "b", "c"]).is_err());
    let mut far = item(stack(), Some((0, 3)));
    let Err(Error::Index(text)) = run(&mut far) else {
        panic!("a channel past the stack must raise IndexError")
    };
    assert!(text.contains("is not two channels"), "{text}");
    let mut negative = item(stack(), Some((-1, 0)));
    assert!(matches!(run(&mut negative), Err(Error::Index(_))));
    let deep = Array::owned(&[3, 4, 5, 2], vec![0.0f32; 120]).unwrap();
    let mut s = item(deep, Some((0, 1)));
    let Err(Error::Value(text)) = run(&mut s) else {
        panic!("a key not (N, H, W, 1) must raise")
    };
    assert!(text.contains("not (N, H, W, 1)"), "{text}");
}
