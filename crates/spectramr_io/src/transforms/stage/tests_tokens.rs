//! The token of a per-sample stream (`<op>|<file_id>|<slice>|<salt>`) as literals, so a byte moved
//! in it is a failing test rather than a changed seed.

use super::super::super::core::error::Error;
use super::super::super::rng::{Item, derive_seed};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::StageCtx;

fn subject(file_id: Option<Meta>, slice: Option<Meta>) -> Subject<'static> {
    let data = Array::owned(&[1, 1, 1, 1], vec![0f32]).unwrap();
    let image = Image::held(data, [[0.0; 4]; 4], Kind::Scalar, Domain::Image).unwrap();
    let mut s = Subject::new(vec![("t1".into(), Entry::Image(image))]).unwrap();
    for (name, v) in [("file_id", file_id), ("slice_index", slice)] {
        if let Some(m) = v {
            s.insert(name.into(), Entry::Meta(m));
        }
    }
    s
}

fn want(root: i128, token: &str) -> u64 {
    derive_seed(Item::Int(root), "data_sample", &[Item::Str(token)]).unwrap()
}

#[test]
fn a_per_sample_stream_is_keyed_operation_file_slice_salt() {
    let named = || Some(Meta::Str("scan_01".into()));
    let cases = [
        (
            named(),
            Some(Meta::Int(3)),
            Some(41),
            Some("('g', 0)"),
            41,
            "op|scan_01|3|('g', 0)",
        ),
        (named(), None, Some(0), None, 0, "op|scan_01|None|None"),
        (
            Some(Meta::Int(12)),
            Some(Meta::Str("a".into())),
            Some(-5),
            Some("x"),
            -5,
            "op|12|a|x",
        ),
    ];
    for (file_id, slice, run_seed, salt, root, token) in cases {
        let s = subject(file_id, slice);
        let got = StageCtx::per_sample_stream(&s, "op", run_seed, salt).unwrap();
        assert_eq!(got.seed(), want(root, token), "{token}");
    }
}

#[test]
fn a_subject_without_a_file_id_has_no_per_sample_stream() {
    let s = subject(None, Some(Meta::Int(1)));
    assert!(StageCtx::per_sample_stream(&s, "op", Some(0), None).is_err());
}

#[test]
fn a_draw_without_a_run_seed_is_refused_not_seeded_zero() {
    let s = subject(Some(Meta::Str("scan_01".into())), None);
    let e = StageCtx::per_sample_stream(&s, "op", None, None).unwrap_err();
    assert!(
        matches!(e, Error::Value(ref m) if m.contains("`run_seed` is None")),
        "{e}"
    );
}
