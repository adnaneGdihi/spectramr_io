//! `EnsureSpatialConsistency` and `BundleMultiEcho` build from their options and refuse a
//! malformed affine, an unknown compute dtype, a negative TE count, a missing or mistyped echo
//! list and an option they do not list.

use super::super::super::super::sample::args::{Args, Res};
use super::super::super::super::sample::array::Array;
use super::super::super::super::sample::subject::Meta;
use super::super::super::stage_kinds::row;

fn build(kind: &str, given: Vec<(&str, Meta)>, res: Vec<(&str, Res)>) -> Result<(), String> {
    let b = row(kind)
        .and_then(|r| r.build.as_ref())
        .expect("a built row");
    let given: Vec<_> = given.into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
    let res: Vec<_> = res.into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
    let args = Args::with_resources(b.spec, &given, &res).map_err(|r| r.to_string())?;
    (b.make)(&args).map_err(|r| r.to_string())?;
    args.finish().map_err(|r| r.to_string())
}

fn floats(shape: &[usize]) -> Meta {
    Meta::Floats {
        shape: shape.to_vec(),
        values: vec![1.0; shape.iter().product()],
        f32: false,
    }
}

fn consistency(affine: Meta) -> Result<(), String> {
    build(
        "EnsureSpatialConsistency",
        vec![("reference_affine", affine)],
        vec![],
    )
}

#[test]
fn the_reference_affine_is_a_4x4_float_array_and_anything_else_is_the_owner_text() {
    assert!(consistency(floats(&[4, 4])).is_ok());
    for bad in [floats(&[3, 3]), floats(&[16]), floats(&[4, 4, 1])] {
        let text = consistency(bad).unwrap_err();
        assert_eq!(
            text,
            "EnsureSpatialConsistency reference_affine must be 4x4"
        );
    }
    let text = consistency(Meta::Int(1)).unwrap_err();
    assert!(text.contains("reference_affine"), "{text}");
}

fn echoes(n: u8) -> Res {
    let one = |_| Array::from_cow::<f32>(&[2, 2, 2], vec![1.0f32; 8].into()).unwrap();
    Res::ArrayList((0..n).map(one).collect())
}

fn multi_echo(compute: &str, te_len: Meta, list: Option<Res>) -> Result<(), String> {
    build(
        "BundleMultiEcho",
        vec![
            ("compute", Meta::Str(compute.into())),
            ("te_len", te_len),
            ("validate", Meta::Bool(true)),
        ],
        list.map(|l| vec![("echoes", l)]).unwrap_or_default(),
    )
}

#[test]
fn bundle_multi_echo_reads_its_echo_list_compute_and_te_count() {
    assert!(multi_echo("float32", Meta::None, Some(echoes(2))).is_ok());
    assert!(multi_echo("float64", Meta::Int(2), Some(echoes(0))).is_ok());
}

#[test]
fn an_unknown_compute_or_a_negative_te_count_is_refused() {
    let text = multi_echo("float16", Meta::None, Some(echoes(1))).unwrap_err();
    assert_eq!(text, "compute must be float32 or float64, got \"float16\"");
    let text = multi_echo("float32", Meta::Int(-1), Some(echoes(1))).unwrap_err();
    assert!(text.contains("te_len"), "{text}");
}

#[test]
fn a_missing_echo_list_or_an_unlisted_option_is_refused_by_name() {
    let text = multi_echo("float32", Meta::None, None).unwrap_err();
    assert!(text.contains("echoes"), "{text}");
    let text = build(
        "BundleMultiEcho",
        vec![
            ("compute", Meta::Str("float32".into())),
            ("te_len", Meta::None),
            ("validate", Meta::Bool(true)),
            ("axis", Meta::Int(3)),
        ],
        vec![("echoes", echoes(1))],
    )
    .unwrap_err();
    assert!(text.contains("has no option \"axis\""), "{text}");
}
