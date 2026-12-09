//! `CoilWhitening` builds from its derived options and refuses a covariance that is not
//! interleaved real and imaginary values, and an unlisted option.

use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::subject::Meta;
use super::super::super::stage_kinds::row;

fn build(cov: Meta, extra: Option<&str>) -> Result<(), String> {
    let b = row("CoilWhitening")
        .and_then(|r| r.build.as_ref())
        .expect("a built row");
    let mut given = vec![
        ("source".to_owned(), Meta::Str("committed".into())),
        ("committed_cov".to_owned(), cov),
        (
            "non_coil".to_owned(),
            Meta::Tuple(vec![Meta::Str("mask".into())]),
        ),
    ];
    given.extend(extra.map(|k| (k.to_owned(), Meta::Int(1))));
    let args = Args::new(b.spec, &given).map_err(|r| r.to_string())?;
    (b.make)(&args).map_err(|r| r.to_string())?;
    args.finish().map_err(|r| r.to_string())
}

fn floats(n: usize) -> Meta {
    Meta::Floats {
        shape: vec![n],
        values: vec![1.0; n],
        f32: false,
    }
}

#[test]
fn a_committed_covariance_is_pairs_of_floats_and_none_means_the_scan_s_own() {
    assert!(build(floats(8), None).is_ok());
    assert!(build(Meta::None, None).is_ok());
    let odd = build(floats(7), None).unwrap_err();
    assert!(odd.contains("committed_cov"), "{odd}");
    assert!(build(Meta::Int(3), None).is_err());
}

#[test]
fn an_option_the_row_does_not_list_is_refused() {
    let text = build(Meta::None, Some("dataset_type")).unwrap_err();
    assert!(text.contains("dataset_type"), "{text}");
}
