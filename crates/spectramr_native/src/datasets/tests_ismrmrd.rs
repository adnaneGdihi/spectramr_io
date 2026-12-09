//! The `ismrmrd` source's options. Its items are characterised against the Python owner on h5py
//! fixtures in `tests/unit/data/plane/datasets/test_ismrmrd.py`.

use super::super::sample::Meta;
use super::sources::parse;

fn options(im_size: Option<Vec<i64>>) -> Vec<(String, Meta)> {
    let mut o = vec![
        (
            "include".into(),
            Meta::List(vec![Meta::Str("noise".into())]),
        ),
        ("paired_trajectory".into(), Meta::Bool(true)),
        ("precision".into(), Meta::Str("single".into())),
        ("compute".into(), Meta::None),
    ];
    if let Some(v) = im_size {
        o.push((
            "im_size".into(),
            Meta::List(v.into_iter().map(Meta::Int).collect()),
        ));
    }
    o
}

#[test]
fn the_source_reads_its_options_with_or_without_an_im_size() {
    assert!(parse("ismrmrd", &options(None)).is_ok());
    assert!(parse("ismrmrd", &options(Some(vec![190, 230]))).is_ok());
}

#[test]
fn an_im_size_that_is_not_two_ints_is_refused_with_the_owners_text() {
    let e = parse("ismrmrd", &options(Some(vec![1, 2, 3])))
        .err()
        .unwrap()
        .to_string();
    assert!(
        e.contains("ismrmrd.im_size must be [H, W] (two ints) or null."),
        "{e}"
    );
}

#[test]
fn a_recon_option_given_to_the_source_itself_is_refused() {
    let mut o = options(None);
    o.push(("density_compensation".into(), Meta::Str("none".into())));
    assert!(parse("ismrmrd", &o).is_err());
}
