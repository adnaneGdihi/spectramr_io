//! The `ismrmrd` source's options. Its items are characterised against the Python owner on h5py
//! fixtures in `tests/unit/data/plane/datasets/test_ismrmrd.py`.

use super::super::core::dtype::DType;
use super::super::core::reader::Attr;
use super::super::sample::Meta;
use super::super::sample::precision::PrecisionPlan;
use super::ismrmrd::{encoded_size, trajectory};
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
fn an_im_size_that_is_not_two_positive_ints_is_refused_at_parse() {
    for v in [vec![1, 2, 3], vec![0, 5], vec![4, -1]] {
        let e = parse("ismrmrd", &options(Some(v.clone())))
            .err()
            .unwrap()
            .to_string();
        assert!(
            e.contains("ismrmrd.im_size must be [H, W] (two ints) or null; both positive"),
            "{v:?}: {e}"
        );
    }
}

#[test]
fn a_trajectory_that_is_not_float32_or_not_an_array_is_named() {
    let plan = PrecisionPlan::named("single", None).unwrap();
    let wide = vec![(
        "trajectory".to_owned(),
        Attr::Array(DType::F64, vec![2, 3, 2], vec![0u8; 96]),
    )];
    let e = trajectory(&wide, &plan, "f.h5").unwrap_err().to_string();
    assert!(
        e.contains("ISMRMRD trajectory of f.h5 is float64 [2, 3, 2], not float32"),
        "{e}"
    );
    let text = vec![("trajectory".to_owned(), Attr::Str("x".into()))];
    let e = trajectory(&text, &plan, "f.h5").unwrap_err().to_string();
    assert!(e.contains("is not an array"), "{e}");
    assert!(trajectory(&Vec::new(), &plan, "f.h5").unwrap().is_none());
}

#[test]
fn a_header_that_is_not_text_is_named_and_one_without_a_matrix_gives_the_owners_text() {
    let bytes = vec![("xml".to_owned(), Attr::Bytes(b"<x/>".to_vec()))];
    let e = encoded_size(&bytes, "f.h5").unwrap_err().to_string();
    assert!(e.contains("ISMRMRD xml header of f.h5 is not text"), "{e}");
    let e = encoded_size(&Vec::new(), "f.h5").unwrap_err().to_string();
    assert!(
        e.contains("no im_size set and the XML header carries no encodedSpace"),
        "{e}"
    );
    let xml = "<ismrmrdHeader><encoding><encodedSpace><matrixSize><x>20</x><y>12</y>\
               </matrixSize></encodedSpace></encoding></ismrmrdHeader>";
    let ok = vec![("xml".to_owned(), Attr::Str(xml.into()))];
    assert_eq!(encoded_size(&ok, "f.h5").unwrap(), (20, 12));
}

#[test]
fn a_recon_option_given_to_the_source_itself_is_refused() {
    let mut o = options(None);
    o.push(("density_compensation".into(), Meta::Str("none".into())));
    assert!(parse("ismrmrd", &o).is_err());
}
