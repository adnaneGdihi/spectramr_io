//! A single-output call runs on `call.image` alone, so options that deselect it are refused.

use super::super::super::core::dtype::DType;
use super::super::super::core::meta::Meta;
use super::tests::{call, t};
use super::*;

fn names(v: &[&str]) -> Meta {
    Meta::List(v.iter().map(|s| Meta::Str((*s).into())).collect())
}

#[test]
fn single_refuses_options_that_deselect_the_image() {
    let inputs = [("input".to_string(), t(&[1, 1, 4, 4, 1], DType::F32))];
    let plan = |o: Vec<(String, Meta)>| single(&call("ZNormalization", &inputs, &[o], &[]));
    for (key, list) in [
        ("exclude", names(&["input"])),
        ("include", names(&["target"])),
    ] {
        match plan(vec![(key.into(), list)]) {
            Err(Error::Unsupported(m)) => assert!(m.contains("\"input\""), "{m}"),
            other => panic!("{key}: {other:?}"),
        }
    }
    let text = plan(vec![("include".into(), Meta::Str("input".into()))]);
    assert!(
        text.is_err(),
        "a bare string is refused, as the host refuses it"
    );
    for kept in [
        vec![],
        vec![("include".into(), Meta::None)],
        vec![("include".into(), names(&["input", "target"]))],
        vec![("exclude".into(), names(&["target"]))],
    ] {
        assert_eq!(plan(kept).unwrap().reads, ["input".to_string()]);
    }
}
