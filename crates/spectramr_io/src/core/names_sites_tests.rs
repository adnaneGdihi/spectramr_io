//! Texts of the parsers moved onto `Names`, as their owners printed them before the move.

use super::super::transforms::project::kspace_scale::Domain;
use super::png_writer::{compression, filter};

#[test]
fn png_names() {
    assert_eq!(
        compression("x").unwrap_err(),
        "compression must be one of fast, default, best; got \"x\""
    );
    assert_eq!(
        filter("x").unwrap_err(),
        "filter must be one of none, sub, adaptive; got \"x\""
    );
    assert!(compression("best").is_ok() && filter("sub").is_ok());
}

#[test]
fn scale_domain() {
    let e = Domain::parse("x", Some(-1)).err().unwrap();
    assert_eq!(
        e.to_string(),
        "unknown scale domain \"x\"; one of kspace, image, acs, acs_window"
    );
}
