//! The census reaches every row: a row given no options reports its refusal by name, and a
//! fixture's shapes are timed.

use super::{Fixture, census, subject};
use crate::transforms::stage_kinds::STAGES;

#[test]
fn every_row_yields_a_timing_or_a_reason() {
    let only: Vec<String> = STAGES.iter().map(|r| r.name.to_owned()).collect();
    // Builds only: an unknown shape stops each row before any voxel work.
    let fx: Vec<(String, Fixture)> = only
        .iter()
        .map(|k| {
            let f = Fixture {
                options: vec![],
                shapes: vec!["none".into()],
            };
            (k.clone(), f)
        })
        .collect();
    let rows = census(&fx, Some(&only), 1, 0, 1);
    assert_eq!(rows.len(), STAGES.len());
    for t in rows {
        let e = t.result.expect_err("no shape `none`");
        assert!(!e.is_empty(), "{}", t.kind);
    }
}

#[test]
fn a_unit_row_is_timed_on_its_shape() {
    let fx = vec![(
        "_NoOpTransform".to_owned(),
        Fixture {
            options: vec![],
            shapes: vec!["real2d".into()],
        },
    )];
    let only = ["_NoOpTransform".to_owned()];
    let rows = census(&fx, Some(&only), 1, 0, 2);
    let m = rows[0].result.as_ref().expect("a unit stage applies");
    assert!(m.median >= 0.0 && m.bytes_in == 2 * 320 * 320 * 4, "{m:?}");
    assert!(subject("mc2d").is_ok() && subject("x").is_err());
}
