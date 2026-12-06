//! The project stages on hand-built subjects: written entries, refusals, the keep rules.

use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::stage::{DrawKey, Stage, StageCtx};
use super::bookkeeping::{
    KSpaceToInput, RefuseSpatialAugmentationOfPaddedSlice, StampAcquiredExtent,
};
use super::coils::{CoilKeep, Rule};
use num_complex::Complex;

const EYE: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn complex(c: usize) -> Image<'static> {
    let v: Vec<Complex<f32>> = (0..c * 8)
        .map(|i| Complex::new(i as f32, -(i as f32)))
        .collect();
    Image::held(
        Array::owned(&[c, 2, 4, 1], v).unwrap(),
        EYE,
        Kind::Scalar,
        Domain::Image,
    )
    .unwrap()
}

fn ctx() -> StageCtx {
    let key = DrawKey {
        root: "7".into(),
        pass: 0,
        sample: "s".into(),
    };
    StageCtx::new(Ok(key), 0, 1)
}

#[test]
fn the_stamp_is_the_first_images_grid_and_the_guard_refuses_a_moved_one() {
    let mut s = Subject::new(vec![("input".into(), Entry::Image(complex(2)))]).unwrap();
    StampAcquiredExtent.apply(&mut s, &mut ctx()).unwrap();
    let (stamp, bool) = s.array("acquired_extent").unwrap();
    assert_eq!(
        (stamp.view::<i64>().unwrap(), bool),
        (&[0, 0, 0, 2, 4, 1][..], false)
    );
    assert!(s.wants_sync());
    RefuseSpatialAugmentationOfPaddedSlice
        .apply(&mut s, &mut ctx())
        .unwrap();
    s.insert_array(
        "acquired_extent",
        Array::owned::<i64>(&[6], vec![1, 0, 0, 2, 4, 1]).unwrap(),
        false,
    );
    let e = RefuseSpatialAugmentationOfPaddedSlice
        .apply(&mut s, &mut ctx())
        .unwrap_err();
    assert!(
        e.to_string()
            .contains("(acquisition (2, 4, 1) in a (2, 4, 1) grid)"),
        "{e}"
    );
}

#[test]
fn kspace_to_input_aliases_kspace_and_keeps_an_existing_target() {
    let mut s = Subject::new(vec![
        ("kspace".into(), Entry::Image(complex(2))),
        ("target".into(), Entry::Image(complex(1))),
    ])
    .unwrap();
    KSpaceToInput.apply(&mut s, &mut ctx()).unwrap();
    assert_eq!(s.image("input").unwrap().data().shape(), &[2, 2, 4, 1]);
    assert_eq!(s.image("target").unwrap().data().shape(), &[1, 2, 4, 1]);
}

#[test]
fn a_subset_zeroes_dropped_coils_and_publishes_the_keep_mask() {
    let mut s = Subject::new(vec![("input".into(), Entry::Image(complex(3)))]).unwrap();
    let stage = CoilKeep {
        rule: Rule::Subset(vec![0, 2]),
        full_reference: true,
        non_coil: vec![],
        given: None,
    };
    stage.apply(&mut s, &mut ctx()).unwrap();
    let x = s
        .image("input")
        .unwrap()
        .data()
        .view::<Complex<f32>>()
        .unwrap()
        .to_vec();
    assert!(x[8..16].iter().all(|v| v.re == 0.0) && x[0..8].iter().any(|v| v.re != 0.0));
    let (keep, bool) = s.array("coil_keep").unwrap();
    assert_eq!((keep.view::<u8>().unwrap(), bool), (&[1, 0, 1][..], true));
    assert!(!s.contains("target_full_coil"), "no target, no reference");
    let e = stage.apply(&mut s, &mut ctx()).unwrap_err();
    assert!(
        e.to_string().contains("two coil subsets in one chain"),
        "{e}"
    );
}

#[test]
fn dropout_draws_are_keyed_and_respect_min_coils() {
    let mut s = Subject::new(vec![("input".into(), Entry::Image(complex(2)))]).unwrap();
    let stage = CoilKeep {
        rule: Rule::Dropout {
            probability: 0.5,
            min_coils: 2,
        },
        full_reference: false,
        non_coil: vec![],
        given: None,
    };
    let e = stage.apply(&mut s, &mut ctx()).unwrap_err();
    assert!(
        e.to_string()
            .contains("min_coils=2 is not below the 2 coils"),
        "{e}"
    );
}
