//! `meta_eval_clean_refs`: the owner's pick of a dict's tensor and `coil_axis`, the channel
//! permutation of `_as_channel_slice` and its refusals, and an unreadable file. The bytes
//! against the owner are `tests/unit/data/plane/datasets/test_meta_eval_clean_refs.py` (Rust
//! writes no `.pt`).

use super::super::super::core::error::Error;
use super::super::super::core::pt_elem::storage_elem;
use super::super::super::core::pt_value::{Dict, Key as PtKey, StorageRef, Tensor, Val};
use super::super::index::Entry;
use super::super::tests_files::{index, item, no_scope, scratch};
use super::{channel_perm, pick};
use std::cell::RefCell;
use std::rc::Rc;

fn tensor() -> Val {
    let elem = storage_elem("FloatStorage").unwrap();
    let storage = Rc::new(StorageRef {
        typed: Some(elem),
        key: "0".into(),
        nbytes: 24,
        location: "cpu".into(),
    });
    Val::Tensor(Rc::new(Tensor {
        elem,
        storage,
        offset: 0,
        shape: vec![2, 3],
        strides: vec![3, 1],
        requires_grad: false,
    }))
}

fn dict(items: Vec<(PtKey, Val)>) -> Val {
    let mut d = Dict::default();
    for (k, v) in items {
        d.set(k, v);
    }
    Val::Dict(Rc::new(RefCell::new(d)))
}

fn s(k: &str) -> PtKey {
    PtKey::Str(k.into())
}

#[test]
fn the_owner_picks_image_then_clean_then_the_first_other_value() {
    let path = |r: &Val| pick(r, "f.pt").unwrap().map(|(k, c)| (k, c.is_some()));
    assert_eq!(path(&tensor()), Some((String::new(), false)));
    let both = dict(vec![(s("clean"), tensor()), (s("image"), tensor())]);
    assert_eq!(path(&both), Some(("image".into(), false)));
    let clean = dict(vec![(s("x"), tensor()), (s("clean"), tensor())]);
    assert_eq!(path(&clean), Some(("clean".into(), false)));
    let first = dict(vec![
        (s("coil_axis"), Val::Int(0)),
        (PtKey::Int(7), tensor()),
        (s("y"), tensor()),
    ]);
    assert_eq!(path(&first), Some(("7".into(), true)));
    let unset = dict(vec![(s("coil_axis"), Val::None), (s("image"), tensor())]);
    assert_eq!(path(&unset), Some(("image".into(), false)));
    assert_eq!(path(&dict(vec![(s("image"), Val::Int(3))])), None);
    assert_eq!(path(&Val::Int(1)), None);
    assert!(pick(&dict(vec![(s("coil_axis"), Val::Int(1))]), "f.pt").is_err());
}

#[test]
fn the_channel_axis_moves_first_and_other_shapes_raise() {
    assert_eq!(channel_perm(&[5, 6], None, "f").unwrap(), [0, 1]);
    assert_eq!(channel_perm(&[1, 5, 6], None, "f").unwrap(), [0, 1, 2]);
    assert_eq!(
        channel_perm(&[5, 6, 4], Some(&Val::Int(2)), "f").unwrap(),
        [2, 0, 1]
    );
    assert_eq!(
        channel_perm(&[5, 6, 4], Some(&Val::Int(-2)), "f").unwrap(),
        [1, 0, 2]
    );
    for bad in [Val::Int(3), Val::Bool(true), Val::Float(1.0)] {
        let e = channel_perm(&[5, 6, 4], Some(&bad), "f").unwrap_err();
        assert!(matches!(e, Error::Value(m) if m.contains("must be an int axis")));
    }
    assert!(channel_perm(&[5, 6], Some(&Val::Int(0)), "f").is_err());
    let e = channel_perm(&[3, 5, 6], None, "f").unwrap_err();
    assert!(matches!(e, Error::Value(m) if m.contains("is not a slice")));
}

#[test]
fn a_missing_or_corrupt_file_and_an_option_raise() {
    let d = scratch("clean_refs_bad");
    let corrupt = d.join("bad.pt");
    std::fs::write(&corrupt, b"PK not a zip").unwrap();
    for p in [d.join("absent.pt"), corrupt] {
        let e = Entry::new(p.to_string_lossy().into_owned(), None);
        let idx = index("meta_eval_clean_refs", Vec::new(), vec![e]);
        assert!(item(&idx, 0, &no_scope()).is_err());
    }
    let opt = vec![(
        "precision".to_owned(),
        super::super::super::sample::Meta::None,
    )];
    let e = Entry::new("x.pt".into(), None);
    assert!(item(&index("meta_eval_clean_refs", opt, vec![e]), 0, &no_scope()).is_err());
}
