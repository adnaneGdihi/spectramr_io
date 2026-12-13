//! `sfc_keys.rs`: the owner's hash vectors, the grid and design values, the Jacobian raise, the
//! keys' order, and the option refusals. Bitwise parity with the owner is `tests/test_sfc_keys.py`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::Error;
use super::super::super::sample::args::Args;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageSpec};
use super::super::testkit::ctx;
use super::sfc_keys::SfcKeys;
use super::sfc_keys_values::{GRID, MODULUS, stable_id};

fn all() -> SfcKeys {
    SfcKeys {
        jacobian: false,
        grid: true,
        design: true,
        scanner: true,
        site: true,
        field_strength: true,
        field_default: Some(3.0),
        n_timepoints: 32,
        conformal: None,
    }
}

fn sample(extra: Vec<(&str, Entry<'static>)>) -> Subject<'static> {
    let input = Array::owned(&[2, 5, 5], vec![0f32; 50]).unwrap();
    let mut e = vec![(
        "input".to_owned(),
        Entry::Array {
            data: input,
            bool: false,
        },
    )];
    e.extend(extra.into_iter().map(|(k, v)| (k.to_owned(), v)));
    Subject::fields(e)
}

fn run(k: &SfcKeys, s: &mut Subject<'static>) -> Result<(), Error> {
    k.apply(s, &mut ctx(false, 1))
}

fn arr<'a>(s: &'a Subject<'static>, k: &str) -> &'a Array<'static> {
    s.array(k).unwrap_or_else(|| panic!("no tensor {k}")).0
}

#[test]
fn the_ids_are_the_owners_blake2b_digits() {
    assert_eq!(MODULUS, 1000);
    let want = [
        ("Siemens", 299),
        ("GE", 961),
        ("Philips", 258),
        ("", 876),
        ("3.0", 119),
        ("vendor_é", 698),
    ];
    for (label, id) in want {
        assert_eq!(stable_id(label), id, "{label:?}");
    }
}

#[test]
fn every_key_is_attached_in_the_owners_order() {
    let mut s = sample(vec![(
        "scanner",
        Entry::Meta(Meta::List(vec![
            Meta::Str("Siemens".into()),
            Meta::Str("GE".into()),
        ])),
    )]);
    run(&all(), &mut s).unwrap();
    let keys: Vec<&str> = s.keys().collect();
    assert_eq!(
        keys,
        [
            "input",
            "scanner",
            "cortex_flatten_grid",
            "design_matrix",
            "scanner_id",
            "site_id",
            "field_strength"
        ]
    );
    assert_eq!(arr(&s, "scanner_id").view::<i64>().unwrap(), [299, 961]);
    assert_eq!(arr(&s, "site_id").view::<i64>().unwrap(), [0, 0]);
    assert_eq!(arr(&s, "field_strength").view::<f32>().unwrap(), [3.0, 3.0]);
    assert_eq!(arr(&s, "cortex_flatten_grid").shape(), [2, GRID, GRID, 2]);
    let design = arr(&s, "design_matrix");
    assert_eq!(design.shape(), [2, 32]);
    let row = &design.view::<f32>().unwrap()[..32];
    assert!(
        row.iter()
            .enumerate()
            .all(|(t, &v)| v == f32::from(t.is_multiple_of(8)))
    );
}

#[test]
fn the_grid_is_x_then_y_over_a_linspace() {
    let mut s = sample(vec![]);
    run(&all(), &mut s).unwrap();
    let g = arr(&s, "cortex_flatten_grid").view::<f32>().unwrap();
    let at = |i: usize, j: usize, c: usize| g[((i * GRID) + j) * 2 + c];
    assert_eq!((at(0, 0, 0), at(0, 0, 1)), (-1.0, -1.0));
    assert_eq!((at(0, GRID - 1, 0), at(0, GRID - 1, 1)), (1.0, -1.0));
    assert_eq!((at(GRID - 1, 0, 0), at(GRID - 1, 0, 1)), (-1.0, 1.0));
}

#[test]
fn the_jacobian_is_never_fabricated() {
    let k = SfcKeys {
        jacobian: true,
        ..all()
    };
    let mut s = sample(vec![]);
    let e = run(&k, &mut s).unwrap_err();
    assert!(
        matches!(e, Error::Value(ref m) if m.contains("_conformal_jacobian_override")),
        "{e}"
    );
    assert!(
        !s.contains("conformal_jacobian") && !s.contains("scanner_id"),
        "nothing is written on a raise"
    );
    let over = Array::owned(&[2, 3], vec![2f32; 6]).unwrap();
    let mut s = sample(vec![(
        "_conformal_jacobian_override",
        Entry::Array {
            data: over,
            bool: false,
        },
    )]);
    run(&k, &mut s).unwrap();
    assert_eq!(
        arr(&s, "conformal_jacobian").view::<f32>().unwrap(),
        [2.0; 6]
    );
    let kept = Array::owned(&[1], vec![5f32]).unwrap();
    let mut s = sample(vec![(
        "conformal_jacobian",
        Entry::Array {
            data: kept,
            bool: false,
        },
    )]);
    run(&k, &mut s).unwrap();
    assert_eq!(arr(&s, "conformal_jacobian").view::<f32>().unwrap(), [5.0]);
}

#[test]
fn an_unsupported_reference_and_a_missing_one_are_told_apart() {
    let half = Array::zeros::<crate::core::half::F16>(&[1, 4, 4]).unwrap();
    let mut s = Subject::fields(vec![(
        "input".into(),
        Entry::Array {
            data: half,
            bool: false,
        },
    )]);
    let e = run(&all(), &mut s).unwrap_err();
    assert!(
        matches!(e, Error::Unsupported(ref m) if m.contains(DType::F16.name())),
        "{e}"
    );
    let mut none = Subject::fields(vec![]);
    run(&all(), &mut none).unwrap();
    assert!(!none.contains("cortex_flatten_grid") && !none.contains("design_matrix"));
    assert_eq!(arr(&none, "scanner_id").shape(), [1]);
}

#[test]
fn options_build_and_an_unknown_one_is_refused_by_name() {
    let given = vec![
        ("scanner_id".to_owned(), Meta::Bool(true)),
        ("field_strength_default".to_owned(), Meta::Float(1.5)),
    ];
    let a = Args::new(&SfcKeys::SPEC, &given).unwrap();
    let k = SfcKeys::build(&a).unwrap();
    assert!(k.scanner && !k.site && k.field_default == Some(1.5) && k.n_timepoints == 32);
    let bad = vec![("expose_scanner_id".to_owned(), Meta::Bool(true))];
    let e = Args::new(&SfcKeys::SPEC, &bad).unwrap_err();
    assert!(e.to_string().contains("expose_scanner_id"), "{e}");
    let neg = vec![("glm_design_n_timepoints".to_owned(), Meta::Int(-1))];
    assert!(SfcKeys::build(&Args::new(&SfcKeys::SPEC, &neg).unwrap()).is_err());
    assert!(super::super::stage_kinds::row("SfcConformalFmriKeys").is_some());
}
