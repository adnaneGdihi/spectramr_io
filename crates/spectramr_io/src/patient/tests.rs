//! The grid convention, the value table against its other owner, and determinism.

use super::render::{Grid, render};
use super::tissue::{CORTEX, TISSUES, WHITE};
use super::{Phase, Request, Spec, build};
use crate::transforms::project::lesion_tissue::{GM, WM};

fn request() -> Request {
    Request {
        matrix: (64, 64),
        fov: (224.0, 224.0),
        field_t: 3.0,
        slice_index: 0,
        z_mm: None,
        oversample: 2,
        phase: Phase::default(),
    }
}

fn brain(seed: u64) -> Spec {
    Spec {
        anatomy: "brain".into(),
        pathology: "healthy".into(),
        seed,
        ..Spec::default()
    }
}

fn maps(seed: u64) -> (Vec<f32>, Vec<u8>) {
    let p = build(&brain(seed), &request()).unwrap();
    let n = p.grid.len();
    let (mut m, mut l) = (vec![0.0; 6 * n], vec![0; n]);
    render(&p.scene, &p.table, &p.grid, &mut m, &mut l).unwrap();
    (m, l)
}

#[test]
fn a_cell_is_centred_where_the_contract_says() {
    let g = Grid::new(&request(), 0.0);
    let (d, n) = (224.0 / 64.0, 64.0);
    for j in [0usize, 1, 77] {
        let want = (j as f64 + 0.5) * d / 2.0 - (n / 2.0 + 0.5) * d;
        assert_eq!(g.centre(0, j)[0], want);
    }
}

#[test]
fn white_and_grey_matter_equal_the_lesion_transform_values() {
    for (tissue, other) in [(WHITE, WM), (CORTEX, GM)] {
        let v = TISSUES[usize::from(tissue)].v;
        assert_eq!((v[0].0 as f32, v[1].0 as f32), (other.1, other.2));
    }
}

#[test]
fn a_seed_reproduces_a_patient_and_another_does_not() {
    assert_eq!(maps(7), maps(7));
    assert_ne!(maps(7), maps(8));
}

#[test]
fn an_unset_spread_is_four_percent_bit_for_bit() {
    let table = |tissue_cv| {
        let spec = Spec {
            tissue_cv,
            ..brain(5)
        };
        build(&spec, &request()).unwrap().table
    };
    assert_eq!(table(None), table(Some([0.04; 4])));
    assert_ne!(table(None), table(Some([0.1; 4])));
}

#[test]
fn a_spread_that_allows_non_physical_tissue_is_refused() {
    let refusal = |cv: [f64; 4]| {
        let spec = Spec {
            tissue_cv: Some(cv),
            ..brain(5)
        };
        build(&spec, &request()).err().map(|e| e.to_string())
    };
    for bad in [-0.01, 0.5, f64::NAN] {
        assert!(refusal([0.0, 0.0, bad, 0.0]).unwrap().contains("zero"));
    }
    assert!(refusal([0.3, 0.3, 0.0, 0.0]).unwrap().contains("above T1"));
    assert_eq!(refusal([0.0, 0.0, 0.4, 0.4]), None);
}
