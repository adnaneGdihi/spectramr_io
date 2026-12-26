//! The grid convention, the value table against its other owner, and determinism.

use super::draw::{Rec, get};
use super::render::{Grid, render};
use super::tissue::{CORTEX, TISSUES, WHITE};
use super::{Disease, Phase, Request, Spec, build};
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

fn with(spec: Spec, also: &[&str]) -> Spec {
    let also = also.iter().map(|&p| Disease {
        pathology: p.into(),
        ..Disease::default()
    });
    Spec {
        also: also.collect(),
        ..spec
    }
}

#[test]
fn diseases_that_make_no_sense_together_are_refused_by_name() {
    let of = |first: &str, also: &[&str]| {
        let spec = Spec {
            pathology: first.into(),
            ..brain(1)
        };
        build(&with(spec, also), &request())
            .err()
            .unwrap()
            .to_string()
    };
    assert!(of("tumour", &["tumour"]).contains("twice"));
    assert!(of("tumour", &["healthy"]).contains("no other disease"));
    assert!(of("healthy", &["stroke"]).contains("no other disease"));
    assert!(of("stroke", &["liver_lesion"]).contains("belongs to anatomy 'abdomen'"));
}

#[test]
fn a_further_disease_keeps_the_first_and_is_drawn_on_its_own() {
    let spec = |also: &[&str]| {
        let spec = Spec {
            pathology: "tumour".into(),
            ..brain(2)
        };
        // 1.75 mm: multiple sclerosis needs 2 mm.
        let req = Request {
            matrix: (128, 128),
            ..request()
        };
        build(&with(spec, also), &req).unwrap()
    };
    let (alone, two) = (spec(&[]), spec(&["stroke"]));
    let three = spec(&["multiple_sclerosis", "stroke"]);
    let entry = |p: &super::Patient, name: &str| {
        let Some(Rec::L(all)) = get(&p.record, "diseases") else {
            panic!("no diseases")
        };
        let own = all.iter().find(|d| match d {
            Rec::M(m) => get(m, "pathology") == Some(&Rec::S(name.into())),
            _ => false,
        });
        own.cloned().expect(name)
    };
    assert_eq!(entry(&two, "stroke"), entry(&three, "stroke"));
    let Rec::M(tumour) = entry(&two, "tumour") else {
        panic!("not a record")
    };
    for (key, value) in &tumour[1..] {
        assert_eq!(get(&alone.record, key), Some(value), "{key}");
    }
}
