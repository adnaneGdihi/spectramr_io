//! The optional structures: off is the plain scene, and what each one paints.

use super::chest_disease::N_CHEST_STATE;
use super::late::{
    DURA, EFFUSION, LATE, LATE_STATES, LENS, MENINGIOMA, N_LATE, N_LATE_STATE, VITREOUS,
};
use super::organs::{FIBROGLANDULAR, N_ORGAN, N_ORGAN_STATE, ORGAN_STATES, ORGANS};
use super::parts::N_PART;
use super::shape::{Con, Scene, mask};
use super::structure::{LIGAMENT, STRUCTURE, STRUCTURE_STATES};
use super::tissue::{
    LABELS, N_BEFORE_TORSO, N_STATE, N_STATE_BEFORE_TORSO, N_TISSUE, STATES, TISSUES,
};
use super::torso::tissues::{N_TORSO, N_TORSO_STATE, TORSO, TORSO_STATES};
use super::vascular::{N_VASCULAR_STATE, VASCULAR_STATES};
use super::{Phase, Request, Spec, build};

fn request(z: f64) -> Request {
    Request {
        matrix: (64, 64),
        fov: (120.0, 120.0),
        field_t: 3.0,
        slice_index: 0,
        z_mm: Some(z),
        oversample: 2,
        phase: Phase::default(),
    }
}

fn spec(anatomy: &str, details: &[&str]) -> Spec {
    Spec {
        anatomy: anatomy.into(),
        pathology: "healthy".into(),
        seed: 4,
        details: details.iter().map(|d| (*d).to_owned()).collect(),
        ..Spec::default()
    }
}

#[test]
fn the_new_rows_follow_the_old_ones() {
    assert_eq!(TISSUES[usize::from(LIGAMENT)].name, STRUCTURE[0].name);
    assert_eq!(
        N_TISSUE,
        usize::from(LIGAMENT) + 1 + N_ORGAN + N_PART + N_TORSO + N_LATE
    );
    let after = N_ORGAN_STATE + N_VASCULAR_STATE + N_TORSO_STATE + N_CHEST_STATE + N_LATE_STATE;
    let last = &STATES[N_STATE - 1 - after];
    assert_eq!(last.name, STRUCTURE_STATES[1].name);
    assert_eq!(LABELS[usize::from(last.label)], "meniscus_tear");
    assert_eq!(LABELS[usize::from(STRUCTURE[0].label)], "ligament");
    assert_eq!(TISSUES[usize::from(FIBROGLANDULAR)].name, "fibroglandular");
    for t in ORGANS.iter().filter(|t| !t.name.starts_with("cord_")) {
        assert_eq!(LABELS[usize::from(t.label)], t.name);
    }
    for s in &ORGAN_STATES {
        assert!(s.name.starts_with(LABELS[usize::from(s.label)]));
    }
    for s in &LATE_STATES {
        let of = LABELS[usize::from(s.label)];
        assert!(s.name.starts_with(of) || of == "modic_change", "{}", s.name);
    }
    for s in &VASCULAR_STATES {
        assert_eq!(LABELS[usize::from(s.label)], s.name);
    }
    for (i, t) in TORSO.iter().enumerate() {
        assert_eq!(LABELS[usize::from(t.label)], t.name);
        assert_eq!(TISSUES[N_BEFORE_TORSO + i].name, t.name);
    }
    for (i, s) in TORSO_STATES.iter().enumerate() {
        assert_eq!(STATES[N_STATE_BEFORE_TORSO + i].name, s.name);
    }
    for (at, t) in [DURA, VITREOUS, LENS].into_iter().zip(&LATE) {
        assert_eq!(TISSUES[usize::from(at)].name, t.name);
        assert_eq!(LABELS[usize::from(t.label)], t.name);
    }
    assert_eq!(STATES[usize::from(MENINGIOMA)].name, "meningioma");
    assert_eq!(STATES[usize::from(EFFUSION)].name, "effusion");
    let once: std::collections::BTreeSet<&str> = LABELS.into();
    assert_eq!(once.len(), LABELS.len());
}

#[test]
fn a_detail_only_adds_to_the_scene_of_a_brain() {
    let plain = build(&spec("brain", &[]), &request(-21.0)).unwrap();
    let more = build(&spec("brain", &["sinuses", "hippocampus"]), &request(-21.0)).unwrap();
    let n = plain.scene.rows.len();
    assert_eq!(plain.scene.rows[..], more.scene.rows[..n]);
    assert!(more.scene.rows.len() > n);
    assert_eq!(plain.table, more.table);
}

#[test]
fn a_detail_of_another_anatomy_or_no_detail_is_refused() {
    for (anatomy, detail, why) in [
        ("knee", "sinuses", "belongs to anatomy 'brain'"),
        ("brain", "nose", "known"),
    ] {
        let e = build(&spec(anatomy, &[detail]), &request(0.0))
            .err()
            .unwrap();
        assert!(e.to_string().contains(why), "{e}");
    }
}

#[test]
fn gyri_close_around_the_brain() {
    let mut scene = Scene::default();
    let con = Con::Gyri {
        c: [0.0; 3],
        a: [60.0, 80.0, 79.0],
        depth: 0.2,
        count: 20.0,
        phase: 1.3,
        sharp: 16.0,
    };
    scene.paint(1, mask(&[0]), vec![con]);
    // On both sides of the cut of atan2, close together: the same tissue nearly everywhere.
    let same = (0..200)
        .filter(|i| {
            let x = -44.0 - 0.08 * f64::from(*i);
            scene.eval([x, 1e-6, 10.0]) == scene.eval([x, -1e-6, 10.0])
        })
        .count();
    assert_eq!(same, 200);
}

#[test]
fn a_knee_with_ligaments_has_its_condyle_beside_the_notch() {
    let plain = build(&spec("knee", &[]), &request(0.0)).unwrap();
    let whole = build(&spec("knee", &["ligaments"]), &request(-24.0)).unwrap();
    let radius = |p: &super::Patient| super::draw::get(&p.record, "femur_radius_mm").cloned();
    assert_eq!(radius(&plain), radius(&whole));
    let mirrored = build(&spec("knee", &["ligaments"]), &request(24.0)).unwrap();
    assert_eq!(radius(&plain), radius(&mirrored));
}
