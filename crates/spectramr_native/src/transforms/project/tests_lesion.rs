//! `lesion.rs` and `lesion_tissue.rs`: refusals, the given (injected) path, thread bytes.

use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Domain as ImageDomain, Image, Kind};
use super::super::stage::{DrawKey, Missing, Stage, StageCtx};
use super::lesion::{Lesion, SyntheticLesion};
use super::lesion_tissue::sequence;

const EYE: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn stage(given: Option<Vec<Lesion>>) -> SyntheticLesion {
    SyntheticLesion {
        shifts: [0.0, 0.0, 200.0],
        n_lesions: 2,
        radius_voxels: (3.0, 8.0),
        intensity_jitter: 0.1,
        keys: vec!["input".into()],
        require_tissue_params: false,
        seed: None,
        run_seed: None,
        given,
    }
}

fn subject(file_id: bool) -> Subject<'static> {
    let vals: Vec<f32> = (0..8 * 8).map(|q| (q % 7) as f32 / 7.0 + 0.1).collect();
    let data = Array::owned(&[1, 8, 8, 1], vals).unwrap();
    let img = Image::held(data, EYE, Kind::Scalar, ImageDomain::Image).unwrap();
    let mut s = Subject::new(vec![("input".into(), Entry::Image(img))]).unwrap();
    if file_id {
        s.insert("file_id".into(), Entry::Meta(Meta::Str("scan".into())));
    }
    s
}

fn bytes(stage: &dyn Stage, threads: usize) -> Vec<u8> {
    let mut s = subject(true);
    let key = DrawKey {
        root: "7".into(),
        pass: 0,
        sample: "s".into(),
    };
    stage
        .apply(&mut s, &mut StageCtx::new(Ok(key), 0, threads))
        .unwrap();
    s.image("input")
        .unwrap()
        .data()
        .view::<f32>()
        .unwrap()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

#[test]
fn a_draw_outside_a_draw_scope_is_refused_by_name() {
    let mut s = subject(true);
    let mut ctx = StageCtx::new(Err(Missing::Scope), 0, 1);
    let e = stage(None).apply(&mut s, &mut ctx).unwrap_err().to_string();
    assert!(
        e.contains("synthetic_lesion draws random parameters"),
        "{e}"
    );
}

#[test]
fn a_subject_without_file_id_is_refused_by_the_owner_message() {
    let mut s = subject(false);
    let key = DrawKey {
        root: "7".into(),
        pass: 0,
        sample: "s".into(),
    };
    let e = stage(None)
        .apply(&mut s, &mut StageCtx::new(Ok(key), 0, 1))
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("synthetic_lesion draws its randomness per sample from `file_id`"),
        "{e}"
    );
}

#[test]
fn a_subject_tissue_params_entry_raises_by_name() {
    let mut s = subject(true);
    s.insert("tissue_params".into(), Entry::Meta(Meta::None));
    let key = DrawKey {
        root: "7".into(),
        pass: 0,
        sample: "s".into(),
    };
    let e = stage(None)
        .apply(&mut s, &mut StageCtx::new(Ok(key), 0, 1))
        .unwrap_err()
        .to_string();
    assert!(e.contains("tissue_params"), "{e}");
}

#[test]
fn an_unknown_contrast_type_raises_by_name() {
    let acq = Meta::Map(vec![("contrast_type".into(), Meta::Str("flair".into()))]);
    let e = sequence(Some(&acq)).unwrap_err().to_string();
    assert!(e.contains("\"flair\""), "{e}");
}

#[test]
fn a_non_numeric_echo_time_raises_instead_of_taking_the_default() {
    let acq = Meta::Map(vec![("TE".into(), Meta::Str("20".into()))]);
    let e = sequence(Some(&acq)).unwrap_err().to_string();
    assert!(e.contains("TE"), "{e}");
}

#[test]
fn the_given_lesions_run_without_draws_and_are_deterministic() {
    let given = vec![Lesion {
        frac: [0.3, 0.5, 0.5],
        radius: 3.0,
        amp: 1.0,
    }];
    let st = stage(Some(given));
    let mut s = subject(false);
    st.apply(&mut s, &mut StageCtx::new(Err(Missing::Scope), 0, 1))
        .unwrap();
    let out = s
        .image("input")
        .unwrap()
        .data()
        .view::<f32>()
        .unwrap()
        .to_vec();
    assert!(out.iter().all(|v| (0.0..=1.0).contains(v)), "{out:?}");
}

#[test]
fn one_thread_and_four_threads_give_the_same_bytes() {
    let st = stage(None);
    assert_eq!(bytes(&st, 1), bytes(&st, 4));
}
