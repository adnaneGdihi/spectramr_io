//! `Sim2Rank`'s history entry: the applied `(θ, master)` under the owner's names, one entry per
//! call, none without `record`; replaying the recorded draws through `given` gives equal bytes.

use super::super::super::degrade::Source;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::stage::{DrawKey, Stage, StageCtx};
use super::sim2rank::{Sim2Rank, TAG};

const EYE: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn subject() -> Subject<'static> {
    let sh = [1, 8, 6, 2];
    let x: Vec<f32> = (0..96).map(|i| 1.0 + (i % 7) as f32).collect();
    let img = Image::held(
        Array::owned(&sh, x).unwrap(),
        EYE,
        Kind::Scalar,
        Domain::Image,
    );
    Subject::new(vec![
        ("input".into(), Entry::Image(img.unwrap())),
        ("file_id".into(), Entry::Meta(Meta::Str("scan".into()))),
    ])
    .unwrap()
}

fn stage(given: Option<(f64, i128)>, record: bool) -> Sim2Rank {
    Sim2Rank {
        source: Source::Registry,
        axis: "rician".into(),
        theta: (0.2, 0.8),
        pe_w: false,
        options: vec![],
        run_seed: Some(3),
        given,
        draws: vec![],
        draws64: vec![],
        record,
    }
}

fn apply(st: &Sim2Rank) -> Subject<'static> {
    let key = DrawKey {
        root: "7".into(),
        pass: 0,
        sample: "s".into(),
    };
    let mut s = subject();
    st.apply(&mut s, &mut StageCtx::new(Ok(key), 0, 1)).unwrap();
    s
}

fn input_bytes(s: &Subject<'_>) -> Vec<u8> {
    s.image("input").unwrap().data().bytes().to_vec()
}

#[test]
fn the_entry_records_the_applied_draws_and_replays_to_the_same_bytes() {
    let drawn = apply(&stage(None, true));
    let h = drawn.history();
    assert_eq!(h.len(), 1);
    assert_eq!(h[0].name, TAG);
    let (theta, master) = match h[0].params.as_slice() {
        [(t, Meta::Float(theta)), (m, Meta::Int(master))]
            if t == "theta_applied" && m == "master_seed_applied" =>
        {
            (*theta, *master)
        }
        other => panic!("unexpected record {other:?}"),
    };
    assert!((0.2..0.8).contains(&theta), "{theta}");
    assert!((0..(1i64 << 31) - 1).contains(&master), "{master}");
    let replay = apply(&stage(Some((theta, i128::from(master))), true));
    assert_eq!(input_bytes(&replay), input_bytes(&drawn));
    assert_eq!(replay.history(), h);
    let other = apply(&stage(Some((theta, i128::from(master) + 1)), true));
    assert_ne!(input_bytes(&other), input_bytes(&drawn));
}

#[test]
fn no_record_leaves_the_history_empty() {
    assert!(apply(&stage(None, false)).history().is_empty());
}

#[test]
fn a_master_seed_beyond_int64_raises() {
    let key = DrawKey {
        root: "7".into(),
        pass: 0,
        sample: "s".into(),
    };
    let st = stage(Some((0.5, i128::from(i64::MAX) + 1)), true);
    let err = st
        .apply(&mut subject(), &mut StageCtx::new(Ok(key), 0, 1))
        .unwrap_err();
    assert!(err.to_string().contains("exceeds int64"), "{err}");
}
