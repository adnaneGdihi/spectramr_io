//! `Sim2Rank`'s history entry: the applied `(θ, master)` under the owner's names, one entry per
//! call, none without `record`; replaying the recorded draws gives equal bytes.

use super::super::super::core::error::Error;
use super::super::super::degrade::Source;
use super::super::super::rng::replay::{REPLAYABLE, Replay};
use super::super::super::sample::args::{Args, Opt, Spec};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::stage::Stage;
use super::super::testkit::ctx;
use super::degrade_spec::opts_of;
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

fn stage(record: bool) -> Sim2Rank {
    Sim2Rank {
        source: Source::Registry,
        axis: "rician".into(),
        theta: (0.2, 0.8),
        pe_w: false,
        options: vec![],
        run_seed: Some(3),
        record,
    }
}

/// A master seed past int64 replays as its decimal text, as the binding passes a big int.
fn run(st: &Sim2Rank, given: Option<(f64, i128)>) -> Result<Subject<'static>, String> {
    let mut s = subject();
    let mut cx = ctx(true, 1);
    if let Some((theta, master)) = given {
        let m = i64::try_from(master).map_or(Meta::Str(master.to_string()), Meta::Int);
        let mut r = Replay::new(REPLAYABLE);
        r.inject(TAG, "theta", Meta::Float(theta)).unwrap();
        r.inject(TAG, "master_seed", m).unwrap();
        cx.scope.replay = r;
    }
    st.apply(&mut s, &mut cx).map_err(|e| e.to_string())?;
    Ok(s)
}

fn apply(st: &Sim2Rank, given: Option<(f64, i128)>) -> Subject<'static> {
    run(st, given).unwrap()
}

fn input_bytes(s: &Subject<'_>) -> Vec<u8> {
    s.image("input").unwrap().data().bytes().to_vec()
}

#[test]
fn the_entry_records_the_applied_draws_and_replays_to_the_same_bytes() {
    let drawn = apply(&stage(true), None);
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
    let replay = apply(&stage(true), Some((theta, i128::from(master))));
    assert_eq!(input_bytes(&replay), input_bytes(&drawn));
    assert_eq!(replay.history(), h);
    let other = apply(&stage(true), Some((theta, i128::from(master) + 1)));
    assert_ne!(input_bytes(&other), input_bytes(&drawn));
}

#[test]
fn no_record_leaves_the_history_empty() {
    assert!(apply(&stage(false), None).history().is_empty());
}

/// Planted: the one owner of "an axis kwarg is plain" (`degrade_spec::opts_of`) refuses a map and
/// an array value, bare or inside a list; `degrade::apply` no longer checks them.
#[test]
fn a_map_or_array_axis_kwarg_is_refused_where_it_enters() {
    static KW: Spec = Spec {
        name: "kw",
        options: &[Opt::any("axis_kwargs")],
    };
    let floats = Meta::Floats {
        shape: vec![1],
        values: vec![1.0],
        f32: false,
    };
    let read = |v: Meta| {
        let given = vec![("axis_kwargs".to_owned(), Meta::Map(vec![("k".into(), v)]))];
        let a = Args::new(&KW, &given).expect("binds");
        opts_of(&a, "axis_kwargs").map_err(Error::from)
    };
    let want = r#"option "k" must be a number, a string, a bool or None"#;
    for bad in [
        Meta::Map(vec![]),
        floats.clone(),
        Meta::List(vec![Meta::Int(1), floats]),
    ] {
        let e = read(bad.clone()).expect_err("refused");
        assert!(matches!(&e, Error::Type(m) if m == want), "{bad:?}: {e}");
    }
    let plain = Meta::Tuple(vec![Meta::Int(2), Meta::Float(4.0)]);
    assert_eq!(read(plain.clone()).unwrap(), vec![("k".to_owned(), plain)]);
}

#[test]
fn a_master_seed_beyond_int64_raises() {
    let err = run(&stage(true), Some((0.5, i128::from(i64::MAX) + 1))).unwrap_err();
    assert!(err.contains("exceeds int64"), "{err}");
}
