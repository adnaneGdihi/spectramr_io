//! `RepetitionTarget` reads the source's decision `p_loo` and never redoes it (Corrections 8), each
//! with a planted violation: the decision missing, a decision the served set contradicts, an unknown
//! one, a stamp served without its group; an absent group passes, as it does through
//! `FederatedPair` and `RepetitionLayout` (Corrections 9). The value arithmetic is pinned against
//! the single route in `plan/heads_cross_tests.rs`.

use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::super::sample::{Array, Domain, Image, Kind};
use super::super::super::stage::{Missing, Stage, StageCtx, StageSpec};
use super::super::federated_pair::FederatedPair;
use super::super::rep_layout::RepetitionLayout;
use super::RepetitionTarget;
use num_complex::Complex;

fn texts(v: &[&str]) -> Meta {
    Meta::List(v.iter().map(|t| Meta::Str((*t).into())).collect())
}

fn built<S: StageSpec>(given: Vec<(&str, Meta)>) -> S {
    let given: Vec<(String, Meta)> = given.into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
    let a = Args::new(&S::SPEC, &given).unwrap();
    let s = S::build(&a).unwrap();
    a.finish().unwrap();
    s
}

fn target(mode: &str) -> RepetitionTarget {
    built(vec![
        ("groups", texts(&["_g"])),
        ("target_mode", Meta::Str(mode.into())),
    ])
}

fn image(n: usize) -> Entry<'static> {
    let v: Vec<Complex<f32>> = (0..n * 2 * 2 * 3)
        .map(|i| Complex::new(i as f32, 1.0))
        .collect();
    let a = Array::owned(&[n * 2, 1, 2, 3], v).unwrap();
    Entry::Image(Image::new(a, None, Kind::Scalar, Domain::Image).unwrap())
}

/// Group `_g` of `n` repetitions of `(2, 1, 2, 3)`, its decision `loo` when given.
fn group(n: usize, loo: Option<&str>) -> Subject<'static> {
    let mut e = vec![
        ("_g".to_owned(), image(n)),
        (
            "_g_order".to_owned(),
            Entry::Meta(Meta::List((0..n as i64).map(Meta::Int).collect())),
        ),
        (
            "_g_context".to_owned(),
            Entry::Meta(Meta::Str("idx=0 target=g".into())),
        ),
    ];
    if let Some(l) = loo {
        e.push(("_g_loo".to_owned(), Entry::Meta(Meta::Str(l.into()))));
    }
    Subject::new(e).unwrap()
}

fn run(st: &dyn Stage, s: &mut Subject<'static>) -> Result<(), String> {
    st.apply(s, &mut StageCtx::new(Err(Missing::Scope), 0, 1))
        .map_err(|e| e.to_string())
}

#[test]
fn the_decision_is_the_stamps_alone() {
    let mut s = group(3, Some("input"));
    run(&target("phase_aligned_mean"), &mut s).unwrap();
    let bytes = |k: &str| s.image(k).unwrap().data().bytes().to_vec();
    assert_eq!(
        bytes("_g_input"),
        bytes("_g_target"),
        "'input' serves the input as the target"
    );
    let keys: Vec<&str> = s.keys().collect();
    assert_eq!(
        keys,
        ["_g_input", "_g_target"],
        "the stack and its stamps are consumed"
    );
    let (mut inc, mut exc) = (group(3, Some("include")), group(3, Some("exclude")));
    run(&target("complex_mean"), &mut inc).unwrap();
    run(&target("complex_mean"), &mut exc).unwrap();
    let t = |s: &Subject<'_>| s.image("_g_target").unwrap().data().bytes().to_vec();
    assert_ne!(
        t(&inc),
        t(&exc),
        "the stamp decides whether the input is kept"
    );
}

#[test]
fn a_missing_unknown_or_contradicted_decision_raises() {
    let raises = |mode: &str, mut s: Subject<'static>, want: &str| {
        let err = run(&target(mode), &mut s).expect_err("must raise");
        assert!(err.contains(want), "{err:?} lacks {want:?}");
    };
    raises(
        "complex_mean",
        group(3, None),
        "served without its target decision \"_g_loo\"",
    );
    raises(
        "complex_mean",
        group(3, Some("maybe")),
        "must be 'input', 'include' or 'exclude'",
    );
    raises(
        "phase_aligned_mean",
        group(2, Some("exclude")),
        "contradicts the 2 served repetitions",
    );
    raises(
        "rep_pair",
        group(3, Some("include")),
        "rep_pair always leaves the input out",
    );
    let mut orphan = group(3, Some("include"));
    orphan.insert("_h_loo".into(), Entry::Meta(Meta::Str("include".into())));
    let two: RepetitionTarget = built(vec![
        ("groups", texts(&["_g", "_h"])),
        ("target_mode", Meta::Str("complex_mean".into())),
    ]);
    let err = run(&two, &mut orphan).unwrap_err();
    assert!(
        err.contains("\"_h_loo\" was served without its group \"_h\""),
        "{err}"
    );
}

#[test]
fn an_absent_group_passes_every_new_stage() {
    let plain = || {
        let a = Array::owned(&[1, 2, 2, 1], vec![0.0f32; 4]).unwrap();
        let im = Image::new(a, None, Kind::Scalar, Domain::Image).unwrap();
        Subject::new(vec![("input".to_owned(), Entry::Image(im))]).unwrap()
    };
    let pair: FederatedPair = built(vec![
        ("sides", texts(&["_source", "_target"])),
        ("combine", Meta::Str("_pair_combine".into())),
        ("split", Meta::Str("_coil_split".into())),
    ]);
    let layout: RepetitionLayout = built(vec![
        ("keys", texts(&["input", "target"])),
        ("combine", Meta::Str("_pair_combine".into())),
        ("precision_mode", Meta::Str("single".into())),
    ]);
    for st in [&target("complex_mean") as &dyn Stage, &pair, &layout] {
        let mut s = plain();
        run(st, &mut s).unwrap();
        assert_eq!(s.keys().collect::<Vec<_>>(), ["input"]);
    }
    let mut served = plain();
    served.insert("_source_input".into(), image(1));
    let err = run(&pair, &mut served).unwrap_err();
    assert!(err.contains("no layout was given"), "{err}");
}
