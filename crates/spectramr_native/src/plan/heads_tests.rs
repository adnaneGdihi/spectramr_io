//! `plan::heads`, each rule with a planted violation: a per-arm `head.<Stage>.*` option and a mapped
//! index option reaching a real stage, which then runs in the item path; an option the stage does
//! not read, one it refuses, and an unknown stage name raising at build with the refusal's class,
//! naming the source and the stage; a key a head adds joining the item's order; and a `sources!`
//! row naming a stage `STAGES` does not serve.

use super::super::core::error::{Error, Result};
use super::super::datasets::heads::{Head, split};
use super::super::datasets::item::Item;
use super::super::datasets::options::req;
use super::super::datasets::sources::{SOURCES, Source, parse};
use super::super::sample::args::{Spec, Ty};
use super::super::sample::array::Array;
use super::super::sample::subject::{Entry, Meta, Subject};
use super::super::sample::{Domain, Image, Kind};
use super::super::transforms::stage::{Missing, Stage, StageCtx};
use super::heads::{Heads, unserved};

static PROBE: Spec = Spec {
    name: "probe",
    options: &[req("n", Ty::Int)],
};

const HEADS: &[Head] = &[Head {
    stage: "ZNormalization",
    fixed: &[],
    options: &[("masked", "znorm_masked")],
}];

fn item() -> Item {
    let image = |kind| {
        let v: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let a = Array::owned(&[1, 2, 3, 4], v).unwrap();
        Image::held(a, [[0.0; 4]; 4], kind, Domain::Image).unwrap()
    };
    let subject = Subject::new(vec![
        ("t1".into(), Entry::Image(image(Kind::Scalar))),
        ("t2".into(), Entry::Image(image(Kind::Scalar))),
    ])
    .unwrap();
    Item {
        subject,
        links: Vec::new(),
        order: vec!["t1".into(), "t2".into()],
        plain: Vec::new(),
        notes: Vec::new(),
    }
}

fn pixels(item: &Item, key: &str) -> Vec<f32> {
    match item.subject.get(key) {
        Some(Entry::Image(img)) => img.data().view::<f32>().unwrap().to_vec(),
        _ => panic!("{key} is not an image"),
    }
}

fn built(extra: &[(&str, Meta)]) -> Result<Heads> {
    let mut options = vec![
        ("n".to_owned(), Meta::Int(1)),
        ("znorm_masked".to_owned(), Meta::Bool(false)),
        ("head.ZNormalization.exclude".to_owned(), Meta::None),
    ];
    options.extend(extra.iter().map(|(k, v)| ((*k).to_owned(), v.clone())));
    let (_, given) = split("probe", &PROBE, HEADS, &options)?;
    Heads::build("probe", &given)
}

#[test]
fn a_per_arm_head_option_passes_through_to_the_stage() {
    let include = Meta::List(vec![Meta::Str("t1".into())]);
    let heads = built(&[("head.ZNormalization.include", include)]).unwrap();
    let mut it = item();
    let before = pixels(&it, "t1");
    heads.apply(&mut it, &Err(Missing::Scope)).unwrap();
    let after = pixels(&it, "t1");
    assert_ne!(after, before, "the head stage did not run");
    let mean = after.iter().sum::<f32>() / after.len() as f32;
    assert!(mean.abs() < 1e-5, "t1 is not z-normalized: mean {mean}");
    // `include` reached the stage: the other image is untouched.
    assert_eq!(pixels(&it, "t2"), before);
}

#[test]
fn a_refused_head_option_raises_naming_the_source_and_the_stage() {
    let include = ("head.ZNormalization.include", Meta::None);
    let unread = built(&[include.clone(), ("head.ZNormalization.mean", Meta::Int(0))]);
    let Err(Error::Value(text)) = unread else {
        panic!("an option ZNormalization does not read must raise a ValueError")
    };
    assert!(
        text.starts_with("dataset \"probe\" head stage \"ZNormalization\": "),
        "{text}"
    );
    assert!(text.contains("mean"), "{text}");
    let missing = built(&[])
        .err()
        .expect("a required stage option is missing");
    assert!(
        missing
            .to_string()
            .contains("head stage \"ZNormalization\""),
        "{missing}"
    );
}

#[test]
fn an_unknown_head_stage_raises_at_build() {
    let given = vec![("NoSuchStage", Vec::new())];
    let Err(Error::Value(text)) = Heads::build("probe", &given) else {
        panic!("an unknown head stage must raise a ValueError")
    };
    assert!(
        text.contains("dataset \"probe\" head stage \"NoSuchStage\""),
        "{text}"
    );
}

struct Stamp;

impl Stage for Stamp {
    fn apply(&self, s: &mut Subject<'_>, _: &mut StageCtx) -> Result<()> {
        s.insert("stamp".into(), Entry::Meta(Meta::Int(7)));
        Ok(())
    }
}

#[test]
fn a_key_a_head_adds_joins_the_order_after_the_declared_ones() {
    let mut it = item();
    Heads::of(vec![Box::new(Stamp)])
        .apply(&mut it, &Err(Missing::Scope))
        .unwrap();
    assert_eq!(it.order, ["t1", "t2", "stamp"]);
}

#[test]
fn every_row_names_a_served_stage_and_a_planted_row_does_not() {
    assert_eq!(unserved(SOURCES), None);
    let planted = [Source {
        head: &[Head {
            stage: "NoSuchStage",
            fixed: &[],
            options: &[],
        }],
        ..SOURCES[0]
    }];
    assert_eq!(unserved(&planted), Some((SOURCES[0].name, "NoSuchStage")));
}

#[test]
fn a_source_without_heads_parses_as_before() {
    let options = vec![("precision".to_owned(), Meta::Str("single".into()))];
    let mut with_compute = options.clone();
    with_compute.push(("compute".to_owned(), Meta::None));
    assert!(parse("png_paired", &with_compute).is_ok());
    let Err(Error::Value(text)) = parse(
        "png_paired",
        &[("head.FixedScale.scale".to_owned(), Meta::Float(1.0))],
    ) else {
        panic!("a head option for a source with no head stage must raise")
    };
    assert!(
        text.contains("dataset \"png_paired\" has no head stage \"FixedScale\""),
        "{text}"
    );
}
