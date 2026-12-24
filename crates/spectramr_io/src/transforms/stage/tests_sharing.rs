//! Which images one device call serves: per-image values, drawn or declared, and any item whose
//! kind or affine differs keep two images over one buffer apart.

use super::super::super::core::geometry::Affine;
use super::super::super::sample::Kind;
use super::super::super::sample::subject::Meta;
use super::chain::{Gate, Node};
use super::crop_pad::{CropOrPad, Pad, PadSpec};
use super::cursor::{Cursor, ImageCall, Next, Work};
use super::flip::RandomFlip;
use super::intensity::RandomNoise;
use super::{DrawKey, ImageDesc, ItemDesc, Options, Select, Stage, StageCtx, sharing};

const EYE: Affine = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
const MOVED: Affine = [[1.0, 0.0, 0.0, 9.0], EYE[1], EYE[2], EYE[3]];

fn desc<'a>(name: &'a str, kind: Kind, affine: &'a Affine) -> ImageDesc<'a> {
    ImageDesc {
        name,
        shape: [2, 6, 7, 5],
        kind,
        affine,
        buffer: Some(3),
    }
}

fn first(stage: Box<dyn Stage>, items: &[ItemDesc<'_>]) -> Next {
    let gate = Gate {
        p: 1.0,
        name: "Under test".into(),
    };
    let node = Node::Stage {
        gate,
        stage,
        records: false,
        id: 0,
    };
    let context = |r: usize| {
        let key = DrawKey {
            root: "13".into(),
            pass: 2,
            sample: format!("s{r}"),
        };
        StageCtx::new(Ok(key), 0, 1)
    };
    let mut cursor = Cursor::new(&node, (0..items.len()).map(context).collect()).unwrap();
    let own = |_: u32| Some(Options::new());
    cursor.next(&node, items, &own).unwrap().unwrap()
}

fn called(n: &Next) -> Vec<&str> {
    let Work::Images { calls, .. } = &n.work else {
        panic!("a stage called per image: {n:?}");
    };
    calls.iter().map(|c| c.image.as_str()).collect()
}

fn twins(affine: &Affine) -> ItemDesc<'_> {
    let image = |n| desc(n, Kind::Scalar, affine);
    ItemDesc(vec![image("kspace"), image("input"), image("target")])
}

#[test]
fn images_with_their_own_draws_keep_their_own_calls() {
    let noise = RandomNoise {
        mean_range: (0.0, 0.0),
        std_range: (0.1, 0.4),
        select: Select::default(),
        record: true,
    };
    let n = first(Box::new(noise), &vec![twins(&EYE); 3]);
    assert_eq!(called(&n), ["kspace", "input", "target"]);
    assert!(n.once.is_empty());
}

#[test]
fn images_with_one_draw_share_a_call() {
    let flip = || RandomFlip {
        axes: vec![0],
        flip_probability: 1.0,
        select: Select::default(),
        record: true,
    };
    let n = first(Box::new(flip()), &vec![twins(&EYE); 3]);
    assert_eq!(called(&n), ["kspace"]);
    let served = ["input".to_string(), "target".to_string()].to_vec();
    assert_eq!(n.once, [("kspace".to_string(), served)]);
}

#[test]
fn a_later_item_that_differs_keeps_the_images_apart() {
    let crop = || CropOrPad {
        target: [Some(4.0); 3],
        units: "voxels".into(),
        only_crop: false,
        only_pad: false,
        random: false,
        pad: Pad {
            bounds: [0; 6],
            mode: PadSpec::Number(0.0),
            select: Select::default(),
        },
        fixed: None,
        record: true,
    };
    let two = |kind, affine| {
        ItemDesc(vec![
            desc("input", Kind::Scalar, &EYE),
            desc("target", kind, affine),
        ])
    };
    let same = two(Kind::Scalar, &EYE);
    assert_eq!(
        first(Box::new(crop()), &[same.clone(), same.clone()])
            .once
            .len(),
        1
    );
    for other in [two(Kind::Label, &EYE), two(Kind::Scalar, &MOVED)] {
        assert!(
            first(Box::new(crop()), &[same.clone(), other])
                .once
                .is_empty()
        );
    }
}

#[test]
fn a_batch_call_keeps_input_wherever_it_is_listed() {
    let groups = sharing::groups(&[twins(&EYE)], &[0]);
    assert_eq!(groups, [["input", "kspace", "target"]]);
}

#[test]
fn a_declared_map_tells_images_apart_only_where_its_values_differ() {
    let calls = || {
        let call = |n: &str| ImageCall {
            image: n.into(),
            options: vec![Vec::new()],
            seeds: None,
        };
        vec![call("input"), call("target")]
    };
    let own = |b: f64| -> Options {
        let map = [("input", 1.0), ("target", b)].map(|(k, v)| (k.into(), Meta::Float(v)));
        vec![("std".into(), Meta::Map(map.to_vec()))]
    };
    let groups = [vec!["input".to_string(), "target".to_string()]];
    for (options, served) in [(Some(own(1.0)), 1), (Some(own(2.0)), 0), (None, 0)] {
        let mut c = calls();
        assert_eq!(
            sharing::calls(&mut c, options.as_ref(), &groups).len(),
            served
        );
        assert_eq!(c.len(), 2 - served);
    }
}
