//! The fastMRI source mounts `CoilCombineTransform` as the first stage its items meet (data-layer
//! ruling, section 6): the row declares it as its first head, pinned to the head mount and built at
//! index build from the dataset's precision options and the per-arm `head.CoilCombineTransform.*`
//! options, and the item path applies it before any chain stage reads the item. Planted: the same
//! row without its head refuses the per-arm coil options instead of serving the coil-resolved item,
//! and an arm that names the pinned mount is refused.

use super::super::core::error::Error;
use super::super::datasets::heads::{NO_HEAD, split};
use super::super::datasets::item::Item;
use super::super::datasets::sources::{SOURCES, Source, head, parse_with_heads};
use super::super::sample::array::Array;
use super::super::sample::subject::{Entry, Meta, Subject};
use super::super::sample::{Domain, Image, Kind};
use super::super::transforms::stage::Missing;
use super::heads::Heads;
use num_complex::Complex;

const FASTMRI: &str = "universal_fastmri_h5";

fn s(v: &str) -> Meta {
    Meta::Str(v.into())
}

/// The options `plane_spec.dataset_options.fastmri_options` passes for coil mode `method`.
fn options(method: &str) -> Vec<(String, Meta)> {
    let stage = |k: &str, v: Meta| (format!("head.CoilCombineTransform.{k}"), v);
    vec![
        ("precision".into(), s("single")),
        ("compute".into(), Meta::None),
        stage("method", s(method)),
        stage("pairing", s("slice_interleave")),
    ]
}

/// One item as the fastMRI family serves it: coil-resolved complex k-space `(2, 4, 6, 1)`.
fn item() -> Item {
    let v: Vec<Complex<f32>> = (0..48)
        .map(|i| Complex::new((i as f32 * 0.3).sin(), (i as f32 * 0.7).cos()))
        .collect();
    let a = Array::owned(&[2, 4, 6, 1], v).unwrap();
    let image = Image::held(a, [[0.0; 4]; 4], Kind::Scalar, Domain::KSpace).unwrap();
    Item {
        subject: Subject::new(vec![("kspace".into(), Entry::Image(image))]).unwrap(),
        links: Vec::new(),
        order: vec!["kspace".into()],
        plain: Vec::new(),
        notes: Vec::new(),
    }
}

fn shape(item: &Item) -> Vec<usize> {
    match item.subject.get("kspace") {
        Some(Entry::Image(img)) => img.data().shape().to_vec(),
        _ => panic!("kspace is not an image"),
    }
}

#[test]
fn the_fastmri_row_mounts_the_coil_stage_as_its_first_head() {
    assert_eq!(head(FASTMRI).unwrap()[0].stage, "CoilCombineTransform");
    let (_, given) = parse_with_heads(FASTMRI, &options("rss_image")).unwrap();
    let heads = Heads::build(FASTMRI, &given).unwrap();
    let mut it = item();
    heads.apply(&mut it, &Err(Missing::Scope)).unwrap();
    assert_eq!(
        shape(&it),
        [1, 4, 6, 1],
        "the coil stage did not combine the item"
    );
    let (_, given) = parse_with_heads(FASTMRI, &options("none")).unwrap();
    let mut kept = item();
    Heads::build(FASTMRI, &given)
        .unwrap()
        .apply(&mut kept, &Err(Missing::Scope))
        .unwrap();
    assert_eq!(shape(&kept), [2, 4, 6, 1]);
}

#[test]
fn a_bad_coil_mode_raises_at_index_build_naming_the_source_and_the_stage() {
    let (_, given) = parse_with_heads(FASTMRI, &options("sum")).unwrap();
    let Err(Error::Value(text)) = Heads::build(FASTMRI, &given) else {
        panic!("an unknown coil mode must raise a ValueError at index build")
    };
    assert!(
        text.contains("head stage \"CoilCombineTransform\"") && text.contains("sum"),
        "{text}"
    );
}

#[test]
fn a_planted_row_without_its_head_refuses_the_coil_options() {
    let row = SOURCES.iter().find(|r| r.name == FASTMRI).unwrap();
    let planted = Source {
        head: NO_HEAD,
        ..*row
    };
    let Err(Error::Value(text)) = split(planted.name, planted.head, &options("rss")) else {
        panic!("a fastMRI row without its head must refuse the coil options")
    };
    assert!(
        text.contains("has no head stage \"CoilCombineTransform\""),
        "{text}"
    );
}

#[test]
fn an_arm_cannot_move_the_stage_off_the_head_mount() {
    let mut given = options("rss");
    given.push(("head.CoilCombineTransform.mount".into(), s("chain")));
    let Err(Error::Value(text)) = parse_with_heads(FASTMRI, &given) else {
        panic!("a per-arm mount must be refused: the row pins it")
    };
    assert!(text.contains("pins option \"mount\""), "{text}");
}

#[test]
fn an_arm_cannot_give_the_chain_mounts_options() {
    for (option, value) in [
        ("sensitivity_key", s("maps")),
        ("channel_groups", Meta::Int(1)),
    ] {
        let mut given = options("rss");
        given.push((format!("head.CoilCombineTransform.{option}"), value));
        let Err(Error::Value(text)) = parse_with_heads(FASTMRI, &given) else {
            panic!("{option}: the head mount never reads it, so an arm cannot give it")
        };
        assert!(
            text.contains(&format!("takes no per-arm option {option:?}")),
            "{text}"
        );
    }
}

#[test]
fn the_plane_table_serves_the_head_options_the_option_table_lists() {
    // The spec check reads this row: without the head options every fastMRI arm is refused.
    let rows = super::table::plane_table();
    let row = rows
        .iter()
        .find(|r| r.area == "dataset" && r.kind == FASTMRI)
        .expect("the fastMRI row is listed");
    let head = |o: &str| format!("head.CoilCombineTransform.{o}");
    let mut want: Vec<String> = [
        "coil_maps",
        "domain_mix",
        "image_domain_crop_or_pad",
        "precision",
        "compute",
    ]
    .map(String::from)
    .to_vec();
    want.extend(["method", "combine", "domain", "channels", "pairing"].map(head));
    assert_eq!(row.options.as_ref(), Some(&want));
    for required in [head("method"), head("pairing")] {
        assert!(
            row.required.contains(&required),
            "{required}: {:?}",
            row.required
        );
    }
    assert!(
        !row.required.contains(&head("combine")),
        "{:?}",
        row.required
    );
}
