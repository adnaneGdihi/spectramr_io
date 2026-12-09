//! `ForegroundMaskExtractor`, `ComplexToRealTransform`, `CoordinateGridTransform`,
//! `SlabToChannel`, `SelectMiddleSlice` and `_EnsureMinimumSpatialSize` build from their shells'
//! options; an interleave rule outside its table and an unknown `_flatten_when` are refused with
//! the owner's text, and a size that is not three non-negative ints, a mistyped include and an
//! option they do not list by name.

use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::subject::Meta;
use super::super::super::stage_kinds::{Source, row};

fn build(kind: &str, given: Vec<(&str, Meta)>) -> Result<(), String> {
    let b = row(kind)
        .and_then(|r| r.build.as_ref())
        .expect("a built row");
    assert_eq!(b.from, Source::Op, "{kind} reads its shell's options");
    let given: Vec<_> = given.into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
    let args = Args::new(b.spec, &given).map_err(|r| r.to_string())?;
    (b.make)(&args).map_err(|r| r.to_string())?;
    args.finish().map_err(|r| r.to_string())
}

fn s(v: &str) -> Meta {
    Meta::Str(v.into())
}

fn texts(v: &[&str]) -> Meta {
    Meta::Tuple(v.iter().map(|s| Meta::Str((*s).into())).collect())
}

fn ints(v: &[i64]) -> Meta {
    Meta::Tuple(v.iter().map(|&i| Meta::Int(i)).collect())
}

#[test]
fn foreground_complex_to_real_and_coordinate_grid_build_from_their_options() {
    build(
        "ForegroundMaskExtractor",
        vec![
            ("source_image", s("input")),
            ("mask_name", s("foreground_mask")),
            ("threshold", Meta::Float(0.05)),
        ],
    )
    .unwrap();
    build(
        "CoordinateGridTransform",
        vec![
            ("enabled", Meta::Bool(true)),
            ("normalize", Meta::Bool(true)),
            ("include_batch_dim", Meta::Bool(false)),
        ],
    )
    .unwrap();
    let c2r = |dtype: &str| {
        build(
            "ComplexToRealTransform",
            vec![
                ("keys", Meta::List(vec![s("kspace")])),
                ("interleave", Meta::Bool(true)),
                ("interleaved_dtype", s(dtype)),
            ],
        )
    };
    c2r("float32").unwrap();
    c2r("source").unwrap();
    let text = c2r("float16").unwrap_err();
    assert_eq!(
        text,
        "_interleaved_dtype \"float16\" is not one of [\"float32\", \"source\"]"
    );
}

fn slab(when: &str) -> Result<(), String> {
    build(
        "SlabToChannel",
        vec![("include", texts(&["input"])), ("flatten_when", s(when))],
    )
}

#[test]
fn slab_to_channel_reads_its_flatten_rule_and_refuses_another_with_the_owner_text() {
    assert!(slab("width_above_one").is_ok());
    assert!(slab("depth_above_one").is_ok());
    assert_eq!(
        slab("both").unwrap_err(),
        "_flatten_when must be one of [\"width_above_one\", \"depth_above_one\"], got \"both\""
    );
}

#[test]
fn an_include_of_none_builds_and_the_stage_raises_later() {
    for kind in ["SlabToChannel", "SelectMiddleSlice"] {
        let mut given = vec![("include", Meta::None)];
        if kind == "SlabToChannel" {
            given.push(("flatten_when", s("width_above_one")));
        }
        assert!(build(kind, given).is_ok(), "{kind}");
    }
}

#[test]
fn a_mistyped_include_or_an_unlisted_option_is_refused_by_name() {
    let text = build("SelectMiddleSlice", vec![("include", ints(&[1]))]).unwrap_err();
    assert!(text.contains("SelectMiddleSlice option include"), "{text}");
    let text = build(
        "SelectMiddleSlice",
        vec![("include", texts(&[])), ("_flatten_when", s("x"))],
    )
    .unwrap_err();
    assert!(text.contains("has no option \"_flatten_when\""), "{text}");
}

#[test]
fn the_minimum_size_is_three_non_negative_ints() {
    let min = |v: Meta| build("_EnsureMinimumSpatialSize", vec![("min_size", v)]);
    assert!(min(ints(&[20, 14, 1])).is_ok());
    for bad in [ints(&[20, 14]), ints(&[-1, 2, 3]), ints(&[1, 2, 3, 4])] {
        let text = min(bad).unwrap_err();
        assert!(text.contains("min_size"), "{text}");
    }
    let text = min(Meta::Tuple(vec![Meta::Float(2.0); 3])).unwrap_err();
    assert!(text.contains("min_size"), "{text}");
}
