//! `ForegroundMaskExtractor`, `ComplexToRealTransform`, `CoordinateGridTransform` and
//! `HardwareUnwarp` build from their shells' options; an interleave rule outside its table, a
//! malformed degree block or centre, a negative exponent and a block whose lengths disagree are
//! refused, the last with the text the attribute read raised.

use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::subject::Meta;
use super::super::super::stage_kinds::row;

fn build(kind: &str, given: Vec<(&str, Meta)>) -> Result<(), String> {
    let b = row(kind)
        .and_then(|r| r.build.as_ref())
        .expect("a built row");
    let given: Vec<_> = given.into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
    let args = Args::new(b.spec, &given).map_err(|r| r.to_string())?;
    (b.make)(&args).map_err(|r| r.to_string())?;
    args.finish().map_err(|r| r.to_string())
}

fn s(v: &str) -> Meta {
    Meta::Str(v.into())
}

fn list(v: Vec<Meta>) -> Meta {
    Meta::List(v)
}

fn floats(v: &[f64]) -> Meta {
    list(v.iter().map(|x| Meta::Float(*x)).collect())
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
                ("keys", list(vec![s("kspace")])),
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

fn exps(rows: &[[i64; 3]]) -> Meta {
    list(
        rows.iter()
            .map(|r| list(r.iter().map(|e| Meta::Int(*e)).collect()))
            .collect(),
    )
}

/// One degree block: two monomials, one field.
fn block(poly: usize) -> Meta {
    Meta::Tuple(vec![
        exps(&[[0, 0, 0], [1, 0, 0]]),
        floats(&vec![0.5; poly]),
        floats(&[1.0]),
    ])
}

fn unwarp(blocks: Meta, center: Meta) -> Result<(), String> {
    build(
        "HardwareUnwarp",
        vec![
            ("image_key", s("input")),
            ("apply_jacobian", Meta::Bool(false)),
            ("displacement_key", s("hardware_warp_displacement")),
            ("chunk_size", Meta::Int(65536)),
            ("blocks", blocks),
            ("center", center),
        ],
    )
}

fn center() -> Meta {
    floats(&[0.0, 0.0, 0.0])
}

#[test]
fn hardware_unwarp_builds_from_its_blocks_and_centre() {
    unwarp(list(vec![block(2), block(2)]), center()).unwrap();
    unwarp(list(vec![]), center()).unwrap();
}

#[test]
fn a_block_whose_lengths_disagree_keeps_the_attribute_read_text() {
    let text = unwarp(list(vec![block(3)]), center()).unwrap_err();
    assert_eq!(
        text,
        "HardwareUnwarp block: 3 polynomial values for 1 fields of 2 monomials"
    );
}

#[test]
fn a_malformed_block_exponent_or_centre_is_refused_by_option_name() {
    let short = Meta::Tuple(vec![exps(&[[0, 0, 0]]), floats(&[1.0])]);
    let negative = Meta::Tuple(vec![exps(&[[0, -1, 0]]), floats(&[1.0]), floats(&[1.0])]);
    let two = list(vec![list(vec![Meta::Int(0), Meta::Int(0)])]);
    let pair = Meta::Tuple(vec![two, floats(&[1.0]), floats(&[1.0])]);
    for bad in [
        list(vec![short]),
        list(vec![negative]),
        list(vec![pair]),
        s("blocks"),
    ] {
        let text = unwarp(bad, center()).unwrap_err();
        assert!(text.contains("blocks"), "{text}");
    }
    for bad in [floats(&[0.0, 0.0]), s("centre")] {
        let text = unwarp(list(vec![block(2)]), bad).unwrap_err();
        assert!(text.contains("center"), "{text}");
    }
}
