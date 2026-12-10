//! `HardwareUnwarp` builds from its shell's blocks and centre; a malformed degree block or
//! centre and a negative exponent are refused by option name, and a block whose lengths disagree
//! with the text the attribute read raised.

use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::subject::Meta;
use super::super::super::stage_kinds::{Source, row};

fn s(v: &str) -> Meta {
    Meta::Str(v.into())
}

fn list(v: Vec<Meta>) -> Meta {
    Meta::List(v)
}

fn floats(v: &[f64]) -> Meta {
    list(v.iter().map(|x| Meta::Float(*x)).collect())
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
    let b = row("HardwareUnwarp")
        .map(|r| &r.build)
        .expect("a built row");
    assert_eq!(
        b.from,
        Source::Op,
        "HardwareUnwarp reads its shell's options"
    );
    let given: Vec<(String, Meta)> = vec![
        ("image_key".into(), s("input")),
        ("apply_jacobian".into(), Meta::Bool(false)),
        ("displacement_key".into(), s("hardware_warp_displacement")),
        ("chunk_size".into(), Meta::Int(65536)),
        ("blocks".into(), blocks),
        ("center".into(), center),
    ];
    let args = Args::new(b.spec, &given).map_err(|r| r.to_string())?;
    (b.make)(&args).map_err(|r| r.to_string())?;
    args.finish().map_err(|r| r.to_string())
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
fn a_block_above_degree_four_is_refused_at_plan_time() {
    let block = |d: i64| {
        Meta::Tuple(vec![
            exps(&[[d, 0, 0], [0, d, 0]]),
            floats(&[0.5, 0.5]),
            floats(&[1.0]),
        ])
    };
    unwarp(list(vec![block(4)]), center()).unwrap();
    let text = unwarp(list(vec![block(4), block(5)]), center()).unwrap_err();
    assert!(
        text.starts_with("HardwareUnwarp refuses harmonic degree 5 (max 4): the basis above degree 4 is not node-stable"),
        "{text}"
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
