//! The spatial rows build from their options, hand axes named by orientation and an unplanned
//! mask-centred `CropOrPad` to Python, and refuse an option they do not list.

use super::super::super::super::core::refusal::Refusal;
use super::super::super::super::sample::subject::Meta;
use super::super::super::stage_kinds::row;

fn build(kind: &str, given: &[(&str, Meta)]) -> Result<(), Refusal> {
    let b = row(kind)
        .and_then(|r| r.build.as_ref())
        .expect("a built row");
    let given: Vec<_> = given
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect();
    let args = super::super::super::super::sample::args::Args::new(b.spec, &given)?;
    (b.make)(&args).map(|_| ())
}

fn s(x: &str) -> Meta {
    Meta::Str(x.into())
}

fn select() -> Vec<(&'static str, Meta)> {
    vec![("include", Meta::None), ("exclude", Meta::None)]
}

fn with(
    mut v: Vec<(&'static str, Meta)>,
    more: Vec<(&'static str, Meta)>,
) -> Vec<(&'static str, Meta)> {
    v.extend(more);
    v
}

#[test]
fn an_axis_named_by_orientation_or_negative_is_a_python_step() {
    let flip = |axes| build("Flip", &with(select(), vec![("axes", axes)]));
    assert!(flip(Meta::Tuple(vec![Meta::Int(0), Meta::Int(2)])).is_ok());
    for bad in [Meta::Tuple(vec![s("R")]), Meta::Tuple(vec![Meta::Int(-1)])] {
        assert!(matches!(flip(bad), Err(Refusal::NeedsPython { kind }) if kind == "Flip"));
    }
}

#[test]
fn a_mask_centred_crop_or_pad_needs_python_until_the_shell_plans_it() {
    let base = |mask: Meta, plan: Option<Meta>| {
        let mut v = with(
            select(),
            vec![
                (
                    "target",
                    Meta::Tuple(vec![Meta::Float(8.0), Meta::None, Meta::Float(4.0)]),
                ),
                ("units", s("voxels")),
                ("only_crop", Meta::Bool(false)),
                ("only_pad", Meta::Bool(false)),
                ("location", s("center")),
                ("padding_mode", Meta::Int(0)),
                ("mask_name", mask),
                ("record", Meta::Bool(true)),
            ],
        );
        v.extend(plan.map(|p| ("plan", p)));
        build("CropOrPad", &v)
    };
    assert!(base(Meta::None, None).is_ok());
    assert!(matches!(
        base(s("m"), None),
        Err(Refusal::NeedsPython { .. })
    ));
    let six = Meta::Tuple(vec![Meta::Int(0); 6]);
    assert!(base(s("m"), Some(Meta::Tuple(vec![six, Meta::None]))).is_ok());
    assert!(base(s("m"), Some(Meta::Int(3))).is_err());
}

#[test]
fn pad_takes_a_name_a_number_or_a_callable_marker_and_refuses_the_rest() {
    let pad = |mode| {
        build(
            "Pad",
            &with(
                select(),
                vec![
                    ("bounds", Meta::Tuple(vec![Meta::Int(1); 6])),
                    ("padding_mode", mode),
                ],
            ),
        )
    };
    assert!(pad(s("reflect")).is_ok() && pad(Meta::Float(0.5)).is_ok());
    assert!(pad(Meta::Map(vec![("callable".into(), Meta::Bool(true))])).is_ok());
    assert_eq!(
        pad(Meta::None).unwrap_err().to_string(),
        "padding mode must be a name or a number, got None"
    );
}

#[test]
fn a_name_the_row_does_not_list_is_refused() {
    let given = with(
        select(),
        vec![("axes", Meta::Tuple(vec![])), ("plan", Meta::None)],
    );
    assert!(build("Flip", &given).is_err());
}
