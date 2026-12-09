//! `RandomGhosting::build`: integer axes build, a named axis without the orientation check is a
//! Python step, named axes are dropped once checked (as the owner does), none left is refused
//! naming the option, and a negative axis is refused by name.

use super::super::super::super::core::refusal::Refusal;
use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::subject::Meta;
use super::super::StageSpec;
use super::super::artifacts::RandomGhosting;

fn build(axes: Vec<Meta>, checked: Option<bool>) -> Result<(), Refusal> {
    let mut given = vec![
        (
            "num_ghosts_range".to_owned(),
            Meta::Tuple(vec![Meta::Int(4), Meta::Int(10)]),
        ),
        ("axes".to_owned(), Meta::Tuple(axes)),
        (
            "intensity_range".to_owned(),
            Meta::Tuple(vec![Meta::Float(0.5), Meta::Float(1.0)]),
        ),
        ("restore".to_owned(), Meta::None),
        ("record".to_owned(), Meta::Bool(true)),
        ("include".to_owned(), Meta::None),
        ("exclude".to_owned(), Meta::None),
    ];
    if let Some(c) = checked {
        given.push(("orientation_checked".to_owned(), Meta::Bool(c)));
    }
    let args = Args::new(&RandomGhosting::SPEC, &given)?;
    RandomGhosting::build(&args).map(|_| ())
}

fn r() -> Meta {
    Meta::Str("R".into())
}

#[test]
fn integer_axes_build_and_a_named_axis_needs_the_orientation_check() {
    build(vec![Meta::Int(0), Meta::Int(1)], None).unwrap();
    assert!(matches!(
        build(vec![r(), Meta::Int(1)], None),
        Err(Refusal::NeedsPython { .. })
    ));
    build(vec![r(), Meta::Int(1)], Some(true)).unwrap();
}

#[test]
fn no_integer_axis_left_or_a_negative_axis_is_refused_naming_axes() {
    let text = build(vec![r()], Some(true)).unwrap_err().to_string();
    assert_eq!(
        text,
        "RandomGhosting: axes ('R',) has no integer axis after named axes are dropped"
    );
    let text = build(vec![Meta::Int(-1)], None).unwrap_err().to_string();
    assert!(text.contains("axes"), "{text}");
}
