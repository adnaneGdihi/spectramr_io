//! `Resize` and `RandomAnisotropy` build from their options and refuse a wrong value or an
//! option they do not list.

use super::super::super::super::core::refusal::Refusal;
use super::super::super::super::sample::args::Args;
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
    let args = Args::new(b.spec, &given)?;
    (b.make)(&args).map(|_| ())
}

fn s(x: &str) -> Meta {
    Meta::Str(x.into())
}

fn ints(v: &[i64]) -> Meta {
    Meta::Tuple(v.iter().map(|&i| Meta::Int(i)).collect())
}

fn common(mut v: Vec<(&'static str, Meta)>) -> Vec<(&'static str, Meta)> {
    v.extend([
        ("image_interpolation", s("linear")),
        ("record", Meta::Bool(true)),
        ("include", Meta::None),
        ("exclude", Meta::None),
    ]);
    v
}

#[test]
fn resize_needs_a_three_number_target_and_both_interpolations() {
    let resize = |t| {
        let mut v = common(vec![("target_shape", t)]);
        v.push(("label_interpolation", s("nearest")));
        build("Resize", &v)
    };
    assert!(resize(ints(&[8, 8, 4])).is_ok());
    assert!(resize(ints(&[8, 8])).is_err());
    assert!(resize(Meta::Int(8)).is_err());
}

#[test]
fn random_anisotropy_reads_its_axes_and_range_and_refuses_a_negative_axis() {
    let aniso = |axes, range| {
        build(
            "RandomAnisotropy",
            &common(vec![
                ("axes", axes),
                ("downsampling_range", range),
                ("scalars_only", Meta::Bool(true)),
            ]),
        )
    };
    let range = Meta::Tuple(vec![Meta::Float(1.5), Meta::Int(5)]);
    assert!(aniso(ints(&[0, 2]), range.clone()).is_ok());
    assert!(aniso(ints(&[-1]), range).is_err());
    assert!(aniso(ints(&[0]), Meta::Float(2.0)).is_err());
}

#[test]
fn a_name_the_row_does_not_list_is_refused() {
    let v = common(vec![
        ("target_shape", ints(&[1, 1, 1])),
        ("plan", Meta::None),
    ]);
    assert!(build("Resize", &v).is_err());
}
