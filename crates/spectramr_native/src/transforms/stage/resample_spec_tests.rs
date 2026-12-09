//! `Resize`, `RandomAnisotropy` and `Resample` build from their options and refuse a wrong value
//! or an option they do not list.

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

fn resample(target: Meta, skip: Meta) -> Result<(), Refusal> {
    build(
        "Resample",
        &[
            ("target", target),
            ("skip", skip),
            ("image_interpolation", s("linear")),
            ("label_interpolation", s("nearest")),
            ("scalars_only", Meta::Bool(false)),
            ("antialias", Meta::Bool(true)),
            ("include", Meta::None),
            ("exclude", Meta::None),
        ],
    )
}

fn tuple(v: Vec<Meta>) -> Meta {
    Meta::Tuple(v)
}

fn affine(n: usize) -> Meta {
    Meta::Floats {
        shape: vec![n, n],
        values: vec![0.0; n * n],
        f32: false,
    }
}

#[test]
fn resample_builds_onto_an_image_a_spacing_or_a_grid() {
    assert!(resample(tuple(vec![s("image"), s("t1")]), Meta::None).is_ok());
    let spacing = tuple(vec![Meta::Float(1.0), Meta::Float(1.0), Meta::Int(2)]);
    assert!(resample(tuple(vec![s("spacing"), spacing]), s("mask")).is_ok());
    let grid = tuple(vec![ints(&[8, 8, 4]), affine(4)]);
    assert!(resample(tuple(vec![s("grid"), grid]), Meta::None).is_ok());
}

#[test]
fn a_target_only_python_resolves_is_needs_python() {
    let r = resample(tuple(vec![s("python")]), Meta::None).unwrap_err();
    assert!(
        matches!(&r, Refusal::NeedsPython { kind } if kind == "Resample"),
        "{r}"
    );
}

#[test]
fn a_malformed_target_or_skip_is_refused_by_name() {
    for bad in [
        Meta::Int(1),
        tuple(vec![s("bogus")]),
        tuple(vec![s("spacing"), ints(&[1, 1])]),
        tuple(vec![s("grid"), tuple(vec![ints(&[8, 8, 4])])]),
    ] {
        let text = resample(bad.clone(), Meta::None).unwrap_err().to_string();
        assert!(text.contains("target"), "{bad:?}: {text}");
    }
    let text = resample(tuple(vec![s("image"), s("t1")]), Meta::Int(3))
        .unwrap_err()
        .to_string();
    assert!(text.contains("skip"), "{text}");
}

#[test]
fn a_grid_affine_that_is_not_4x4_is_refused_with_the_owner_text() {
    let grid = tuple(vec![ints(&[8, 8, 4]), affine(3)]);
    let text = resample(tuple(vec![s("grid"), grid]), Meta::None)
        .unwrap_err()
        .to_string();
    assert!(
        text.ends_with("Affine shape must be (4, 4), not (3, 3)"),
        "{text}"
    );
}

#[test]
fn a_grid_shape_that_is_not_three_non_negative_ints_is_refused_by_name() {
    for shape in [
        ints(&[8, -1, 4]),
        ints(&[8, 8]),
        tuple(vec![Meta::Float(8.5), Meta::Int(8), Meta::Int(4)]),
    ] {
        let grid = tuple(vec![shape.clone(), affine(4)]);
        let text = resample(tuple(vec![s("grid"), grid]), Meta::None)
            .unwrap_err()
            .to_string();
        assert!(text.contains("target"), "{shape:?}: {text}");
    }
}

#[test]
fn a_name_the_row_does_not_list_is_refused() {
    let v = common(vec![
        ("target_shape", ints(&[1, 1, 1])),
        ("plan", Meta::None),
    ]);
    assert!(build("Resize", &v).is_err());
}
