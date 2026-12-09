//! The warp rows build from their options, refuse a wrong value, and an option they do not list.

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

fn floats(v: &[f64]) -> Meta {
    Meta::Tuple(v.iter().map(|&x| Meta::Float(x)).collect())
}

fn common(mut v: Vec<(&'static str, Meta)>) -> Vec<(&'static str, Meta)> {
    v.extend([
        ("image_interpolation", s("linear")),
        ("label_interpolation", s("nearest")),
        ("include", Meta::None),
        ("exclude", Meta::None),
    ]);
    v
}

fn affine(scales: Meta, pad: Meta) -> Result<(), Refusal> {
    build(
        "Affine",
        &common(vec![
            ("scales", scales),
            ("degrees", floats(&[0.0; 3])),
            ("translation", floats(&[0.0; 3])),
            ("use_image_center", Meta::Bool(true)),
            ("invert_transform", Meta::Bool(false)),
            ("default_pad_value", pad),
            ("default_pad_label", Meta::Int(0)),
            ("check_shape", Meta::Bool(true)),
        ]),
    )
}

#[test]
fn affine_reads_three_numbers_and_a_pad_value_name_or_number() {
    assert!(affine(floats(&[1.0; 3]), s("minimum")).is_ok());
    assert!(affine(floats(&[1.0; 3]), Meta::Float(2.0)).is_ok());
    assert!(affine(floats(&[1.0; 2]), s("minimum")).is_err());
    assert!(affine(floats(&[1.0; 3]), Meta::None).is_err());
}

fn elastic(points: Meta) -> Result<(), Refusal> {
    build(
        "ElasticDeformation",
        &common(vec![
            ("control_points", points),
            ("max_displacement", floats(&[1.0; 3])),
            ("invert_transform", Meta::Bool(false)),
        ]),
    )
}

#[test]
fn elastic_needs_a_four_axis_control_grid_and_names_the_shape_it_refuses() {
    let grid = |shape: Vec<usize>| {
        let n = shape.iter().product();
        Meta::Floats {
            shape,
            values: vec![0.0; n],
            f32: false,
        }
    };
    assert!(elastic(grid(vec![4, 4, 4, 3])).is_ok());
    assert_eq!(
        elastic(grid(vec![4, 4, 3])).unwrap_err().to_string(),
        "control points [4, 4, 3] must be (nx, ny, nz, 3) with at least 4 per axis"
    );
    assert!(elastic(Meta::None).is_err());
}

#[test]
fn random_elastic_takes_three_control_counts_and_refuses_a_negative_one() {
    let random = |counts: &[i64]| {
        build(
            "RandomElasticDeformation",
            &common(vec![
                (
                    "num_control_points",
                    Meta::Tuple(counts.iter().map(|&i| Meta::Int(i)).collect()),
                ),
                ("max_displacement", floats(&[1.0; 3])),
                ("num_locked_borders", Meta::Int(2)),
                ("record", Meta::Bool(true)),
            ]),
        )
    };
    assert!(random(&[7, 7, 7]).is_ok());
    assert!(random(&[7, 7]).is_err());
    assert!(random(&[7, -1, 7]).is_err());
}

#[test]
fn a_name_the_row_does_not_list_is_refused() {
    let v = common(vec![("plan", Meta::None)]);
    assert!(build("RandomAffine", &v).is_err());
}
