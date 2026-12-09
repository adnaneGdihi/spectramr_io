//! The draw-free project stages build from their shells' options; each refusal is planted: a
//! mistyped or negative size, an unknown profile and a short target shape (with the owners'
//! texts), a non-finite acceleration, and an option a row does not list. `MetaTaskUndersample`
//! reads its shell's options alone, so the binding refuses every override it is given.

use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::subject::Meta;
use super::super::super::stage::StageSpec;
use super::super::super::stage_kinds::{Source, row};
use super::super::slice_profile::SliceProfile;

fn pairs(given: Vec<(&str, Meta)>) -> Vec<(String, Meta)> {
    given.into_iter().map(|(k, v)| (k.to_owned(), v)).collect()
}

fn build(kind: &str, given: Vec<(&str, Meta)>) -> Result<(), String> {
    let b = row(kind)
        .and_then(|r| r.build.as_ref())
        .expect("a built row");
    let given = pairs(given);
    let args = Args::new(b.spec, &given).map_err(|r| r.to_string())?;
    (b.make)(&args).map_err(|r| r.to_string())?;
    args.finish().map_err(|r| r.to_string())
}

fn s(v: &str) -> Meta {
    Meta::Str(v.into())
}

fn texts(v: &[&str]) -> Meta {
    Meta::Tuple(v.iter().map(|x| s(x)).collect())
}

fn graph(k: Meta, seed: Meta) -> Result<(), String> {
    build(
        "GraphEncodingTransform",
        vec![
            ("k_neighbors", k),
            ("max_nodes", Meta::Int(4096)),
            ("normalize_coords", Meta::Bool(true)),
            ("run_seed", seed),
        ],
    )
}

#[test]
fn graph_encoding_reads_its_counts_and_an_optional_seed() {
    assert!(graph(Meta::Int(8), Meta::None).is_ok());
    assert!(graph(Meta::Int(8), Meta::Int(7)).is_ok());
    let text = graph(Meta::Float(8.0), Meta::None).unwrap_err();
    assert!(text.contains("k_neighbors"), "{text}");
    let text = graph(Meta::Int(8), s("7")).unwrap_err();
    assert!(text.contains("run_seed"), "{text}");
}

fn decomposition(kernel: Meta, extra: Option<&str>) -> Result<(), String> {
    let mut given = vec![
        ("epsilon", Meta::Float(1e-6)),
        ("smoothness", Meta::Int(8)),
        ("kernel_size", kernel),
        ("image_key", s("image")),
        ("store_bias_key", s("log_bias")),
        ("store_anatomy_key", s("log_anatomy")),
        ("enabled", Meta::Bool(true)),
    ];
    given.extend(extra.map(|k| (k, Meta::Int(1))));
    build("HomomorphicBiasFieldDecomposition", given)
}

#[test]
fn the_bias_field_stages_read_a_non_negative_kernel_size() {
    assert!(decomposition(Meta::Int(31), None).is_ok());
    let text = decomposition(Meta::Int(-1), None).unwrap_err();
    assert!(text.contains("kernel_size"), "{text}");
    let text = decomposition(Meta::Int(31), Some("foreground_fraction")).unwrap_err();
    assert!(
        text.contains("has no option \"foreground_fraction\""),
        "{text}"
    );
    let correction = |f: Meta| {
        build(
            "HomomorphicBiasFieldCorrection",
            vec![
                ("smoothness", Meta::Float(8.0)),
                ("kernel_size", Meta::Int(31)),
                ("foreground_fraction", f),
                ("image_key", s("input")),
                ("store_bias_key", s("input_log_bias")),
            ],
        )
    };
    assert!(correction(Meta::Float(0.05)).is_ok());
    assert!(
        correction(s("0.05"))
            .unwrap_err()
            .contains("foreground_fraction")
    );
}

#[test]
fn phase_residual_reads_its_kernel_keys_and_output() {
    let run = |k: Meta| {
        build(
            "PhaseResidualTransform",
            vec![
                ("kernel_size", k),
                ("keys", texts(&["input"])),
                ("output_key", s("phase_residual")),
            ],
        )
    };
    assert!(run(Meta::Int(9)).is_ok());
    assert!(run(Meta::Int(-9)).unwrap_err().contains("kernel_size"));
}

fn profile_args(profile: &str, thickness: Meta) -> Vec<(String, Meta)> {
    pairs(vec![
        ("profile", s(profile)),
        ("slice_thickness_mm", thickness),
        ("kernel_length", Meta::Int(21)),
        ("decimate", Meta::Bool(true)),
        ("z_axis", Meta::Int(3)),
        ("keys", texts(&["input", "target"])),
    ])
}

#[test]
fn slice_profile_derives_the_thickness_text_as_str_and_refuses_an_unknown_profile() {
    for (t, want) in [
        (Meta::Float(4.0), "4.0"),
        (Meta::Int(4), "4"),
        (Meta::Float(2.5), "2.5"),
    ] {
        let given = profile_args("gauss", t);
        let args = Args::new(&<SliceProfile as StageSpec>::SPEC, &given).unwrap();
        let built = <SliceProfile as StageSpec>::build(&args).unwrap();
        assert_eq!(built.thickness_text, want);
        args.finish().unwrap();
    }
    let given = profile_args("box", Meta::Float(4.0));
    let args = Args::new(&<SliceProfile as StageSpec>::SPEC, &given).unwrap();
    let text = <SliceProfile as StageSpec>::build(&args)
        .err()
        .expect("an unknown profile")
        .to_string();
    assert_eq!(text, "SliceProfileTransform has no profile \"box\"");
}

#[test]
fn the_smart_geometric_target_is_two_non_negative_ints_with_the_owner_text() {
    let run = |v: Vec<i64>| {
        let t = Meta::Tuple(v.into_iter().map(Meta::Int).collect());
        build("SmartGeometricStandardization", vec![("target_shape", t)])
    };
    assert!(run(vec![320, 320]).is_ok());
    assert_eq!(
        run(vec![320]).unwrap_err(),
        "SmartGeometricStandardization target_shape[:2] must hold (H, W); got [320]"
    );
    assert!(run(vec![-1, 320]).unwrap_err().contains("target_shape"));
}

#[test]
fn meta_task_reads_its_shell_alone_and_refuses_a_non_finite_acceleration() {
    let b = row("MetaTaskUndersample")
        .and_then(|r| r.build.as_ref())
        .expect("a built row");
    assert_eq!(b.from, Source::OpOnly);
    let run = |v: Meta| build("MetaTaskUndersample", vec![("acceleration", v)]);
    assert!(run(Meta::None).is_ok());
    assert!(run(Meta::Float(4.0)).is_ok());
    assert_eq!(
        run(Meta::Float(f64::NAN)).unwrap_err(),
        "MetaTaskUndersample acceleration must be finite, got Some(NaN)"
    );
    let text = run(s("4")).unwrap_err();
    assert!(text.contains("acceleration"), "{text}");
}

#[test]
fn a_check_shell_row_lists_its_check_options_not_the_build_s() {
    for (kind, built_only) in [
        ("HomomorphicBiasFieldDecomposition", "epsilon"),
        ("HomomorphicBiasFieldDecomposition", "image_key"),
        ("HomomorphicBiasFieldCorrection", "store_bias_key"),
    ] {
        let r = row(kind).expect("a row");
        let listed = r.spec.expect("a check spec").names();
        assert!(!listed.contains(&built_only), "{kind} lists {built_only}");
        assert!(r.check.is_some() && r.build.is_some(), "{kind}");
    }
}
