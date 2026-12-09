//! The six project stages build from their shells' options; a negative size, a malformed pair, an
//! axis or solver outside the owner's table and an unlisted option are refused, the size ones by
//! option name and the table ones with the owner's text.

use super::super::super::super::coils::compress::Solver;
use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::layout::PeAxis;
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

fn texts(v: &[&str]) -> Meta {
    Meta::Tuple(v.iter().map(|t| s(t)).collect())
}

fn ints(v: &[i64]) -> Meta {
    Meta::Tuple(v.iter().map(|i| Meta::Int(*i)).collect())
}

#[test]
fn noise_gate_and_physics_synchronization_build_from_their_options() {
    build(
        "NoiseGateTransform",
        vec![
            ("keys", texts(&["input"])),
            ("threshold_percentile", Meta::Int(5)),
            ("mask_value", Meta::Float(0.0)),
        ],
    )
    .unwrap();
    build(
        "PhysicsSynchronization",
        vec![("source_key", s("target")), ("kspace_key", s("kspace"))],
    )
    .unwrap();
    let text = build(
        "PhysicsSynchronization",
        vec![
            ("source_key", s("target")),
            ("kspace_key", s("kspace")),
            ("fft_norm", s("ortho")),
        ],
    )
    .unwrap_err();
    assert!(text.contains("has no option \"fft_norm\""), "{text}");
}

#[test]
fn acquired_measurement_refuses_an_axis_with_the_owner_text() {
    for pe in [-1, -2] {
        build(
            "AcquiredMeasurement",
            vec![("phase_encode_axis", Meta::Int(pe))],
        )
        .unwrap();
    }
    let text = build(
        "AcquiredMeasurement",
        vec![("phase_encode_axis", Meta::Int(0))],
    )
    .unwrap_err();
    assert_eq!(text, PeAxis::from_int(0).unwrap_err().to_string());
}

fn truncation(size: Meta) -> Result<(), String> {
    build(
        "KSpaceTruncation",
        vec![("size", size), ("kspace_dataset", Meta::Bool(true))],
    )
}

#[test]
fn a_size_pair_that_is_not_two_non_negative_ints_is_refused_by_name() {
    truncation(ints(&[8, 6])).unwrap();
    for bad in [ints(&[8]), ints(&[8, 6, 1]), ints(&[-1, 6])] {
        let text = truncation(bad).unwrap_err();
        assert!(text.contains("size"), "{text}");
    }
    let scout = |r: Meta| {
        build(
            "ScoutAcquisitionTransform",
            vec![
                ("scout_resolution", r),
                ("domain", s("image")),
                ("keys", texts(&["input"])),
            ],
        )
    };
    scout(ints(&[32, 32])).unwrap();
    let text = scout(ints(&[32, -32])).unwrap_err();
    assert!(text.contains("scout_resolution"), "{text}");
}

fn svd(k: i64, lines: Meta, solver: &str) -> Result<(), String> {
    build(
        "SVDCoilCompressionOnInput",
        vec![
            ("num_virtual_coils", Meta::Int(k)),
            ("calibration_lines", lines),
            ("basis_solver", s(solver)),
            ("non_coil", texts(&["target"])),
        ],
    )
}

#[test]
fn svd_compression_refuses_a_negative_count_or_an_unknown_solver() {
    svd(2, Meta::None, "svd").unwrap();
    svd(2, Meta::Int(24), "eigh").unwrap();
    let text = svd(-2, Meta::None, "svd").unwrap_err();
    assert!(text.contains("num_virtual_coils"), "{text}");
    let text = svd(2, Meta::Int(-1), "svd").unwrap_err();
    assert!(text.contains("calibration_lines"), "{text}");
    let text = svd(2, Meta::None, "qr").unwrap_err();
    assert_eq!(text, Solver::parse("qr").unwrap_err().to_string());
}
