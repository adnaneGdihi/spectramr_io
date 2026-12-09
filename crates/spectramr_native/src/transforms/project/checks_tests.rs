//! Each project check refuses its violation with the owner's text, accepts a legal value, and
//! the option reader refuses a name its spec does not list.

use super::super::super::sample::subject::Meta;
use super::super::stage_kinds::row;

fn run(kind: &str, given: &[(&str, Meta)]) -> Result<(), String> {
    let c = row(kind)
        .and_then(|r| r.check.as_ref())
        .expect("a check row");
    let given: Vec<_> = given
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect();
    let args =
        super::super::super::sample::args::Args::new(c.spec, &given).map_err(|r| r.to_string())?;
    (c.run)(&args).map_err(|r| r.to_string())
}

fn f(x: f64) -> Meta {
    Meta::Float(x)
}

#[test]
fn a_legal_value_passes_and_the_violation_reads_as_the_owner_text() {
    assert!(run("PhaseResidualTransform", &[("kernel_size", Meta::Int(5))]).is_ok());
    assert_eq!(
        run("PhaseResidualTransform", &[("kernel_size", Meta::Int(4))]).unwrap_err(),
        "kernel_size must be a positive odd integer; got 4"
    );
    assert_eq!(
        run("PhaseResidualTransform", &[("kernel_size", f(0.0))]).unwrap_err(),
        "kernel_size must be a positive odd integer; got 0.0"
    );
    assert!(run("PhaseResidualTransform", &[("kernel_size", f(2.5))]).is_ok());
    assert_eq!(
        run(
            "CoilDropout",
            &[("probability", f(1.0)), ("min_coils", Meta::Int(1))]
        )
        .unwrap_err(),
        "coil_dropout probability must be in [0, 1), got 1.0."
    );
    assert_eq!(
        run(
            "CoilDropout",
            &[("probability", f(0.5)), ("min_coils", Meta::Int(0))]
        )
        .unwrap_err(),
        "coil_dropout min_coils must be >= 1, got 0."
    );
    assert_eq!(
        run(
            "RetrospectiveImageUndersampling",
            &[("acceleration", f(0.5)), ("center_fraction", f(0.1))]
        )
        .unwrap_err(),
        "acceleration must be >= 1, got 0.5"
    );
    assert_eq!(
        run(
            "RetrospectiveImageUndersampling",
            &[
                ("acceleration", Meta::Int(4)),
                ("center_fraction", Meta::Int(2))
            ]
        )
        .unwrap_err(),
        "center_fraction must be in (0, 1], got 2"
    );
    assert_eq!(
        run(
            "ResolutionDegradation",
            &[("fractions", Meta::List(vec![f(0.5), Meta::Int(2)]))]
        )
        .unwrap_err(),
        "fractions must be a non-empty list in (0, 1], got [0.5, 2]."
    );
    assert!(
        run(
            "ResolutionDegradation",
            &[("fractions", Meta::List(vec![f(1.0)]))]
        )
        .is_ok()
    );
    assert_eq!(
        run("NoiseGateTransform", &[("keys", Meta::List(vec![]))]).unwrap_err(),
        "NoiseGateTransform needs at least one image key to gate."
    );
    assert_eq!(
        run(
            "PhysicsSynchronization",
            &[
                ("fft_norm", Meta::Str("backward".into())),
                ("source_key", Meta::Str("k".into()))
            ]
        )
        .unwrap_err()
        .split("; got ")
        .nth(1)
        .unwrap(),
        "'backward'. (CLAUDE.md pitfall #15)"
    );
    assert_eq!(
        run(
            "PhysicsSynchronization",
            &[
                ("fft_norm", Meta::Str("ortho".into())),
                ("source_key", Meta::Str(String::new()))
            ]
        )
        .unwrap_err(),
        "PhysicsSynchronization needs an explicit source_key."
    );
    assert!(
        run(
            "AcquiredMeasurement",
            &[("phase_encode_axis", Meta::Int(-2))]
        )
        .is_ok()
    );
    assert!(
        run(
            "AcquiredMeasurement",
            &[("phase_encode_axis", Meta::Int(0))]
        )
        .unwrap_err()
        .ends_with("got 0.")
    );
}

#[test]
fn a_name_the_spec_does_not_list_and_a_non_number_are_refused() {
    let r = run(
        "CoilDropout",
        &[
            ("probability", f(0.5)),
            ("min_coils", Meta::Int(1)),
            ("p", f(1.0)),
        ],
    );
    assert!(r.unwrap_err().contains("CoilDropout has no option \"p\""));
    let r = run(
        "PhaseResidualTransform",
        &[("kernel_size", Meta::List(vec![]))],
    );
    assert!(r.unwrap_err().contains("kernel_size must be a number"));
}
