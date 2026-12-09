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

fn s(x: &str) -> Meta {
    Meta::Str(x.into())
}

fn ints(v: &[i64]) -> Meta {
    Meta::List(v.iter().map(|i| Meta::Int(*i)).collect())
}

fn sp(p: &str, t: f64, k: i64) -> Result<(), String> {
    let given = [
        ("profile", s(p)),
        ("slice_thickness_mm", f(t)),
        ("kernel_length", Meta::Int(k)),
    ];
    run("SliceProfileTransform", &given)
}

fn hb(sm: f64, k: i64, ff: f64) -> Result<(), String> {
    let given = [
        ("smoothness", f(sm)),
        ("kernel_size", Meta::Int(k)),
        ("foreground_fraction", f(ff)),
    ];
    run("HomomorphicBiasFieldCorrection", &given)
}

#[test]
fn the_coil_subset_slice_profile_and_bias_field_checks_read_as_the_owners_do() {
    let keep = |k: &[i64], r: &str| run("CoilSubset", &[("keep", ints(k)), ("reference", s(r))]);
    assert!(keep(&[0, 2], "subset").is_ok());
    assert_eq!(
        keep(&[1, 1], "full").unwrap_err(),
        "coil_subset keep must be unique indices >= 0, got [1, 1]."
    );
    assert_eq!(
        keep(&[0], "x").unwrap_err(),
        "coil_subset reference must be one of ['full', 'subset'], got 'x'."
    );
    assert!(sp("gauss", 2.0, 21).is_ok());
    assert!(sp("shinnar_le_roux", 2.0, 20).is_ok());
    assert_eq!(
        sp("gauss", 0.0, 21).unwrap_err(),
        "slice_thickness_mm must be > 0, got 0.0"
    );
    assert_eq!(
        sp("gauss", 2.0, 2).unwrap_err(),
        "kernel_length must be >= 3, got 2"
    );
    assert_eq!(
        sp("gauss", 2.0, 20).unwrap_err(),
        "kernel_length must be odd, got 20; use 19 or 21"
    );
    assert!(sp("box", 2.0, 21).unwrap_err().ends_with("got 'box'"));
    assert!(hb(1.0, 3, 0.5).is_ok());
    assert_eq!(
        hb(1.0, 3, 1.0).unwrap_err(),
        "foreground_fraction must lie in (0, 1), got 1.0"
    );
    assert_eq!(
        hb(0.0, 3, 0.5).unwrap_err(),
        "smoothness must be positive, got 0.0"
    );
    assert_eq!(
        hb(1.0, 4, 0.5).unwrap_err(),
        "kernel_size must be odd, got 4"
    );
}

#[test]
fn the_combine_scout_svd_and_whitening_checks_read_as_the_owners_do() {
    let cc = |m: &str, g: i64| {
        run(
            "CoilCombineTransform",
            &[("method", s(m)), ("channel_groups", Meta::Int(g))],
        )
    };
    assert!(cc("rss_image", 2).is_ok());
    assert_eq!(
        cc("sos", 2).unwrap_err(),
        "channel_groups=2 is implemented for method='rss_image' only, got method='sos'."
    );
    assert_eq!(
        cc("sos", 0).unwrap_err(),
        "channel_groups must be >= 1, got 0."
    );
    let sc = |r: Meta, d: &str| {
        run(
            "ScoutAcquisitionTransform",
            &[("scout_resolution", r), ("domain", s(d))],
        )
    };
    assert!(sc(Meta::Tuple(vec![f(2.0), f(2.0)]), "image").is_ok());
    assert_eq!(
        sc(Meta::Tuple(vec![f(2.0), f(0.0)]), "image").unwrap_err(),
        "scout_resolution components must be > 0; got (2.0, 0.0)"
    );
    assert_eq!(
        sc(Meta::Tuple(vec![f(2.0)]), "x").unwrap_err(),
        "domain must be 'kspace' or 'image'; got 'x'"
    );
    let sv = |k: i64, l: Meta, b: &str| {
        let given = [
            ("num_virtual_coils", Meta::Int(k)),
            ("calibration_lines", l),
            ("basis_solver", s(b)),
        ];
        run("SVDCoilCompressionOnInput", &given)
    };
    assert!(sv(4, Meta::None, "svd").is_ok());
    assert_eq!(
        sv(0, Meta::None, "svd").unwrap_err(),
        "num_virtual_coils must be >= 1, got 0."
    );
    assert_eq!(
        sv(4, Meta::Int(0), "svd").unwrap_err(),
        "calibration_lines must be >= 1 or None, got 0."
    );
    assert_eq!(
        sv(4, Meta::None, "qr").unwrap_err(),
        "basis_solver must be one of ('svd', 'eigh'), got 'qr'."
    );
    let cw = |src: &str, d: Meta| {
        let given = [
            ("source", s(src)),
            ("dataset_type", d),
            ("m4raw", Meta::List(vec![s("m4raw")])),
        ];
        run("CoilWhitening", &given)
    };
    assert!(cw("committed", s("m4raw")).is_ok());
    assert!(cw("scan", Meta::None).is_ok());
    assert!(
        cw("committed", Meta::None)
            .unwrap_err()
            .contains("data.dataset_type is None, not one of ['m4raw']")
    );
    assert!(cw("x", Meta::None).unwrap_err().ends_with("got 'x'."));
}
