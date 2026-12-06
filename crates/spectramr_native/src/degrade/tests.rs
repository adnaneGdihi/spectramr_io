//! The entry point: names, refusals, options, draws, seeds and θ, against the owners' rules.

use super::super::core::error::Error;
use super::super::rng::{Item, derive_seed};
use super::inputs::{Input, Values};
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    source: Source,
    name: &str,
    shape: [usize; 4],
    theta: f64,
    x: Data,
    opts: &[(String, Opt)],
    draws: &Draws,
    threads: usize,
) -> Result<Data<'static>> {
    let call = Call {
        source,
        name,
        shape,
        theta,
        master_seed: Some(1234),
        threads,
        pool: pools(source, name).unwrap_or(false).then_some(Pool::Call),
        chain: &[],
    };
    // An op reading voxel_mm is run as the owners' unknown voxel.
    let voxel = table::lookup(source, name).is_ok_and(|o| o.inputs.contains(&"voxel_mm"));
    let none = Input {
        name: "voxel_mm".into(),
        shape: vec![],
        values: Values::None,
    };
    let inputs = Inputs::new(if voxel { vec![none] } else { vec![] })?;
    match x {
        Data::Complex(s) => {
            let mut o = vec![C32::new(0.0, 0.0); s.len()];
            apply(&call, x, DataMut::Complex(&mut o), opts, draws, &inputs)?;
            Ok(Data::Complex(Box::leak(o.into_boxed_slice())))
        }
        Data::Real(s) => {
            let mut o = vec![0f32; s.len()];
            apply(&call, x, DataMut::Real(&mut o), opts, draws, &inputs)?;
            Ok(Data::Real(Box::leak(o.into_boxed_slice())))
        }
    }
}

fn real(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 37 % 23) as f32 - 7.0) * 0.25)
        .collect()
}

fn err_of(source: Source, name: &str) -> Error {
    let x = real(16);
    run(
        source,
        name,
        [1, 1, 4, 4],
        0.5,
        Data::Real(&x),
        &[],
        &Draws::default(),
        1,
    )
    .err()
    .expect("an error")
}

#[test]
fn theta_clamps_as_python() {
    assert_eq!(clamp_theta(f64::NAN), 1.0);
    assert_eq!(clamp_theta(-0.5), 0.0);
    assert_eq!(clamp_theta(1.5), 1.0);
    assert_eq!(clamp_theta(-0.0).to_bits(), 0f64.to_bits());
    assert_eq!(clamp_theta(0.37), 0.37);
}

#[test]
fn names_refusals_and_planned() {
    assert!(
        matches!(err_of(Source::Registry, "nope"), Error::Key(m) if m.starts_with("Unknown degradation 'nope'"))
    );
    assert!(matches!(err_of(Source::Core, "nope"), Error::Value(_)));
    assert!(matches!(err_of(Source::Twin, "nope"), Error::Value(_)));
    for (name, detail) in [
        ("inflow_enhancement", "no entry depth"),
        ("slice_crosstalk", "no neighbouring slice"),
        ("through_plane_pve", "slice axis D"),
        ("spin_history", "needs the slice axis"),
        ("off_resonance_slice_shift", "needs the slice axis"),
    ] {
        assert!(
            matches!(err_of(Source::Registry, name), Error::Value(m) if m.contains(detail)),
            "{name}"
        );
    }
    assert!(matches!(
        err_of(Source::Registry, "gfactor_noise"),
        Error::Unsupported(_)
    ));
    assert!(matches!(err_of(Source::Twin, "b1"), Error::Unsupported(_)));
    let count = |s| names(s).len();
    assert_eq!(
        (
            count(Source::Registry),
            count(Source::Core),
            count(Source::Twin)
        ),
        (70, 8, 14)
    );
    let all = [Source::Registry, Source::Core, Source::Twin];
    let of = |want: fn(Status) -> bool| -> usize {
        all.iter()
            .map(|&s| {
                names(s)
                    .iter()
                    .filter(|n| want(status(s, n).unwrap()))
                    .count()
            })
            .sum()
    };
    assert_eq!(of(|s| s == Status::Ported), 81);
    assert_eq!(of(|s| s == Status::Refused), 5);
}

#[test]
fn options_and_draws_are_checked() {
    let x = real(32);
    let d = Draws::default();
    let bad = [("nope".to_owned(), Opt::Num(1.0))];
    let r = run(
        Source::Registry,
        "rician",
        [2, 1, 4, 4],
        0.5,
        Data::Real(&x),
        &bad,
        &d,
        1,
    );
    assert!(matches!(r, Err(Error::Type(_))));
    let any = [("sigma_max".to_owned(), Opt::Num(1.0))];
    let r = run(
        Source::Core,
        "gamma",
        [2, 1, 4, 4],
        0.5,
        Data::Real(&x),
        &any,
        &d,
        1,
    );
    assert!(matches!(r, Err(Error::Value(_))));
    let unknown = Draws::new(vec![("zz".into(), vec![0.0; 32])]);
    let r = run(
        Source::Registry,
        "rician",
        [2, 1, 4, 4],
        0.5,
        Data::Real(&x),
        &[],
        &unknown,
        1,
    );
    assert!(matches!(r, Err(Error::Value(m)) if m.contains("unknown draw")));
    // A real core gaussian draws one field; a second given field is a caller error.
    let two = Draws::new(vec![
        ("re".into(), vec![0.5; 32]),
        ("im".into(), vec![0.5; 32]),
    ]);
    let r = run(
        Source::Core,
        "gaussian_noise",
        [2, 1, 4, 4],
        0.5,
        Data::Real(&x),
        &[],
        &two,
        1,
    );
    assert!(matches!(r, Err(Error::Value(m)) if m.contains("not used")));
    let short = Draws::new(vec![("rand".into(), vec![0.5; 3])]);
    let r = run(
        Source::Registry,
        "bias",
        [2, 1, 4, 4],
        0.5,
        Data::Real(&x),
        &[],
        &short,
        1,
    );
    assert!(matches!(r, Err(Error::Value(_))));
}

#[test]
fn validation_precedes_the_zero_shortcut() {
    let x = real(16);
    let d = Draws::default();
    for (name, key, v) in [
        ("adc_clipping", "depth", 1.5),
        ("receiver_gain_drift", "drift_max", -1.0),
        ("receiver_gain_drift", "step_max_db", f64::NAN),
    ] {
        let o = [(key.to_owned(), Opt::Num(v))];
        let r = run(
            Source::Registry,
            name,
            [1, 1, 4, 4],
            0.0,
            Data::Real(&x),
            &o,
            &d,
            1,
        );
        assert!(matches!(r, Err(Error::Value(_))), "{name}");
    }
}

#[test]
fn seeds_use_the_owner_scopes() {
    let want =
        |scope: &str| derive_seed(Item::Int(99), "degradation_axis", &[Item::Str(scope)]).unwrap();
    assert_eq!(
        axis_seed(Source::Registry, "rician", 99).unwrap(),
        want("rician")
    );
    assert_eq!(
        axis_seed(Source::Core, "gamma", 99).unwrap(),
        want("core_library/gamma")
    );
    assert_eq!(
        axis_seed(Source::Twin, "noise", 99).unwrap(),
        want("twin_native/noise")
    );
}

#[test]
fn zero_theta_returns_x_for_the_identity_ops() {
    let x = real(48);
    let d = Draws::default();
    for name in [
        "rician",
        "receiver_gain_drift",
        "adc_clipping",
        "adc_quantization",
    ] {
        let y = run(
            Source::Registry,
            name,
            [3, 1, 4, 4],
            0.0,
            Data::Real(&x),
            &[],
            &d,
            1,
        )
        .unwrap();
        let Data::Real(y) = y else { unreachable!() };
        assert_eq!(y, x.as_slice(), "{name}");
    }
}
