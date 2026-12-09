//! D64 `gfactor_noise` and D65 `pi_residual_aliasing`: the owner's option checks, the draw scope,
//! thread-count independence and the structure of the result. Against the owner's numbers:
//! `native/tests/test_degrade_sense.py`.

use super::super::core::error::Error;
use super::super::core::meta::Meta;
use super::inputs::{Input, Values};
use super::*;

const SHAPE: [usize; 4] = [3, 4, 16, 6];

fn x() -> Vec<C32> {
    (0..SHAPE.iter().product::<usize>())
        .map(|i| C32::new((i % 13) as f32 - 6.0, (i % 7) as f32 * 0.5 - 1.5))
        .collect()
}

fn uniform(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 37 % 101) as f32) / 101.0).collect()
}

fn voxel() -> Input {
    Input {
        name: "voxel_mm".into(),
        shape: vec![],
        values: Values::None,
    }
}

fn call(name: &str, theta: f64, seed: Option<i128>, threads: usize) -> Call<'_> {
    Call {
        source: Source::Registry,
        name,
        shape: SHAPE,
        theta,
        master_seed: seed,
        threads,
        pool: None,
        chain: &[],
    }
}

fn go(
    name: &str,
    theta: f64,
    opts: &[(&str, Meta)],
    extra: Vec<Input>,
    threads: usize,
) -> Result<Vec<C32>> {
    let (x, mut out) = (x(), vec![C32::new(0.0, 0.0); x().len()]);
    let opts: Vec<(String, Meta)> = opts
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect();
    let inputs = Inputs::new([vec![voxel()], extra].concat())?;
    let c = call(name, theta, Some(5), threads);
    apply(
        &c,
        Data::Complex(&x),
        DataMut::Complex(&mut out),
        &opts,
        &Draws::default(),
        &inputs,
    )?;
    Ok(out)
}

fn accel(a: f64, b: f64) -> (&'static str, Meta) {
    (
        "acceleration",
        Meta::Tuple(vec![Meta::Float(a), Meta::Float(b)]),
    )
}

#[test]
fn native_draws_are_the_same_bytes_at_any_thread_count_and_change_the_input() {
    for name in ["gfactor_noise", "pi_residual_aliasing"] {
        let a = go(name, 0.7, &[], vec![], 1).unwrap();
        assert_eq!(a, go(name, 0.7, &[], vec![], 4).unwrap(), "{name}");
        assert_ne!(a, x(), "{name}");
        assert!(
            a.iter().all(|z| z.re.is_finite() && z.im.is_finite()),
            "{name}"
        );
    }
}

#[test]
fn theta_zero_returns_the_input_after_the_option_checks() {
    for name in ["gfactor_noise", "pi_residual_aliasing"] {
        let r = go(name, 0.0, &[accel(2.5, 1.0)], vec![], 1).unwrap();
        assert_eq!(r, x(), "{name}");
    }
    let bad = [("sigma_max", Meta::Float(-1.0))];
    assert!(
        matches!(go("gfactor_noise", 0.0, &bad, vec![], 1), Err(Error::Value(m)) if m.contains("sigma_max must be >= 0"))
    );
    let bad = [("eps_max", Meta::Float(-1.0))];
    assert!(
        matches!(go("pi_residual_aliasing", 0.5, &bad, vec![], 1), Err(Error::Value(m)) if m.contains("eps_max must be >= 0"))
    );
}

#[test]
fn the_acceleration_checks_are_the_owners() {
    let value = |opts: &[(&str, Meta)], want: &str| match go("gfactor_noise", 0.5, opts, vec![], 1)
    {
        Err(Error::Value(m)) => assert!(m.contains(want), "{m}"),
        other => panic!("{other:?}"),
    };
    value(
        &[accel(2.5, 1.0)],
        "must be a whole number >= 1 to alias the FOV; got 2.5",
    );
    value(&[accel(0.0, 1.0)], "got 0.0");
    value(
        &[accel(2.0, 2.0)],
        "a 2-D slice has no slice/kz acceleration; got R_slice = 2",
    );
    value(
        &[accel(4.0, 1.0), ("n_coils", Meta::Int(3))],
        "needs at least 4 coils; got 3",
    );
    value(
        &[("caipi_shift", Meta::Float(1.0))],
        "caipi_shift must be an integer >= 0; got 1.0",
    );
    value(&[("caipi_shift", Meta::Int(-1))], "got -1");
    assert!(matches!(
        go(
            "gfactor_noise",
            0.5,
            &[("acceleration", Meta::Float(2.0))],
            vec![],
            1
        ),
        Err(Error::Type(_))
    ));
    assert!(matches!(
        go(
            "gfactor_noise",
            0.5,
            &[("nope", Meta::Float(1.0))],
            vec![],
            1
        ),
        Err(Error::Type(_))
    ));
}

#[test]
fn a_coil_count_too_large_to_size_is_refused_by_name() {
    // i64::MAX overflows `coils * 8`; 2^60 does not, but its draw exceeds isize::MAX bytes.
    let huge = [
        (Meta::Int(i64::MAX), "n_coils = 9223372036854775807"),
        (Meta::Float(1e30), "n_coils = 18446744073709551615"),
        (Meta::Int(1 << 60), "n_coils = 1152921504606846976"),
    ];
    for (n, want) in huge {
        match go("gfactor_noise", 0.5, &[("n_coils", n)], vec![], 1) {
            Err(Error::Value(m)) => {
                assert!(m.contains(want) && m.contains("too large to size"), "{m}")
            }
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(super::sense::csm_len("d", 4, (16, 6)).unwrap(), 32);
    let d = Draws::new(vec![("csm".into(), uniform(5))]);
    let r = super::draws::Src::new(
        &d,
        None,
        "csm",
        super::draws::Kind::Uniform,
        usize::MAX,
        2,
        0,
        0,
    );
    assert!(matches!(r, Err(Error::Value(m)) if m.contains(&format!("needs {} x 2", usize::MAX))));
}

#[test]
fn maps_and_covariance_shapes_are_checked_by_name() {
    let bad = Input {
        name: "coil_maps".into(),
        shape: vec![1, 4, 16, 5],
        values: Values::Real(vec![0.0; 4 * 16 * 5]),
    };
    match go("pi_residual_aliasing", 0.5, &[], vec![bad], 1) {
        Err(Error::Value(m)) => assert!(
            m.contains("coil_maps must be (1|B, 4, [1,] 16, 6); got (1, 4, 1, 16, 5)"),
            "{m}"
        ),
        other => panic!("{other:?}"),
    }
    let cov = Input {
        name: "coil_covariance".into(),
        shape: vec![3, 3],
        values: Values::Real(vec![1.0; 9]),
    };
    match go("pi_residual_aliasing", 0.5, &[], vec![cov], 1) {
        Err(Error::Value(m)) => assert!(
            m.contains("coil_covariance must be 4 x 4; got (3, 3)"),
            "{m}"
        ),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_draw_outside_a_scope_and_a_single_coil_raise() {
    let x = x();
    let mut out = vec![C32::new(0.0, 0.0); x.len()];
    let inputs = Inputs::new(vec![voxel()]).unwrap();
    let c = call("gfactor_noise", 0.5, None, 1);
    let r = apply(
        &c,
        Data::Complex(&x),
        DataMut::Complex(&mut out),
        &[],
        &Draws::default(),
        &inputs,
    );
    assert!(matches!(r, Err(Error::Value(m)) if m.contains("needs a master seed")));
    let one = vec![C32::new(1.0, 0.0); 16 * 6];
    let mut o = vec![C32::new(0.0, 0.0); 16 * 6];
    let c = Call {
        shape: [1, 1, 16, 6],
        ..call("pi_residual_aliasing", 0.5, Some(1), 1)
    };
    let r = apply(
        &c,
        Data::Complex(&one),
        DataMut::Complex(&mut o),
        &[],
        &Draws::default(),
        &inputs,
    );
    assert!(matches!(r, Err(Error::Value(m)) if m.contains("requires input multicoil")));
}

#[test]
fn injected_draws_are_checked_for_length_and_use() {
    let n = SHAPE[1] * SHAPE[2] * SHAPE[3];
    let x = x();
    let mut out = vec![C32::new(0.0, 0.0); x.len()];
    let inputs = Inputs::new(vec![voxel()]).unwrap();
    let d = Draws::new(vec![
        ("csm".into(), uniform(SHAPE[0] * 8 * 8)),
        ("re".into(), uniform(SHAPE[0] * n)),
        ("im".into(), uniform(SHAPE[0] * n)),
    ]);
    apply(
        &call("gfactor_noise", 0.5, Some(1), 2),
        Data::Complex(&x),
        DataMut::Complex(&mut out),
        &[],
        &d,
        &inputs,
    )
    .unwrap();
    let short = Draws::new(vec![("csm".into(), uniform(5))]);
    let r = apply(
        &call("gfactor_noise", 0.5, Some(1), 2),
        Data::Complex(&x),
        DataMut::Complex(&mut out),
        &[],
        &short,
        &inputs,
    );
    assert!(matches!(r, Err(Error::Value(m)) if m.contains("draw \"csm\" has 5 values")));
    let extra = Draws::new(vec![("eps".into(), uniform(5))]);
    let r = apply(
        &call("gfactor_noise", 0.5, Some(1), 2),
        Data::Complex(&x),
        DataMut::Complex(&mut out),
        &[],
        &extra,
        &inputs,
    );
    assert!(matches!(r, Err(Error::Value(m)) if m.contains("unknown draw \"eps\"")));
}
