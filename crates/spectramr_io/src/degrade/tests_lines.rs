//! The per-line multiplier against a scalar loop, and the line ops' θ = 0 and option rules.

use super::super::core::error::Error;
use super::super::core::meta::Meta;
use super::kspace::{Mul, Per, scale};
use super::tests::run;
use super::*;

fn z(n: usize) -> Vec<C32> {
    (0..n)
        .map(|i| C32::new((i % 11) as f32 - 5.0, (i % 5) as f32 * 0.7 - 1.0))
        .collect()
}

#[test]
fn scale_lines_is_the_scalar_broadcast_at_every_thread_count() {
    let shape = [3, 2, 5, 4];
    let k = z(3 * 2 * 5 * 4);
    for per in [1, 3] {
        let real: Vec<f32> = (0..per * 5).map(|i| i as f32 * 0.5 - 1.0).collect();
        let cplx: Vec<C32> = real.iter().map(|&r| C32::new(r, 1.0 - r)).collect();
        for m in [Mul::Real(&real), Mul::Complex(&cplx)] {
            let mut want = k.clone();
            for (i, v) in want.iter_mut().enumerate() {
                let j = if per == 3 { i / 40 * 5 } else { 0 } + i / 4 % 5;
                *v = match m {
                    Mul::Real(r) => C32::new(v.re * r[j] - v.im * 0.0, v.re * 0.0 + v.im * r[j]),
                    Mul::Complex(c) => *v * c[j],
                };
            }
            for t in [1, 2, 7] {
                let mut got = k.clone();
                scale(&mut got, shape, m, Per::Line, t).unwrap();
                assert_eq!(got, want, "per {per} threads {t}");
            }
        }
    }
    let mut k = z(8);
    let bad = scale(&mut k, [1, 1, 2, 4], Mul::Real(&[1.0; 3]), Per::Line, 1);
    assert!(matches!(bad, Err(Error::Value(_))));
}

#[test]
fn line_ops_return_x_where_their_multiplier_is_one() {
    let x = z(2 * 2 * 8 * 6);
    let d = Draws::default();
    for (name, theta) in [
        ("nyquist_ghost", 0.0),
        ("partial_fourier", 0.0),
        ("partial_fourier", 0.01),
    ] {
        let o = run(
            Source::Registry,
            name,
            [2, 2, 8, 6],
            theta,
            Data::Complex(&x),
            &[],
            &d,
            2,
        )
        .unwrap();
        assert!(
            matches!(o, Data::Complex(y) if y == &x[..]),
            "{name} {theta}"
        );
    }
}

#[test]
fn line_op_options_are_the_loaders() {
    let x = z(2 * 2 * 8 * 6);
    let d = Draws::default();
    let go = |name: &str, theta: f64, o: &[(String, Meta)], d: &Draws| {
        run(
            Source::Registry,
            name,
            [2, 2, 8, 6],
            theta,
            Data::Complex(&x),
            o,
            d,
            1,
        )
    };
    let axis = |a: &str| [("axis".to_owned(), Meta::Str(a.into()))];
    assert!(matches!(
        go("partial_fourier", 0.0, &axis("kz"), &d),
        Err(Error::Value(m)) if m.contains("'kz'")
    ));
    // `ky` is the default; `kx` cuts columns instead.
    let data = |o: &[(String, Meta)]| match go("partial_fourier", 1.0, o, &d).unwrap() {
        Data::Complex(y) => y.to_vec(),
        _ => unreachable!(),
    };
    assert_eq!(data(&axis("ky")), data(&[]));
    assert_ne!(data(&axis("kx")), data(&[]));
    let nan = [("min_fraction".to_owned(), Meta::Float(f64::NAN))];
    assert!(
        matches!(go("partial_fourier", 0.5, &nan, &d), Err(Error::Value(m)) if m.contains("NaN"))
    );
    let o = go("cartesian_undersamp", 0.0, &[], &d).unwrap();
    assert!(matches!(o, Data::Complex(y) if y == &x[..]));
    // H = 8, R = 8: n_center = min(max(1, int(0.64)), max(1, round(1))) = 1, outer pool of 7.
    let short = Draws::new(vec![("perm".into(), vec![0.0, 1.0, 2.0])]);
    assert!(matches!(
        go("cartesian_undersamp", 1.0, &[], &short),
        Err(Error::Value(_))
    ));
    let twice = Draws::new(vec![(
        "perm".into(),
        vec![0.0, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )]);
    assert!(matches!(
        go("cartesian_undersamp", 1.0, &[], &twice),
        Err(Error::Value(_))
    ));
    let ok = Draws::new(vec![(
        "perm".into(),
        vec![6.0, 0.0, 2.0, 3.0, 4.0, 5.0, 1.0],
    )]);
    go("cartesian_undersamp", 1.0, &[], &ok).unwrap();
}

#[test]
fn scale_per_point_is_the_scalar_broadcast_at_every_thread_count() {
    let shape = [3, 2, 5, 4];
    let k = z(3 * 2 * 5 * 4);
    for per in [1, 3] {
        let real: Vec<f32> = (0..per * 20).map(|i| i as f32 * 0.25 - 2.0).collect();
        let mut want = k.clone();
        for (i, v) in want.iter_mut().enumerate() {
            let j = if per == 3 { i / 40 * 20 } else { 0 } + i % 20;
            *v = C32::new(v.re * real[j] - v.im * 0.0, v.re * 0.0 + v.im * real[j]);
        }
        for t in [1, 2, 7] {
            let mut got = k.clone();
            scale(&mut got, shape, Mul::Real(&real), Per::Point, t).unwrap();
            assert_eq!(got, want, "per {per} threads {t}");
        }
    }
}
