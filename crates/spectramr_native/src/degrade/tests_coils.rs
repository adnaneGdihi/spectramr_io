//! D50 `coil_dropout`: the dead set and lines against a scalar reference, nesting in θ, the
//! owner's option checks, and thread-count independence of `partial`.

use super::super::core::error::Error;
use super::super::core::meta::Meta;
use super::super::kernels::fft::{Conv, Dir, transform_threads};
use super::tests::run;
use super::*;

const SHAPE: [usize; 4] = [2, 4, 8, 6];
const PLANE: usize = 8 * 6;

fn x() -> Vec<C32> {
    (0..2 * 4 * PLANE)
        .map(|i| C32::new((i % 13) as f32 - 6.0, (i % 7) as f32 * 0.5 - 1.5))
        .collect()
}

fn opts(mode: &str) -> Vec<(String, Meta)> {
    vec![("mode".to_owned(), Meta::Str(mode.to_owned()))]
}

fn complex<'a>(d: Data<'a>) -> &'a [C32] {
    match d {
        Data::Complex(z) => z,
        Data::Real(_) => unreachable!(),
    }
}

/// Per `(sample, coil)` plane: all zero, bitwise `x`, or neither.
fn planes(out: &[C32], x: &[C32]) -> Vec<char> {
    out.chunks(PLANE)
        .zip(x.chunks(PLANE))
        .map(|(o, x)| {
            if o.iter().all(|v| v.re == 0.0 && v.im == 0.0) {
                '0'
            } else if o == x {
                'x'
            } else {
                '~'
            }
        })
        .collect()
}

// Sample 0 kills coils 2 then 0 (the smallest u), first line 3; sample 1 coils 2 then 1, line 0.
const U: [f32; 10] = [0.4, 0.9, 0.1, 0.7, 0.4, 0.8, 0.5, 0.3, 0.6, 0.0];

#[test]
fn full_zeroes_the_smallest_uniforms_coils_and_leaves_the_rest_bitwise() {
    let x = x();
    for (theta, want) in [(0.25, "xx0xxx0x"), (1.0, "0x0xx00x")] {
        let d = Draws::new(vec![("rand".into(), U.to_vec())]);
        let o = run(
            Source::Registry,
            "coil_dropout",
            SHAPE,
            theta,
            Data::Complex(&x),
            &opts("full"),
            &d,
            2,
        )
        .unwrap();
        assert_eq!(
            planes(complex(o), &x).iter().collect::<String>(),
            want,
            "θ {theta}"
        );
    }
}

#[test]
fn partial_zeroes_the_dead_coils_lines_from_the_first_on() {
    let x = x();
    let d = Draws::new(vec![("rand".into(), U.to_vec())]);
    let o = run(
        Source::Registry,
        "coil_dropout",
        SHAPE,
        0.25,
        Data::Complex(&x),
        &opts("partial"),
        &d,
        2,
    )
    .unwrap();
    let o = complex(o);
    assert_eq!(planes(o, &x).iter().collect::<String>(), "xx~xxx0x");
    // Sample 0: first = floor(0.4 * 8) = 3; sample 1: floor(0.0 * 8) = 0, every line.
    for (plane, first) in [(2, 3), (6, 0)] {
        let mut k = o[plane * PLANE..(plane + 1) * PLANE].to_vec();
        let mut want = x[plane * PLANE..(plane + 1) * PLANE].to_vec();
        for buf in [&mut k, &mut want] {
            transform_threads(
                None,
                buf,
                &[1, 8, 6],
                &[1, 2],
                Dir::Forward,
                Conv::Centred,
                1,
            )
            .unwrap();
        }
        for (i, (a, b)) in k.iter().zip(&want).enumerate() {
            let expect = if i / 6 >= first {
                C32::new(0.0, 0.0)
            } else {
                *b
            };
            assert!(
                crate::kernels::math::exact::cabs(a - expect) < 1e-4,
                "plane {plane} index {i}: {a} vs {expect}"
            );
        }
    }
}

#[test]
fn native_dead_coils_are_nested_in_theta() {
    let x = x();
    let shape = [2, 8, 8, 6];
    let xx: Vec<C32> = x.iter().chain(&x).copied().collect();
    let d = Draws::default();
    let mut prev = vec![false; 16];
    for theta in [0.2, 0.5, 0.8, 1.0] {
        let o = run(
            Source::Registry,
            "coil_dropout",
            shape,
            theta,
            Data::Complex(&xx),
            &opts("full"),
            &d,
            3,
        )
        .unwrap();
        let dead: Vec<bool> = planes(complex(o), &xx).iter().map(|&p| p == '0').collect();
        assert!(prev.iter().zip(&dead).all(|(&a, &b)| !a || b), "θ {theta}");
        let n = (theta * 0.5 * 8.0 - 1e-9_f64).ceil() as usize;
        assert_eq!(dead.iter().filter(|&&v| v).count(), 2 * n.min(4));
        prev = dead;
    }
}

#[test]
fn partial_does_not_depend_on_the_thread_count() {
    let x = x();
    let d = Draws::default();
    let one = complex(
        run(
            Source::Registry,
            "coil_dropout",
            SHAPE,
            0.9,
            Data::Complex(&x),
            &opts("partial"),
            &d,
            1,
        )
        .unwrap(),
    );
    for t in [2, 5] {
        let o = complex(
            run(
                Source::Registry,
                "coil_dropout",
                SHAPE,
                0.9,
                Data::Complex(&x),
                &opts("partial"),
                &d,
                t,
            )
            .unwrap(),
        );
        assert!(
            one.iter()
                .zip(o)
                .all(|(a, b)| a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits())
        );
    }
}

#[test]
fn options_are_checked_as_the_owner_checks_them_before_the_zero_shortcut() {
    let x = x();
    let d = Draws::default();
    let bad = |o: Vec<(String, Meta)>| {
        run(
            Source::Registry,
            "coil_dropout",
            SHAPE,
            0.0,
            Data::Complex(&x),
            &o,
            &d,
            1,
        )
        .err()
        .unwrap()
    };
    let value = |e: Error, has: &str| matches!(&e, Error::Value(m) if m.contains(has));
    assert!(value(bad(opts("half")), "mode must be one of"));
    assert!(value(
        bad(vec![("n_coils".into(), Meta::Float(3.0))]),
        "declares n_coils=3"
    ));
    assert!(value(
        bad(vec![("max_fraction".into(), Meta::Float(0.6))]),
        "<= 0.5"
    ));
    assert!(value(
        bad(vec![("max_fraction".into(), Meta::Float(0.0))]),
        "finite number > 0"
    ));
    assert!(matches!(
        bad(vec![("mode".into(), Meta::Float(1.0))]),
        Error::Type(_)
    ));
    let ok = vec![
        ("n_coils".into(), Meta::None),
        ("max_fraction".into(), Meta::Float(0.5)),
    ];
    let o = run(
        Source::Registry,
        "coil_dropout",
        SHAPE,
        0.0,
        Data::Complex(&x),
        &ok,
        &d,
        1,
    )
    .unwrap();
    assert_eq!(complex(o), &x[..]);
    let one = run(
        Source::Registry,
        "coil_dropout",
        [2, 1, 8, 6],
        0.5,
        Data::Complex(&x[..96]),
        &[],
        &d,
        1,
    );
    assert!(matches!(one, Err(Error::Value(m)) if m.contains("requires input multicoil")));
}
