//! The one extremum rule (`min_max_by_threads`) against the rules it replaced: `reduce`'s float64
//! pick (NaN wins, first of equal values wins) and the old `Fill for F16` loop. Results must be
//! bitwise equal except that a NaN result may carry another payload.

use super::super::super::core::half::F16;
use super::super::super::core::scoped_par::PAR_MIN_BYTES;
use super::min_max_by_threads;

/// `reduce::extreme` before the consolidation.
fn old_reduce(x: &[f64], want_max: bool) -> f64 {
    let pick = |a: f64, b: f64| {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else if (b > a) == want_max && b != a {
            b
        } else {
            a
        }
    };
    x.iter().skip(1).fold(x[0], |a, &v| pick(a, v))
}

/// `Fill for F16::stat` before the consolidation.
fn old_f16(x: &[F16], want_max: bool) -> F16 {
    let mut best: Option<F16> = None;
    for &v in x {
        if v.is_nan() {
            return v;
        }
        best = Some(match best {
            Some(b) if (v.to_f32() > b.to_f32()) != want_max || v.to_f32() == b.to_f32() => b,
            _ => v,
        });
    }
    best.unwrap()
}

fn same(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
}

/// Inputs long enough to run on several threads, with the special values at run boundaries.
fn cases() -> Vec<Vec<f64>> {
    let n = PAR_MIN_BYTES / 4 * 5 + 7;
    let base: Vec<f64> = (0..n)
        .map(|i| ((i * 7919) % 1000) as f64 / 10.0 - 50.0)
        .collect();
    let mut out = vec![
        vec![0.0, -0.0],
        vec![-0.0, 0.0],
        vec![f64::INFINITY, -f64::INFINITY],
    ];
    for (at, v) in [
        (0, f64::NAN),
        (n / 5, f64::NAN),
        (n - 1, f64::NAN),
        (n / 2, f64::INFINITY),
        (n / 3, f64::NEG_INFINITY),
    ] {
        let mut x = base.clone();
        x[at] = v;
        out.push(x);
    }
    let mut zeros = vec![0.0; n];
    zeros[n / 5] = -0.0;
    out.push(zeros.clone());
    zeros[0] = -0.0;
    out.push(zeros);
    let mut two_nans = base;
    two_nans[n / 4] = f64::from_bits(f64::NAN.to_bits() | 1);
    two_nans[n / 2] = -f64::NAN;
    out.push(two_nans);
    out
}

#[test]
fn the_rule_matches_the_float_reduce_it_replaced() {
    for x in cases() {
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        for threads in [1, 2, 3, 8] {
            let (lo, hi) = min_max_by_threads(&x, threads, |v| v).unwrap();
            assert!(same(lo, old_reduce(&x, false)) && same(hi, old_reduce(&x, true)));
            let (lo, hi) = min_max_by_threads(&x32, threads, |v: f32| v as f64).unwrap();
            let x64: Vec<f64> = x32.iter().map(|&v| v as f64).collect();
            assert!(same(lo as f64, old_reduce(&x64, false)));
            assert!(same(hi as f64, old_reduce(&x64, true)));
            if x.iter().any(|v| v.is_nan()) {
                let first = *x.iter().find(|v| v.is_nan()).unwrap();
                assert_eq!(lo.to_bits(), (first as f32).to_bits(), "the first NaN wins");
            }
        }
    }
}

#[test]
fn the_rule_matches_the_half_fill_it_replaced() {
    for x in cases() {
        let h: Vec<F16> = x.iter().map(|&v| F16::from_f64(v)).collect();
        for threads in [1, 3, 8] {
            let (lo, hi) = min_max_by_threads(&h, threads, F16::to_f32).unwrap();
            for (got, want) in [(lo, old_f16(&h, false)), (hi, old_f16(&h, true))] {
                assert_eq!(got, want);
            }
        }
    }
}

/// Every length around the lane width, on few distinct magnitudes, so ties and signed zeros are
/// everywhere; the key drops the sign, so the first element of a tie shows in the result.
#[test]
fn the_first_of_equal_extrema_wins_at_every_length() {
    for n in 1..150usize {
        let x: Vec<f32> = (0..n)
            .map(|i| [0.0, -0.0, 2.0, -2.0, 1.0][(i * i + n) % 5])
            .collect();
        let (mut lo, mut hi) = (x[0], x[0]);
        for &v in &x {
            if v.abs() < lo.abs() {
                lo = v;
            }
            if v.abs() > hi.abs() {
                hi = v;
            }
        }
        let got = min_max_by_threads(&x, 1, |v: f32| v.abs()).unwrap();
        assert_eq!(
            (got.0.to_bits(), got.1.to_bits()),
            (lo.to_bits(), hi.to_bits()),
            "{n}"
        );
    }
}
