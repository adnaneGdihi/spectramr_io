//! The extremum path of `percentile_numpy` against the select it replaces at percentiles 0 and
//! 100, bitwise on every case of `tests_ends`, and planted variants (one ulp, a NaN skipped, a NaN
//! of another payload, a zero of the other sign, the range guard dropped) that the comparison
//! must turn red.

use super::super::math::Real;
use super::order::Ordered;
use super::quantile::{percentile_ends, percentile_select};
use super::tests_ends::{SETS, bits, cases, index, lerp};
use super::{min_max_by, percentile_numpy};

/// The first case where `f` answers and differs in any bit from the select; `answered` counts
/// the cases `f` took.
fn divergence<T: Real + Ordered>(
    xs: &[Vec<T>],
    f: impl Fn(&[T], &[f64], &mut [f64]) -> bool,
    answered: &mut usize,
) -> Option<String> {
    for x in xs {
        for ps in SETS {
            let mut want = vec![0.0; ps.len()];
            percentile_select(x, ps, &mut want);
            let mut got = vec![f64::from_bits(0x7ff0_dead_0000_0001); ps.len()];
            if f(x, ps, &mut got) {
                *answered += 1;
                if bits(&got) != bits(&want) {
                    return Some(format!("n={} {ps:?}: {got:?} vs {want:?}", x.len()));
                }
            }
        }
    }
    None
}

fn f32s() -> Vec<Vec<f32>> {
    cases(f64::from(f32::MAX), 1e-40)
}

fn f64s() -> Vec<Vec<f64>> {
    cases(f64::MAX, 1e-310)
}

#[test]
fn the_extremum_path_is_bitwise_the_select_and_answers_every_finite_range() {
    let (mut a32, mut a64) = (0, 0);
    assert_eq!(divergence(&f32s(), percentile_ends, &mut a32), None);
    assert_eq!(divergence(&f64s(), percentile_ends, &mut a64), None);
    assert!(a32 > 250 && a64 > 250, "answered {a32} / {a64}");
}

#[test]
fn percentile_numpy_dispatches_and_matches_the_select_on_mixed_percentiles() {
    for x in f32s() {
        for ps in [
            &[0.0, 50.0][..],
            &[0.5, 99.5],
            &[100.0, 99.0],
            &[0.0, 100.0],
        ] {
            let (mut got, mut want) = (vec![0.0; ps.len()], vec![0.0; ps.len()]);
            percentile_numpy(&x, ps, &mut got).unwrap();
            percentile_select(&x, ps, &mut want);
            assert_eq!(bits(&got), bits(&want), "n={} {ps:?}", x.len());
        }
    }
}

fn has_nan<T: Ordered>(x: &[T]) -> bool {
    x.iter().any(|v| Ordered::is_nan(*v))
}

/// The extremum rule with the finite-range guard dropped (rank 1 read as the minimum always).
fn unguarded<T: Real + Ordered>(x: &[T], ps: &[f64], out: &mut [f64]) -> bool {
    if has_nan(x) || !ps.iter().all(|&p| p == 0.0 || p == 100.0) {
        return false;
    }
    let (lo, hi) = min_max_by(x, |v| v).unwrap();
    let at = |k: usize| if k == x.len() - 1 { hi } else { lo };
    for (o, &p) in out.iter_mut().zip(ps) {
        let (i, j, t) = index(x.len(), p);
        *o = lerp(at(i), at(j), t);
    }
    true
}

fn planted_is_red<T: Real + Ordered>(xs: &[Vec<T>]) {
    let mut n = 0;
    let one_ulp = |x: &[T], ps: &[f64], o: &mut [f64]| {
        percentile_ends(x, ps, o) && {
            o[0] = f64::from_bits(o[0].to_bits() + 1);
            true
        }
    };
    let nan_skipped = |x: &[T], ps: &[f64], o: &mut [f64]| {
        let kept: Vec<T> = x.iter().copied().filter(|v| !Ordered::is_nan(*v)).collect();
        has_nan(x) && !kept.is_empty() && percentile_ends(&kept, ps, o)
    };
    let other_nan = |x: &[T], _: &[f64], o: &mut [f64]| {
        has_nan(x) && {
            o.fill(-f64::NAN);
            true
        }
    };
    let other_zero = |x: &[T], ps: &[f64], o: &mut [f64]| {
        percentile_ends(x, ps, o) && {
            o.iter_mut().filter(|v| **v == 0.0).for_each(|v| *v = -*v);
            true
        }
    };
    assert!(divergence(xs, one_ulp, &mut n).is_some(), "one ulp");
    assert!(divergence(xs, nan_skipped, &mut n).is_some(), "NaN skipped");
    assert!(divergence(xs, other_nan, &mut n).is_some(), "NaN payload");
    assert!(divergence(xs, other_zero, &mut n).is_some(), "zero sign");
    assert!(divergence(xs, unguarded, &mut n).is_some(), "range guard");
}

#[test]
fn planted_differences_turn_the_comparison_red() {
    planted_is_red(&f32s());
    planted_is_red(&f64s());
}
