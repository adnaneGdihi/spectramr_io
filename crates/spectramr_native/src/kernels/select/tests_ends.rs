//! `np.percentile` at 0 and 100 against the extrema, characterised on the select: the result is
//! numpy's lerp over the sorted ranks, and stays bitwise the same with rank 1 replaced by the
//! minimum whenever `max - min` is finite in the dtype; the select's ranks 0 and `n - 1` are
//! `min_max_by`'s up to the sign of a tied zero.

use super::super::math::Real;
use super::order::{Ordered, cmp, stats_of};
use super::{min_max_by, percentile_numpy};

pub(super) const SETS: [&[f64]; 5] = [
    &[0.0, 100.0],
    &[100.0, 0.0],
    &[0.0],
    &[100.0],
    &[-0.0, 100.0, 0.0],
];

/// numpy's `_get_indexes`: `(prev, next, t)` for percentile `p` of `n` values.
pub(super) fn index(n: usize, p: f64) -> (usize, usize, f64) {
    let last = (n - 1) as f64;
    let virt = last * (p / 100.0);
    if virt >= last {
        (n - 1, n - 1, virt + 1.0)
    } else if virt < 0.0 {
        (0, 0, virt)
    } else {
        let f = virt.floor();
        (f as usize, f as usize + 1, virt - f)
    }
}

/// numpy's `_lerp` with the difference taken in the dtype.
pub(super) fn lerp<T: Real>(a: T, b: T, t: f64) -> f64 {
    let diff = (b - a).to_f64();
    if t >= 0.5 {
        b.to_f64() - diff * (1.0 - t)
    } else {
        a.to_f64() + diff * t
    }
}

fn sorted_ref<T: Real + Ordered>(x: &[T], ps: &[f64]) -> Vec<f64> {
    if x.iter().any(|v| Ordered::is_nan(*v)) {
        return vec![f64::NAN; ps.len()];
    }
    let mut s = x.to_vec();
    s.sort_by(|a, b| cmp(*a, *b));
    ps.iter()
        .map(|&p| {
            let (i, j, t) = index(x.len(), p);
            lerp(s[i], s[j], t)
        })
        .collect()
}

/// The percentiles from `min_max_by` alone (rank 1 read as the minimum); `None` on NaN or a range
/// that is not finite in the dtype.
fn extrema_ref<T: Real + Ordered>(x: &[T], ps: &[f64]) -> Option<Vec<f64>> {
    let (lo, hi) = min_max_by(x, |v| v)?;
    if !(hi - lo).to_f64().is_finite() {
        return None;
    }
    let at = |k: usize| if k == x.len() - 1 { hi } else { lo };
    Some(
        ps.iter()
            .map(|&p| {
                let (i, j, t) = index(x.len(), p);
                lerp(at(i), at(j), t)
            })
            .collect(),
    )
}

pub(super) fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn noise(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * 100.0
        })
        .collect()
}

/// Short edge cases and long inputs (past the 4096-element select and the 16-bit histogram) with
/// zeros of both signs, infinities, NaN payloads, ties, denormals and an overflowing range.
pub(super) fn cases<T: Real>(big: f64, tiny: f64) -> Vec<Vec<T>> {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let nan2 = f64::from_bits(0xfff8_0000_0000_0123);
    let mut out: Vec<Vec<f64>> = vec![
        vec![1.5],
        vec![-0.0],
        vec![0.0],
        vec![inf],
        vec![-inf],
        vec![nan],
        vec![0.0, -0.0],
        vec![-0.0, 0.0],
        vec![1.0, inf],
        vec![-inf, 1.0],
        vec![-inf, inf],
        vec![inf, inf],
        vec![-inf, -inf],
        vec![big, -big],
        vec![-big, big, big],
        vec![0.0, -1.0, -0.0],
        vec![-0.0, 1.0, 0.0],
        vec![-0.0, -0.0, 0.0],
        vec![2.0, nan2, -1.0],
        vec![tiny, -tiny, 0.0, -0.0],
    ];
    for (k, n) in [3usize, 4, 4096, 4097, 70_001].into_iter().enumerate() {
        let base = noise(n, 0x9e37_79b9 + k as u64);
        let ends = [0, n / 2, n - 1];
        let mut put = |edits: &[(usize, f64)]| {
            let mut x = base.clone();
            for &(i, v) in edits {
                x[i] = v;
            }
            out.push(x);
        };
        put(&[]);
        for &i in &ends {
            let j = (i + 1) % n;
            put(&[(i, -1e3), (j, -1e3)]);
            put(&[(i, 1e3), (j, 1e3)]);
            put(&[(i, nan)]);
            put(&[(i, nan2), (j, nan)]);
            put(&[(i, inf)]);
            put(&[(i, -inf)]);
            put(&[(i, big), (j, -big)]);
        }
        let neg: Vec<f64> = base.iter().map(|v| -v.abs() - 1.0).collect();
        let pos: Vec<f64> = base.iter().map(|v| v.abs() + 1.0).collect();
        for &i in &ends {
            let j = (i + n / 3 + 1) % n;
            for (a, b) in [(0.0, -0.0), (-0.0, 0.0)] {
                let (mut lo, mut hi) = (pos.clone(), neg.clone());
                (lo[i], lo[j], hi[i], hi[j]) = (a, b, a, b);
                out.push(lo);
                out.push(hi);
            }
        }
        out.push(vec![-0.0; n]);
        out.push(
            (0..n)
                .map(|i| if i % 3 == 0 { 0.0 } else { -0.0 })
                .collect(),
        );
        out.push((0..n).map(|i| [tiny, -tiny, 0.0, -0.0][i % 4]).collect());
        out.push(base.iter().map(|v| 1.0 + v * 1e-9).collect());
    }
    out.into_iter()
        .map(|x| x.into_iter().map(T::from_f64).collect())
        .collect()
}

fn each_case(f: impl Fn(&str, &[f32]), g: impl Fn(&str, &[f64])) {
    for x in cases::<f32>(f64::from(f32::MAX), 1e-40) {
        f("f32", &x);
    }
    for x in cases::<f64>(f64::MAX, 1e-310) {
        g("f64", &x);
    }
}

fn select_is_sorted_lerp<T: Real + Ordered>(dt: &str, x: &[T]) {
    for ps in SETS {
        let mut got = vec![0.0; ps.len()];
        percentile_numpy(x, ps, &mut got).unwrap();
        assert_eq!(
            bits(&got),
            bits(&sorted_ref(x, ps)),
            "{dt} n={} {ps:?}",
            x.len()
        );
    }
}

fn select_is_extrema_lerp<T: Real + Ordered>(x: &[T]) -> bool {
    let mut covered = false;
    for ps in SETS {
        if let Some(want) = extrema_ref(x, ps) {
            let mut got = vec![0.0; ps.len()];
            percentile_numpy(x, ps, &mut got).unwrap();
            assert_eq!(bits(&got), bits(&want), "n={} {ps:?}", x.len());
            covered = true;
        }
    }
    covered
}

#[test]
fn percentiles_0_and_100_are_numpy_lerp_over_the_sorted_ranks() {
    each_case(select_is_sorted_lerp::<f32>, select_is_sorted_lerp::<f64>);
}

#[test]
fn rank_1_does_not_move_percentile_0_once_the_range_is_finite() {
    let (mut yes, mut no) = (0, 0);
    let mut tally = |c: bool| if c { yes += 1 } else { no += 1 };
    for x in cases::<f32>(f64::from(f32::MAX), 1e-40) {
        tally(select_is_extrema_lerp(&x));
    }
    for x in cases::<f64>(f64::MAX, 1e-310) {
        tally(select_is_extrema_lerp(&x));
    }
    // Both branches are exercised: the extremum rule and the cases it must leave to the select.
    assert!(yes > 50 && no > 20, "covered {yes}, declined {no}");
}

/// Ranks 0 and `n - 1` of the select against `min_max_by` (NaN-free inputs; the percentile maps
/// any NaN to NaN before either runs): equal in order always, and the bits differ only where a
/// `-0.0` ties a `0.0`. Returns the lengths at which the sign differed.
fn select_ranks_vs_extrema<T: Real + Ordered>(x: &[T], zero_bits: fn(T) -> bool) -> Option<usize> {
    if x.iter().any(|v| Ordered::is_nan(*v)) {
        return None;
    }
    let n = x.len();
    let mut s = [x[0]; 2];
    let ranks: &[usize] = if n == 1 { &[0] } else { &[0, n - 1] };
    stats_of(x, ranks, &mut s[..ranks.len()]);
    if n == 1 {
        s[1] = s[0];
    }
    let (lo, hi) = min_max_by(x, |v| v).unwrap();
    let mut differs = false;
    for (a, b) in [(s[0], lo), (s[1], hi)] {
        assert_eq!(cmp(a, b), std::cmp::Ordering::Equal, "n={n}");
        if !zero_bits(a) || !zero_bits(b) {
            assert!(a.to_f64().to_bits() == b.to_f64().to_bits(), "n={n}");
        } else if a.to_f64().to_bits() != b.to_f64().to_bits() {
            differs = true;
        }
    }
    differs.then_some(n)
}

#[test]
fn select_ranks_0_and_last_are_the_extrema_up_to_a_tied_zero_sign() {
    let mut signs = Vec::new();
    for x in cases::<f32>(f64::from(f32::MAX), 1e-40) {
        signs.extend(select_ranks_vs_extrema(&x, |v| v == 0.0));
    }
    for x in cases::<f64>(f64::MAX, 1e-310) {
        signs.extend(select_ranks_vs_extrema(&x, |v| v == 0.0));
    }
    eprintln!("CHARACTERISE zero-sign differences at lengths {signs:?}");
}

#[test]
fn an_empty_input_is_refused_before_any_rank() {
    let mut out = [0.0; 2];
    let e = percentile_numpy::<f32>(&[], &[0.0, 100.0], &mut out).unwrap_err();
    assert!(
        e.to_string().contains("percentile of an empty array"),
        "{e}"
    );
}
