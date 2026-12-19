//! Scalar references for each normalization, thread-count independence on arrays above the
//! parallel threshold, and non-finite input (a result or an error, never a panic).

use super::map::{self, Step};
use super::scale::{Keep, image_scale};
use super::{divide, minmax, quantile_scale, robust, robust_log_blocks, stats, zscore};
use num_complex::Complex32;

fn data(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32 * 0.37).sin() * 3.0 + 1.0) * (1.0 + (i % 7) as f32))
        .collect()
}

#[test]
fn zscore_and_minmax_match_their_scalar_reference() {
    let x = data(1001);
    let mean = (x.iter().map(|&v| f64::from(v)).sum::<f64>() / 1001.0) as f32;
    let var = x
        .iter()
        .map(|&v| (f64::from(v) - f64::from(mean)).powi(2))
        .sum::<f64>()
        / 1000.0;
    let mut out = vec![0f32; x.len()];
    let (m, s) = zscore(&x, None, Some(1e-8), &mut out, 1).unwrap().unwrap();
    assert!(
        (m - mean).abs() <= f32::EPSILON * mean.abs()
            && (s - (var.sqrt() as f32 + 1e-8)).abs() < 1e-6
    );
    assert!(x.iter().zip(&out).all(|(&v, &o)| o == (v - m) / s));
    let (lo, hi, done) = minmax(&x, (-1.0, 3.0), 1e-8, &mut out, 1).unwrap();
    assert!(done);
    let k = 4.0f32;
    assert!(
        x.iter()
            .zip(&out)
            .all(|(&v, &o)| o == (v - lo) / (hi - lo) * k + -1.0)
    );
    let flat = vec![2.5f32; 10];
    assert_eq!(zscore(&flat, None, None, &mut out[..10], 1).unwrap(), None);
    assert!(
        !minmax(&flat, (0.0, 1.0), 1e-8, &mut out[..10], 1)
            .unwrap()
            .2
    );
    assert_eq!(&out[..10], &flat[..]);
}

#[test]
fn complex_divide_is_a_reciprocal_multiply_and_range_steps_follow_the_owner() {
    let x = [3.0f32, -1.5, 0.25, 7.0];
    let mut out = [0f32; 4];
    divide(&x, 3.7, true, (0.0, 1.0), false, false, &mut out, 1).unwrap();
    let r = 1.0f32 / 3.7;
    assert_eq!(out, x.map(|v| v * r));
    divide(&x, 3.7, false, (-1.0, 1.0), true, true, &mut out, 1).unwrap();
    assert_eq!(out, x.map(|v| (v / 3.7f32).clamp(0.0, 1.0) * 2.0 + -1.0));
    assert!(divide(&x, 3.7, true, (0.0, 1.0), true, false, &mut out, 1).is_err());
}

/// torch 2.14's `complex / real`, `* real` and `+ real` on the planted pairs, read on this node
/// (`torch.view_as_real(z / torch.tensor(0.5))`, then `* 2.0 + -1.0`).
#[test]
fn complex_steps_are_torchs_complex_arithmetic_on_planted_pairs() {
    let (n, i) = (f32::NAN, f32::INFINITY);
    let x = [-0.0f32, 1.0, 1.0, -0.0, -0.0, -1.0, n, 1.0, 2.0, i, i, 1.0];
    let want_div = [0.0f32, 2.0, 2.0, -0.0, -0.0, -2.0, n, n, n, i, i, n];
    let mut out = [0f32; 12];
    divide(&x, 0.5, true, (0.0, 1.0), false, false, &mut out, 1).unwrap();
    let same = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .all(|(p, q)| p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan()))
    };
    assert!(same(&out, &want_div), "{out:?}");
    let shifted: Vec<f32> = want_div
        .chunks(2)
        .flat_map(|p| {
            [
                p[0] * 2.0 - p[1] * 0.0 + -1.0,
                p[0] * 0.0 + p[1] * 2.0 + 0.0,
            ]
        })
        .collect();
    divide(&x, 0.5, true, (-1.0, 1.0), false, false, &mut out, 1).unwrap();
    assert!(same(&out, &shifted), "{out:?}");
    assert_eq!(shifted[1].to_bits(), 4.0f32.to_bits());
    let mut back = out;
    map::apply_complex_inplace(&mut back, &[map::CStep::Mul(3.0)], 1).unwrap();
    let mut via = [0f32; 12];
    map::apply_complex(&out, &mut via, &[map::CStep::Mul(3.0)], 1).unwrap();
    assert!(same(&back, &via));
    assert!(divide(&x, 0.5, true, (-1.0, 1.0), true, false, &mut out, 1).is_err());
    divide(
        &[1.0f32, -1.0],
        0.0,
        true,
        (0.0, 1.0),
        false,
        false,
        &mut out[..2],
        1,
    )
    .unwrap();
    assert_eq!(out[..2], [i, -i]);
}

#[test]
fn the_step_pass_and_log_rescale_are_bitwise_the_same_at_any_thread_count() {
    let x = data(3 << 18);
    let steps = [
        Step::Sub(0.5),
        Step::Div(1.7),
        Step::Clamp(Some(-1.0), Some(2.0)),
        Step::Mul(3.0),
        Step::Add(-0.25),
    ];
    let (mut a, mut b) = (vec![0f32; x.len()], vec![0f32; x.len()]);
    map::apply(&x, &mut a, &steps, 1).unwrap();
    map::apply(&x, &mut b, &steps, 7).unwrap();
    assert_eq!(a, b);
    for (post, inv) in [(0, None), (1 << 10, Some(30.0))] {
        let pre = if post == 0 { 0 } else { x.len() / (2 * post) };
        map::log_rescale(&x, &mut a, pre, post, 1e-8, inv, 1).unwrap();
        map::log_rescale(&x, &mut b, pre, post, 1e-8, inv, 5).unwrap();
        assert_eq!(a, b);
    }
}

/// `robust` with `log` before the fused pass: divide into `out`, copy it, log-rescale the copy.
fn robust_copying(x: &[f32], complex: bool, pp: (usize, usize), out: &mut [f32], t: usize) {
    divide(x, 3.7, complex, (0.0, 1.0), false, false, out, t).unwrap();
    let divided = out.to_vec();
    map::log_rescale(&divided, out, pp.0, pp.1, 1e-8, None, t).unwrap();
}

fn robust_inputs() -> Vec<(Vec<f32>, bool, (usize, usize))> {
    let mut x = data(2 * 307 * 1001);
    for (i, v) in [f32::NAN, f32::INFINITY, -0.0, 0.0, f32::NEG_INFINITY, 1e-40]
        .iter()
        .enumerate()
    {
        x[i * 99_991] = *v;
    }
    vec![
        (x.clone(), true, (1, 0)),
        (x.clone(), false, (307, 1001)),
        (x[..2 * 300 * 1024].to_vec(), false, (300, 1024)),
        (x[..6].to_vec(), true, (1, 0)),
        (vec![], false, (0, 4)),
    ]
}

fn first_bit_difference(a: &[f32], b: &[f32]) -> Option<usize> {
    (a.len() != b.len()).then_some(0).or_else(|| {
        a.iter()
            .zip(b)
            .position(|(p, q)| p.to_bits() != q.to_bits())
    })
}

#[test]
fn robust_log_is_the_copying_composition_bitwise_at_any_block_and_thread_count() {
    for (x, complex, pp) in robust_inputs() {
        let before = x.clone();
        let mut want = vec![0f32; x.len()];
        robust_copying(&x, complex, pp, &mut want, 1);
        let mut got = vec![0f32; x.len()];
        robust(&x, 3.7, complex, Some(pp), 1e-8, &mut got, 4).unwrap();
        assert_eq!(first_bit_difference(&got, &want), None, "robust {pp:?}");
        let group = 2 * pp.1.max(1);
        for block in [1, group, 3 * group + 1, 1 << 14, 1 << 30] {
            for t in [1, 3, 8] {
                got.fill(f32::NAN);
                robust_log_blocks(&x, 3.7, complex, pp.1, 1e-8, &mut got, t, block).unwrap();
                assert_eq!(
                    first_bit_difference(&got, &want),
                    None,
                    "{pp:?} {block} {t}"
                );
            }
        }
        assert_eq!(first_bit_difference(&x, &before), None, "input mutated");
    }
    let mut out = [0f32; 6];
    assert!(robust(&data(6), 3.7, false, Some((2, 2)), 1e-8, &mut out, 1).is_err());
}

#[test]
fn planted_robust_differences_turn_the_comparison_red() {
    let (x, complex, pp) = robust_inputs().swap_remove(1);
    let mut want = vec![0f32; x.len()];
    robust_copying(&x, complex, pp, &mut want, 1);
    let mut got = want.clone();
    got[x.len() / 2] = f32::from_bits(got[x.len() / 2].to_bits() + 1);
    assert!(first_bit_difference(&got, &want).is_some(), "one ulp");
    // The two steps in the other order (log of the input, then the divide) differ.
    map::log_rescale(&x, &mut got, pp.0, pp.1, 1e-8, None, 1).unwrap();
    let logged = got.clone();
    divide(&logged, 3.7, complex, (0.0, 1.0), false, false, &mut got, 1).unwrap();
    assert!(first_bit_difference(&got, &want).is_some(), "step order");
    // A block cut inside a pair group (half a group shifted) differs.
    let half = pp.1;
    divide(&x, 3.7, complex, (0.0, 1.0), false, false, &mut got, 1).unwrap();
    let d = got.clone();
    got.copy_from_slice(&want);
    let n = x.len() - 2 * half;
    map::log_rescale(
        &d[half..half + n],
        &mut got[half..half + n],
        n / (2 * half),
        half,
        1e-8,
        None,
        1,
    )
    .unwrap();
    assert!(
        first_bit_difference(&got, &want).is_some(),
        "misaligned group"
    );
}

#[test]
fn log_compress_then_decompress_returns_the_input() {
    let x: Vec<f32> = data(64).iter().map(|v| v * 0.1).collect();
    let (mut c, mut d) = (vec![0f32; 64], vec![0f32; 64]);
    map::log_rescale(&x, &mut c, 0, 0, 1e-8, None, 1).unwrap();
    map::log_rescale(&c, &mut d, 0, 0, 1e-8, Some(30.0), 1).unwrap();
    assert!(
        x.iter()
            .zip(&d)
            .all(|(a, b)| (a - b).abs() <= 1e-5 * a.abs().max(1.0))
    );
    stats::stacked_magnitude(&x[..16], 2, 4, 0.0, &mut [0f32; 4], 1).unwrap_err();
    let mut m = vec![0f32; 8];
    stats::stacked_magnitude(&x[..16], 2, 4, 1e-8, &mut m, 1).unwrap();
    assert_eq!(m[5], (x[9] * x[9] + x[13] * x[13] + 1e-8).sqrt());
}

#[test]
fn non_finite_input_never_panics_and_nan_repair_matches_nan_to_num() {
    let x = [
        1.0f32,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -2.0,
        0.0,
    ];
    let mut out = [0f32; 6];
    let _ = zscore(&x, None, Some(1e-8), &mut out, 1);
    let _ = minmax(&x, (0.0, 1.0), 1e-8, &mut out, 1);
    let _ = quantile_scale(&x, 0.99, 1e-8, 3);
    divide(&x, 2.0, false, (0.0, 1.0), false, true, &mut out, 1).unwrap();
    assert_eq!(out, [0.5, 0.0, f32::MAX, f32::MIN, -1.0, 0.0]);
    let mut lr = [0f32; 6];
    map::log_rescale(&x, &mut lr, 0, 0, 1e-8, Some(30.0), 1).unwrap();
    let k = [Complex32::new(f32::NAN, 1.0); 4];
    assert!(
        image_scale(&k, 1, 1, 2, 2, &Keep::All, 0.95, 1e-8, 1)
            .unwrap()
            .is_nan()
    );
    assert!(image_scale(&k, 1, 1, 2, 3, &Keep::All, 0.95, 1e-8, 1).is_err());
}

#[test]
fn crop2_reads_the_owner_narrow_in_row_major_order() {
    let x: Vec<u32> = (0..2 * 4 * 5).collect();
    let got = stats::crop2(&x, &[2, 4, 5], (1, 2), (1, 2), (2, 3)).unwrap();
    assert_eq!(got, [7, 8, 9, 12, 13, 14, 27, 28, 29, 32, 33, 34]);
}
