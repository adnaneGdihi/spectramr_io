//! Distribution checks with fixed seeds: KS for uniform and normal, moments, chi-square-style
//! bounds for bounded integers and permutations, exact enumeration for weighted sampling.

use super::stream::Stream;

const N: usize = 200_000;

/// Kolmogorov–Smirnov statistic of `x` against `cdf`.
fn ks(mut x: Vec<f64>, cdf: impl Fn(f64) -> f64) -> f64 {
    x.sort_by(f64::total_cmp);
    let n = x.len() as f64;
    x.iter().enumerate().fold(0.0, |d: f64, (i, &v)| {
        let f = cdf(v);
        d.max((f - i as f64 / n).abs())
            .max(((i + 1) as f64 / n - f).abs())
    })
}

/// Standard normal CDF via Abramowitz–Stegun 7.1.26 (|error| < 1.5e-7, far under the KS bound).
fn phi(z: f64) -> f64 {
    let x = z.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf = 1.0 - poly * (-x * x).exp();
    0.5 * (1.0 + if z < 0.0 { -erf } else { erf })
}

/// 1.95 / sqrt(n): the KS critical value at alpha = 0.001.
fn ks_bound(n: usize) -> f64 {
    1.95 / (n as f64).sqrt()
}

#[test]
fn uniforms_pass_ks_and_stay_in_range() {
    let st = Stream::from_seed(11);
    let mut a = vec![0f64; N];
    st.fill_uniform_f64(0, &mut a).unwrap();
    assert!(a.iter().all(|&v| (0.0..1.0).contains(&v)));
    assert!(ks(a, |v| v.clamp(0.0, 1.0)) < ks_bound(N));
    let mut b = vec![0f32; N];
    st.fill_uniform_f32(0, &mut b).unwrap();
    assert!(b.iter().all(|&v| (0.0..1.0).contains(&v)));
    let b: Vec<f64> = b.iter().map(|&v| f64::from(v)).collect();
    assert!(ks(b, |v| v.clamp(0.0, 1.0)) < ks_bound(N));
}

#[test]
fn normals_have_unit_moments_and_pass_ks() {
    let mut z = vec![0f64; N];
    Stream::from_seed(12).fill_normal_f64(0, &mut z).unwrap();
    let n = N as f64;
    let m = z.iter().sum::<f64>() / n;
    let var = z.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n;
    let skew = z.iter().map(|v| (v - m).powi(3)).sum::<f64>() / n / var.powf(1.5);
    let kurt = z.iter().map(|v| (v - m).powi(4)).sum::<f64>() / n / (var * var);
    // 5 standard errors: mean 1/sqrt(n), var sqrt(2/n), skew sqrt(6/n), kurtosis sqrt(24/n).
    assert!(m.abs() < 5.0 / n.sqrt(), "mean {m}");
    assert!((var - 1.0).abs() < 5.0 * (2.0 / n).sqrt(), "var {var}");
    assert!(skew.abs() < 5.0 * (6.0 / n).sqrt(), "skew {skew}");
    assert!(
        (kurt - 3.0).abs() < 5.0 * (24.0 / n).sqrt(),
        "kurtosis {kurt}"
    );
    assert!(z.iter().all(|v| v.abs() < 8.6));
    assert!(ks(z, phi) < ks_bound(N));
}

#[test]
fn f32_normals_have_unit_moments_and_pass_ks() {
    let mut z32 = vec![0f32; N];
    Stream::from_seed(13).fill_normal_f32(7, &mut z32).unwrap();
    let z: Vec<f64> = z32.iter().map(|&v| f64::from(v)).collect();
    let n = N as f64;
    let m = z.iter().sum::<f64>() / n;
    let var = z.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n;
    let kurt = z.iter().map(|v| (v - m).powi(4)).sum::<f64>() / n / (var * var);
    assert!(m.abs() < 5.0 / n.sqrt(), "mean {m}");
    assert!((var - 1.0).abs() < 5.0 * (2.0 / n).sqrt(), "var {var}");
    assert!(
        (kurt - 3.0).abs() < 5.0 * (24.0 / n).sqrt(),
        "kurtosis {kurt}"
    );
    // 24-bit uniforms bound |z| by sqrt(48 ln 2).
    assert!(z.iter().all(|v| v.abs() <= 5.77));
    assert!(ks(z, phi) < ks_bound(N));
}

/// Every bin within 5 binomial standard deviations of its expectation.
fn assert_flat(hist: &[u64], draws: u64) {
    let p = 1.0 / hist.len() as f64;
    let (mean, sd) = (draws as f64 * p, (draws as f64 * p * (1.0 - p)).sqrt());
    for (k, &c) in hist.iter().enumerate() {
        assert!(
            (c as f64 - mean).abs() <= 5.0 * sd,
            "bin {k}: {c} vs {mean}"
        );
    }
}

#[test]
fn bounded_integers_are_unbiased_on_awkward_ranges() {
    let st = Stream::from_seed(13);
    let mut v = vec![0u64; N];
    for n in [1u64, 3, 6, 7] {
        st.fill_below(n, 0, &mut v).unwrap();
        let mut hist = vec![0u64; n as usize];
        v.iter().for_each(|&x| hist[x as usize] += 1);
        assert_flat(&hist, N as u64);
    }
    // n = 3 * 2^62: plain `x % n` would put half again as much mass on the low third.
    let big = 3u64 << 62;
    st.fill_below(big, 0, &mut v).unwrap();
    let mut thirds = [0u64; 3];
    v.iter()
        .for_each(|&x| thirds[(x / (1u64 << 62)) as usize] += 1);
    assert!(v.iter().all(|&x| x < big));
    assert_flat(&thirds, N as u64);
}

#[test]
fn permutations_of_four_are_uniform() {
    let st = Stream::from_seed(14);
    let draws = 120_000u64;
    let mut hist = [0u64; 24];
    let mut p = [0u64; 4];
    for i in 0..draws {
        st.permutation_into(i, &mut p).unwrap();
        // Lehmer code of the permutation as its bin.
        let mut code = 0usize;
        for a in 0..4 {
            let smaller_after = (a + 1..4).filter(|&b| p[b] < p[a]).count();
            code = code * (4 - a) + smaller_after;
        }
        hist[code] += 1;
    }
    assert_flat(&hist, draws);
}

#[test]
fn weighted_sampling_matches_sequential_draw_probabilities() {
    let w = [1.0, 2.0, 3.0, 4.0];
    let total: f64 = w.iter().sum();
    let st = Stream::from_seed(15);
    let draws = 200_000u64;
    let mut hist = [[0u64; 4]; 4];
    let mut out = [0u64; 2];
    for i in 0..draws {
        st.sample_weighted_into(i, &w, &mut out).unwrap();
        hist[out[0] as usize][out[1] as usize] += 1;
    }
    for a in 0..4 {
        for b in 0..4 {
            let p = if a == b {
                0.0
            } else {
                w[a] / total * w[b] / (total - w[a])
            };
            let (mean, sd) = (draws as f64 * p, (draws as f64 * p * (1.0 - p)).sqrt());
            let c = hist[a][b] as f64;
            assert!((c - mean).abs() <= 5.0 * sd, "({a},{b}): {c} vs {mean}");
        }
    }
    // Zero weight is never drawn, even when k equals the positive count.
    let mut all = [0u64; 3];
    for i in 0..1000 {
        st.sample_weighted_into(i, &[1.0, 0.0, 5.0, 2.0], &mut all)
            .unwrap();
        assert!(!all.contains(&1));
    }
}
