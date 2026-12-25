//! `x^-q` as a sum of poles, so that a power of a matrix is a sum of inverses. On a device the
//! inverses of one matrix run side by side, and together take a fraction of its decomposition.

use crate::transforms::project::harmonic_basis::householder_r;

/// Poles of a fit.
pub const POLES: usize = 22;
/// Points of the fit, equally spaced in `ln x`.
const POINTS: usize = 200;

/// `(s, w)` with `sum_j w_j / (x + s_j) = x^-q` for `1 <= x <= top` and `0 < q < 1`. The poles are
/// equally spaced in `ln s` over an interval that is wider than that of `x`, the weights those of
/// least relative error: under 3e-7 up to `top = 1e7`, under 3e-8 up to 1e5.
pub fn power(q: f64, top: f64) -> Vec<(f64, f64)> {
    let (n, last) = (POLES + 1, (POLES - 1) as f64);
    let (low, high) = (0.03f64.ln(), (30.0 * top).ln());
    let poles: Vec<f64> = (0..POLES)
        .map(|j| (low + (high - low) * j as f64 / last).exp())
        .collect();
    // Every column at about unit size: x^q / (x + s) peaks near s^(q - 1).
    let sizes: Vec<f64> = poles.iter().map(|s| s.powf(q - 1.0)).collect();
    let mut rows = Vec::with_capacity(POINTS * n);
    for i in 0..POINTS {
        let x = (top.ln() * i as f64 / (POINTS - 1) as f64).exp();
        let columns = poles.iter().zip(&sizes);
        rows.extend(columns.map(|(s, size)| x.powf(q) / (x + s) / size));
        rows.push(1.0);
    }
    let r = householder_r(&mut rows, POINTS, n);
    let mut w = vec![0.0; POLES];
    for j in (0..POLES).rev() {
        let known: f64 = (j + 1..POLES).map(|l| r[j * n + l] * w[l]).sum();
        w[j] = (r[j * n + POLES] - known) / r[j * n + j];
    }
    (poles.into_iter().zip(w).zip(sizes))
        .map(|((s, w), size)| (s, w / size))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::power;

    #[test]
    fn the_poles_give_the_power_at_every_exponent_of_the_solver() {
        for q in [0.5, 0.55, 0.7, 0.85, 0.95, 0.995] {
            for (top, most) in [(1e2, 1e-10), (1e5, 3e-8), (1e7, 3e-7)] {
                let fit = power(q, top);
                let mut worst = 0.0f64;
                for i in 0..997 {
                    let x = f64::powf(top, f64::from(i) / 996.0);
                    let v: f64 = fit.iter().map(|(s, w)| w / (x + s)).sum();
                    worst = worst.max((v * x.powf(q) - 1.0).abs());
                }
                println!("q {q}, top {top:.0e}: {worst:.1e}");
                assert!(worst < most, "{q} {top:e}: {worst:e}");
            }
        }
    }
}
