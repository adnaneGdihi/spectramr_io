//! The Kaiser-Bessel window of the gridding NUFFT and its Fourier transform, in float64.
//!
//! `psi(d) = I0(alpha sqrt(1 - (2 d / J)^2)) / I0(alpha)` for `|d| <= J / 2` (0 outside), with
//! `J` the width in grid cells and `alpha = kbwidth J` (order 0). Its continuous transform is
//! `Psi(f) = J sinh(z) / (z I0(alpha))`, `z = sqrt(alpha^2 - (pi J f)^2)` (`sin` past the zero),
//! which the apodisation divides out. Evaluated directly per tap, so no table and no table error.

use std::f64::consts::PI;

/// `1 / k^2` for the series terms, so the hot loop multiplies only.
const INV_K2: [f64; 128] = {
    let mut t = [0.0; 128];
    let mut k = 1;
    while k < 128 {
        t[k] = 1.0 / ((k * k) as f64);
        k += 1;
    }
    t
};

/// The modified Bessel function of the first kind, order 0, by its power series (all terms
/// positive, so no cancellation; to f64 rounding for the `x <= 40` a window reaches).
pub fn bessel_i0(x: f64) -> f64 {
    let q = 0.25 * x * x;
    let (mut term, mut sum) = (1.0f64, 1.0f64);
    for inv in &INV_K2[1..] {
        term *= q * inv;
        sum += term;
        if term <= sum * 1e-17 {
            break;
        }
    }
    sum
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    /// `J`, the taps per axis.
    pub width: usize,
    pub alpha: f64,
    inv_i0: f64,
}

impl Window {
    /// `width` taps with `alpha = kbwidth width`.
    pub fn kaiser_bessel(width: usize, kbwidth: f64) -> Self {
        let alpha = kbwidth * width as f64;
        Window {
            width,
            alpha,
            inv_i0: 1.0 / bessel_i0(alpha),
        }
    }

    /// `psi(d)`, `d` in grid cells from the sample.
    pub fn at(&self, d: f64) -> f64 {
        let r = 2.0 * d / self.width as f64;
        let z = 1.0 - r * r;
        if z < 0.0 {
            0.0
        } else {
            bessel_i0(self.alpha * z.sqrt()) * self.inv_i0
        }
    }

    /// `Psi(f)`, `f` in cycles per grid cell.
    pub fn transform(&self, f: f64) -> f64 {
        let j = self.width as f64;
        let q = self.alpha * self.alpha - (PI * j * f) * (PI * j * f);
        let ratio = if q > 1e-12 {
            let z = q.sqrt();
            z.sinh() / z
        } else if q < -1e-12 {
            let z = (-q).sqrt();
            z.sin() / z
        } else {
            1.0
        };
        j * ratio * self.inv_i0
    }

    /// The apodisation of one axis: `1 / Psi((n - N / 2) / K)` for `n < N` on a `K` grid.
    pub fn apodisation(&self, n: usize, k: usize) -> Vec<f32> {
        let c = (n / 2) as f64;
        (0..n)
            .map(|i| (1.0 / self.transform((i as f64 - c) / k as f64)) as f32)
            .collect()
    }
}
