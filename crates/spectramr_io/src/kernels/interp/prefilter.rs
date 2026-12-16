//! Cubic B-spline coefficients of a 3-D volume (`BSplineDecompositionImageFilter`, order 3).
//!
//! The volume is copied into a float64 coefficient buffer, then every line along axis 0, 1, 2 in
//! turn (ITK's index dimensions 0, 1, 2) runs `DataToCoefficients1D` in place: the gain
//! `(1 - z)(1 - 1/z)` with `z = sqrt(3) - 2`, the causal initialisation (the horizon sum when
//! `ceil(ln 1e-10 / ln |z|) = 18` is shorter than the line, else the closed mirror sum with
//! `pow`), the causal recursion, the anticausal initialisation `z/(z^2 - 1) (z c[n-2] + c[n-1])`
//! and the anticausal recursion. A length-1 axis is left unchanged. Same operation order as ITK,
//! and `ln`/`pow` from the same libm, so the coefficients are bitwise ITK's on glibc.
//! Memory: `8 * voxels` bytes of coefficients (the caller's buffer) plus the line tiles.

use super::super::conv::lines::{Geom, for_each_line};
use super::Pixel;

pub(crate) const TOLERANCE: f64 = 1e-10;

/// ITK's order-3 pole.
pub fn pole() -> f64 {
    3f64.sqrt() - 2.0
}

/// Fill `coef` (float64, `src.len()` long) with the B-spline coefficients of `src` (`size`).
pub fn coefficients<T: Pixel>(src: &[T], size: [usize; 3], coef: &mut [f64], threads: usize) {
    for (c, v) in coef.iter_mut().zip(src) {
        *c = v.to_f64();
    }
    let z = pole();
    let horizon = (TOLERANCE.ln() / z.abs().ln()).ceil() as usize;
    for axis in 0..3 {
        let g = Geom::of(&size, axis);
        if g.n == 1 {
            continue;
        }
        for_each_line::<f64, f64>(None, coef, g, (0, 0), threads, |tile, lanes, out| {
            line(tile, lanes, g.n, z, horizon);
            out.copy_from_slice(tile);
        });
    }
}

/// `DataToCoefficients1D` on every lane of a `[n][lanes]` tile.
fn line(s: &mut [f64], lanes: usize, n: usize, z: f64, horizon: usize) {
    let c0 = 1.0 * (1.0 - z) * (1.0 - 1.0 / z);
    for v in s.iter_mut() {
        *v *= c0;
    }
    for lane in 0..lanes {
        let at = |p: usize| p * lanes + lane;
        // Causal initialisation.
        if horizon < n {
            let (mut sum, mut zn) = (s[at(0)], z);
            for p in 1..horizon {
                sum += zn * s[at(p)];
                zn *= z;
            }
            s[at(0)] = sum;
        } else {
            let iz = 1.0 / z;
            let mut zn = z;
            let mut z2n = z.powf((n - 1) as f64);
            let mut sum = s[at(0)] + z2n * s[at(n - 1)];
            // ITK's own expression (`z2n *= z2n * iz`); the evaluation order is the bitwise contract.
            #[allow(clippy::assign_op_pattern, clippy::misrefactored_assign_op)]
            {
                z2n *= z2n * iz;
            }
            for p in 1..=n.saturating_sub(2) {
                sum += (zn + z2n) * s[at(p)];
                zn *= z;
                z2n *= iz;
            }
            s[at(0)] = sum / (1.0 - zn * zn);
        }
        for p in 1..n {
            s[at(p)] += z * s[at(p - 1)];
        }
        s[at(n - 1)] = (z / (z * z - 1.0)) * (z * s[at(n - 2)] + s[at(n - 1)]);
        for p in (0..n - 1).rev() {
            s[at(p)] = z * (s[at(p + 1)] - s[at(p)]);
        }
    }
}
