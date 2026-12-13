//! D5 `radial_undersamp` (`slice2d/sampling_vd_radial.py::degrade_radial_undersampling`):
//! golden-angle spokes laid on the Cartesian grid, a cell kept when one of the first `n` spokes
//! passes within half a pixel of it.
//!
//! The spoke-cover rule ([`spoke_mask`]) is the owner's `_radial_spoke_cover`, not
//! `masks/traj.rs::radial` (which samples points along spokes for a NUFFT trajectory, with the
//! other golden-angle convention): spoke `j` has angle `φ0 + j π (3 - √5)` (float64, `φ0 = 2π u`),
//! cell `(ky, kx)` (centred integer coordinates) is under it when
//! `|kx f32(sin a) - ky f32(cos a)| < 0.5` in float32, and `first` is the first such spoke out of
//! `n_cap = max(8, ceil(2π sqrt(H^2 + W^2) / 2))`; `coverage[n]` is the fraction of cells with
//! `first <= n`. With `R = 1 + (R_max - 1) θ`, the spoke count is the first `n` whose coverage
//! reaches `f32(1 / R)`, plus one, and centred k-space is multiplied by `first < n`. `R <= 1`
//! returns the complexified `x` (the owner's `x`).
//!
//! Draw `rand`: one uniform per call (the owner's generator, seeded with the call's seed);
//! natively the call's stream, so the spoke order does not depend on θ and the kept set grows
//! as θ falls (nested). Equivalence given the owner's draw: the mask is bitwise (float64 `sin`/
//! `cos` are correctly rounded in both up to an ulp that moves a cell only at `d` within an ulp
//! of 0.5); the FFT pair `FFT_RTOL`. Cost `O(n (H + W))` for the `n` spokes the mask keeps;
//! peak memory one float32 per cell.

#[cfg(test)]
#[path = "tests_spokes.rs"]
mod tests;

use super::super::core::error::Result;
use super::draws::Kind;
use super::kplan::{Domain, Factors, KPlan};
use super::kspace::Per;
use super::{Applied, C32, Ctx};

super::op::numbers!(Complex Radial = "radial_undersamp" by radial { R_max = 8.0 });

/// The 0/1 mask of the first `n` spokes of the owner's golden-angle cover for phase `phi0`, `n`
/// the first count whose coverage reaches `target` plus one (the owner's rule): spokes are
/// laid in order, each on the cells within half a pixel of it (the same float32 test), a cell
/// taking the first spoke over it, and the walk stops once the covered share reaches `target`.
/// Cost `O(n (H + W))` against the owner's `O(n_cap H W)` per-cell scan.
pub(super) fn spoke_mask(h: usize, w: usize, phi0: f64, target: f32) -> Vec<f32> {
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    let corner = ((h * h + w * w) as f64).sqrt() / 2.0;
    let n_cap = ((std::f64::consts::TAU * corner).ceil() as usize).max(8);
    let (cy, cx) = ((h / 2) as f32, (w / 2) as f32);
    let cells = (h * w) as f32;
    // Grid indices whose centred coordinate `u` may satisfy `|u den - t num| < 0.5`: the exact
    // interval widened by one cell each side, which covers the float32 rounding of the test.
    let near = |t: f32, num: f32, den: f32, off: f32, n: usize| {
        let (t, num, den) = (f64::from(t), f64::from(num), f64::from(den));
        let (a, b) = ((t * num - 0.5) / den, (t * num + 0.5) / den);
        let lo = (a.min(b).floor() - 1.0 + f64::from(off)).max(0.0);
        let hi = (a.max(b).ceil() + 2.0 + f64::from(off)).min(n as f64);
        if hi > lo {
            lo as usize..hi as usize
        } else {
            0..0
        }
    };
    let mut mask = vec![0f32; h * w];
    let mut covered = 0u64;
    for j in 0..n_cap {
        let a = phi0 + j as f64 * golden;
        let (s, c) = (a.sin() as f32, a.cos() as f32);
        let mut mark = |row: usize, col: usize| {
            let (y, x) = (row as f32 - cy, col as f32 - cx);
            let m = &mut mask[row * w + col];
            if *m == 0.0 && (x * s - y * c).abs() < 0.5 {
                *m = 1.0;
                covered += 1;
            }
        };
        if s.abs() >= c.abs() {
            for row in 0..h {
                near(row as f32 - cy, c, s, cx, w).for_each(|col| mark(row, col));
            }
        } else {
            for col in 0..w {
                near(col as f32 - cx, s, c, cy, h).for_each(|row| mark(row, col));
            }
        }
        if covered as f32 / cells >= target {
            return mask;
        }
    }
    vec![1.0; h * w]
}

pub(crate) fn radial_plan(o: &Radial, ctx: &Ctx) -> Result<KPlan<'static>> {
    let r_max = o.R_max;
    let u = ctx.draw("rand", Kind::Uniform, 1, 1)?;
    let r = 1.0 + (r_max - 1.0) * ctx.theta;
    if r.is_nan() || r <= 1.0 {
        return Ok(KPlan::Skip(Applied::Done));
    }
    let [_, _, h, w] = ctx.shape;
    let phi0 = f64::from(u.sample(0)?[0]) * std::f64::consts::TAU;
    let mask = spoke_mask(h, w, phi0, (1.0 / r) as f32);
    Ok(KPlan::Mul(Factors::Real(mask), Per::Point, Domain::Always))
}

super::kplan::host!(radial(Radial) = radial_plan);
