//! D5 `radial_undersamp` (`slice2d/sampling_vd_radial.py::degrade_radial_undersampling`):
//! golden-angle spokes laid on the Cartesian grid, a cell kept when one of the first `n` spokes
//! passes within half a pixel of it.
//!
//! The spoke-cover rule ([`spoke_cover`]) is the owner's `_radial_spoke_cover`, not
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
//! of 0.5); the FFT pair `FFT_RTOL`. Cost `O(n_spoke H W)` in the worst cell, parallel over rows;
//! peak memory one `u32` and one float32 per cell.

use super::super::core::error::Result;
use super::super::core::scoped_par::try_for_each_run;
use super::draws::{Kind, Src};
use super::kspace::{Mul, Per, through_kspace};
use super::{Applied, C32, Ctx};

/// `(first, coverage)` of the owner's golden-angle spoke cover for phase `phi0`.
pub(super) fn spoke_cover(
    h: usize,
    w: usize,
    phi0: f64,
    threads: usize,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    let corner = ((h * h + w * w) as f64).sqrt() / 2.0;
    let n_cap = ((std::f64::consts::TAU * corner).ceil() as usize).max(8);
    let trig: Vec<(f32, f32)> = (0..n_cap)
        .map(|j| {
            let a = phi0 + j as f64 * golden;
            (a.sin() as f32, a.cos() as f32)
        })
        .collect();
    let mut first = vec![n_cap as u32; h * w];
    let (cy, cx) = ((h / 2) as f32, (w / 2) as f32);
    try_for_each_run(&mut first, w, threads, |row0, rows| {
        for (k, f) in rows.iter_mut().enumerate() {
            let (y, x) = ((row0 + k / w) as f32 - cy, (k % w) as f32 - cx);
            if let Some(j) = trig.iter().position(|&(s, c)| (x * s - y * c).abs() < 0.5) {
                *f = j as u32;
            }
        }
        Ok::<(), super::super::core::error::Error>(())
    })?;
    let mut counts = vec![0u64; n_cap + 1];
    for &f in &first {
        counts[f as usize] += 1;
    }
    let cells = (h * w) as f32;
    let mut run = 0u64;
    let coverage = counts
        .iter()
        .map(|&n| {
            run += n;
            run as f32 / cells
        })
        .collect();
    Ok((first, coverage))
}

pub(super) fn radial(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let r_max = ctx.opt("R_max", 8.0)?;
    let u = Src::new(ctx.draws, ctx.stream, "rand", Kind::Uniform, 1, 1, 1, 0)?;
    let r = 1.0 + (r_max - 1.0) * ctx.theta;
    if r.is_nan() || r <= 1.0 {
        return Ok(Applied::Done);
    }
    let [_, _, h, w] = ctx.shape;
    let phi0 = f64::from(u.sample(0)?[0]) * std::f64::consts::TAU;
    let (first, coverage) = spoke_cover(h, w, phi0, ctx.threads)?;
    let target = (1.0 / r) as f32;
    let idx = coverage
        .iter()
        .position(|&c| c >= target)
        .unwrap_or(coverage.len());
    let n = (idx + 1).max(1) as u32;
    let mask: Vec<f32> = first
        .iter()
        .map(|&f| if f < n { 1.0 } else { 0.0 })
        .collect();
    through_kspace(ctx, buf, Mul::Real(&mask), Per::Point)
}
