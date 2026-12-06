//! D34 `local_intermittent_motion` (`catalogue/motion_local.py::local_intermittent_motion_volume`
//! through `run_as_volume`, family iii) on a slice: the lines `ky` in `[start, start + n)`,
//! `n = round_half_even(θ max_block_fraction H)` and `start = floor(v (H - n))` (`motion_block`;
//! on a slice the acquisition order is `ky`), see sample `b`'s region displaced, every other line
//! sees the image at rest ([`pose_lines_by`], state 0 the image itself). The displacement
//! (`regional_displacement_mm`, planar) is `θ peak_mm (1 - ρ²)²₊ (sin φ, cos φ)` along
//! `(y, x)` in mm, divided by the required `voxel_mm` input's `(pe, ro)` sizes ([`voxel_mm`]), `ρ` the elliptical radius about a centre
//! voxel in the central half of each axis with semi-axes `0.2 + 0.2 u`; it is applied by
//! [`warp_slab`] with border padding (`warp_volume`'s default), all in the owner's float32 order.
//!
//! Draws: `block`, one float64 uniform per call (`v`; natively variate 0 of the stream's float64
//! uniforms), and `rand`, 8 float32 uniforms per sample (`per_sample_rand(B, 8)`; columns 1, 2
//! the centre, 4, 5 the semi-axes, 6 the direction; natively the documented layout, stride 8).
//! Neither depends on θ, so the blocks are nested in θ. θ <= 0 or an empty block returns `x`.
//! Equivalence given the draws: the field differs from torch's by `sin`/`cos` (libm against
//! SLEEF), the warp is bitwise given it, the FFT pair `FFT_RTOL`. Peak memory: [`pose_lines_by`]'s
//! and one grid (`3 H W`) per sample.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::Dir;
use super::super::kernels::interp::grid_sample::Padding;
use super::draws::{Kind, Src, call_uniform_f64};
use super::inputs::voxel_mm;
use super::kspace::{centred_freqs, fft2c};
use super::slab::{slab_grid, warp_slab};
use super::warp::pose_lines_by;
use super::{Applied, C32, Ctx};

const AXIS: &str = "local_intermittent_motion";

/// `((2 f_i - centre) / semi)²` along one axis of `n` from the draws `u_centre`, `u_semi`; an
/// axis of one pixel does not bound the region.
fn axis_term(n: usize, u_centre: f32, u_semi: f32) -> Vec<f32> {
    if n == 1 {
        return vec![0.0];
    }
    let q = n / 4;
    let idx = (u_centre * (n - 2 * q) as f32)
        .floor()
        .min((n - q - 1) as f32)
        + q as f32;
    let centre = (idx - (n / 2) as f32) * 2.0 / n as f32;
    let semi = u_semi * 0.2f32 + 0.2f32;
    centred_freqs(n)
        .iter()
        .map(|&f| {
            let t = (f * 2.0 - centre) / semi;
            t * t
        })
        .collect()
}

pub(super) fn local_intermittent(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let peak_mm = ctx.opt("peak_mm", 10.0)?;
    let frac = ctx.opt("max_block_fraction", 0.3)?;
    let tr = ctx.opt("tr_s", 0.5)?;
    if peak_mm.is_nan() || peak_mm < 0.0 {
        return Err(Error::Value(format!(
            "{AXIS}: peak_mm must be >= 0; got {peak_mm}"
        )));
    }
    if !(frac > 0.0 && frac <= 1.0) {
        return Err(Error::Value(format!(
            "{AXIS}: max_block_fraction must be in (0, 1]; got {frac}"
        )));
    }
    if tr.is_nan() || tr <= 0.0 {
        return Err(Error::Value(format!("{AXIS}: tr_s must be > 0; got {tr}")));
    }
    let vox = voxel_mm(ctx, AXIS)?;
    if ctx.theta <= 0.0 {
        return Ok(Applied::Done);
    }
    let [b, c, h, w] = ctx.shape;
    let n_block = (ctx.theta * frac * h as f64).round_ties_even() as usize;
    let v = call_uniform_f64(ctx.draws, ctx.stream, "block", 0)?;
    let start = (v * (h - n_block) as f64).floor() as usize;
    if n_block == 0 {
        return Ok(Applied::Done);
    }
    let u = Src::new(ctx.draws, ctx.stream, "rand", Kind::Uniform, b, 8, 8, 0)?;
    let (vy, vx) = (vox[1] as f32, vox[2] as f32);
    let peak = (ctx.theta * peak_mm) as f32;
    let mut grids = Vec::with_capacity(b);
    for s in 0..b {
        let r = u.sample(s)?;
        let (ty, tx) = (axis_term(h, r[1], r[4]), axis_term(w, r[2], r[5]));
        let phi = r[6] * std::f64::consts::TAU as f32;
        let (sn, cs) = (phi.sin(), phi.cos());
        grids.push(slab_grid(h, w, |i| {
            let rho2 = (0.0 + ty[i / w]) + tx[i % w];
            let one = 1.0 - rho2;
            let bump = if one < 0.0 { 0.0 } else { one };
            let m = bump * bump * peak;
            (m * sn / vy, m * cs / vx)
        }));
    }
    let lines: Vec<usize> = (0..h)
        .map(|ky| usize::from(ky >= start && ky < start + n_block))
        .collect();
    let mut k = pose_lines_by(
        ctx,
        buf,
        |_| lines.clone(),
        |s, p, src, dst| {
            if p == 0 {
                return Ok(false);
            }
            warp_slab(&grids[s], [c, h, w], src, dst, Padding::Border, ctx.threads)?;
            Ok(true)
        },
    )?;
    fft2c(&mut k, (h, w, 1), Dir::Inverse, ctx.threads)?;
    buf.copy_from_slice(&k);
    Ok(Applied::Done)
}
