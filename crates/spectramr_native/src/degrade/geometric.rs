//! Off-resonance geometric distortion (family iv), image space.
//!
//! - D10b `b0_geometric_distortion` (`slice2d/fields.py::_delegate_b0_geometric` ->
//!   `digital_twin/image_geometry.py::simulate_b0_geometric_distortion`, synthetic field): per
//!   sample `f = 0.05 c0 + 0.1 c1 X + 0.1 c2 Y + c3 X^2 + c4 Y^2 + 0.3 c5 X Y` ([`poly2`]),
//!   centred on its mean and scaled to `0.8 P` at its peak, plus a `max(2, H // 16) x
//!   max(2, W // 16)` normal grid upsampled by torch's bicubic ([`bicubic`]) and scaled to
//!   `0.2 P`, `P = 600 b0_strength` Hz, `b0_strength = θ max_b0_strength` unless given (raises if
//!   both are given with a changed endpoint). The image is pulled back by `df / BW` px along
//!   readout, `BW = 1 / (W dwell_time)`, and for `sequence="epi"` by `8 df / BW` along PE, with
//!   [`grid_sample_2d`] (border, align_corners true) on the real and imaginary parts. Draw
//!   `randn`, `6 + h w` normals per sample (the owner's `per_sample_randn` under
//!   `rng_scope(seed)`, coefficients first); natively the stream at that layout, so the field is
//!   linear in θ. No θ shortcut: at θ = 0 the identity grid still resamples, as the owner's.
//!   The `external_b0_field` seam is not offered (it needs a kernel input).
//!
//! Equivalence given the owner's draws: the field in the owner's float32 order except its mean
//! (summed in float64 here, torch's float32 cascade there), the upsampling and the sampling
//! bitwise given the field. No FFT: the error is the mean's rounding carried through the grid.
//! Peak memory: the output's two float32 part planes twice and one grid, `2 B H W`.

use super::super::core::error::{Error, Result};
use super::super::kernels::interp::bicubic::bicubic;
use super::super::kernels::interp::grid_sample::{Padding, grid_sample_2d};
use super::super::kernels::select::min_max_by;
use super::super::masks::traj::linspace_f32;
use super::draws::{Kind, Src};
use super::field_maps::{Mono, poly2};
use super::{Applied, C32, Ctx};

/// `key(x).abs().amax().clamp(min=floor)` over `x` ([`min_max_by`]'s rule), a NaN kept.
pub(super) fn peak_abs<T: Copy>(x: &[T], key: impl Fn(T) -> f32, floor: f32) -> f32 {
    let mag = |v: T| key(v).abs();
    let m = min_max_by(x, mag).map_or(0.0, |(_, hi)| mag(hi));
    if m.is_nan() { m } else { m.max(floor) }
}

/// The synthetic Halbach field (Hz) of one sample from its draws `r`.
fn halbach_field(r: &[f32], h: usize, w: usize, peak: f32, threads: usize) -> Result<Vec<f32>> {
    let mut f = poly2(
        &[
            (r[0], Mono::One, Some(0.05)),
            (r[1], Mono::X, Some(0.1)),
            (r[2], Mono::Y, Some(0.1)),
            (r[3], Mono::X2, None),
            (r[4], Mono::Y2, None),
            (r[5], Mono::Xy, Some(0.3)),
        ],
        h,
        w,
    );
    let mean = (f.iter().map(|&v| v as f64).sum::<f64>() / (h * w) as f64) as f32;
    f.iter_mut().for_each(|v| *v -= mean);
    let top = peak_abs(&f, |v| v, 1e-8);
    let (hl, wl) = ((h / 16).max(2), (w / 16).max(2));
    let mut n = vec![0f32; h * w];
    bicubic(&r[6..], [1, hl, wl], [h, w], &mut n, false, threads)?;
    let ntop = peak_abs(&n, |v| v, 1e-8);
    Ok(f.iter()
        .zip(&n)
        .map(|(&a, &b)| a / top * peak * 0.8 + b / ntop * peak * 0.2)
        .collect())
}

pub(super) fn b0_geometric(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let axis = "b0_geometric_distortion";
    let (given, max) = ctx.endpoint_override(axis, "b0_strength", "max_b0_strength", 1.0)?;
    let strength = given.unwrap_or(ctx.theta * max);
    let dwell = ctx.opt("dwell_time", 5e-5)?;
    let pe_divisor = match ctx.opt_str("sequence", "spin_warp")? {
        "spin_warp" => 0.0,
        "epi" => 8.0,
        s => {
            return Err(Error::Value(format!(
                "sequence must be one of ['epi', 'spin_warp']; got {s:?}."
            )));
        }
    };
    let [b, c, h, w] = ctx.shape;
    let per = 6 + (h / 16).max(2) * (w / 16).max(2);
    let z = Src::new(ctx.draws, ctx.stream, "randn", Kind::Normal, b, per, per, 0)?;
    let peak = (600.0 * strength) as f32;
    let bw = 1.0 / (w as f64 * dwell);
    let (sx, sy) = (bw as f32, (pe_divisor / bw) as f32);
    let (gx, gy) = (
        (2.0 / w.saturating_sub(1).max(1) as f64) as f32,
        (2.0 / h.saturating_sub(1).max(1) as f64) as f32,
    );
    let (ys, xs) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
    let mut grid = Vec::with_capacity(b * h * w * 2);
    for s in 0..b {
        let field = halbach_field(&z.sample(s)?, h, w, peak, ctx.threads)?;
        for (i, &df) in field.iter().enumerate() {
            grid.extend([xs[i % w] + df / sx * gx, ys[i / w] + df * sy * gy]);
        }
    }
    let (re, im): (Vec<f32>, Vec<f32>) = buf.iter().map(|v| (v.re, v.im)).unzip();
    let (mut rr, mut ri) = (vec![0f32; buf.len()], vec![0f32; buf.len()]);
    for (src, dst) in [(&re, &mut rr), (&im, &mut ri)] {
        grid_sample_2d(
            src,
            [b, c, h, w],
            &grid,
            [h, w],
            dst,
            Padding::Border,
            true,
            ctx.threads,
        )?;
    }
    for ((v, &a), &bb) in buf.iter_mut().zip(&rr).zip(&ri) {
        *v = C32::new(a, bb);
    }
    Ok(Applied::Done)
}
