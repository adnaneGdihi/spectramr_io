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
//!   [`grid_sample_2d`] (border, align_corners true) of the complex image into the output. Draw
//!   `randn`, `6 + h w` normals per sample (the owner's `per_sample_randn` under
//!   `rng_scope(seed)`, coefficients first); natively the stream at that layout, so the field is
//!   linear in θ. No θ shortcut: at θ = 0 the identity grid still resamples, as the owner's.
//!   `external_b0_field` is refused as an input: the owner's delegate drops it in `**kw`.
//!
//! Equivalence given the owner's draws: the field in the owner's float32 order except its mean
//! (summed in float64 here, torch's float32 cascade there), the upsampling and the sampling
//! bitwise given the field. No FFT: the error is the mean's rounding carried through the grid.
//! Peak memory: one grid, `2 B H W` float32, beyond the output.

use super::super::core::error::Result;
use super::super::core::names::{List, Names};
use super::super::kernels::interp::bicubic::bicubic;
use super::super::kernels::interp::grid_sample::{Padding, grid_sample_2d};
use super::super::kernels::math::axis::linspace_f32;
use super::super::kernels::select::peak_abs;
use super::draws::Kind;
use super::field_maps::{Mono, poly2};
use super::op_read::endpoint_override;
use super::{Applied, C32, Ctx};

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

// Sorted, with a closing full stop: b0_drift prints its own spelling of the same two names.
const SEQUENCE: Names<f64> = Names::pairs(
    &[("epi", 8.0), ("spin_warp", 0.0)],
    "sequence must be one of {legal}; got {name:?}.",
    List::Brackets,
);

super::op::opts!(Gather B0Geometric = "b0_geometric_distortion" by b0_geometric {
    max_b0_strength: f64 = opt(1.0),
    b0_strength: Option<f64> = opt_given(),
    dwell_time: f64 = opt(5e-5),
    sequence: String = opt_str("spin_warp"),
});

/// D10b past its checks and draw: the draws (`6 + hl wl` per sample), `P = 600 strength`, the
/// readout and PE divisors `(BW, 8 / BW or 0)` and the grid steps `(2 / (W - 1), 2 / (H - 1))`.
pub(crate) type GeoSetup<'a> = (super::draws::Src<'a>, f32, (f32, f32), (f32, f32));

pub(crate) fn b0_geometric_setup<'a>(o: &B0Geometric, ctx: &Ctx<'a>) -> Result<GeoSetup<'a>> {
    let axis = "b0_geometric_distortion";
    let (over, endpoint) = (
        ("b0_strength", o.b0_strength),
        ("max_b0_strength", o.max_b0_strength),
    );
    let (given, max) = endpoint_override(axis, over, endpoint, 1.0)?;
    let strength = given.unwrap_or(ctx.theta * max);
    let dwell = o.dwell_time;
    let pe_divisor = SEQUENCE.parse(&o.sequence)?;
    let [b, _, h, w] = ctx.shape;
    let per = 6 + (h / 16).max(2) * (w / 16).max(2);
    let z = ctx.draw("randn", Kind::Normal, b, per)?;
    let peak = (600.0 * strength) as f32;
    let bw = 1.0 / (w as f64 * dwell);
    let (sx, sy) = (bw as f32, (pe_divisor / bw) as f32);
    let (gx, gy) = (
        (2.0 / w.saturating_sub(1).max(1) as f64) as f32,
        (2.0 / h.saturating_sub(1).max(1) as f64) as f32,
    );
    Ok((z, peak, (sx, sy), (gx, gy)))
}

pub(super) fn b0_geometric(
    o: &B0Geometric,
    ctx: &Ctx,
    x: &[C32],
    out: &mut [C32],
) -> Result<Applied> {
    b0_geometric_field(o, ctx, x, out, None)
}

/// The applied field `(B H W, Hz)` and the PE shift `df sy` (pixels), the twin's `last_b0_field`
/// and `last_pe_shift_field`.
pub(crate) type Field2 = (Vec<f32>, Vec<f32>);

/// [`b0_geometric`], also collecting the field of every sample into `keep` when given.
pub(crate) fn b0_geometric_field(
    o: &B0Geometric,
    ctx: &Ctx,
    x: &[C32],
    out: &mut [C32],
    mut keep: Option<&mut Field2>,
) -> Result<Applied> {
    let (z, peak, (sx, sy), (gx, gy)) = b0_geometric_setup(o, ctx)?;
    let [b, c, h, w] = ctx.shape;
    let (ys, xs) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
    let mut grid = Vec::with_capacity(b * h * w * 2);
    for s in 0..b {
        let field = halbach_field(&z.sample(s)?, h, w, peak, ctx.threads)?;
        if let Some((hz, pe)) = keep.as_deref_mut() {
            hz.extend_from_slice(&field);
            pe.extend(field.iter().map(|&df| df * sy));
        }
        for (i, &df) in field.iter().enumerate() {
            grid.extend([xs[i % w] + df / sx * gx, ys[i / w] + df * sy * gy]);
        }
    }
    grid_sample_2d(
        x,
        [b, c, h, w],
        &grid,
        [h, w],
        out,
        Padding::Border,
        true,
        ctx.threads,
    )?;
    Ok(Applied::Computed)
}
