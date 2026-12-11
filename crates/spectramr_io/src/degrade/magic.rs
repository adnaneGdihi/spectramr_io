//! D18 `magic_angle` (`slice2d/fields.py::_delegate_magic_angle` ->
//! `digital_twin/magic_angle.py::simulate_magic_angle`, family iv), image space: collagen patches
//! (ellipses centred on the anatomy support, [`anatomy_support`]) see `T2_eff = T2_base + (T2_magic
//! - T2_base) exp(-3 |3 cos² ϑ - 1|)`, `ϑ = π/2 sin(π f x + φ)` along readout, and `x` is scaled by
//! `1 + (e^{-TE/T2_eff} / e^{-TE/T2_base} - 1) mask`; `T2_magic` moves from `t2_base` to
//! `t2_magic` with θ. `tissue_class` other than `msk` returns `x`; a `foreground_mask` input
//! (`(B or 1, 1, H, W)` or `(B or 1, H, W)`) is intersected with the support.
//!
//! Draw `rand`, `2 + 3 * 64` uniforms per sample (`torch.rand(B, 194)` under `rng_scope(seed)`:
//! frequency, phase, then 64 centre, `ry` and `rx` slots); natively the stream at that layout.
//! The patches do not depend on θ. Equivalence given the draws: every step in the owner's
//! float32 order (the CDF summed in float64 as torch's CPU `cumsum`), `sin`/`cos`/`exp` libm
//! against SLEEF, so a patch edge or the support threshold could flip only at an exact tie. A
//! patch is tested only on the rows and columns whose own term is below one, which the sum of the
//! two non-negative terms can never undercut, so the mask is the full-image test's. The table op
//! reads `x` and writes `out` in one pass ([`magic_angle_into`]).
//! Peak memory: one `H W` modulation per sample.

use super::super::core::error::Result;
use super::super::core::meta::Meta;
use super::super::kernels::math::axis::linspace_f32;
use super::super::kernels::math::elementwise::mul_field_threads;
use super::draws::Kind;
use super::kspace::{Mul, Per, scale};
use super::support::object_support;
use super::{Applied, C32, Ctx};

const SLOTS: usize = 64;

super::op::opts!(Gather MagicAngle = "magic_angle" by magic_angle_into {
    te: f64 = opt(20.0),
    t2_base: f64 = opt(10.0),
    t2_magic: f64 = opt(30.0),
    collagen_fraction: f64 = opt(0.30),
    tissue_class: Option<Meta> = opt_raw(),
});

/// `_anatomy_support`: per sample `|x|` over the coils above `0.05` of its peak (floored at 1e-8),
/// the whole FOV when empty, times the `foreground_mask` input.
fn anatomy_support(ctx: &Ctx, x: &[C32]) -> Result<Vec<f32>> {
    let [b, _, h, w] = ctx.shape;
    let n = h * w;
    let mut s = object_support(x, ctx.shape, 1e-8, ctx.threads)?;
    for out in s.chunks_mut(n) {
        if out.iter().sum::<f32>() < 1.0 {
            out.fill(1.0);
        }
    }
    if let Some(a) = ctx.inputs.get("foreground_mask") {
        // The owner squeezes a 4-D mask's channel axis, then broadcasts against (B, H, W).
        let mut view = a.clone();
        if let [bb, hh, ww] = a.shape[..] {
            view.shape = vec![bb, 1, hh, ww];
        }
        let m = view.broadcast("magic_angle", [b, 1, h, w])?;
        s.iter_mut().zip(&m).for_each(|(v, &f)| *v *= f);
    }
    Ok(s)
}

/// In place (the twin's stage).
pub(super) fn magic_angle(o: &MagicAngle, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    if let Some(m) = modulation(o, ctx, buf)? {
        scale(buf, ctx.shape, Mul::Real(&m), Per::Point, ctx.threads)?;
    }
    Ok(Applied::Done)
}

/// `out = x` times the modulation, one pass (the table op).
fn magic_angle_into(o: &MagicAngle, ctx: &Ctx, x: &[C32], out: &mut [C32]) -> Result<Applied> {
    match modulation(o, ctx, x)? {
        Some(m) => mul_field_threads(Some(x), &m, ctx.shape[2] * ctx.shape[3], out, ctx.threads)?,
        // `Done`, not `Identity`: the owner still lifts a real input to complex (its magnitude).
        None => out.copy_from_slice(x),
    }
    Ok(Applied::Done)
}

/// The per-sample `H W` modulation; `None` for a tissue class the owner leaves untouched.
fn modulation(o: &MagicAngle, ctx: &Ctx, x: &[C32]) -> Result<Option<Vec<f32>>> {
    let te = o.te;
    let t2_base = o.t2_base;
    let t2_magic = t2_base + (o.t2_magic - t2_base) * ctx.theta;
    let cf = o.collagen_fraction;
    // Any tissue_class but "msk" (None or a non-string included) is the owner's no-op, so the
    // value is read as given rather than refused.
    let msk = match &o.tissue_class {
        None => true,
        Some(Meta::Str(t)) => t == "msk",
        Some(_) => false,
    };
    let [b, _, h, w] = ctx.shape;
    let u = ctx.draw("rand", Kind::Uniform, b, 2 + 3 * SLOTS)?;
    if !msk {
        return Ok(None);
    }
    let (xs, ys) = (linspace_f32(-1.0, 1.0, w), linspace_f32(-1.0, 1.0, h));
    let support = anatomy_support(ctx, x)?;
    let rs = 1.0 + 2.0 * (cf - 0.05).max(0.0);
    let area = std::f64::consts::PI * (0.07 * rs) * (0.105 * rs);
    let (pi, rs32) = (std::f64::consts::PI as f32, rs as f32);
    let d_t2 = (t2_magic - t2_base) as f32;
    let base = (-te / t2_base).exp() as f32;
    let n = h * w;
    let mut modulation = Vec::with_capacity(b * n);
    for s in 0..b {
        let r = u.sample(s)?;
        let sup = &support[s * n..][..n];
        let (freq, phase) = (r[0] * 3.0 + 1.0, r[1] * 2.0 * pi);
        let boost: Vec<f32> = xs
            .iter()
            .map(|&x| {
                let o = (std::f64::consts::FRAC_PI_2 as f32) * (freq * pi * x + phase).sin();
                let cs = o.cos();
                let dip = (3.0 * (cs * cs) - 1.0).abs();
                let t2 = t2_base as f32 + d_t2 * (-3.0f32 * dip).exp();
                ((-te as f32) / t2).exp() / base
            })
            .collect();
        let frac = (sup.iter().map(|&v| v as f64).sum::<f64>() as f32 / n as f32).max(1e-3) as f64;
        let patches = (cf * frac * 4.0 / area)
            .round_ties_even()
            .clamp(1.0, SLOTS as f64) as usize;
        let mut acc = 0f64;
        let cdf: Vec<f32> = sup
            .iter()
            .map(|&v| {
                acc += (v + 1e-12f32) as f64;
                acc as f32
            })
            .collect();
        let last = cdf[n - 1];
        let mut inside = vec![false; n];
        for k in 0..patches {
            let target = r[2 + k] * last;
            let idx = cdf.partition_point(|&c| c <= target).min(n - 1);
            let cy = 2.0 * (idx / w) as f32 / (h.saturating_sub(1).max(1)) as f32 - 1.0;
            let cx = 2.0 * (idx % w) as f32 / (w.saturating_sub(1).max(1)) as f32 - 1.0;
            let ry = (r[2 + SLOTS + k] * 0.1 + 0.02) * rs32;
            let rx = (r[2 + 2 * SLOTS + k] * 0.15 + 0.03) * rs32;
            let cols: Vec<(usize, f32)> = (xs.iter().enumerate())
                .map(|(j, &x)| (j, ((x - cx) / rx) * ((x - cx) / rx)))
                .filter(|&(_, d)| d < 1.0)
                .collect();
            for (i, &y) in ys.iter().enumerate() {
                let dy = (y - cy) / ry;
                let dy2 = dy * dy;
                if dy2 < 1.0 {
                    let row = &mut inside[i * w..][..w];
                    cols.iter().for_each(|&(j, dx2)| row[j] |= dx2 + dy2 < 1.0);
                }
            }
        }
        modulation.extend((0..n).map(|p| {
            let mask = f32::from(u8::from(inside[p])) * sup[p];
            1.0 + (boost[p % w] - 1.0) * mask
        }));
    }
    Ok(Some(modulation))
}
