//! Magnetisation preparation (`catalogue/transmit_prep.py`, family vii), a residual added in phase
//! with the local image: `x + Δ u(x)`, `u` the unit phasor `polar(1, angle(x))` of a complex `x`
//! (`(1, 0)` at 0) or the sign of a real one (1 at 0); the input keeps its dtype.
//!
//! - D54 `imperfect_inversion`: `Δ = pd (|M(κ)| - |M(1)|)`, `M(k) = 1 - f32(1 + k) exp(-ti_ms /
//!   t1)`, `κ = 1 - θ max_inefficiency`, from the `qmaps.t1` and `qmaps.pd` inputs (lifted and
//!   broadcast as `lift_maps`); `ti_ms` has no default. Deterministic. `voxel_mm` is required and
//!   unread, as the owner.
//!
//! - D53 `imperfect_fat_sat`: `Δ = F (1 - exp(-(ΔB0 / band_hz)^2))`, `ΔB0 = f32(θ max_db0_hz)
//!   s_b0` (or `θ b0_map_hz`), `F = f32(fat_fraction) p99 (0.5 (1 + s_fat)) support` (or
//!   `fat_map`), `s_b0`, `s_fat` two unit-peak smooth fields ([`smooth_field`]), `p99` each
//!   `(sample, coil)` plane's `robust_quantile(|x|, 0.99)` floored at 1e-12, `support` the object
//!   support ([`object_support_by`]). Draws `rand` and `fat`, 16 uniforms per sample each (the
//!   owner's two generators, `seed` and `_fat_seed(seed)`, `per_sample_rand(B, 4, 4)`); natively
//!   the call's stream at stride 32, `rand` at 0 and `fat` at 16, so both fields do not depend
//!   on θ. `voxel_mm` is required and unread.
//!
//! Equivalence: the owner's float32 order (`-ti / t1` as torch's `reciprocal(t1) * -ti`, `exp`
//! libm against SLEEF), `atan2`/`cos`/`sin` libm, the complex add as torch's `a + alpha b`
//! (`elementwise::add_alpha`); a few ulp. Peak memory, `N` the input's element count: D54 two lifted
//! maps and `Δ`, `3 N` float32; D53 `|x|` and `Δ`, `2 N`, plus the support `B H W`, two fields
//! `2 H W` and up to two given maps `2 N`. No SIMD dispatch: the loops are `exp`/`atan2`/`sin_cos`
//! bound (libm, scalar), not bandwidth bound.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::elementwise::{add_alpha, mul_real};
use super::super::kernels::select::quantile::{QUANTILE_MAX_ELEMS, quantile_torch_threads};
use super::draws::Kind;
use super::inputs::{lifted_map, voxel_mm_or_none};
use super::smooth::smooth_field;
use super::support::object_support_by;
use super::{C32, Ctx, DataMut, Opt};

/// `x + d u(x)` element-wise, `d` of the input's element count.
fn add_in_phase(out: DataMut, d: &[f32]) {
    match out {
        DataMut::Complex(z) => z.iter_mut().zip(d).for_each(|(v, &d)| {
            let (s, c) = v.im.atan2(v.re).sin_cos();
            *v = add_alpha(*v, mul_real(C32::new(c, s), d));
        }),
        DataMut::Real(x) => x.iter_mut().zip(d).for_each(|(v, &d)| {
            *v += d * if *v < 0.0 { -1.0 } else { 1.0 };
        }),
    }
}

pub(super) fn imperfect_inversion(ctx: &Ctx, out: DataMut) -> Result<()> {
    let axis = "imperfect_inversion";
    voxel_mm_or_none(ctx, axis)?;
    let (Some(t1), Some(pd)) = (
        lifted_map(ctx, "qmaps.t1", axis)?,
        lifted_map(ctx, "qmaps.pd", axis)?,
    ) else {
        return Err(Error::Value(format!(
            "degradation '{axis}' requires input qmaps but none was given"
        )));
    };
    let ti = match ctx.opt_raw("ti_ms") {
        Some(Opt::Num(v)) if *v > 0.0 => *v,
        Some(Opt::Int(v)) if *v > 0 => *v as f64,
        v => {
            let shown = v.map_or_else(|| "None".to_owned(), Opt::py_repr);
            return Err(Error::Value(format!(
                "imperfect_inversion needs a positive ti_ms (no default), got {shown}"
            )));
        }
    };
    let ineff = ctx.opt("max_inefficiency", 0.3)?;
    if ctx.theta <= 0.0 {
        return Ok(());
    }
    let (gain, neg_ti) = ((1.0 + (1.0 - ineff * ctx.theta)) as f32, -ti as f32);
    let d: Vec<f32> = t1
        .iter()
        .zip(&pd)
        .map(|(&t, &p)| {
            let e = ((1.0 / t) * neg_ti).exp();
            p * ((1.0 - gain * e).abs() - (1.0 - 2.0 * e).abs())
        })
        .collect();
    add_in_phase(out, &d);
    Ok(())
}

fn repr(ctx: &Ctx, name: &str, v: f64) -> String {
    ctx.opt_raw(name)
        .map_or_else(|| Opt::Num(v).py_repr(), Opt::py_repr)
}

pub(super) fn imperfect_fat_sat(ctx: &Ctx, out: DataMut) -> Result<()> {
    let axis = "imperfect_fat_sat";
    voxel_mm_or_none(ctx, axis)?;
    let band = ctx.opt("band_hz", 100.0)?;
    if band.is_nan() || band <= 0.0 {
        return Err(Error::Value(format!(
            "band_hz must be positive, got {}",
            repr(ctx, "band_hz", band)
        )));
    }
    let ff = ctx.opt("fat_fraction", 0.1)?;
    if !(0.0..=1.0).contains(&ff) {
        return Err(Error::Value(format!(
            "fat_fraction must be in [0, 1], got {}",
            repr(ctx, "fat_fraction", ff)
        )));
    }
    let max_db0 = ctx.opt("max_db0_hz", 300.0)?;
    if ctx.theta <= 0.0 {
        return Ok(());
    }
    let shape @ [b, c, h, w] = ctx.shape;
    let (n, per) = (h * w, c * h * w);
    let r_b0 = ctx.draw_at("rand", Kind::Uniform, b, 16, 32, 0)?;
    let r_fat = ctx.draw_at("fat", Kind::Uniform, b, 16, 32, 16)?;
    let b0_map = lifted_map(ctx, "b0_map_hz", axis)?;
    let fat_map = lifted_map(ctx, "fat_map", axis)?;
    let mags: Vec<f32> = match &out {
        DataMut::Complex(z) => z.iter().map(|v| v.norm()).collect(),
        DataMut::Real(x) => x.iter().map(|v| v.abs()).collect(),
    };
    let (support, levels) = if fat_map.is_none() {
        let levels = mags
            .chunks(n)
            .map(|m| {
                let l = quantile_torch_threads(m, 0.99, QUANTILE_MAX_ELEMS, ctx.threads)?;
                Ok(if l < 1e-12 { 1e-12 } else { l })
            })
            .collect::<Result<Vec<f32>>>()?;
        (object_support_by(|i| mags[i], shape, 0.0), levels)
    } else {
        (Vec::new(), Vec::new())
    };
    let (a, t, ffs, band) = (
        (ctx.theta * max_db0) as f32,
        ctx.theta as f32,
        ff as f32,
        band as f32,
    );
    let mut d = vec![0f32; b * per];
    for (s, ds) in d.chunks_exact_mut(per).enumerate() {
        let s_b0 = smooth_field(&r_b0.sample(s)?, 1.5, h, w);
        let s_fat = smooth_field(&r_fat.sample(s)?, 1.5, h, w);
        for (k, v) in ds.iter_mut().enumerate() {
            let (i, p) = (s * per + k, k % n);
            let db0 = b0_map.as_ref().map_or(a * s_b0[p], |m| t * m[i]);
            let fat = fat_map.as_ref().map_or_else(
                || ffs * levels[s * c + k / n] * (0.5 * (1.0 + s_fat[p])) * support[s * n + p],
                |m| m[i],
            );
            let r = db0 / band;
            *v = fat * (1.0 - (-(r * r)).exp());
        }
    }
    add_in_phase(out, &d);
    Ok(())
}
