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
//! libm against SLEEF), the phasor as `z / |z|` (`kernels::math::phasor`, within a few ulp of the
//! owner's `atan2`/`cos`/`sin`), the complex add as torch's `a + alpha b`; a few ulp. Peak memory, `N` the input's element count: D54 the two
//! maps and `Δ` at the maps' own extent (`(B or 1, C or 1, H, W)`); D53 `|x|`, the support `B H W`,
//! two fields and the washout `2 B H W`, and up to two given maps `2 N`. The add is chunk-parallel
//! (`try_for_chunks`), each element from its own value, so the result does not depend on the thread
//! count. SIMD: the in-phase add is `kernels::math::phasor`'s (packed float64 `sqrt`/`div`).

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::kernels::math::canon::canonical_nan;
use super::super::kernels::math::elem::Elem;
use super::super::kernels::math::elementwise::{CHUNK, magnitude_threads, try_for_chunks};
use super::super::kernels::math::phasor;
use super::super::kernels::select::quantile::{QUANTILE_MAX_ELEMS, quantile_torch_threads};
use super::draws::Kind;
use super::inputs::{lifted_dims, lifted_map, lifted_map_to, voxel_mm_or_none};
use super::op_read::retired_repr;
use super::smooth::smooth_field;
use super::support::object_support_by;
use super::{Ctx, DataMut};

super::op::opts!(Core ImperfectFatSat = "imperfect_fat_sat" by imperfect_fat_sat {
    fat_fraction: (f64, String) = opt_shown(0.1),
    band_hz: (f64, String) = opt_shown(100.0),
    max_db0_hz: f64 = opt(300.0),
});
super::op::opts!(Core ImperfectInversion = "imperfect_inversion" by imperfect_inversion {
    ti_ms: Option<Meta> = opt_raw(),
    max_inefficiency: f64 = opt(0.3),
});

/// `x + Δ u(x)` element-wise; `delta(plane, p0, d)` fills `d` with `Δ` of plane `plane` (of `n`
/// elements) at positions `p0..p0 + d.len()`.
fn add_in_phase(
    out: DataMut,
    n: usize,
    threads: usize,
    delta: impl Fn(usize, usize, &mut [f32]) + Sync,
) -> Result<()> {
    // `Δ` of the `len` elements from flat index `start`, plane by plane.
    let fill = |start: usize, d: &mut [f32]| {
        let mut at = 0;
        while at < d.len() {
            let (q, p0) = ((start + at) / n, (start + at) % n);
            let len = (n - p0).min(d.len() - at);
            delta(q, p0, &mut d[at..at + len]);
            at += len;
        }
    };
    match out {
        DataMut::Complex(z) => try_for_chunks(z, threads, |start, piece| {
            let mut d = vec![0f32; piece.len().min(CHUNK)];
            fill(start, &mut d);
            phasor::add_in_phase(piece, &d);
            canonical_nan(piece);
            Ok(())
        }),
        DataMut::Real(x) => try_for_chunks(x, threads, |start, piece| {
            let mut d = vec![0f32; piece.len().min(CHUNK)];
            fill(start, &mut d);
            piece.iter_mut().zip(&d).for_each(|(v, &d)| {
                *v = (*v + d * if *v < 0.0 { -1.0 } else { 1.0 }).canon();
            });
            Ok(())
        }),
    }
}

/// D54 past its checks (`None` at θ <= 0): the maps' extent `(bm, cm)`, `T1` and `PD` at that
/// extent, `f32(1 + κ)` and `-ti`.
pub(crate) type InversionSetup = ((usize, usize), Vec<f32>, Vec<f32>, f32, f32);

pub(crate) fn inversion_setup(o: &ImperfectInversion, ctx: &Ctx) -> Result<Option<InversionSetup>> {
    let axis = "imperfect_inversion";
    voxel_mm_or_none(ctx, axis)?;
    let (Some(t1_dims), Some(pd_dims)) = (
        lifted_dims(ctx, "qmaps.t1", axis)?,
        lifted_dims(ctx, "qmaps.pd", axis)?,
    ) else {
        return Err(Error::Value(format!(
            "degradation '{axis}' requires input qmaps but none was given"
        )));
    };
    let ti = match &o.ti_ms {
        Some(Meta::Float(v)) if *v > 0.0 => *v,
        Some(Meta::Int(v)) if *v > 0 => *v as f64,
        Some(Meta::Bool(true)) => 1.0,
        v => {
            let shown = v.as_ref().map_or_else(|| "None".to_owned(), retired_repr);
            return Err(Error::Value(format!(
                "imperfect_inversion needs a positive ti_ms (no default), got {shown}"
            )));
        }
    };
    let ineff = o.max_inefficiency;
    if ctx.theta <= 0.0 {
        return Ok(None);
    }
    // `Δ` depends on the maps only: computed once per map pixel, at the extent they vary over.
    let [b, c, h, w] = ctx.shape;
    let (bm, cm) = (
        if t1_dims[0] > 1 || pd_dims[0] > 1 {
            b
        } else {
            1
        },
        if t1_dims[1] > 1 || pd_dims[1] > 1 {
            c
        } else {
            1
        },
    );
    let small = [bm, cm, h, w];
    let (Some(t1), Some(pd)) = (
        lifted_map_to(ctx, "qmaps.t1", axis, small)?,
        lifted_map_to(ctx, "qmaps.pd", axis, small)?,
    ) else {
        unreachable!("both maps were found above");
    };
    let (gain, neg_ti) = ((1.0 + (1.0 - ineff * ctx.theta)) as f32, -ti as f32);
    Ok(Some(((bm, cm), t1, pd, gain, neg_ti)))
}

fn imperfect_inversion(o: &ImperfectInversion, ctx: &Ctx, out: DataMut) -> Result<()> {
    let Some(((bm, cm), t1, pd, gain, neg_ti)) = inversion_setup(o, ctx)? else {
        return Ok(());
    };
    let [_, c, h, w] = ctx.shape;
    let d: Vec<f32> = t1
        .iter()
        .zip(&pd)
        .map(|(&t, &p)| {
            let e = ((1.0 / t) * neg_ti).exp();
            p * ((1.0 - gain * e).abs() - (1.0 - 2.0 * e).abs())
        })
        .collect();
    let n = h * w;
    add_in_phase(out, n, ctx.threads, |q, p0, dst| {
        let (s, k) = (q / c, q % c);
        let plane = (if bm > 1 { s } else { 0 }) * cm + if cm > 1 { k } else { 0 };
        dst.copy_from_slice(&d[plane * n + p0..][..dst.len()]);
    })
}

/// D53 past its checks: the two draws, the given `b0_map_hz` and `fat_map` (full shape), and
/// `f32(θ max_db0)`, `f32(θ)`, `f32(fat_fraction)`, `f32(band_hz)`.
pub(crate) struct FatSatSetup<'a> {
    pub r_b0: super::draws::Src<'a>,
    pub r_fat: super::draws::Src<'a>,
    pub b0_map: Option<Vec<f32>>,
    pub fat_map: Option<Vec<f32>>,
    pub a: f32,
    pub t: f32,
    pub ffs: f32,
    pub band: f32,
}

pub(crate) fn fat_sat_setup<'a>(
    o: &ImperfectFatSat,
    ctx: &Ctx<'a>,
) -> Result<Option<FatSatSetup<'a>>> {
    let axis = "imperfect_fat_sat";
    voxel_mm_or_none(ctx, axis)?;
    let band = o.band_hz.0;
    if band.is_nan() || band <= 0.0 {
        return Err(Error::Value(format!(
            "band_hz must be positive, got {}",
            o.band_hz.1
        )));
    }
    let ff = o.fat_fraction.0;
    if !(0.0..=1.0).contains(&ff) {
        return Err(Error::Value(format!(
            "fat_fraction must be in [0, 1], got {}",
            o.fat_fraction.1
        )));
    }
    let max_db0 = o.max_db0_hz;
    if ctx.theta <= 0.0 {
        return Ok(None);
    }
    let b = ctx.shape[0];
    Ok(Some(FatSatSetup {
        r_b0: ctx.draw_at("rand", Kind::Uniform, b, 16, 32, 0)?,
        r_fat: ctx.draw_at("fat", Kind::Uniform, b, 16, 32, 16)?,
        b0_map: lifted_map(ctx, "b0_map_hz", axis)?,
        fat_map: lifted_map(ctx, "fat_map", axis)?,
        a: (ctx.theta * max_db0) as f32,
        t: ctx.theta as f32,
        ffs: ff as f32,
        band: band as f32,
    }))
}

fn imperfect_fat_sat(o: &ImperfectFatSat, ctx: &Ctx, out: DataMut) -> Result<()> {
    let Some(FatSatSetup {
        r_b0,
        r_fat,
        b0_map,
        fat_map,
        a,
        t,
        ffs,
        band,
    }) = fat_sat_setup(o, ctx)?
    else {
        return Ok(());
    };
    let shape @ [b, c, h, w] = ctx.shape;
    let n = h * w;
    let wash = |db0: f32| {
        let r = db0 / band;
        1.0 - (-(r * r)).exp()
    };
    // Per sample, `H W`: the fat field `0.5 (1 + s_fat)` and the washout of `θ max_db0 s_b0`.
    let (mut half_fat, mut washout) = (Vec::new(), Vec::new());
    for s in 0..b {
        if b0_map.is_none() {
            let s_b0 = smooth_field(&r_b0.sample(s)?, 1.5, h, w, ctx.threads)?;
            washout.extend(s_b0.iter().map(|&v| wash(a * v)));
        }
        if fat_map.is_none() {
            let s_fat = smooth_field(&r_fat.sample(s)?, 1.5, h, w, ctx.threads)?;
            half_fat.extend(s_fat.iter().map(|&v| 0.5 * (1.0 + v)));
        }
    }
    let (support, levels) = if fat_map.is_none() {
        let mut mags = vec![0f32; b * c * n];
        match &out {
            DataMut::Complex(z) => magnitude_threads(z, &mut mags, ctx.threads)?,
            DataMut::Real(x) => mags
                .iter_mut()
                .zip(x.iter())
                .for_each(|(m, v)| *m = v.abs()),
        }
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
    add_in_phase(out, n, ctx.threads, |q, p0, dst| {
        let (s, at) = (q / c, q * n + p0);
        for (j, v) in dst.iter_mut().enumerate() {
            let (i, p) = (at + j, s * n + p0 + j);
            let fat = match &fat_map {
                Some(m) => m[i],
                None => ffs * levels[q] * half_fat[p] * support[p],
            };
            *v = fat
                * match &b0_map {
                    Some(m) => wash(t * m[i]),
                    None => washout[p],
                };
        }
    })
}
