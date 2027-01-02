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

/// D54 past its checks: `T1` and `PD` at the extent `(bm, cm)` they vary over, `f32(1 + κ)` and
/// `-ti`.
pub(crate) struct InversionSetup {
    pub bm: usize,
    pub cm: usize,
    pub t1: Vec<f32>,
    pub pd: Vec<f32>,
    pub gain: f32,
    pub neg_ti: f32,
}

/// The `(bm, cm)` of maps of batch and channel extents `dims` in a batch of `(b, c)`.
pub(super) fn joint_extent(dims: [[usize; 2]; 2], (b, c): (usize, usize)) -> (usize, usize) {
    let varies = |k: usize| dims.iter().any(|d| d[k] > 1);
    (if varies(0) { b } else { 1 }, if varies(1) { c } else { 1 })
}

impl ImperfectInversion {
    /// The refusal of a call without both maps.
    pub(super) fn no_maps() -> Error {
        Error::Value(
            "degradation 'imperfect_inversion' requires input qmaps but none was given".into(),
        )
    }

    pub(super) fn ti(&self) -> Result<f64> {
        match &self.ti_ms {
            Some(Meta::Float(v)) if *v > 0.0 => Ok(*v),
            Some(Meta::Int(v)) if *v > 0 => Ok(*v as f64),
            Some(Meta::Bool(true)) => Ok(1.0),
            v => {
                let shown = v.as_ref().map_or_else(|| "None".to_owned(), retired_repr);
                Err(Error::Value(format!(
                    "imperfect_inversion needs a positive ti_ms (no default), got {shown}"
                )))
            }
        }
    }

    /// `f32(1 + κ)`.
    pub(super) fn gain(&self, theta: f64) -> f32 {
        (1.0 + (1.0 - self.max_inefficiency * theta)) as f32
    }
}

pub(crate) fn inversion_setup(o: &ImperfectInversion, ctx: &Ctx) -> Result<Option<InversionSetup>> {
    let axis = "imperfect_inversion";
    voxel_mm_or_none(ctx, axis)?;
    let (Some(t1_dims), Some(pd_dims)) = (
        lifted_dims(ctx, "qmaps.t1", axis)?,
        lifted_dims(ctx, "qmaps.pd", axis)?,
    ) else {
        return Err(ImperfectInversion::no_maps());
    };
    let ti = o.ti()?;
    if ctx.theta <= 0.0 {
        return Ok(None);
    }
    let [b, c, h, w] = ctx.shape;
    let (bm, cm) = joint_extent([t1_dims, pd_dims].map(|d| [d[0], d[1]]), (b, c));
    let small = [bm, cm, h, w];
    let (Some(t1), Some(pd)) = (
        lifted_map_to(ctx, "qmaps.t1", axis, small)?,
        lifted_map_to(ctx, "qmaps.pd", axis, small)?,
    ) else {
        unreachable!("both maps were found above");
    };
    Ok(Some(InversionSetup {
        bm,
        cm,
        t1,
        pd,
        gain: o.gain(ctx.theta),
        neg_ti: -ti as f32,
    }))
}

fn imperfect_inversion(o: &ImperfectInversion, ctx: &Ctx, out: DataMut) -> Result<()> {
    match inversion_setup(o, ctx)? {
        Some(s) => add_recovery(&s, ctx, out),
        None => Ok(()),
    }
}

/// `out += pd (|M(κ)| - |M(1)|)` in phase; computed once per map pixel, at the maps' extent.
pub(super) fn add_recovery(s: &InversionSetup, ctx: &Ctx, out: DataMut) -> Result<()> {
    let [_, c, h, w] = ctx.shape;
    let n = h * w;
    let mut d = vec![0f32; s.t1.len()];
    try_for_chunks(&mut d, ctx.threads, |at, d| {
        for ((d, &t), &p) in d.iter_mut().zip(&s.t1[at..]).zip(&s.pd[at..]) {
            let e = ((1.0 / t) * s.neg_ti).exp();
            *d = p * ((1.0 - s.gain * e).abs() - (1.0 - 2.0 * e).abs());
        }
        Ok(())
    })?;
    add_in_phase(out, n, ctx.threads, |q, p0, dst| {
        let (b, k) = (q / c, q % c);
        let plane = (if s.bm > 1 { b } else { 0 }) * s.cm + if s.cm > 1 { k } else { 0 };
        dst.copy_from_slice(&d[plane * n + p0..][..dst.len()]);
    })
}

/// D53 past its checks: the uniforms of the two fields (16 a sample), the given `b0_map_hz` and
/// `fat_map` (full shape), and `f32(θ max_db0)`, `f32(θ)`, `f32(fat_fraction)`, `f32(band_hz)`.
pub(crate) struct FatSatSetup {
    pub u_b0: Vec<f32>,
    pub u_fat: Vec<f32>,
    pub b0_map: Option<Vec<f32>>,
    pub fat_map: Option<Vec<f32>>,
    pub a: f32,
    pub t: f32,
    pub ffs: f32,
    pub band: f32,
}

/// `map` reads a map input at the call's full shape.
pub(crate) fn fat_sat_setup(
    o: &ImperfectFatSat,
    ctx: &Ctx,
    map: impl Fn(&str) -> Result<Option<Vec<f32>>>,
) -> Result<Option<FatSatSetup>> {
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
    if ctx.theta <= 0.0 {
        return Ok(None);
    }
    let b = ctx.shape[0];
    Ok(Some(FatSatSetup {
        u_b0: ctx.draw_at("rand", Kind::Uniform, b, 16, 32, 0)?.all(b)?,
        u_fat: ctx.draw_at("fat", Kind::Uniform, b, 16, 32, 16)?.all(b)?,
        b0_map: map("b0_map_hz")?,
        fat_map: map("fat_map")?,
        a: (ctx.theta * o.max_db0_hz) as f32,
        t: ctx.theta as f32,
        ffs: ff as f32,
        band: band as f32,
    }))
}

/// [`fat_sat_setup`] of a slice call.
pub(crate) fn fat_sat_slice(o: &ImperfectFatSat, ctx: &Ctx) -> Result<Option<FatSatSetup>> {
    let axis = "imperfect_fat_sat";
    voxel_mm_or_none(ctx, axis)?;
    fat_sat_setup(o, ctx, |name| lifted_map(ctx, name, axis))
}

fn imperfect_fat_sat(o: &ImperfectFatSat, ctx: &Ctx, out: DataMut) -> Result<()> {
    let Some(s) = fat_sat_slice(o, ctx)? else {
        return Ok(());
    };
    let [_, _, h, w] = ctx.shape;
    add_fat(&s, ctx, out, |u| {
        let mut f = Vec::with_capacity(u.len() / 16 * h * w);
        for u in u.chunks(16) {
            f.extend(smooth_field(u, 1.5, h, w, ctx.threads)?);
        }
        Ok(f)
    })
}

/// `out += F (1 - exp(-(ΔB0 / band)^2))` in phase; `smooth` gives the unit-peak field per sample
/// of its uniforms.
pub(super) fn add_fat(
    setup: &FatSatSetup,
    ctx: &Ctx,
    out: DataMut,
    smooth: impl Fn(&[f32]) -> Result<Vec<f32>>,
) -> Result<()> {
    let FatSatSetup {
        b0_map, fat_map, ..
    } = setup;
    let &FatSatSetup {
        a, t, ffs, band, ..
    } = setup;
    let shape @ [b, c, h, w] = ctx.shape;
    let n = h * w;
    let wash = |db0: f32| {
        let r = db0 / band;
        1.0 - (-(r * r)).exp()
    };
    let each = |mut f: Vec<f32>, g: &(dyn Fn(f32) -> f32 + Sync)| -> Result<Vec<f32>> {
        try_for_chunks(&mut f, ctx.threads, |_, p| {
            p.iter_mut().for_each(|v| *v = g(*v));
            Ok(())
        })?;
        Ok(f)
    };
    let washout = match b0_map {
        None => each(smooth(&setup.u_b0)?, &|v| wash(a * v))?,
        Some(_) => Vec::new(),
    };
    let (half_fat, support, levels) = if fat_map.is_none() {
        let half_fat = each(smooth(&setup.u_fat)?, &|v| 0.5 * (1.0 + v))?;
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
        (half_fat, object_support_by(|i| mags[i], shape, 0.0), levels)
    } else {
        Default::default()
    };
    add_in_phase(out, n, ctx.threads, |q, p0, dst| {
        let (s, at) = (q / c, q * n + p0);
        for (j, v) in dst.iter_mut().enumerate() {
            let (i, p) = (at + j, s * n + p0 + j);
            let fat = match fat_map {
                Some(m) => m[i],
                None => ffs * levels[q] * half_fat[p] * support[p],
            };
            *v = fat
                * match b0_map {
                    Some(m) => wash(t * m[i]),
                    None => washout[p],
                };
        }
    })
}
