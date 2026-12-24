//! D36 `chemical_shift_phase` (`catalogue/chemical_shift_phase.py::chemical_shift_phase_volume`
//! through `run_as_volume`, family iv), image space: fat and water of one voxel add as
//! `|(1 - f) + f e^{iφ}|`, `φ = 2π df TE`, `df = -γ̄ B0 σ` (`fat_offset_hz`) and
//! `TE = (1 + θ max_te_sweep / 2) / |df|` (in-phase at θ = 0, opposed at θ = 1); `x` times that
//! gain as the owner's `x * gain` in one pass (a complex `x` times `(gain, 0)`, a real `x` keeping
//! its sign). `f` is the `fat_map` input (`(B or 1, 1, H, W)` in [0, 1]) or the seeded
//! smooth field ([`smooth_field`], four modes) rescaled to `[0, fat_fraction]` per sample.
//!
//! Draw `rand`, 16 uniforms per sample (`per_sample_rand(B, 4, 4)` on the call's generator),
//! read only without a map; natively the stream at that layout, so `f` does not depend on θ.
//! θ <= 0 returns `x` after the option checks. Equivalence given the draws: `f` in the owner's
//! float32 order with `cos` libm against SLEEF; the gain's `hypot` libm against torch's; the
//! product is torch's complex-by-real multiply, non-finite parts included. No FFT.
//! Peak memory: one `H W` gain per sample.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::elementwise::mul_field_threads;
use super::super::kernels::select::min_max_by;
use super::chemical::chemical_shift_pixels;
use super::draws::{Kind, Src};
use super::smooth::smooth_field;
use super::{Applied, Ctx, Data, DataMut};

const AXIS: &str = "chemical_shift_phase";

super::op::opts!(CoreGather ChemicalShiftPhase = "chemical_shift_phase" by chemical_shift_phase {
    b0_T: f64 = opt(3.0),
    fat_fraction: f64 = opt(0.1),
    sigma_ppm: f64 = opt_or_none(3.5),
    max_te_sweep: f64 = opt(1.0),
});

/// The `fat_map` input as `B` planes, checked as the owner (its 5-D shapes in the messages).
pub(crate) fn fat_map(ctx: &Ctx) -> Result<Option<Vec<f32>>> {
    let Some(a) = ctx.inputs.get("fat_map") else {
        return Ok(None);
    };
    let [b, _, h, w] = ctx.shape;
    let mut five = a.shape.clone();
    five.insert(five.len().min(2), 1);
    let ok = five.len() == 5 && five[1] == 1 && (five[0] == 1 || five[0] == b);
    if !ok {
        return Err(Error::Value(format!(
            "{AXIS}: fat_map must be (B or 1, 1, D, H, W); got {five:?}"
        )));
    }
    if five[2..] != [1, h, w] {
        return Err(Error::Value(format!(
            "{AXIS}: fat_map {:?} != {:?}",
            &five[2..],
            [1, h, w]
        )));
    }
    let f = a.broadcast(AXIS, [b, 1, h, w])?;
    let key = |v: f32| v;
    if let Some((lo, hi)) = min_max_by(&f, key)
        && (lo < 0.0 || hi > 1.0)
    {
        return Err(Error::Value(format!("{AXIS}: fat_map must lie in [0, 1]")));
    }
    Ok(Some(f))
}

/// What `chemical_shift_phase` computes before it touches the data, on every backend.
pub(crate) struct Phase<'a> {
    pub given: Option<Vec<f32>>,
    pub u: Option<Src<'a>>,
    pub cs: f32,
    pub sn: f32,
}

/// The option checks, the given map or the smooth-field draw of `b` items, and `(cos, sin)` of
/// the fat phase; `None` at theta <= 0 (after the draw, as the owner orders them).
pub(crate) fn phase_setup<'a>(
    o: &ChemicalShiftPhase,
    ctx: &Ctx<'a>,
    b: usize,
) -> Result<Option<Phase<'a>>> {
    let (b0, ff, sigma, sweep) = (o.b0_T, o.fat_fraction, o.sigma_ppm, o.max_te_sweep);
    if !(b0 > 0.0 && sigma > 0.0) {
        return Err(Error::Value(format!(
            "{AXIS}: b0_T and sigma_ppm must be > 0; got {b0}, {sigma}"
        )));
    }
    if !(0.0..=1.0).contains(&ff) {
        return Err(Error::Value(format!(
            "{AXIS}: fat_fraction must be in [0, 1]; got {ff}"
        )));
    }
    let given = fat_map(ctx)?;
    let u = match given {
        Some(_) => None,
        None => Some(ctx.draw("rand", Kind::Uniform, b, 16)?),
    };
    if ctx.theta <= 0.0 {
        return Ok(None);
    }
    let df = -chemical_shift_pixels(b0, 1.0, sigma);
    let te_ms = 1e3 * (1.0 / df.abs()) * (1.0 + 0.5 * ctx.theta * sweep);
    let phi = 2.0 * std::f64::consts::PI * df * te_ms * 1e-3;
    Ok(Some(Phase {
        given,
        u,
        cs: phi.cos() as f32,
        sn: phi.sin() as f32,
    }))
}

fn chemical_shift_phase(
    o: &ChemicalShiftPhase,
    ctx: &Ctx,
    x: Data,
    out: DataMut,
) -> Result<Applied> {
    let [b, _, h, w] = ctx.shape;
    let Some(Phase { given, u, cs, sn }) = phase_setup(o, ctx, b)? else {
        return Ok(Applied::Identity);
    };
    let ff = o.fat_fraction;
    let n = h * w;
    let mut gain = Vec::with_capacity(b * n);
    for s in 0..b {
        let f: Vec<f32> = match (&given, &u) {
            (Some(m), _) => m[s * n..][..n].to_vec(),
            (None, Some(u)) => {
                let field = smooth_field(&u.sample(s)?, 1.5, h, w, ctx.threads)?;
                let key = |v: f32| v;
                let (lo, hi) = min_max_by(&field, key).unwrap_or((0.0, 0.0));
                let span = hi - lo;
                let span = if span.is_nan() {
                    span
                } else {
                    span.max(f32::MIN_POSITIVE)
                };
                field.iter().map(|&v| ff as f32 * (v - lo) / span).collect()
            }
            (None, None) => unreachable!("the draws are read without a map"),
        };
        gain.extend(
            f.iter()
                .map(|&f| crate::kernels::math::Real::hypot((1.0 - f) + f * cs, f * sn)),
        );
    }
    match (x, out) {
        (Data::Complex(x), DataMut::Complex(o)) => {
            mul_field_threads(Some(x), &gain, n, o, ctx.threads)
        }
        (Data::Real(x), DataMut::Real(o)) => mul_field_threads(Some(x), &gain, n, o, ctx.threads),
        _ => unreachable!("dtypes checked by apply"),
    }?;
    Ok(Applied::Computed)
}
