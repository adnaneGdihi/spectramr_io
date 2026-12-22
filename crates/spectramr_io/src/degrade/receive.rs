//! Receive-chain amplitude axes on 2-D k-space (`catalogue/receive_adc.py`, `SLICE_2D`): D46
//! `receiver_gain_drift`, D47 `adc_clipping`, D48 `adc_quantization`. Each runs `fft2c` per
//! `(sample, coil)` plane, changes the k-space, and returns `ifft2c`; θ = 0 returns `x`, after the
//! options are validated as the owner validates them.
//!
//! - D46: line `ky` (time `tau = ky / H`) scaled by `g / g(H / 2)`,
//!   `g = (1 + f32(θ drift_max) tau) 2^(±f32(θ step_max_db / 6) [tau >= t0])`, sign `-` when
//!   `u0 < 0.5`, `t0 = u1`: two control uniforms per sample.
//! - D47: Re and Im clamped to `±f32(1 - θ depth) P`, `P` the sample's peak `|Re|` or `|Im|` over
//!   its coils (floored at the smallest normal float, NaN propagated).
//! - D48: Re and Im to `round_half_even(v / d) d`, `d = P / f32(2^(15 - (16 - min_enob) θ))`.
//!
//! Equivalence: the k-space arithmetic is the owner's float32 order (bitwise given the same
//! k-space); the FFT pair is `kernels/fft` against torch's (`FFT_RTOL` in the tests); `exp2` is
//! libm here and SLEEF in torch. Peak memory: in place, plus the FFT's per-thread tiles.

use super::super::core::error::{Error, Result, positive};
use super::super::kernels::fft::Dir;
use super::super::kernels::select::min_max_by_threads;
use super::draws::Kind;
use super::kplan::{Domain, Factors, KPlan};
use super::kspace::{Per, Steps, fft2c, planes};
use super::noise::floor_at;
use super::{Applied, C32, Ctx};

super::op::numbers!(Complex GainDrift = "receiver_gain_drift" by gain_drift {
    drift_max = 0.05,
    step_max_db = 6.0,
});
/// `adc_clipping`'s defaults; an option equal to its default reads as not given.
const DEPTH: f64 = 0.9;
const MIN_CLIP: f64 = 0.1;
super::op::numbers!(Complex Clipping = "adc_clipping" by clipping { depth = DEPTH, min_clip_level = MIN_CLIP });
super::op::numbers!(Complex Quantization = "adc_quantization" by quantization { min_enob = 4.0 });

/// `subject_peak`: per sample, `max(amax |Re|, amax |Im|)` floored at `f32::MIN_POSITIVE`; a NaN
/// anywhere in the sample makes it NaN, as `amax` does.
pub(crate) fn peaks(ctx: &Ctx, k: &[C32]) -> Vec<f32> {
    let key = |z: C32| {
        let (a, b) = (z.re.abs(), z.im.abs());
        if b.is_nan() || b > a { b } else { a }
    };
    k.chunks(ctx.per_sample())
        .map(|s| {
            let p = min_max_by_threads(s, ctx.threads, key).map_or(0.0, |(_, hi)| key(hi));
            floor_at(p, f32::MIN_POSITIVE)
        })
        .collect()
}

/// `f(value, per-sample scalar)` on Re and Im of every k-space sample, then `ifft2c`.
fn per_part(
    ctx: &Ctx,
    buf: &mut [C32],
    scalar: &[f32],
    f: impl Fn(f32, f32) -> f32 + Sync,
) -> Result<()> {
    let c = ctx.shape[1];
    planes(ctx, buf, &[1, 2], None, Steps::Inverse, |p, plane, _| {
        let v = scalar[p / c];
        for z in plane.iter_mut() {
            *z = C32::new(f(z.re, v), f(z.im, v));
        }
        Ok(())
    })
}

super::op::host!(super::kplan::run; gain_drift(GainDrift) = gain_drift_plan,);

pub(crate) fn gain_drift_plan(o: &GainDrift, ctx: &Ctx) -> Result<KPlan<'static>> {
    let h = ctx.shape[2];
    let tau: Vec<f32> = (0..h).map(|ky| ky as f32 / h as f32).collect();
    Ok(match drift_gains(o, ctx, &tau, |_| h / 2)? {
        None => KPlan::Skip(Applied::Identity),
        Some(g) => KPlan::Mul(Factors::Real(g), Per::Line, Domain::Always),
    })
}

/// D46's gain per `(sample, line)` at the line times `tau`, over the gain of line `centre(line)`;
/// `None` at θ <= 0, after the option checks.
pub(crate) fn drift_gains(
    o: &GainDrift,
    ctx: &Ctx,
    tau: &[f32],
    centre: impl Fn(usize) -> usize,
) -> Result<Option<Vec<f32>>> {
    let drift = ctx.theta * positive("drift_max", o.drift_max)?;
    let step_exp = ctx.theta * positive("step_max_db", o.step_max_db)? / 6.0;
    if ctx.theta <= 0.0 {
        return Ok(None);
    }
    let s = ctx.shape[0];
    let u = ctx.draw("rand", Kind::Uniform, s, 2)?;
    let (drift, step_exp) = (drift as f32, step_exp as f32);
    let n = tau.len();
    let mut gains = vec![0f32; s * n];
    for (b, gain) in gains.chunks_mut(n).enumerate() {
        let r = u.sample(b)?;
        let e = if r[0] < 0.5 { -1.0f32 } else { 1.0 } * step_exp;
        let raw: Vec<f32> = tau
            .iter()
            .map(|&t| {
                let on = if t >= r[1] { 1.0f32 } else { 0.0 };
                (1.0 + drift * t) * (e * on).exp2()
            })
            .collect();
        for (l, g) in gain.iter_mut().enumerate() {
            *g = raw[l] / raw[centre(l)];
        }
    }
    Ok(Some(gains))
}

/// D47's clip-level factor `f32(1 - θ depth)` after the owner's option checks; `None` at θ <= 0
/// (the owner returns `x`).
pub(crate) fn clip_factor(o: &Clipping, ctx: &Ctx) -> Result<Option<f32>> {
    let (mut depth, min_clip) = (o.depth, o.min_clip_level);
    if min_clip != MIN_CLIP {
        if depth != DEPTH {
            return Err(Error::Value(format!(
                "adc_clipping: depth={depth} and min_clip_level={min_clip} both set the theta=1 \
                 clip level (depth = 1 - min_clip_level); pass one"
            )));
        }
        depth = 1.0 - min_clip;
    }
    if !(depth > 0.0 && depth < 1.0) {
        return Err(Error::Value(format!(
            "depth must lie in (0, 1) so the clip level stays positive, got {depth:?}"
        )));
    }
    Ok((ctx.theta > 0.0).then_some((1.0 - ctx.theta * depth) as f32))
}

/// `clamp(v, -l, l)` with NaN propagated from either side (torch's `clamp`).
#[inline]
pub(crate) fn clip(v: f32, l: f32) -> f32 {
    let lo = if v.is_nan() || (-l).is_nan() {
        f32::NAN
    } else {
        v.max(-l)
    };
    if lo.is_nan() || l.is_nan() {
        f32::NAN
    } else {
        lo.min(l)
    }
}

fn clipping(o: &Clipping, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let Some(f) = clip_factor(o, ctx)? else {
        return Ok(Applied::Identity);
    };
    let [_, _, h, w] = ctx.shape;
    fft2c(buf, (h, w, 1), Dir::Forward, ctx.threads)?;
    let level: Vec<f32> = peaks(ctx, buf).iter().map(|p| f * p).collect();
    per_part(ctx, buf, &level, clip)?;
    Ok(Applied::Computed)
}

/// D48's step divisor `f32(2^(enob - 1))`; `None` at θ <= 0 (the owner returns `x`).
pub(crate) fn quant_den(o: &Quantization, ctx: &Ctx) -> Option<f32> {
    let enob = 16.0 - (16.0 - o.min_enob) * ctx.theta;
    (ctx.theta > 0.0).then(|| 2f64.powf(enob - 1.0) as f32)
}

fn quantization(o: &Quantization, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let Some(den) = quant_den(o, ctx) else {
        return Ok(Applied::Identity);
    };
    fft2c(
        buf,
        (ctx.shape[2], ctx.shape[3], 1),
        Dir::Forward,
        ctx.threads,
    )?;
    let step: Vec<f32> = peaks(ctx, buf).iter().map(|p| p / den).collect();
    per_part(ctx, buf, &step, |v, d| (v / d).round_ties_even() * d)?;
    Ok(Applied::Computed)
}
