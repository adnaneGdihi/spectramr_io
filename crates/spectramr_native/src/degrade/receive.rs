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

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::{Conv, Dir, transform_threads};
use super::super::kernels::math::elementwise::try_for_chunks;
use super::super::kernels::select::min_max_by_threads;
use super::domain::mul_real;
use super::draws::{Kind, Src, segments};
use super::{Applied, C32, Ctx};

fn fft(ctx: &Ctx, buf: &mut [C32], dir: Dir) -> Result<()> {
    let [s, c, h, w] = ctx.shape;
    transform_threads(
        None,
        buf,
        &[s * c, h, w],
        &[1, 2],
        dir,
        Conv::Centred,
        ctx.threads,
    )
}

/// `positive(name, value)`: finite and > 0, else the owner's message.
fn positive(name: &str, v: f64) -> Result<f64> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(Error::Value(format!(
            "{name} must be a finite number > 0, got {v:?}"
        )))
    }
}

/// `subject_peak`: per sample, `max(amax |Re|, amax |Im|)` floored at `f32::MIN_POSITIVE`; a NaN
/// anywhere in the sample makes it NaN, as `amax` does.
fn peaks(ctx: &Ctx, k: &[C32]) -> Vec<f32> {
    let key = |z: C32| {
        let (a, b) = (z.re.abs(), z.im.abs());
        if b.is_nan() || b > a { b } else { a }
    };
    k.chunks(ctx.per_sample())
        .map(|s| {
            let p = min_max_by_threads(s, ctx.threads, key).map_or(0.0, |(_, hi)| key(hi));
            if p < f32::MIN_POSITIVE {
                f32::MIN_POSITIVE
            } else {
                p
            }
        })
        .collect()
}

/// `f(value, per-sample scalar)` on Re and Im of every k-space sample, between the FFTs.
fn per_part(
    ctx: &Ctx,
    buf: &mut [C32],
    scalar: &[f32],
    f: impl Fn(f32, f32) -> f32 + Sync,
) -> Result<()> {
    let n = ctx.per_sample();
    try_for_chunks(buf, ctx.threads, |start, piece| {
        for (s, at, len) in segments(start, piece.len(), n) {
            for z in &mut piece[at..at + len] {
                *z = C32::new(f(z.re, scalar[s]), f(z.im, scalar[s]));
            }
        }
        Ok(())
    })
}

pub(super) fn gain_drift(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let drift = ctx.theta * positive("drift_max", ctx.opt("drift_max", 0.05)?)?;
    let step_exp = ctx.theta * positive("step_max_db", ctx.opt("step_max_db", 6.0)?)? / 6.0;
    if ctx.theta <= 0.0 {
        return Ok(Applied::Identity);
    }
    let [s, c, h, w] = ctx.shape;
    let u = Src::new(ctx.draws, ctx.stream, "rand", Kind::Uniform, s, 2, 2, 0)?;
    let tau: Vec<f32> = (0..h).map(|ky| ky as f32 / h as f32).collect();
    let (drift, step_exp) = (drift as f32, step_exp as f32);
    let mut gains = vec![0f32; s * h];
    for (b, gain) in gains.chunks_mut(h).enumerate() {
        let r = u.sample(b)?;
        let e = if r[0] < 0.5 { -1.0f32 } else { 1.0 } * step_exp;
        for (g, &t) in gain.iter_mut().zip(&tau) {
            let on = if t >= r[1] { 1.0f32 } else { 0.0 };
            *g = (1.0 + drift * t) * (e * on).exp2();
        }
        let centre = gain[h / 2];
        gain.iter_mut().for_each(|g| *g /= centre);
    }
    fft(ctx, buf, Dir::Forward)?;
    let plane = h * w;
    try_for_chunks(buf, ctx.threads, |start, piece| {
        for (k, z) in piece.iter_mut().enumerate() {
            let i = start + k;
            *z = mul_real(*z, gains[(i / (c * plane)) * h + (i % plane) / w]);
        }
        Ok(())
    })?;
    fft(ctx, buf, Dir::Inverse)?;
    Ok(Applied::Done)
}

pub(super) fn clipping(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let (mut depth, min_clip) = (ctx.opt("depth", 0.9)?, ctx.opt("min_clip_level", 0.1)?);
    if min_clip != 0.1 {
        if depth != 0.9 {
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
    if ctx.theta <= 0.0 {
        return Ok(Applied::Identity);
    }
    fft(ctx, buf, Dir::Forward)?;
    let level: Vec<f32> = peaks(ctx, buf)
        .iter()
        .map(|p| (1.0 - ctx.theta * depth) as f32 * p)
        .collect();
    per_part(ctx, buf, &level, |v, l| {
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
    })?;
    fft(ctx, buf, Dir::Inverse)?;
    Ok(Applied::Done)
}

pub(super) fn quantization(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let min_enob = ctx.opt("min_enob", 4.0)?;
    if ctx.theta <= 0.0 {
        return Ok(Applied::Identity);
    }
    let enob = 16.0 - (16.0 - min_enob) * ctx.theta;
    let den = 2f64.powf(enob - 1.0) as f32;
    fft(ctx, buf, Dir::Forward)?;
    let step: Vec<f32> = peaks(ctx, buf).iter().map(|p| p / den).collect();
    per_part(ctx, buf, &step, |v, d| (v / d).round_ties_even() * d)?;
    fft(ctx, buf, Dir::Inverse)?;
    Ok(Applied::Done)
}
