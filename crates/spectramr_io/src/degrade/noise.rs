//! Additive noise: D1 `complex_gaussian`, D2 `rician` (registry), `gaussian_noise` and
//! `rician_noise` (core library).
//!
//! - D1 adds `CN(0, 2 sigma^2)` in k-space, `sigma = rms / 10^(snr/20) / sqrt 2` per sample with
//!   `snr = snr_max + (snr_min - snr_max) θ` and `rms` the RMS of `fft2c(x)` over the sample's
//!   coils. `ifft2c` is unitary, so `ifft2c(fft2c x + sigma n) = x + sigma ifft2c(n)` and `rms` is
//!   the image RMS: the kernel adds `sigma ifft2c(n)` for the owner's k-space draws and
//!   `sigma n` for native draws (white circular noise is invariant under a unitary map), with
//!   no FFT of the image. θ = 0 still adds noise at `snr_max` (the owner's endpoint).
//! - D2: `sqrt((m + sigma e1)^2 + (sigma e2)^2)` on the magnitude (`kernels::math::rician`,
//!   shared with the stage `RandomRicianNoise`), `sigma = f32(θ sigma_max) p99`
//!   with `p99` the sample's `robust_quantile(q = 0.99)` floored at 1e-12; θ = 0 returns `x`.
//!   A complex input gets its phase back as `x / |x|` in float64 (`degrade/domain.rs`), not the
//!   owner's float32 `atan2` then `cos`/`sin`: within 2 ulp of the exact re-attach per part,
//!   where torch's rounded angle is up to ~140 ulp off on a part near an axis. A ulp-moving
//!   choice under the owner's perf ruling of 2026-12-10 (ulp changes are the default).
//! - core: `sigma = max(0.3 θ std(|x|), 0.05 θ)`, the unbiased std over the whole call (the
//!   owner's) or each sample, as the call's `Pool` states; gaussian adds
//!   `sigma n` (complex: `sigma (n_re + i n_im)`); rician on a real input is D2's kernel on `|x|`
//!   times `sign(x)`, on a complex one `x + sigma (n1 + i n2)`.
//!
//! Draws: two normal fields per sample, first then second (owner: `per_sample_normal_pair`, or
//! two whole-tensor `randn` for core). Equivalence given the owner's draws: D2 and the core
//! additions are bitwise in the owner's float32 order, a complex addition in torch's `a + alpha b`
//! form ([`add_scaled`]), non-finite parts included; D1 differs by the FFT round trip and the
//! RMS sum order (`FFT_RTOL` in the tests); the core sigma by torch's std rounding (an ulp of
//! sigma). Peak memory: D1 with injected draws one complex copy of the noise; D2 none beyond the
//! magnitude; core one float32 magnitude copy for the std.

use super::super::core::error::Result;
use super::super::kernels::fft::Dir;
use super::super::kernels::math::canon::{canon, canon_c};
use super::super::kernels::math::elementwise::{
    CHUNK, add_alpha, clamp, magnitude_threads, mul_real, sign, try_for_chunks,
};
use super::super::kernels::math::reduce::{Ddof, std, sum_sq_f64};
use super::super::kernels::math::rician::rician_magnitude;
use super::super::kernels::select::quantile::{QUANTILE_MAX_ELEMS, quantile_torch_threads};
use super::draws::{Kind, Src, segments};
use super::kspace::fft2c;
use super::{Applied, C32, Ctx, DataMut, Pool};

super::op::numbers!(Complex ComplexGaussian = "complex_gaussian" by complex_gaussian {
    snr_max_db = 40.0,
    snr_min_db = 2.0,
});
super::op::numbers!(Magnitude Rician = "rician" by rician { sigma_max = 0.3 });

/// The two normal fields of a call, `n` values per sample each, in the owner's order.
pub(crate) fn normal_pair<'a>(ctx: &Ctx<'a>, a: &str, b: &str) -> Result<(Src<'a>, Src<'a>)> {
    let (s, n) = (ctx.shape[0], ctx.per_sample());
    Ok((
        ctx.draw_at(a, Kind::Normal, s, n, 2 * n, 0)?,
        ctx.draw_at(b, Kind::Normal, s, n, 2 * n, n)?,
    ))
}

/// NaN-propagating `clamp(min = lo)`.
pub(super) fn floor_at(v: f32, lo: f32) -> f32 {
    clamp(v, Some(lo), None)
}

/// Each sample's RMS, `sqrt(sum |x|^2 / per)` in float64, rounded once, floored at 1e-8.
pub(super) fn sample_rms(buf: &[C32], per: usize, threads: usize) -> Result<Vec<f32>> {
    sample_rms_floor(buf, per, Some(1e-8), threads)
}

/// [`sample_rms`] floored at `floor` when given.
pub(super) fn sample_rms_floor(
    buf: &[C32],
    per: usize,
    floor: Option<f32>,
    threads: usize,
) -> Result<Vec<f32>> {
    buf.chunks(per.max(1))
        .map(|s| {
            let rms = (sum_sq_f64(s, threads)? / per as f64).sqrt() as f32;
            Ok(clamp(rms, floor, None))
        })
        .collect()
}

/// `buf += sigma[sample] * w`, `w` complex with parts from `re`, `im`, first times `unit` when
/// given (`mul_real` order).
pub(super) fn add_noise(
    buf: &mut [C32],
    n: usize,
    sigma: &[f32],
    re: &Src,
    im: &Src,
    unit: Option<f32>,
    threads: usize,
) -> Result<()> {
    try_for_chunks(buf, threads, |start, piece| {
        add_noise_at(piece, start, n, sigma, re, im, unit)
    })
}

/// [`add_noise`] on `piece`, elements `[start, start + piece.len())` of the flat call.
pub(super) fn add_noise_at(
    piece: &mut [C32],
    start: usize,
    n: usize,
    sigma: &[f32],
    re: &Src,
    im: &Src,
    unit: Option<f32>,
) -> Result<()> {
    let (mut r, mut i) = ([0f32; CHUNK], [0f32; CHUNK]);
    for (j, piece) in piece.chunks_mut(CHUNK).enumerate() {
        let start = start + j * CHUNK;
        re.fill(start, &mut r[..piece.len()])?;
        im.fill(start, &mut i[..piece.len()])?;
        for (s, at, len) in segments(start, piece.len(), n) {
            let g = sigma[s];
            for k in at..at + len {
                add_scaled(&mut piece[k], C32::new(r[k], i[k]), unit, g);
            }
        }
    }
    Ok(())
}

/// `d + w g` as torch adds complex tensors ([`add_alpha`]: an infinite part of `w g` makes the
/// other part NaN), `w` first times `unit` when given, each a [`mul_real`]: the one complex-noise
/// add.
#[inline(always)]
pub(super) fn add_scaled(d: &mut C32, w: C32, unit: Option<f32>, g: f32) {
    let w = match unit {
        Some(u) => mul_real(w, u),
        None => w,
    };
    *d = add_alpha(*d, mul_real(w, g));
}

/// D1's divisors at θ, float32: `sigma = rms / den / root2`.
pub(crate) fn complex_gaussian_den(o: &ComplexGaussian, ctx: &Ctx) -> (f32, f32) {
    let (snr_max, snr_min) = (o.snr_max_db, o.snr_min_db);
    let snr_db = snr_max + (snr_min - snr_max) * ctx.theta;
    (10f64.powf(snr_db / 20.0) as f32, 2f64.sqrt() as f32)
}

pub(super) fn complex_gaussian(o: &ComplexGaussian, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let [_, _, h, w] = ctx.shape;
    complex_gaussian_in(o, ctx, buf, |noise| {
        fft2c(noise, (h, w, 1), Dir::Inverse, ctx.threads)
    })
}

/// [`complex_gaussian`] with `to_image` bringing injected k-space noise to the image.
pub(crate) fn complex_gaussian_in(
    o: &ComplexGaussian,
    ctx: &Ctx,
    buf: &mut [C32],
    to_image: impl FnOnce(&mut [C32]) -> Result<()>,
) -> Result<Applied> {
    let n = ctx.per_sample();
    let (re, im) = normal_pair(ctx, "re", "im")?;
    let (den, root2) = complex_gaussian_den(o, ctx);
    let sigma: Vec<f32> = sample_rms(buf, n, ctx.threads)?
        .iter()
        .map(|rms| rms / den / root2)
        .collect();
    if !re.is_given() {
        return add_noise(buf, n, &sigma, &re, &im, None, ctx.threads).map(|_| Applied::Computed);
    }
    // The owner's draws are k-space noise: bring them to the image as ifft2c(n_re + i n_im).
    let mut noise = vec![C32::new(0.0, 0.0); buf.len()];
    try_for_chunks(&mut noise, ctx.threads, |start, piece| {
        let (mut r, mut i) = ([0f32; CHUNK], [0f32; CHUNK]);
        re.fill(start, &mut r[..piece.len()])?;
        im.fill(start, &mut i[..piece.len()])?;
        for ((z, a), b) in piece.iter_mut().zip(&r).zip(&i) {
            *z = C32::new(*a, *b);
        }
        Ok(())
    })?;
    to_image(&mut noise)?;
    try_for_chunks(buf, ctx.threads, |start, piece| {
        for (s, at, len) in segments(start, piece.len(), n) {
            for k in at..at + len {
                add_scaled(&mut piece[k], noise[start + k], None, sigma[s]);
            }
        }
        Ok(())
    })?;
    Ok(Applied::Computed)
}

/// `_signal_level`: each sample's `robust_quantile(|x|, 0.99)` over its coils, floored at 1e-12.
pub(super) fn signal_levels(ctx: &Ctx, mag: &[f32]) -> Result<Vec<f32>> {
    mag.chunks(ctx.per_sample())
        .map(|m| {
            let level = quantile_torch_threads(m, 0.99, QUANTILE_MAX_ELEMS, ctx.threads)?;
            Ok(floor_at(level, 1e-12))
        })
        .collect()
}

pub(super) fn rician(o: &Rician, ctx: &Ctx, mag: &mut [f32]) -> Result<Applied> {
    let sigma_max = o.sigma_max;
    if ctx.theta <= 0.0 {
        return Ok(Applied::Identity);
    }
    let n = ctx.per_sample();
    let scale = (ctx.theta * sigma_max) as f32;
    let sigma: Vec<f32> = signal_levels(ctx, mag)?
        .iter()
        .map(|&l| scale * l)
        .collect();
    let (e1, e2) = normal_pair(ctx, "eta1", "eta2")?;
    try_for_chunks(mag, ctx.threads, |start, piece| {
        let (mut a, mut b) = ([0f32; CHUNK], [0f32; CHUNK]);
        e1.fill(start, &mut a[..piece.len()])?;
        e2.fill(start, &mut b[..piece.len()])?;
        for (s, at, len) in segments(start, piece.len(), n) {
            for k in at..at + len {
                piece[k] = rician_magnitude(piece[k], a[k], b[k], sigma[s]);
            }
        }
        Ok(())
    })?;
    Ok(Applied::Computed)
}

/// `_noise_sigma` per sample: `max(0.3 θ std(|x|), 0.05 θ)` with Python's `max` (a NaN std
/// stays NaN), the std over the whole call or each sample (`Pool`).
fn core_sigma(ctx: &Ctx, out: &DataMut) -> Result<Vec<f32>> {
    let mag: Vec<f32> = match out {
        DataMut::Complex(z) => {
            let mut m = vec![0f32; z.len()];
            magnitude_threads(z, &mut m, ctx.threads)?;
            m
        }
        DataMut::Real(x) => x.to_vec(),
    };
    let samples = ctx.shape[0];
    let group = match ctx.pool {
        Pool::Call => mag.len(),
        Pool::Sample => ctx.per_sample(),
    };
    let sigma = mag
        .chunks(group.max(1))
        .map(|g| {
            let sd = f64::from(std(g, Ddof::Unbiased, ctx.threads)?);
            let (a, b) = (0.3 * ctx.theta * sd, 0.05 * ctx.theta);
            Ok((if b > a { b } else { a }) as f32)
        })
        .collect::<Result<Vec<f32>>>()?;
    Ok(match ctx.pool {
        Pool::Call => vec![sigma.first().copied().unwrap_or(0.0); samples],
        Pool::Sample => sigma,
    })
}

/// Core noise on `out`: `f(x, n1 sigma, n2 sigma)` per element, the draws laid out per sample.
fn core_apply(ctx: &Ctx, mut out: DataMut, signed_rician_noise: bool) -> Result<()> {
    let sigma = core_sigma(ctx, &out)?;
    let n = ctx.per_sample();
    let real = matches!(out, DataMut::Real(_));
    let (re, im) = if real && !signed_rician_noise {
        let one = ctx.draw("re", Kind::Normal, ctx.shape[0], n)?;
        (one, None)
    } else {
        let (a, b) = normal_pair(ctx, "re", "im")?;
        (a, Some(b))
    };
    let draw = |start: usize, len: usize| -> Result<([f32; CHUNK], [f32; CHUNK])> {
        let (mut a, mut b) = ([0f32; CHUNK], [0f32; CHUNK]);
        re.fill(start, &mut a[..len])?;
        if let Some(im) = &im {
            im.fill(start, &mut b[..len])?;
        }
        Ok((a, b))
    };
    match &mut out {
        DataMut::Complex(z) => try_for_chunks(z, ctx.threads, |start, piece| {
            let (a, b) = draw(start, piece.len())?;
            for (smp, at, len) in segments(start, piece.len(), n) {
                let sigma = sigma[smp];
                for k in at..at + len {
                    let v = &mut piece[k];
                    if signed_rician_noise {
                        // The owner scales each real part, then adds the complex tensor.
                        *v = add_alpha(*v, C32::new(a[k] * sigma, b[k] * sigma));
                    } else {
                        add_scaled(v, C32::new(a[k], b[k]), None, sigma);
                    }
                    *v = canon_c(*v);
                }
            }
            Ok(())
        }),
        DataMut::Real(x) => try_for_chunks(x, ctx.threads, |start, piece| {
            let (a, b) = draw(start, piece.len())?;
            for (smp, at, len) in segments(start, piece.len(), n) {
                let sigma = sigma[smp];
                for k in at..at + len {
                    let v = &mut piece[k];
                    *v = canon(if signed_rician_noise {
                        // Odd in x, so it differs from D2 wherever x <= 0 (tests_rician_sites).
                        sign(*v) * rician_magnitude(v.abs(), a[k], b[k], sigma)
                    } else {
                        *v + sigma * a[k]
                    });
                }
            }
            Ok(())
        }),
    }?;
    Ok(())
}

super::op::numbers!(Core CoreGaussian = "gaussian_noise" by core_gaussian {});
super::op::numbers!(Core CoreRician = "rician_noise" by core_rician {});

fn core_gaussian(_: &CoreGaussian, ctx: &Ctx, out: DataMut) -> Result<()> {
    core_apply(ctx, out, false)
}

fn core_rician(_: &CoreRician, ctx: &Ctx, out: DataMut) -> Result<()> {
    core_apply(ctx, out, true)
}
