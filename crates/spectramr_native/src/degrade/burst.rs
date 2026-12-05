//! D45 `emi_burst` (`catalogue/receive_noise.py`, `SLICE_2D`): a transient interferer corrupts a
//! contiguous run of acquired lines with white complex noise.
//!
//! `n_burst = min(n_max, max(1, ceil(θ f H - 1e-9)))` lines from `start = floor(u (H - n_max +
//! 1))`, `n_max = max(1, ceil(f H))`, in acquisition order (`ky` for a slice); each coil of those
//! lines gains `σ (n_re + i n_im) sqrt(0.5)`, `σ = f32(θ sigma_max) rms`, `rms` the sample's
//! k-space RMS floored at 1e-8. θ <= 0 returns `x` untouched, after the options are checked.
//!
//! Draws: `start`, one uniform per sample (the owner's control stream, `seed + 0x5EED`), and
//! `re`, `im`, `C n_burst W` normals per sample (`per_sample_normal_pair(B, C, n_burst, W)`).
//! Natively the noise of line `start + t` sits at `t` within an `n_max`-line span per coil, so a
//! longer burst at a higher θ keeps the shorter one's lines and values (nested); `start` does not
//! depend on θ. Equivalence given the owner's draws: the FFT pair, `FFT_RTOL`. Peak memory: in
//! place, plus one row of `W` normals and the FFT's per-thread tiles.

use super::super::core::error::{Error, Result, positive};
use super::super::kernels::fft::Dir;
use super::super::kernels::math::elementwise::mul_real;
use super::draws::{Kind, Src};
use super::kspace::fft2c;
use super::noise::sample_rms;
use super::{Applied, C32, Ctx};

pub(super) fn emi_burst(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let sigma_max = positive("sigma_max", ctx.opt("sigma_max", 0.5)?)?;
    let f = positive("frac_max", ctx.opt("frac_max", 0.2)?)?;
    if f > 1.0 {
        return Err(Error::Value(format!("frac_max must be <= 1, got {f:?}")));
    }
    if ctx.theta <= 0.0 {
        return Ok(Applied::Identity);
    }
    let [b, c, h, w] = ctx.shape;
    let n_max = ((f * h as f64).ceil() as usize).max(1);
    let n_burst = n_max.min(((ctx.theta * f * h as f64 - 1e-9).ceil() as usize).max(1));
    // The owner's layout when its draws are given, else an n_max span per coil (nested in θ).
    let span = if ctx.draws.is_native() {
        n_max
    } else {
        n_burst
    };
    let per = c * span * w;
    let re = Src::new(
        ctx.draws,
        ctx.stream,
        "re",
        Kind::Normal,
        b,
        per,
        2 * per,
        0,
    )?;
    let im = Src::new(
        ctx.draws,
        ctx.stream,
        "im",
        Kind::Normal,
        b,
        per,
        2 * per,
        per,
    )?;
    let at = 2 * b * per;
    let u = Src::new(ctx.draws, ctx.stream, "start", Kind::Uniform, b, 1, 1, at)?;
    let n = c * h * w;
    fft2c(buf, h, w, Dir::Forward, ctx.threads)?;
    let g = (ctx.theta * sigma_max) as f32;
    let rms = sample_rms(buf, n, ctx.threads)?;
    let unit = std::f64::consts::FRAC_1_SQRT_2 as f32;
    let (mut r, mut i) = (vec![0f32; w], vec![0f32; w]);
    for (s, k) in buf.chunks_mut(n).enumerate() {
        let start = (u.sample(s)?[0] * (h - n_max + 1) as f32).floor() as usize;
        let sigma = g * rms[s];
        for coil in 0..c {
            for t in 0..n_burst {
                let from = s * per + coil * span * w + t * w;
                re.fill(from, &mut r)?;
                im.fill(from, &mut i)?;
                let row = &mut k[coil * h * w + (start + t) * w..][..w];
                for ((z, &a), &bb) in row.iter_mut().zip(&r).zip(&i) {
                    *z += mul_real(mul_real(C32::new(a, bb), unit), sigma);
                }
            }
        }
    }
    fft2c(buf, h, w, Dir::Inverse, ctx.threads)?;
    Ok(Applied::Done)
}
