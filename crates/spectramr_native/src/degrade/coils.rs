//! Coil axes on 2-D k-space: D50 `coil_dropout` (`catalogue/receive_adc.py`, `SLICE_2D`), through
//! the coil-selection kernels of `coils/dropout.rs`, and D44 `correlated_coil_noise` (below).
//!
//! `n_drop = min(ceil(θ f C - 1e-9), C // 2)` coils die: `full` zeroes them, `partial` zeroes
//! their k-space lines from `first` on and returns the `ifft2c` (acquisition order is `ky`, the
//! order of the geometry the 2-D kernel resolves); the other coils are `x` untouched. θ = 0
//! returns `x` after the options are validated.
//!
//! Draws: the owner's `rand` is `C + 1` float32 uniforms per sample, the `n_drop` smallest of the
//! first `C` die and `first = floor(u_C H)`. Natively a per-sample permutation's first `n_drop`
//! coils die and `first` is uniform in `[0, H)` (`d50_dead_stream`): equal in distribution, and
//! the dead set is nested in θ.
//!
//! Equivalence given the owner's draws: `full` is bitwise; `partial` is the FFT pair against
//! torch's (`FFT_RTOL` in the tests). Peak memory: in place, plus the FFT's per-thread tiles.

use super::super::coils::dropout::{d50_dead_from, d50_dead_stream, d50_n_drop};
use super::super::core::error::{Error, Result, positive};
use super::super::kernels::fft::Dir;
use super::super::kernels::linalg::chol::cholesky;
use super::super::kernels::linalg::mix::mix_threads;
use super::super::kernels::linalg::{Planes, PlanesMut};
use super::super::kernels::math::elementwise::mul_real;
use super::covariance::coil_noise_factor;
use super::kspace::fft2c;
use super::noise::{add_noise, normal_pair, sample_rms};
use super::{Applied, C32, Ctx};

/// The profile's `n_coils`, when given, must be the input's coil count.
fn check_n_coils(ctx: &Ctx, c: usize) -> Result<()> {
    match ctx.opt_count("n_coils")? {
        Some(n) if n != c => Err(Error::Value(format!(
            "the scanner profile declares n_coils={n} but the input has {c} channels"
        ))),
        _ => Ok(()),
    }
}

pub(super) fn coil_dropout(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let partial = match ctx.opt_str("mode", "full")? {
        "full" => false,
        "partial" => true,
        m => {
            return Err(Error::Value(format!(
                "coil_dropout mode must be one of ('full', 'partial'), got '{m}'"
            )));
        }
    };
    let [b, c, h, w] = ctx.shape;
    check_n_coils(ctx, c)?;
    let n_drop = d50_n_drop(ctx.theta, ctx.opt("max_fraction", 0.5)?, c)?;
    if ctx.theta <= 0.0 {
        return Ok(Applied::Identity);
    }
    let given = ctx.draws.take("rand");
    if let Some(u) = given
        && u.len() != b * (c + 1)
    {
        return Err(Error::Value(format!(
            "draw \"rand\" has {} values, want {}",
            u.len(),
            b * (c + 1)
        )));
    }
    let plane = h * w;
    let mut dead = vec![false; c];
    for (s, sample) in buf.chunks_mut(c * plane).enumerate() {
        let first = match given {
            Some(u) => d50_dead_from(&u[s * (c + 1)..(s + 1) * (c + 1)], n_drop, h, &mut dead)?,
            None => d50_dead_stream(&ctx.stream, s as u64, n_drop, h, &mut dead)?,
        };
        for (p, _) in sample.chunks_mut(plane).zip(&dead).filter(|(_, d)| **d) {
            if !partial {
                p.fill(C32::new(0.0, 0.0));
                continue;
            }
            fft2c(p, h, w, Dir::Forward, ctx.threads)?;
            p[first.min(h) * w..].fill(C32::new(0.0, 0.0));
            fft2c(p, h, w, Dir::Inverse, ctx.threads)?;
        }
    }
    Ok(Applied::Done)
}

/// D44 `correlated_coil_noise` (`catalogue/receive_noise.py`): k-space gains `s L w`, `w` complex
/// white (`(n_re + i n_im) sqrt(0.5)`, draws `re`, `im` in `per_sample_normal_pair`'s layout),
/// `L` the Cholesky factor of the synthetic coil correlation `0.3^|i - j|` (diagonal mean one),
/// `s = f32(θ sigma_max) rms`, `rms` the sample's k-space RMS floored at 1e-8. The owner's
/// `coil_covariance` is the named input ([`coil_noise_factor`]), else `Σ_ij = 0.3^|i-j|`. θ <= 0 returns `x` untouched, after the options
/// are checked. The coil mixing is `kernels::linalg::mix` (coil-order sums where the owner runs a
/// complex `einsum`): `FFT_RTOL` given the owner's draws; natively one white field at every θ,
/// scaled by θ (nested). Peak memory: two complex copies (`w`, `L w`) plus the FFT tiles.
pub(super) fn correlated_coil_noise(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let [b, c, h, w] = ctx.shape;
    check_n_coils(ctx, c)?;
    let sigma_max = positive("sigma_max", ctx.opt("sigma_max", 0.3)?)?;
    let (re, im) = normal_pair(ctx, "re", "im")?;
    let rho: Vec<f64> = (0..c * c)
        .map(|i| 0.3f64.powi((i / c).abs_diff(i % c) as i32))
        .collect();
    let l: Vec<C32> = match ctx.inputs.get("coil_covariance") {
        Some(a) => coil_noise_factor(a, c)?,
        None => cholesky(&rho, c)?
            .iter()
            .map(|&v| C32::new(v as f32, 0.0))
            .collect(),
    };
    if ctx.theta <= 0.0 {
        return Ok(Applied::Identity);
    }
    let n = c * h * w;
    fft2c(buf, h, w, Dir::Forward, ctx.threads)?;
    let g = (ctx.theta * sigma_max) as f32;
    let sigma: Vec<f32> = sample_rms(buf, n, ctx.threads)?
        .iter()
        .map(|r| g * r)
        .collect();
    let mut white = vec![C32::new(0.0, 0.0); buf.len()];
    let unit = Some(std::f64::consts::FRAC_1_SQRT_2 as f32);
    add_noise(&mut white, n, &vec![1.0; b], &re, &im, unit, ctx.threads)?;
    let mut z = vec![C32::new(0.0, 0.0); buf.len()];
    mix_threads(
        &l,
        false,
        Planes::Complex(&white),
        (b, c, h * w),
        c,
        PlanesMut::Complex(&mut z),
        ctx.threads,
    )?;
    for (k, (zs, s)) in buf.chunks_mut(n).zip(z.chunks(n).zip(&sigma)) {
        for (d, v) in k.iter_mut().zip(zs) {
            *d += mul_real(*v, *s);
        }
    }
    fft2c(buf, h, w, Dir::Inverse, ctx.threads)?;
    Ok(Applied::Done)
}
