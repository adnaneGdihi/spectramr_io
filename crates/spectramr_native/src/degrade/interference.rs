//! RF interference on 2-D k-space (family ii): the registry's D15 `spike`
//! (`slice2d/noise.py::_delegate_spike` → `digital_twin/rf_interference.py::_add_kspace_spikes`),
//! here [`spike_noise`]. Not torchio's `Spike` (`transforms/kspace.rs::spike` sets a few drawn
//! positions to the spectrum's peak times an intensity); the two share only the FFT.
//!
//! Per sample, a `(ky, kx)` position is hit when its uniform is below `p` (shared by every coil,
//! one event in time); each coil then gains `sqrt(-2 ln u1) exp(2πi u2) / sqrt(2) · rms · 5`,
//! `rms` the sample's k-space RMS over its coils floored at 1e-8, `u1` floored at 1e-12.
//! `p = θ max_probability` (default 0.05), or the `probability` override, which ignores θ and may
//! not be combined with a changed `max_probability`.
//!
//! Draws: `rand`, `n + 2 C n` uniforms per sample (`n = H W`): the hit test, then `u1` and `u2`
//! per coil. The owner draws them from torch's global generator under `rng_scope`; natively they
//! are the call's stream at that layout, so a hit at θ is a hit at every higher θ (nested), with
//! the same value. Only the hit positions' `u1`, `u2` are read. No hit returns the complexified
//! `x`, where the owner rounds through the FFT pair. Equivalence given the owner's draws: the
//! RMS is a float64 sum and `ln`, `cos`, `sin`, `sqrt` libm (SLEEF in torch), within `FFT_RTOL`.
//! Peak memory: in place, plus `n` hit uniforms per sample and the FFT's per-thread tiles.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::Dir;
use super::super::kernels::math::reduce::sum_sq_f64;
use super::domain::mul_real;
use super::draws::{Kind, Src};
use super::kspace::fft2c;
use super::noise::floor_at;
use super::{Applied, C32, Ctx};

const AMPLITUDE: f32 = 5.0;

pub(super) fn spike_noise(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let max_p = ctx.opt("max_probability", 0.05)?;
    let given = ctx.opt_given("probability")?;
    if given.is_some() && max_p != 0.05 {
        return Err(Error::Value(format!(
            "spike: probability (the theta-scaled value itself) and max_probability={max_p} \
             (a non-default theta=1 endpoint) cannot be combined; pass one"
        )));
    }
    let p = given.unwrap_or(ctx.theta * max_p) as f32;
    let [b, c, h, w] = ctx.shape;
    let n = h * w;
    let per = n + 2 * c * n;
    let u = Src::new(ctx.draws, ctx.stream, "rand", Kind::Uniform, b, per, per, 0)?;
    let mut hit = vec![0f32; n];
    let mut hits: Vec<Vec<usize>> = Vec::with_capacity(b);
    for s in 0..b {
        u.fill(s * per, &mut hit)?;
        hits.push((0..n).filter(|&i| hit[i] < p).collect());
    }
    if hits.iter().all(Vec::is_empty) {
        return Ok(Applied::Done);
    }
    fft2c(buf, h, w, Dir::Forward, ctx.threads)?;
    let (two_pi, root2) = (
        std::f64::consts::TAU as f32,
        std::f64::consts::SQRT_2 as f32,
    );
    let mut one = [0f32; 1];
    for (s, (k, at)) in buf.chunks_mut(c * n).zip(&hits).enumerate() {
        if at.is_empty() {
            continue;
        }
        let rms = floor_at(
            (sum_sq_f64(k, ctx.threads)? / (c * n) as f64).sqrt() as f32,
            1e-8,
        );
        let scale = rms * AMPLITUDE;
        for coil in 0..c {
            for &i in at {
                u.fill(s * per + n + coil * n + i, &mut one)?;
                let u1 = floor_at(one[0], 1e-12);
                u.fill(s * per + n + (c + coil) * n + i, &mut one)?;
                let t = one[0] * two_pi;
                let v = mul_real(C32::new(t.cos(), t.sin()), (-2.0 * u1.ln()).sqrt()) / root2;
                k[coil * n + i] += mul_real(v, scale);
            }
        }
    }
    fft2c(buf, h, w, Dir::Inverse, ctx.threads)?;
    Ok(Applied::Done)
}
