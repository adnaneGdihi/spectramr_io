//! RF interference on 2-D k-space (family ii): D32 `emi` ([`emi`], below) and the registry's D15
//! `spike`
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
use super::super::kernels::math::elementwise::mul_real;
use super::super::kernels::math::reduce::sum_sq_f64;
use super::draws::{Kind, Src};
use super::kspace::{centred_freqs, fft2c};
use super::noise::{floor_at, sample_rms};
use super::{Applied, C32, Ctx};

const AMPLITUDE: f32 = 5.0;

pub(super) fn spike_noise(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let (given, max_p) = ctx.endpoint_override("spike", "probability", "max_probability", 0.05)?;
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
        let scale = sample_rms(k, c * n, ctx.threads)?[0] * AMPLITUDE;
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

/// D32 `emi` (`infrastructure/physics/emi_degradation.py`): `J = n_tones` narrowband readout
/// tones added to centred k-space. Tone `j` sits `p_j = (u_j - 0.5) f32(0.9 W)` columns from the
/// readout centre, `exp(-2πi p_j kx)`, with weight `a_j exp(i (2π l[b, ky, j] + 2π c[b, c, j]))`
/// per line and coil, `a = (0.5 + 0.5 v) / |0.5 + 0.5 v|`; the sum is scaled by
/// `f32(θ max_amp_ratio) rms`, `rms` the sample's k-space RMS (not floored, as the owner's).
/// Draws: `pos` and `amp`, `J` uniforms per call, then `rows`, `H J + C J` per sample (the owner's
/// order on its one generator); natively the stream at those counters, so the field is one
/// realisation scaled by θ (nested). θ = 0 returns the complexified `x` (the owner rounds through
/// the FFT pair). Equivalence given the owner's draws: the tone sum in order over `j` where torch
/// runs a complex `einsum`, `FFT_RTOL`. Peak memory: in place, plus `J (W + 1)` complex values per
/// row on the stack of each call and the FFT's per-thread tiles.
pub(super) fn emi(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let tones = ctx.opt("n_tones", 4.0)?;
    if tones.fract() != 0.0 {
        return Err(Error::Type(format!(
            "n_tones must be an integer; got {tones:?}"
        )));
    }
    if tones < 1.0 {
        return Err(Error::Value(format!("n_tones must be >= 1; got {tones}.")));
    }
    let ratio = ctx.theta * ctx.opt("max_amp_ratio", 0.3)?;
    let j = tones as usize;
    let [b, c, h, w] = ctx.shape;
    let per = h * j + c * j;
    let pos = Src::new(ctx.draws, ctx.stream, "pos", Kind::Uniform, 1, j, j, 0)?;
    let amp = Src::new(ctx.draws, ctx.stream, "amp", Kind::Uniform, 1, j, j, j)?;
    let u = Src::new(
        ctx.draws,
        ctx.stream,
        "rows",
        Kind::Uniform,
        b,
        per,
        per,
        2 * j,
    )?;
    if ratio == 0.0 {
        return Ok(Applied::Done);
    }
    let (p, mut a) = (pos.sample(0)?, amp.sample(0)?);
    a.iter_mut().for_each(|v| *v = 0.5 + 0.5 * *v);
    let norm = a.iter().fold(0f32, |s, v| s + v * v).sqrt();
    a.iter_mut().for_each(|v| *v /= norm);
    let (two_pi, kx) = (std::f64::consts::TAU as f32, centred_freqs(w));
    let span = (0.9 * w as f64) as f32;
    let tone: Vec<C32> = p
        .iter()
        .flat_map(|&pj| {
            let c0 = -two_pi * ((pj - 0.5) * span);
            kx.iter().map(move |&f| {
                let (sn, cs) = (c0 * f).sin_cos();
                C32::new(cs, sn)
            })
        })
        .collect();
    let n = h * w;
    fft2c(buf, h, w, Dir::Forward, ctx.threads)?;
    for (s, k) in buf.chunks_mut(c * n).enumerate() {
        let rms = ((sum_sq_f64(k, ctx.threads)? / (c * n) as f64).sqrt()) as f32;
        let g = ratio as f32 * rms;
        let r = u.sample(s)?;
        for coil in 0..c {
            for ky in 0..h {
                let wts: Vec<C32> = (0..j)
                    .map(|t| {
                        let ph = r[ky * j + t] * two_pi + r[h * j + coil * j + t] * two_pi;
                        let (sn, cs) = ph.sin_cos();
                        mul_real(C32::new(cs, sn), a[t])
                    })
                    .collect();
                let row = &mut k[coil * n + ky * w..coil * n + (ky + 1) * w];
                for (x, z) in row.iter_mut().enumerate() {
                    let f = wts
                        .iter()
                        .enumerate()
                        .fold(C32::new(0.0, 0.0), |acc, (t, &v)| acc + v * tone[t * w + x]);
                    *z += mul_real(f, g);
                }
            }
        }
    }
    fft2c(buf, h, w, Dir::Inverse, ctx.threads)?;
    Ok(Applied::Done)
}
