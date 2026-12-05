//! Phase and mirror artefacts on 2-D slices (families ii and iii):
//!
//! - D26 `stimulated_echo` (`slice2d/kspace_phase.py`): k-space times `1 + a exp(-2πi ky s)`,
//!   `a = θ max_amp`, `s = f32(θ max_shift_px) (0.7 + 0.3 u)` px along phase encode, `u` one
//!   uniform per call (draw `rand`). The owner adds `a k e` to `k`; here one factor per line, an
//!   ulp of `k` apart.
//! - D25 `iq_ghost` (same file), in the image: `y = x + g conj(x)` mirrored about the centre
//!   (`flip` then `roll` by `1 - n % 2` on both axes), then `d p` added to the real part of the
//!   centre pixel `(H // 2, W // 2)` of every coil, `p` the sample's peak `|y|`; `g`, `d` are
//!   `θ max (1 + 0.1 (u - 0.5))` for two uniforms per call (draw `rand`). No θ shortcut: the
//!   owner's θ = 0 output is `x + 0 · mirror`, so a non-finite mirror entry spreads as there.
//! - D23 `concomitant_phase` (`digital_twin/kspace_phase.py::simulate_concomitant_phase`), in the
//!   image: times `exp(i c r^2)`, `r^2 = x^2 + y^2` on torch's float32 `linspace` over the FOV
//!   (`n voxel_size_mm` mm), `c = γ G^2 τ / (8 B0)` with `G = θ max_gradient_mT_per_m`. No draws.
//! - D14 `eddy` (`slice2d/kspace_phase.py::_delegate_eddy` → `simulate_eddy_current`): k-space
//!   line `u = 2 f` times `exp(iπ (α u + β u^2))`, `α = n0 s`, `β = n1 s / 2` for two normals per
//!   sample (draw `randn`, the owner's `per_sample_randn` on the global generator under
//!   `rng_scope`; natively the call's stream, nested in θ), `s = θ linear_phase_scale` or the
//!   `strength` override.
//!
//! - D41 `gradient_delay` (`catalogue/hardware_field.py`), in hybrid `(ky, x)` space (the centred
//!   FFT along phase encode only): times `exp(-iπ τ s x / W)`, `τ = θ max_delay_dwell`, `s = -1`
//!   on even and `+1` on odd lines, `x` centred at `W // 2`. No draws. The 2-D kernel's
//!   `voxel_mm` (a tuple, unused by this op) is not offered.
//!
//! Phases are the owners' float32 expressions, `sin`/`cos` libm (SLEEF in torch). Where the
//! factor is exactly one the k-space ops return the complexified `x` (the owners round through
//! the FFT pair). Equivalence given the owner's draws: `FFT_RTOL` (the image-domain ops have no
//! FFT and agree to an ulp or two of the peak). Peak memory: in place, plus one factor per line
//! (per pixel for D23) and the FFT's per-thread tiles.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::Dir;
use super::super::kernels::math::elementwise::{add_alpha, mul_real};
use super::super::masks::traj::linspace_f32;
use super::draws::{Kind, Src};
use super::inputs::voxel_mm;
use super::kspace::{Mul, Per, centred_freqs, fftc, ramp, scale, through_kspace};
use super::{Applied, C32, Ctx};

const TWO_PI: f32 = std::f64::consts::TAU as f32;

pub(super) fn stimulated_echo(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let (amp, shift) = (ctx.opt("max_amp", 0.4)?, ctx.opt("max_shift_px", 6.0)?);
    let u = Src::new(ctx.draws, ctx.stream, "rand", Kind::Uniform, 1, 1, 1, 0)?;
    let a = (ctx.theta * amp) as f32;
    if a == 0.0 {
        return Ok(Applied::Done);
    }
    let mut r = [0f32];
    u.fill(0, &mut r)?;
    let s = (ctx.theta * shift) as f32 * (0.7 + 0.3 * r[0]);
    let m: Vec<C32> = centred_freqs(ctx.shape[2])
        .iter()
        .map(|&ky| {
            let (sn, cs) = (-TWO_PI * ky * s).sin_cos();
            C32::new(1.0, 0.0) + mul_real(C32::new(cs, sn), a)
        })
        .collect();
    through_kspace(ctx, buf, Mul::Complex(&m), Per::Line)
}

pub(super) fn iq_ghost(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let (dc_max, iq_max) = (
        ctx.opt("max_dc_offset", 0.2)?,
        ctx.opt("max_iq_imbalance", 0.35)?,
    );
    let u = Src::new(ctx.draws, ctx.stream, "rand", Kind::Uniform, 1, 2, 2, 0)?;
    let mut r = [0f32; 2];
    u.fill(0, &mut r)?;
    let dc = (dc_max * ctx.theta) as f32 * (1.0 + 0.1 * (r[0] - 0.5));
    let iq = (iq_max * ctx.theta) as f32 * (1.0 + 0.1 * (r[1] - 0.5));
    let [_, c, h, w] = ctx.shape;
    // flip then roll by 1 - n % 2: sample i reads n - 1 - ((i - s) mod n).
    let mirror = |n: usize| -> Vec<usize> {
        let s = 1 - n % 2;
        (0..n).map(|i| (n + s - 1 - i) % n).collect()
    };
    let (my, mx) = (mirror(h), mirror(w));
    let mut src = vec![C32::new(0.0, 0.0); h * w];
    for plane in buf.chunks_exact_mut(h * w) {
        src.copy_from_slice(plane);
        for (i, z) in plane.iter_mut().enumerate() {
            *z = add_alpha(src[i], mul_real(src[my[i / w] * w + mx[i % w]].conj(), iq));
        }
    }
    for sample in buf.chunks_exact_mut(c * h * w) {
        let peak = sample.iter().fold(0f32, |p, z| {
            let a = z.re.hypot(z.im);
            if p.is_nan() || a.is_nan() {
                f32::NAN
            } else {
                p.max(a)
            }
        });
        // torch adds the real `dc p` as `(dc p, 0)` through `add_alpha`: an infinite peak makes
        // the imaginary part NaN, and a -0.0 imaginary part becomes +0.0.
        let add = C32::new(dc * peak, 0.0);
        for coil in sample.chunks_exact_mut(h * w) {
            let z = &mut coil[(h / 2) * w + w / 2];
            *z = add_alpha(*z, add);
        }
    }
    Ok(Applied::Done)
}

pub(super) fn concomitant(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let b0 = ctx.opt("b0_T", 0.3)?;
    let g = ctx.theta * ctx.opt("max_gradient_mT_per_m", 30.0)?;
    let (voxel, dur) = (ctx.opt("voxel_size_mm", 1.0)?, ctx.opt("duration_ms", 5.0)?);
    if b0 <= 0.0 || b0.is_nan() {
        return Err(Error::Value(format!("b0_T must be > 0; got {b0:?}.")));
    }
    let [_, _, h, w] = ctx.shape;
    let axis = |n: usize| {
        let fov = n as f64 * voxel * 1e-3;
        linspace_f32((-fov / 2.0) as f32, (fov / 2.0) as f32, n)
    };
    let (y, x) = (axis(h), axis(w));
    let gamma = std::f64::consts::TAU * 42.577e6;
    let gt = g * 1e-3;
    let coef = ((gamma * gt.powi(2) * (dur * 1e-3)) / (8.0 * b0)) as f32;
    let m: Vec<C32> = (0..h * w)
        .map(|i| {
            let (s, c) = (coef * (x[i % w] * x[i % w] + y[i / w] * y[i / w])).sin_cos();
            C32::new(c, s)
        })
        .collect();
    scale(buf, ctx.shape, Mul::Complex(&m), Per::Point, ctx.threads)?;
    Ok(Applied::Done)
}

pub(super) fn eddy(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let (given, lps) = ctx.endpoint_override("eddy", "strength", "linear_phase_scale", 5.0)?;
    let [b, _, h, _] = ctx.shape;
    let n = Src::new(ctx.draws, ctx.stream, "randn", Kind::Normal, b, 2, 2, 0)?;
    let s = given.unwrap_or(ctx.theta * lps) as f32;
    if s == 0.0 {
        return Ok(Applied::Done);
    }
    let u: Vec<f32> = centred_freqs(h).iter().map(|f| 2.0 * f).collect();
    let pi = std::f32::consts::PI;
    let mut m = Vec::with_capacity(b * h);
    for k in 0..b {
        let ab = n.sample(k)?;
        let (alpha, beta) = (ab[0] * s, ab[1] * s * 0.5);
        m.extend(u.iter().map(|&v| {
            let (sn, cs) = (pi * (alpha * v + beta * (v * v))).sin_cos();
            C32::new(cs, sn)
        }));
    }
    through_kspace(ctx, buf, Mul::Complex(&m), Per::Line)
}

pub(super) fn gradient_delay(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    // The owner takes the geometry's voxel size and does not read it; required as every voxel op.
    voxel_mm(ctx, "gradient_delay")?;
    let max = ctx.opt("max_delay_dwell", 0.5)?;
    if max.is_nan() || max < 0.0 {
        return Err(Error::Value(format!(
            "max_delay_dwell must be >= 0, got {max:?}"
        )));
    }
    if ctx.theta <= 0.0 {
        return Ok(Applied::Done);
    }
    let [_, _, h, w] = ctx.shape;
    let c = (-std::f64::consts::PI * (ctx.theta * max)) as f32;
    let (wf, half) = (w as f32, (w / 2) as f32);
    let t = ramp(
        h,
        w,
        |ky, x| {
            let s = if ky % 2 == 1 { 1.0 } else { -1.0 };
            c * s * (x as f32 - half) / wf
        },
        ctx.threads,
    )?;
    fftc(buf, h, w, &[1], Dir::Forward, ctx.threads)?;
    scale(buf, ctx.shape, Mul::Complex(&t), Per::Point, ctx.threads)?;
    fftc(buf, h, w, &[1], Dir::Inverse, ctx.threads)?;
    Ok(Applied::Done)
}
