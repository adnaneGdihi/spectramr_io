//! k-space line axes on 2-D slices (family ii), each one per-line multiplier between `fft2c` and
//! `ifft2c` ([`kspace::scale_lines`]):
//!
//! - D8 `nyquist_ghost` (`slice2d/kspace_phase.py`): odd PE lines times `exp(i φ)`,
//!   `φ = f32(θ max_phase_rad)`, even lines times `1`. Deterministic. This is the EPI N/2 ghost,
//!   not torchio's `RandomGhosting`.
//! - D24 `partial_fourier` (`slice2d/sampling_cartesian.py`): the last
//!   `cut = round_half_even(H (1 - frac))` PE lines zeroed, `frac = 1 - (1 - min_fraction) θ`,
//!   Python's slice `[H - cut:]` (a negative start counts from the end). Deterministic. The
//!   owner's `axis` kwarg is not offered: through the loader it collides with
//!   `apply_registry_axis`'s own `axis` and raises, so only `ky` is reachable.
//! - D3 `cartesian_undersamp`: `undersample.rs`, on the same path.
//!
//! θ: the owners do not short-circuit, so at a multiplier of exactly one they return
//! `ifft2c(fft2c(x))`, `x` up to FFT rounding (and a non-finite value spread over its plane); here
//! that case returns `x` itself, complexified first as the owners do (so `|x|` for a real input). Equivalence otherwise: the line factors are the owners' float32
//! values (`cos`/`sin` libm here, SLEEF in torch), the FFT pair `FFT_RTOL`. Peak memory: in place,
//! plus one factor per line and the FFT's per-thread tiles.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::Dir;
use super::super::masks::rules::{py_round, py_slice};
use super::kspace::{Mul, fft2c, scale_lines};
use super::{Applied, C32, Ctx};

/// `fft2c`, the multiplier, `ifft2c`.
pub(super) fn through_kspace(ctx: &Ctx, buf: &mut [C32], m: Mul) -> Result<Applied> {
    let [_, _, h, w] = ctx.shape;
    fft2c(buf, h, w, Dir::Forward, ctx.threads)?;
    scale_lines(buf, ctx.shape, m, ctx.threads)?;
    fft2c(buf, h, w, Dir::Inverse, ctx.threads)?;
    Ok(Applied::Done)
}

pub(super) fn nyquist_ghost(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let phi = (ctx.theta * ctx.opt("max_phase_rad", std::f64::consts::PI)?) as f32;
    if phi == 0.0 {
        return Ok(Applied::Done);
    }
    let odd = C32::new(phi.cos(), phi.sin());
    let m: Vec<C32> = (0..ctx.shape[2])
        .map(|ky| if ky % 2 == 1 { odd } else { C32::new(1.0, 0.0) })
        .collect();
    through_kspace(ctx, buf, Mul::Complex(&m))
}

/// `v` when finite, else the error Python's `int(v)` / `round(v)` raises.
pub(super) fn finite(v: f64) -> Result<f64> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(Error::Value(format!(
            "cannot convert float {} to integer",
            if v.is_nan() { "NaN" } else { "infinity" }
        )))
    }
}

pub(super) fn partial_fourier(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let frac = 1.0 - (1.0 - ctx.opt("min_fraction", 0.625)?) * ctx.theta;
    let h = ctx.shape[2];
    let cut = py_round(finite(h as f64 * (1.0 - frac))?);
    let zeroed = if cut > 0 {
        py_slice(h as i64 - cut, h as i64, h)
    } else {
        h..h
    };
    if zeroed.is_empty() {
        return Ok(Applied::Done);
    }
    let mut m = vec![1f32; h];
    m[zeroed].fill(0.0);
    through_kspace(ctx, buf, Mul::Real(&m))
}
