//! The transmit-field ops (`catalogue/transmit.py`, family iv), image space, `x` times the signal
//! ratio of a B1+ scale map κ ([`super::transmit_signal`]); θ <= 0 returns `x` after the checks.
//!
//! - D51 `b1_transmit`: the centre-bright shape `s = 0.7 (2 e^{-(x² + y²) / 0.5} - 1) + 0.3 f`
//!   on `field_coords` (the unit grid without a voxel size, else mm over the largest half-extent;
//!   so `voxel_mm` `None` and `(1, 1, 1)` differ on a non-square plane), `f` the seeded smooth
//!   field ([`smooth_field`]), `s` over its peak (floored at 1e-12), `κ_full = 1 + kappa_peak s`
//!   calibrated over the object support. A `kappa_map` input (relative to nominal; rank 4 as
//!   `(B, C, H, W)`, a 5-D one with its slice axis of 1, rank <= 3 against `(1, H, W)`) replaces
//!   it as `1 + θ (kappa_map - 1)`. Draw `rand`, 16 uniforms per sample (`per_sample_rand(B, 4,
//!   4)` on the call's generator), read only without a map; natively the stream at that layout.
//! - D52 `dielectric_b1`: `κ_full = 1 + A cos(2π |r| / λ)`, `r` in mm from `(n // 2)` (the unit
//!   voxel without one), `λ = c / (γ̄ B0 sqrt(ε_r))`, calibrated over the support. No draws.
//!
//! Equivalence: the maps in the owner's float32 order, `exp`/`cos` libm against SLEEF, the
//! support mean in float64. Peak memory: one `H W` map per sample (per coil with a `kappa_map`).

use super::super::core::error::{Error, Result};
use super::super::kernels::select::peak_abs;
use super::chemical::GAMMA_BAR;
use super::draws::{Kind, Src};
use super::grid::{field_axes, mm_axis};
use super::inputs::{voxel_mm, voxel_mm_or_none};
use super::smooth::smooth_field;
use super::support::object_support_by;
use super::transmit_signal::{Signal, apply_ratio, calibrated_kappa};
use super::{Applied, Ctx, DataMut, Opt};

const C_MM_PER_S: f64 = 299_792_458.0e3;

fn support(ctx: &Ctx, out: &DataMut) -> Vec<f32> {
    match out {
        DataMut::Complex(z) => object_support_by(|i| z[i].norm(), ctx.shape, 0.0),
        DataMut::Real(x) => object_support_by(|i| x[i].abs(), ctx.shape, 0.0),
    }
}

/// The `kappa_map` input broadcast to the call's `(B, C, H, W)`, as `lift_maps` then torch do.
fn kappa_map(ctx: &Ctx) -> Result<Option<Vec<f32>>> {
    let Some(a) = ctx.inputs.get("kappa_map") else {
        return Ok(None);
    };
    let mut view = a.clone();
    match a.shape.len() {
        5 if a.shape[2] == 1 => {
            view.shape.remove(2);
        }
        3 if a.shape[0] == 1 => {
            view.shape.remove(0);
        }
        4 | 2 | 1 | 0 => {}
        _ => {
            return Err(Error::Value(format!(
                "b1_transmit: kappa_map of shape {:?} does not broadcast to a one-slice volume \
                 {:?}",
                a.shape, ctx.shape
            )));
        }
    }
    view.broadcast("b1_transmit", ctx.shape).map(Some)
}

pub(super) fn b1_transmit(ctx: &Ctx, out: DataMut) -> Result<Applied> {
    let voxel = voxel_mm_or_none(ctx, "b1_transmit")?;
    let signal = Signal::from_ctx(ctx)?;
    let peak = ctx.opt("kappa_peak", 0.4)? as f32;
    let map = kappa_map(ctx)?;
    if ctx.theta <= 0.0 {
        return Ok(Applied::Identity);
    }
    let [b, _, h, w] = ctx.shape;
    let theta = ctx.theta as f32;
    if let Some(m) = map {
        let ratio: Vec<f32> = m
            .iter()
            .map(|&k| signal.ratio(1.0 + theta * (k - 1.0)))
            .collect();
        apply_ratio(ctx, out, &ratio, true)?;
        return Ok(Applied::Done);
    }
    let u = Src::new(ctx.draws, ctx.stream, "rand", Kind::Uniform, b, 16, 16, 0)?;
    let (ys, xs) = field_axes(h, w, voxel);
    let centre: Vec<f32> = ys
        .iter()
        .flat_map(|&y| {
            xs.iter().map(move |&x| {
                let r2 = (x * x + y * y) + 0.0;
                2.0 * (-r2 / 0.5).exp() - 1.0
            })
        })
        .collect();
    let (wc, wr) = (0.7f32, (1.0 - 0.7f64) as f32);
    let mut full = Vec::with_capacity(b * h * w);
    for s in 0..b {
        let rand = smooth_field(&u.sample(s)?, 1.5, h, w);
        let shape: Vec<f32> = centre
            .iter()
            .zip(&rand)
            .map(|(&c, &r)| wc * c + wr * r)
            .collect();
        let top = peak_abs(&shape, |v| v, 1e-12);
        full.extend(shape.iter().map(|&v| 1.0 + peak * (v / top)));
    }
    let kappa = calibrated_kappa(&full, &support(ctx, &out), h * w, theta);
    let ratio: Vec<f32> = kappa.iter().map(|&k| signal.ratio(k)).collect();
    apply_ratio(ctx, out, &ratio, false)?;
    Ok(Applied::Done)
}

pub(super) fn dielectric_b1(ctx: &Ctx, out: DataMut) -> Result<Applied> {
    let [_, vy, vx] = voxel_mm(ctx, "dielectric_b1")?;
    let signal = Signal::from_ctx(ctx)?;
    let b0 = ctx.opt("b0_T", 3.0)?;
    let eps = ctx.opt("eps_r", 50.0)?;
    let amp = ctx.opt("standing_wave_amplitude", 0.5)? as f32;
    if !(b0 > 0.0 && eps > 0.0) {
        return Err(Error::Value(format!(
            "b0_T and eps_r must be positive, got {}, {}",
            Opt::Num(b0).py_repr(),
            Opt::Num(eps).py_repr()
        )));
    }
    if ctx.theta <= 0.0 {
        return Ok(Applied::Identity);
    }
    let [_, _, h, w] = ctx.shape;
    let lambda = (C_MM_PER_S / (GAMMA_BAR * b0 * eps.sqrt())) as f32;
    let two_pi = (2.0 * std::f64::consts::PI) as f32;
    let (ys, xs) = (mm_axis(h, vy), mm_axis(w, vx));
    let full: Vec<f32> = ys
        .iter()
        .flat_map(|&y| {
            xs.iter().map(move |&x| {
                let r = ((x * x + y * y) + 0.0).sqrt();
                1.0 + amp * ((two_pi * r) / lambda).cos()
            })
        })
        .collect();
    let kappa = calibrated_kappa(&full, &support(ctx, &out), h * w, ctx.theta as f32);
    let ratio: Vec<f32> = kappa.iter().map(|&k| signal.ratio(k)).collect();
    apply_ratio(ctx, out, &ratio, false)?;
    Ok(Applied::Done)
}
