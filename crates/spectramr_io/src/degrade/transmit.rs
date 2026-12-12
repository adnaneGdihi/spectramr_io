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
//! support mean in float64; `x` is read and `out` written in one pass. Peak memory: one `H W` map
//! per sample (per coil with a `kappa_map`).

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::kernels::math::elementwise::map_chunks;
use super::super::kernels::select::peak_abs;
use super::chemical::GAMMA_BAR;
use super::draws::Kind;
use super::grid::{field_axes, mm_axis};
use super::inputs::{lifted_map, voxel_mm, voxel_mm_or_none};
use super::kspace::grid;
use super::op_read::retired_repr;
use super::smooth::smooth_field;
use super::support::{object_support, object_support_by};
use super::transmit_signal::{Signal, apply_ratio, calibrated_kappa};
use super::{Applied, Ctx, Data, DataMut};

pub(crate) const C_MM_PER_S: f64 = 299_792_458.0e3;

super::op::opts!(CoreGather B1Transmit = "b1_transmit" by b1_transmit {
    sequence: String = opt_str_none("spin_echo"),
    fa_deg: Option<f64> = opt_nullable(),
    tr_ms: Option<f64> = opt_nullable(),
    t1_ms: f64 = opt(1000.0),
    kappa_peak: f64 = opt(0.4),
});
super::op::opts!(CoreGather DielectricB1 = "dielectric_b1" by dielectric_b1 {
    b0_T: f64 = opt(3.0),
    eps_r: f64 = opt(50.0),
    sequence: String = opt_str_none("spin_echo"),
    fa_deg: Option<f64> = opt_nullable(),
    tr_ms: Option<f64> = opt_nullable(),
    t1_ms: f64 = opt(1000.0),
    standing_wave_amplitude: f64 = opt(0.5),
});

fn support(ctx: &Ctx, x: &Data) -> Result<Vec<f32>> {
    match x {
        Data::Complex(z) => object_support(z, ctx.shape, 0.0, ctx.threads),
        Data::Real(x) => Ok(object_support_by(|i| x[i].abs(), ctx.shape, 0.0)),
    }
}

/// `signal.ratio` of every `kappa`, chunk-parallel (elementwise: any thread count agrees).
fn ratios(signal: &Signal, kappa: &[f32], threads: usize) -> Result<Vec<f32>> {
    let mut r = vec![0f32; kappa.len()];
    map_chunks(kappa, &mut r, threads, |k, d| {
        d.iter_mut().zip(k).for_each(|(d, &k)| *d = signal.ratio(k));
    })?;
    Ok(r)
}

fn b1_transmit(o: &B1Transmit, ctx: &Ctx, x: Data, out: DataMut) -> Result<Applied> {
    let voxel = voxel_mm_or_none(ctx, "b1_transmit")?;
    let signal = Signal::of(&o.sequence, o.fa_deg, o.tr_ms, o.t1_ms)?;
    let peak = o.kappa_peak as f32;
    let map = lifted_map(ctx, "kappa_map", "b1_transmit")?;
    if ctx.theta <= 0.0 {
        return Ok(Applied::Identity);
    }
    let [b, _, h, w] = ctx.shape;
    let theta = ctx.theta as f32;
    if let Some(m) = map {
        let k: Vec<f32> = m.iter().map(|&k| 1.0 + theta * (k - 1.0)).collect();
        let ratio = ratios(&signal, &k, ctx.threads)?;
        apply_ratio(ctx, x, out, &ratio)?;
        return Ok(Applied::Computed);
    }
    let u = ctx.draw("rand", Kind::Uniform, b, 16)?;
    let (ys, xs) = field_axes(h, w, voxel);
    let centre = grid(h, w, ctx.threads, |y, x| {
        let (x, y) = (xs[x], ys[y]);
        let r2 = (x * x + y * y) + 0.0;
        2.0 * (-r2 / 0.5).exp() - 1.0
    })?;
    let (wc, wr) = (0.7f32, (1.0 - 0.7f64) as f32);
    let mut full = Vec::with_capacity(b * h * w);
    for s in 0..b {
        let rand = smooth_field(&u.sample(s)?, 1.5, h, w, ctx.threads)?;
        let shape: Vec<f32> = centre
            .iter()
            .zip(&rand)
            .map(|(&c, &r)| wc * c + wr * r)
            .collect();
        let top = peak_abs(&shape, |v| v, 1e-12);
        full.extend(shape.iter().map(|&v| 1.0 + peak * (v / top)));
    }
    let kappa = calibrated_kappa(&full, &support(ctx, &x)?, h * w, theta, ctx.threads)?;
    let ratio = ratios(&signal, &kappa, ctx.threads)?;
    apply_ratio(ctx, x, out, &ratio)?;
    Ok(Applied::Computed)
}

fn dielectric_b1(o: &DielectricB1, ctx: &Ctx, x: Data, out: DataMut) -> Result<Applied> {
    let [_, vy, vx] = voxel_mm(ctx, "dielectric_b1")?;
    let signal = Signal::of(&o.sequence, o.fa_deg, o.tr_ms, o.t1_ms)?;
    let (b0, eps) = (o.b0_T, o.eps_r);
    let amp = o.standing_wave_amplitude as f32;
    if !(b0 > 0.0 && eps > 0.0) {
        return Err(Error::Value(format!(
            "b0_T and eps_r must be positive, got {}, {}",
            retired_repr(&Meta::Float(b0)),
            retired_repr(&Meta::Float(eps))
        )));
    }
    if ctx.theta <= 0.0 {
        return Ok(Applied::Identity);
    }
    let [_, _, h, w] = ctx.shape;
    let lambda = (C_MM_PER_S / (GAMMA_BAR * b0 * eps.sqrt())) as f32;
    let two_pi = (2.0 * std::f64::consts::PI) as f32;
    let (ys, xs) = (mm_axis(h, vy), mm_axis(w, vx));
    let full = grid(h, w, ctx.threads, |y, x| {
        let (x, y) = (xs[x], ys[y]);
        let r = ((x * x + y * y) + 0.0).sqrt();
        1.0 + amp * ((two_pi * r) / lambda).cos()
    })?;
    let kappa = calibrated_kappa(
        &full,
        &support(ctx, &x)?,
        h * w,
        ctx.theta as f32,
        ctx.threads,
    )?;
    let ratio = ratios(&signal, &kappa, ctx.threads)?;
    apply_ratio(ctx, x, out, &ratio)?;
    Ok(Applied::Computed)
}
