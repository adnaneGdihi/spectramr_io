//! D51 `b1_transmit` and D52 `dielectric_b1` on the device: the host op's checks and scalars,
//! the κ map built on the device, calibrated over the object support (fixed-order float64
//! partials), its signal ratio and one multiply pass (`transmit.rs`, `transmit_signal.rs`).

use super::super::super::super::core::error::{Error, Result};
use super::super::super::super::core::meta::Meta;
use super::super::super::super::kernels::cuda::rt::Arg;
use super::super::super::Ctx;
use super::super::super::chemical::GAMMA_BAR;
use super::super::super::draws::Kind;
use super::super::super::grid::{field_axes, mm_axis};
use super::super::super::inputs::{lifted_map, voxel_mm, voxel_mm_or_none};
use super::super::super::op::{OpSpec, bind};
use super::super::super::op_read::retired_repr;
use super::super::super::transmit::{B1Transmit, C_MM_PER_S, DielectricB1};
use super::super::super::transmit_signal::Signal;
use super::maps::{affine, start};
use super::regions::{Tables, Ws, unit_axes};
use super::{Dev, Io, Opts, Outcome, Ph, u};

/// `Signal::ratio`'s kernel arguments: mode, alpha, sin alpha, e1, norm.
fn signal_args(s: &Signal) -> [Arg; 5] {
    let (mode, alpha, sin_a, (e1, norm)) = match *s {
        Signal::SpinEcho => (0, 0.0, 1.0, (0.0, 0.0)),
        Signal::Gre {
            alpha,
            sin_a,
            e1: None,
        } => (1, alpha, sin_a, (0.0, 0.0)),
        Signal::Gre {
            alpha,
            sin_a,
            e1: Some(e),
        } => (2, alpha, sin_a, e),
    };
    [
        Arg::U(mode),
        Arg::F(alpha),
        Arg::F(sin_a),
        Arg::F(e1),
        Arg::F(norm),
    ]
}

/// `calibrated_kappa` of `full` (`fp` planes) over the support of `x`, its signal ratio into
/// `ws.field2` and `out = x ratio` (`transmit_signal.rs`).
fn calibrate_apply(
    ph: &Ph,
    ws: &Ws,
    io: Io,
    full: u64,
    fp: usize,
    theta: f32,
    signal: &Signal,
) -> Result<Outcome> {
    let [b, c, h, w] = ph.dev.shape;
    let hw = (h * w) as u64;
    ph.support(ws, io)?;
    let (mag, pk, part, mean) = (
        ph.at(ws.mag),
        ph.at(ws.peak()),
        ph.at(ws.part),
        ph.at(ws.mean(b)),
    );
    let mut a = [
        Arg::P(full),
        u(fp),
        Arg::P(mag),
        Arg::P(pk),
        Arg::L(hw),
        Arg::F(0.0),
        Arg::P(part),
    ];
    ph.l.run("ph_sup_sums", (super::PRB as u32, b as u32), 256, &mut a)?;
    ph.run("ph_sup_mean", b, &mut [Arg::P(part), u(b), Arg::P(mean)])?;
    let ratio = ph.at(ws.field2);
    let [m0, m1, m2, m3, m4] = signal_args(signal);
    let mut a = [
        Arg::P(full),
        u(fp),
        Arg::P(mag),
        Arg::P(pk),
        Arg::P(mean),
        u(b),
        Arg::L(hw),
        Arg::F(theta),
        Arg::F(0.0),
        m0,
        m1,
        m2,
        m3,
        m4,
        Arg::P(ratio),
    ];
    ph.run("ph_ratio", b * h * w, &mut a)?;
    ph.mul(io, ratio, c, false)?;
    Ok(Outcome::Written)
}

pub(super) fn b1_transmit(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&B1Transmit::SPEC, opts, B1Transmit::read)?;
    let voxel = voxel_mm_or_none(ctx, "b1_transmit")?;
    let signal = Signal::of(&o.sequence, o.fa_deg, o.tr_ms, o.t1_ms)?;
    let peak = o.kappa_peak as f32;
    let map = lifted_map(ctx, "kappa_map", "b1_transmit")?;
    if ctx.theta <= 0.0 {
        return Ok(Outcome::Identity);
    }
    let [b, c, h, w] = dev.shape;
    let theta = ctx.theta as f32;
    let (ph, ws) = start(dev, b * c)?;
    if let Some(m) = map {
        let k: Vec<f32> = m.iter().map(|&k| 1.0 + theta * (k - 1.0)).collect();
        let r = ph.at(ws.field2);
        dev.l.upload(r, &k)?;
        let [m0, m1, m2, m3, m4] = signal_args(&signal);
        let n = k.len();
        let mut a = [
            Arg::P(r),
            u(1),
            Arg::P(0),
            Arg::P(0),
            Arg::P(0),
            u(n / (h * w)),
            Arg::L((h * w) as u64),
            Arg::F(theta),
            Arg::F(0.0),
            m0,
            m1,
            m2,
            m3,
            m4,
            Arg::P(r),
        ];
        ph.run("ph_ratio", n, &mut a)?;
        ph.mul(io, r, (b * c) / (n / (h * w)), false)?;
        return Ok(Outcome::Written);
    }
    let draw = ctx.draw("rand", Kind::Uniform, b, 16)?;
    let (ys, xs) = field_axes(h, w, voxel);
    let mut t = Tables::new();
    let ua = t.push(&unit_axes(h, w));
    let mut fa = ys;
    fa.extend(xs);
    let fa = t.push(&fa);
    let un = t.draws(&draw, b)?;
    let base = t.upload(&ph, &ws)?;
    let at = |o: usize| base + 4 * o as u64;
    ph.smooth(&ws, at(un), at(ua), 1.5)?;
    let (f, pk) = (ph.at(ws.field), ph.at(ws.peak2(b)));
    dev.l.zero(pk, 4 * b)?;
    let wr = (1.0 - 0.7f64) as f32;
    let mut a = [
        Arg::P(f),
        u(b),
        u(h),
        u(w),
        Arg::P(at(fa)),
        Arg::P(at(fa + h)),
        Arg::F(wr),
        Arg::P(pk),
    ];
    ph.run("ph_b1_shape", b * h * w, &mut a)?;
    let hw = (h * w) as u64;
    let mut a = [Arg::P(f), Arg::P(pk), u(b), Arg::L(hw), Arg::F(1e-12)];
    ph.run("ph_div_peak", b * h * w, &mut a)?;
    affine(&ph, f, b * h * w, 1.0, 1.0, peak)?;
    calibrate_apply(&ph, &ws, io, f, b, theta, &signal)
}

pub(super) fn dielectric_b1(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&DielectricB1::SPEC, opts, DielectricB1::read)?;
    let [_, vy, vx] = voxel_mm(ctx, "dielectric_b1")?;
    let signal = Signal::of(&o.sequence, o.fa_deg, o.tr_ms, o.t1_ms)?;
    let (b0, eps) = (o.b0_T, o.eps_r);
    if !(b0 > 0.0 && eps > 0.0) {
        return Err(Error::Value(format!(
            "b0_T and eps_r must be positive, got {}, {}",
            retired_repr(&Meta::Float(b0)),
            retired_repr(&Meta::Float(eps))
        )));
    }
    if ctx.theta <= 0.0 {
        return Ok(Outcome::Identity);
    }
    let [_, _, h, w] = dev.shape;
    let lambda = (C_MM_PER_S / (GAMMA_BAR * b0 * eps.sqrt())) as f32;
    let (ph, ws) = start(dev, dev.shape[0])?;
    let mut t = Tables::new();
    let mut axes = mm_axis(h, vy);
    axes.extend(mm_axis(w, vx));
    let ax = t.push(&axes);
    let base = t.upload(&ph, &ws)?;
    let at = |o: usize| base + 4 * o as u64;
    let f = ph.at(ws.field);
    let mut a = [
        Arg::P(f),
        u(h),
        u(w),
        Arg::P(at(ax)),
        Arg::P(at(ax + h)),
        Arg::F(o.standing_wave_amplitude as f32),
        Arg::F(lambda),
    ];
    ph.run("ph_dielectric", h * w, &mut a)?;
    calibrate_apply(&ph, &ws, io, f, 1, ctx.theta as f32, &signal)
}
