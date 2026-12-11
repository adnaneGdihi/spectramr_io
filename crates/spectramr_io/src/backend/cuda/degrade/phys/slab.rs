//! The one-slice slab warps on the device: D42 `gradient_scaling_drift` (below) and D69
//! `gradwarp_residual`: the host's checks, draws and axes
//! (`gradwarp::residual_setup`), then one pass rebuilding each pixel's GNL displacement in the
//! host's float32 order and sampling the one-slice slab (torch's scalar 3-D `grid_sample` on
//! `D = 1`, border, bitwise given the grid). A real input gives `|value|`, as the lifted gather.

use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::degrade::gradwarp::{
    DriftSetup, GradientScalingDrift, GradwarpResidual, ResidualSetup, drift_setup, residual_setup,
};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Call, Ctx};

use super::b0::lifted_identity;
use super::{Dev, Io, Opts, Outcome, Ph, u};

pub(super) fn extra(call: &Call, _: Opts, _: &Launch, _: i32) -> Result<usize> {
    let [b, _, h, w] = call.shape;
    Ok((192 * b).next_multiple_of(256) + 4 * (h + w))
}

pub(super) fn residual(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&GradwarpResidual::SPEC, opts, GradwarpResidual::read)?;
    let ph = Ph::new(dev)?;
    let Some(ResidualSetup {
        ys,
        xs,
        fy,
        fx,
        neg,
        cs,
    }) = residual_setup(&o, ctx)?
    else {
        return lifted_identity(&ph, io);
    };
    let [b, c, h, w] = dev.shape;
    let (ct, at) = (ph.at(0), ph.at((192 * b).next_multiple_of(256)));
    dev.l.upload(ct, &cs)?;
    dev.l.upload(at, &[ys, xs].concat())?;
    let n = dev.elems();
    let mut a = [
        Arg::P(io.x),
        Arg::P(io.out),
        Arg::U(io.real.into()),
        Arg::P(ct),
        Arg::P(at),
        u(c),
        u(h),
        u(w),
        Arg::L(n as u64),
        Arg::F(fy),
        Arg::F(fx),
        Arg::F(neg),
    ];
    ph.run("gr_apply", n, &mut a)?;
    Ok(Outcome::Written)
}

/// D42 `gradient_scaling_drift` on the lifted complex batch: per used state, the slab warp
/// (`gd_warp`, bitwise given the grid), its 2-D FFT, and its lines picked into `out`; then one
/// inverse FFT. The full transform per state is the host's non-finite path; for finite input the
/// host's hybrid route differs by the FFT pair's rounding. Workspace: the stage's scratch, the
/// tables in the extra region.
pub(super) fn drift(dev: &Dev, ctx: &Ctx, opts: Opts, (x, out): (u64, u64)) -> Result<Outcome> {
    let o = bind(
        &GradientScalingDrift::SPEC,
        opts,
        GradientScalingDrift::read,
    )?;
    let Some(DriftSetup { lines, eps, cy, cx }) = drift_setup(&o, ctx)? else {
        return Ok(Outcome::Unchanged);
    };
    let [b, c, h, w] = dev.shape;
    let ph = Ph::new(dev)?;
    let lt: Vec<f32> = lines.iter().map(|&l| l as f32).collect();
    let et: Vec<f32> = eps.iter().flatten().flatten().copied().collect();
    let (lo, ao) = (
        (4 * h).next_multiple_of(256),
        (4 * (h + w)).next_multiple_of(256),
    );
    let (lp, ap, ep) = (ph.at(0), ph.at(lo), ph.at(lo + ao));
    dev.l.upload(lp, &lt)?;
    dev.l.upload(ap, &[cy, cx].concat())?;
    dev.l.upload(ep, &et)?;
    let (z, n) = (dev.at(dev.lay.buf), dev.elems());
    let total = Arg::L(n as u64);
    let s = (1.0 / (h * w) as f64) as f32;
    let mut used = lines.clone();
    used.dedup();
    for p in used {
        let e = ep + (8 * b * p) as u64;
        let mut a = [
            Arg::P(x),
            Arg::P(z),
            Arg::P(e),
            Arg::P(ap),
            u(c),
            u(h),
            u(w),
            total,
        ];
        ph.run("gd_warp", n, &mut a)?;
        dev.fft(z, z, false)?;
        let mut a = [
            Arg::P(z),
            Arg::P(out),
            Arg::P(lp),
            Arg::F(p as f32),
            u(h),
            u(w),
            total,
            Arg::F(s),
        ];
        ph.run("gd_pick", n, &mut a)?;
    }
    dev.fft(out, out, true)?;
    Ok(Outcome::Written)
}

pub(super) fn drift_extra(call: &Call, opts: Opts, _: &Launch, _: i32) -> Result<usize> {
    let o = bind(
        &GradientScalingDrift::SPEC,
        opts,
        GradientScalingDrift::read,
    )?;
    let [b, _, h, w] = call.shape;
    let n = o.n_states.clone().unwrap_or(1).clamp(1, h.max(1) as i64) as usize;
    Ok((4 * h).next_multiple_of(256) + (4 * (h + w)).next_multiple_of(256) + 8 * b * n)
}
