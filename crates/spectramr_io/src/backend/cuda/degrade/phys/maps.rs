//! Field-multiply ops: the host op's checks, draws and scalars, then the field built on the device
//! and one multiply pass. D18 `coil_miscal` and D36 `chemical_shift_phase` (their host modules
//! document the maths and the owners).

use super::regions::{Tables, Ws, unit_axes};
use super::{Dev, Io, Opts, Outcome, Ph, u};
use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::degrade::draws::Kind;
use crate::degrade::fat_water::{ChemicalShiftPhase, Phase, phase_setup};
use crate::degrade::fields::CoilMiscal;
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Call, Ctx};
use crate::kernels::math::axis::linspace_f32;

pub(super) fn plain_extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(Ws::new(call.shape, call.shape[0]).bytes)
}

/// A second field per `(sample, coil)` plane: a `kappa_map` may vary over the coils.
pub(super) fn coil_extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(Ws::new(call.shape, call.shape[0] * call.shape[1]).bytes)
}

pub(super) fn start<'a>(dev: &'a Dev, planes2: usize) -> Result<(Ph<'a>, Ws)> {
    let ph = Ph::new(dev)?;
    let ws = Ws::new(dev.shape, planes2);
    ph.check(&ws)?;
    Ok((ph, ws))
}

pub(super) fn coil_miscal(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&CoilMiscal::SPEC, opts, CoilMiscal::read)?;
    let amp = (ctx.theta * o.max_relative_error) as f32;
    let [b, _, h, w] = dev.shape;
    let draw = ctx.draw("rand", Kind::Uniform, b, 12)?;
    let (ph, ws) = start(dev, b)?;
    let mut t = Tables::new();
    let mut axes = linspace_f32(-1.0, 1.0, h);
    axes.extend(linspace_f32(-1.0, 1.0, w));
    let ax = t.push(&axes);
    let un = t.draws(&draw, b)?;
    let base = t.upload(&ph, &ws)?;
    let at = |o: usize| base + 4 * o as u64;
    let (sm, f) = (ph.at(ws.sm), ph.at(ws.field));
    let mut a = [
        Arg::P(at(un)),
        u(b),
        u(h),
        u(w),
        Arg::P(at(ax)),
        Arg::P(at(ax + h)),
        Arg::P(sm),
    ];
    ph.run("ph_miscal_tab", b * (h + w) * 4, &mut a)?;
    let pk = ph.at(ws.peak2(b));
    let mut a = [Arg::P(sm), u(b), u(4), u(h), u(w), Arg::P(f), Arg::P(pk)];
    ph.run("ph_sm_field", b * h * w, &mut a)?;
    affine(&ph, f, b * h * w, 0.25, 1.0, amp)?;
    ph.mul(io, f, dev.shape[1], true)?;
    Ok(Outcome::Written)
}

pub(in super::super) fn affine(ph: &Ph, f: u64, n: usize, pre: f32, a: f32, c: f32) -> Result<()> {
    let mut args = [
        Arg::P(f),
        Arg::L(n as u64),
        Arg::F(pre),
        Arg::F(a),
        Arg::F(c),
    ];
    ph.run("ph_affine", n, &mut args)
}

pub(super) fn chemical_shift_phase(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&ChemicalShiftPhase::SPEC, opts, ChemicalShiftPhase::read)?;
    let [b, _, h, w] = dev.shape;
    let Some(Phase {
        given,
        u: draw,
        cs,
        sn,
    }) = phase_setup(&o, ctx, b)?
    else {
        return Ok(Outcome::Identity);
    };
    let ff = o.fat_fraction;
    let (ph, ws) = start(dev, b)?;
    let (f, gain) = (ph.at(ws.field), ph.at(ws.field2));
    let mm = match (&given, &draw) {
        (Some(m), _) => {
            dev.l.upload(f, m)?;
            0
        }
        (None, Some(d)) => {
            let mut t = Tables::new();
            let ax = t.push(&unit_axes(h, w));
            let un = t.draws(d, b)?;
            let base = t.upload(&ph, &ws)?;
            let at = |o: usize| base + 4 * o as u64;
            ph.smooth(&ws, at(un), at(ax), 1.5, ph.at(ws.field))?;
            let (mm, nan) = (ph.at(ws.minmax(b)), ph.at(ws.nan(b)));
            let init: Vec<u32> = (0..b).flat_map(|_| [u32::MAX, 0]).collect();
            dev.l.upload(mm, &init)?;
            dev.l.zero(nan, 4 * b)?;
            let hw = (h * w) as u64;
            let mut a = [Arg::P(f), u(b), Arg::L(hw), Arg::P(mm), Arg::P(nan)];
            ph.run("ph_minmax", b * h * w, &mut a)?;
            mm
        }
        (None, None) => unreachable!("the draws are read without a map"),
    };
    let nan = if mm == 0 { 0 } else { ph.at(ws.nan(b)) };
    let mut a = [
        Arg::P(f),
        Arg::P(mm),
        Arg::P(nan),
        u(b),
        Arg::L((h * w) as u64),
        Arg::F(ff as f32),
        Arg::F(cs),
        Arg::F(sn),
        Arg::P(gain),
    ];
    ph.run("ph_csp_gain", b * h * w, &mut a)?;
    ph.mul(io, gain, dev.shape[1], false)?;
    Ok(Outcome::Written)
}
