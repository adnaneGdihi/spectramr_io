//! D54 `imperfect_inversion` and D53 `imperfect_fat_sat` on the device: the host's checks, draws
//! and constants (`transmit_prep::{inversion_setup, fat_sat_slice}`), then one pass adding the
//! residual in phase (`phasor::add_in_phase`: `z / |z|` in float64, bitwise; the atan2 chain for
//! a zero or non-finite `z`). D53's per-plane `p99(|x|)` is the stage's radix selection
//! (`levels::select_levels`, bitwise the host's torch rule), its support the object support,
//! its two fields the device smooth field.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::transmit_prep::{
    FatSatSetup, ImperfectFatSat, ImperfectInversion, InversionSetup, fat_sat_slice,
    inversion_setup,
};
use crate::degrade::{Call, Ctx};

use super::super::levels::{Levels, select_levels};
use super::regions::{Tables, Ws, unit_axes};
use super::{Dev, Io, Opts, Outcome, Ph, u};

/// D54: the two maps at most at the full extent.
fn inv_ws(shape: [usize; 4]) -> Ws {
    let n: usize = shape.iter().product();
    Ws::with_aux(shape, 0, 8 * n + 256)
}

pub(super) fn inversion_extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(inv_ws(call.shape).bytes)
}

pub(super) fn inversion(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&ImperfectInversion::SPEC, opts, ImperfectInversion::read)?;
    let Some(s) = inversion_setup(&o, ctx)? else {
        return Ok(Outcome::Identity);
    };
    let ph = Ph::new(dev)?;
    let ws = inv_ws(dev.shape);
    ph.check(&ws)?;
    recovery(&ph, &s, ph.at(ws.aux), io)?;
    Ok(Outcome::Written)
}

/// Bytes of [`recovery`]'s two maps of `n` values each.
pub(in super::super) fn recovery_bytes(n: usize) -> usize {
    (4 * n).next_multiple_of(256) + 4 * n
}

/// D54's residual added in phase, the maps uploaded to `at`.
pub(in super::super) fn recovery(ph: &Ph, s: &InversionSetup, at: u64, io: Io) -> Result<()> {
    let [b, c, h, w] = ph.dev.shape;
    let (a1, a2) = (at, at + (4 * s.t1.len()).next_multiple_of(256) as u64);
    ph.dev.l.upload(a1, &s.t1)?;
    ph.dev.l.upload(a2, &s.pd)?;
    let mut a = [
        Arg::P(io.x),
        Arg::P(io.out),
        Arg::U(io.real.into()),
        Arg::P(a1),
        Arg::P(a2),
        u(b),
        u(c),
        Arg::L((h * w) as u64),
        u(s.bm),
        u(s.cm),
        Arg::F(s.gain),
        Arg::F(s.neg_ti),
    ];
    ph.run("pr_inversion", ph.dev.elems(), &mut a)
}

/// D53: the s_fat field in `field`, s_b0 in `field2`, the levels and keys (or the maps) in aux.
pub(in super::super) fn fat_ws(shape: [usize; 4]) -> Ws {
    let [b, c, ..] = shape;
    let n: usize = shape.iter().product();
    Ws::with_aux(shape, b, keys_at(b * c) + 8 * n)
}

/// Where the keys sit in `aux`, past the selection's buffers for `planes` planes.
fn keys_at(planes: usize) -> usize {
    Levels::new(0, planes, planes).bytes.next_multiple_of(256)
}

pub(super) fn fat_sat_extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(fat_ws(call.shape).bytes)
}

pub(super) fn fat_sat(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&ImperfectFatSat::SPEC, opts, ImperfectFatSat::read)?;
    let Some(s) = fat_sat_slice(&o, ctx)? else {
        return Ok(Outcome::Identity);
    };
    let [_, _, h, w] = dev.shape;
    let ph = Ph::new(dev)?;
    let ws = fat_ws(dev.shape);
    ph.check(&ws)?;
    let mut t = Tables::new();
    let ax = t.push(&unit_axes(h, w));
    let (ub, uf) = (t.push(&s.u_b0), t.push(&s.u_fat));
    let base = t.upload(&ph, &ws)?;
    let at = |o: usize| base + 4 * o as u64;
    residual_fat(&ph, &ws, &s, io, |fat, dst| {
        ph.smooth(&ws, at(if fat { uf } else { ub }), at(ax), 1.5, dst)
    })?;
    Ok(Outcome::Written)
}

/// D53's residual added in phase on the regions of [`fat_ws`]; `smooth(fat, dst)` writes the
/// unit-peak fat field, or the `b0` one, of every sample.
pub(in super::super) fn residual_fat(
    ph: &Ph,
    ws: &Ws,
    s: &FatSatSetup,
    io: Io,
    smooth: impl Fn(bool, u64) -> Result<()>,
) -> Result<()> {
    let dev = ph.dev;
    let [b, c, h, w] = dev.shape;
    let n = dev.elems();
    // The selection's buffers sit at the head of `aux`, addressed from the workspace base.
    let lv = Levels::new(dev.lay.extra + ws.aux, b * c, b * c);
    let keys = ph.at(ws.aux + keys_at(b * c));
    let (sfat, sb0) = (ph.at(ws.field), ph.at(ws.field2));
    // A given map takes the place of its field; both maps share the keys' bytes.
    let (mut fm, mut bm) = (0u64, 0u64);
    match &s.b0_map {
        Some(m) => {
            bm = keys + 4 * n as u64;
            dev.l.upload(bm, m)?;
        }
        None => smooth(false, sb0)?,
    }
    let (mut lvl, mut mag, mut pk) = (0u64, 0u64, 0u64);
    match &s.fat_map {
        Some(m) => {
            fm = keys;
            dev.l.upload(fm, m)?;
        }
        None => {
            smooth(true, sfat)?;
            if io.real {
                let mut k = [Arg::P(io.x), Arg::L(n as u64), Arg::P(keys)];
                ph.run("pr_abs_keys", n, &mut k)?;
            } else {
                dev.l.zero(dev.at(lv.bad), 4 * b * c)?;
                let mut k = [
                    Arg::P(io.x),
                    Arg::L(n as u64),
                    u(h * w),
                    Arg::P(keys),
                    Arg::P(dev.at(lv.bad)),
                ];
                dev.run("cs_keys", n, &mut k)?;
            }
            select_levels(dev, &lv, keys, (b * c, h * w), 1.0)?;
            ph.support(ws, io)?;
            (lvl, mag, pk) = (dev.at(lv.lam), ph.at(ws.mag), ph.at(ws.peak()));
        }
    }
    let mut args = [
        Arg::P(io.x),
        Arg::P(io.out),
        Arg::U(io.real.into()),
        u(c),
        Arg::L((h * w) as u64),
        Arg::L(n as u64),
        Arg::P(fm),
        Arg::P(bm),
        Arg::P(sfat),
        Arg::P(sb0),
        Arg::P(lvl),
        Arg::P(mag),
        Arg::P(pk),
        Arg::F(s.ffs),
        Arg::F(s.a),
        Arg::F(s.t),
        Arg::F(s.band),
    ];
    ph.run("pr_fat_sat", n, &mut args)
}
