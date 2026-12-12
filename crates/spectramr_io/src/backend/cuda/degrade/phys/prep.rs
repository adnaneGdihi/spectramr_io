//! D54 `imperfect_inversion` and D53 `imperfect_fat_sat` on the device: the host's checks, draws
//! and constants (`transmit_prep::{inversion_setup, fat_sat_setup}`), then one pass adding the
//! residual in phase (`phasor::add_in_phase`: `z / |z|` in float64, bitwise; the atan2 chain for
//! a zero or non-finite `z`). D53's per-plane `p99(|x|)` is the stage's radix selection
//! (`levels::select_levels`, bitwise the host's torch rule), its support the object support,
//! its two fields the device smooth field.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::transmit_prep::{
    FatSatSetup, ImperfectFatSat, ImperfectInversion, fat_sat_setup, inversion_setup,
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
    let Some(((bm, cm), t1, pd, gain, neg_ti)) = inversion_setup(&o, ctx)? else {
        return Ok(Outcome::Identity);
    };
    let [b, c, h, w] = dev.shape;
    let ph = Ph::new(dev)?;
    let ws = inv_ws(dev.shape);
    ph.check(&ws)?;
    let (a1, a2) = (
        ph.at(ws.aux),
        ph.at(ws.aux + (4 * t1.len()).next_multiple_of(256)),
    );
    dev.l.upload(a1, &t1)?;
    dev.l.upload(a2, &pd)?;
    let mut a = [
        Arg::P(io.x),
        Arg::P(io.out),
        Arg::U(io.real.into()),
        Arg::P(a1),
        Arg::P(a2),
        u(b),
        u(c),
        Arg::L((h * w) as u64),
        u(bm),
        u(cm),
        Arg::F(gain),
        Arg::F(neg_ti),
    ];
    ph.run("pr_inversion", dev.elems(), &mut a)?;
    Ok(Outcome::Written)
}

/// D53: the s_fat field in `field`, s_b0 in `field2`, the levels and keys (or the maps) in aux.
fn fat_ws(shape: [usize; 4]) -> (Ws, Levels, usize) {
    let [b, c, ..] = shape;
    let n: usize = shape.iter().product();
    let lv = Levels::new(0, b * c, b * c);
    let keys = lv.bytes.next_multiple_of(256);
    (Ws::with_aux(shape, b, keys + 8 * n), lv, keys)
}

pub(super) fn fat_sat_extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(fat_ws(call.shape).0.bytes)
}

pub(super) fn fat_sat(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&ImperfectFatSat::SPEC, opts, ImperfectFatSat::read)?;
    let Some(FatSatSetup {
        r_b0,
        r_fat,
        b0_map,
        fat_map,
        a,
        t,
        ffs,
        band,
    }) = fat_sat_setup(&o, ctx)?
    else {
        return Ok(Outcome::Identity);
    };
    let [b, c, h, w] = dev.shape;
    let n = dev.elems();
    let ph = Ph::new(dev)?;
    let (ws, _, keys_off) = fat_ws(dev.shape);
    ph.check(&ws)?;
    // The selection's buffers sit at the head of `aux`, addressed from the workspace base.
    let lv = Levels::new(dev.lay.extra + ws.aux, b * c, b * c);
    let keys = ph.at(ws.aux + keys_off);
    let mut t_ = Tables::new();
    let ax = t_.push(&unit_axes(h, w));
    let ub = t_.draws(&r_b0, b)?;
    let uf = t_.draws(&r_fat, b)?;
    let base = t_.upload(&ph, &ws)?;
    let at = |o: usize| base + 4 * o as u64;
    let (sfat, sb0) = (ph.at(ws.field), ph.at(ws.field2));
    // A given map takes the place of its field; both maps share the keys' bytes.
    let (mut fm, mut bm) = (0u64, 0u64);
    match &b0_map {
        Some(m) => {
            bm = keys + 4 * n as u64;
            dev.l.upload(bm, m)?;
        }
        None => ph.smooth(&ws, at(ub), at(ax), 1.5, sb0)?,
    }
    let (mut lvl, mut mag, mut pk) = (0u64, 0u64, 0u64);
    match &fat_map {
        Some(m) => {
            fm = keys;
            dev.l.upload(fm, m)?;
        }
        None => {
            ph.smooth(&ws, at(uf), at(ax), 1.5, sfat)?;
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
            ph.support(&ws, io)?;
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
        Arg::F(ffs),
        Arg::F(a),
        Arg::F(t),
        Arg::F(band),
    ];
    ph.run("pr_fat_sat", n, &mut args)?;
    Ok(Outcome::Written)
}
