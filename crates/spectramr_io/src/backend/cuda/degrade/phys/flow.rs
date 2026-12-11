//! D37 `flow_ghosts` and D38 `flow_voids` on the device: the host's checks, draws and line
//! factors (`flow::{ghost_setup, voids_setup}`); the vessel discs rebuilt per element from the
//! eleven uniforms (bitwise) or a given `vessel_map` (broadcast on the host). D37 runs on the
//! lifted complex batch: the vessel part through the stage's FFT pair with one real factor per
//! line, added to `x`. D38 multiplies by the gain in the input's dtype.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::degrade::draws::Src;
use crate::degrade::flow::{FlowGhosts, FlowVoids, ghost_setup, given_vessels, voids_setup};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Call, Ctx};

use super::{Dev, Io, Opts, Outcome, Ph, u};

/// The draws (`11 B`) then room for a broadcast map (`B C H W`).
pub(super) fn extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(256 + 4 * 11 * call.shape[0] + 4 * call.shape.iter().product::<usize>())
}

/// Uploads the draws and the map (if given); returns their device pointers (0 for no map).
fn stage(ph: &Ph, u: &Src, map: Option<Vec<f32>>) -> Result<(u64, u64)> {
    let b = ph.dev.shape[0];
    let mut all = Vec::with_capacity(11 * b);
    for s in 0..b {
        all.extend(u.sample(s)?);
    }
    let (ut, mt) = (ph.at(0), ph.at((44 * b).next_multiple_of(256)));
    ph.dev.l.upload(ut, &all)?;
    Ok(match map {
        Some(m) => {
            ph.dev.l.upload(mt, &m)?;
            (ut, mt)
        }
        None => (ut, 0),
    })
}

pub(super) fn ghosts(dev: &Dev, ctx: &Ctx, opts: Opts, (x, out): (u64, u64)) -> Result<Outcome> {
    let o = bind(&FlowGhosts::SPEC, opts, FlowGhosts::read)?;
    let Some((u_, m, given)) = ghost_setup(&o, ctx)? else {
        return Ok(Outcome::Unchanged);
    };
    let [_, c, h, w] = dev.shape;
    let n = dev.elems();
    let ph = Ph::new(dev)?;
    let (ut, mt) = stage(&ph, &u_, given)?;
    let g = dev.at(dev.lay.buf);
    let t = dev.table(&m)?;
    let total = Arg::L(n as u64);
    let mut a = [
        Arg::P(x),
        Arg::P(g),
        Arg::P(mt),
        Arg::P(ut),
        u(c),
        u(h),
        u(w),
        total,
    ];
    ph.run("fl_split", n, &mut a)?;
    dev.fft(g, g, false)?;
    let s = (1.0 / (h * w) as f64) as f32;
    let mut a = [Arg::P(g), Arg::P(t), u(c), u(h), u(w), total, Arg::F(s)];
    ph.run("fl_line", n, &mut a)?;
    dev.fft(g, g, true)?;
    ph.run("fl_add", n, &mut [Arg::P(x), Arg::P(out), Arg::P(g), total])?;
    Ok(Outcome::Written)
}

pub(super) fn voids(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&FlowVoids::SPEC, opts, FlowVoids::read)?;
    let Some((u_, keep)) = voids_setup(&o, ctx)? else {
        return Ok(Outcome::Identity);
    };
    let given = given_vessels(ctx, "flow_voids")?;
    let [_, c, h, w] = dev.shape;
    let n = dev.elems();
    let ph = Ph::new(dev)?;
    let (ut, mt) = stage(&ph, &u_, given)?;
    let f = dev.at(dev.lay.buf);
    let mut a = [
        Arg::P(mt),
        Arg::P(ut),
        u(c),
        u(h),
        u(w),
        Arg::L(n as u64),
        Arg::F(keep),
        Arg::P(f),
    ];
    ph.run("fl_gain", n, &mut a)?;
    // The gain holds every element: one "plane" of B C H W, one sample.
    let mut a = [
        Arg::P(io.x),
        Arg::P(io.out),
        Arg::P(f),
        Arg::L(n as u64),
        u(1),
        Arg::L(n as u64),
        Arg::U(io.real.into()),
        Arg::U(0),
    ];
    ph.run("ph_mul", n, &mut a)?;
    Ok(Outcome::Written)
}
