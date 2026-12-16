//! The physics_registry `rician` (`noise::rician`, a magnitude op) on the device: per sample
//! `sigma = f32(θ sigma_max) floor_at(p99, 1e-12)` by the stage's radix selection (bitwise the
//! host's torch rule; a real input's signed values through order-preserving keys), then one pass
//! drawing both normals at the host's stream counters (bitwise) and writing the Rician magnitude,
//! in the input's phase for a complex input, re-attached as the host's `x / |x|` in float64
//! (`unit_phasor`, not torch's `atan2` chain; `degrade/noise.rs` D2). Extra workspace: one key
//! per element and the selection's buffers.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};
use crate::degrade::draws::Kind;
use crate::degrade::noise::{Rician, normal_pair};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Call, Ctx};
use crate::kernels::select::quantile::{QUANTILE_MAX_ELEMS, torch_ranks_f32};

use super::super::levels::{Levels, select_levels};
use super::{Dev, Io, Opts, Outcome, Ph, u};

/// `(keys, nan flags, sigma, selection)` offsets and the total, inside the extra region.
fn regions(shape: [usize; 4], extra: usize) -> (usize, usize, usize, Levels, usize) {
    let (b, n) = (shape[0], shape.iter().product::<usize>());
    let keys = 0;
    let nan = (4 * n).next_multiple_of(256);
    let sigma = nan + (4 * b).next_multiple_of(256);
    let lv_at = sigma + (4 * b).next_multiple_of(256);
    let lv = Levels::new(extra + lv_at, b, b);
    let bytes = lv_at + lv.bytes;
    (keys, nan, sigma, lv, bytes)
}

pub(super) fn extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(regions(call.shape, 0).4)
}

pub(super) fn run(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&Rician::SPEC, opts, Rician::read)?;
    if ctx.theta <= 0.0 {
        return Ok(Outcome::Identity);
    }
    let [b, c, h, w] = dev.shape;
    let (n, per) = (dev.elems(), c * h * w);
    let ph = Ph::new(dev)?;
    let (k_off, nan_off, s_off, lv, bytes) = regions(dev.shape, dev.lay.extra);
    if dev.lay.extra_bytes < bytes {
        return Err(Error::Value(format!(
            "rician workspace region of {} bytes, the call needs {bytes}",
            dev.lay.extra_bytes
        )));
    }
    let (keys, sigma) = (ph.at(k_off), ph.at(s_off));
    let scale = (ctx.theta * o.sigma_max) as f32;
    if io.real {
        let nan = ph.at(nan_off);
        dev.l.zero(nan, 4 * b)?;
        let mut a = [
            Arg::P(io.x),
            Arg::L(per as u64),
            Arg::L(n as u64),
            Arg::P(keys),
            Arg::P(nan),
        ];
        ph.run("rc_keys", n, &mut a)?;
        select_levels(dev, &lv, keys, (b, per), 1.0)?;
        let (_, _, wt) = torch_ranks_f32(0.99, per, QUANTILE_MAX_ELEMS)?;
        let mut a = [
            Arg::P(dev.at(lv.state)),
            Arg::P(nan),
            u(b),
            Arg::F(wt),
            Arg::F(scale),
            Arg::P(sigma),
        ];
        ph.run("rc_level", b, &mut a)?;
    } else {
        dev.l.zero(dev.at(lv.bad), 4 * b)?;
        let mut a = [
            Arg::P(io.x),
            Arg::L(n as u64),
            u(per),
            Arg::P(keys),
            Arg::P(dev.at(lv.bad)),
        ];
        dev.run("cs_keys", n, &mut a)?;
        select_levels(dev, &lv, keys, (b, per), scale)?;
        dev.l.copy(sigma, dev.at(lv.lam), 4 * b)?;
    }
    let (e1, e2) = normal_pair(ctx, "eta1", "eta2")?;
    let (Some((st, Kind::Normal, stride, o1)), Some((_, Kind::Normal, _, o2))) =
        (e1.counters(), e2.counters())
    else {
        return Err(Error::Unsupported(
            "the CUDA stage draws natively; injected draws are degrade_into's".into(),
        ));
    };
    let mut a = [
        Arg::P(io.x),
        Arg::P(io.out),
        Arg::U(io.real.into()),
        Arg::L(per as u64),
        Arg::L(n as u64),
        Arg::P(sigma),
        Arg::L(st.seed()),
        Arg::L(stride),
        Arg::L(o1),
        Arg::L(o2),
    ];
    ph.run("rc_apply", n, &mut a)?;
    Ok(Outcome::Written)
}
