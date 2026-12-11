//! The one-slice slab warp of D69 `gradwarp_residual` on the device: the host's checks, draws and
//! axes
//! (`gradwarp::residual_setup`), then one pass rebuilding each pixel's GNL displacement in the
//! host's float32 order and sampling the one-slice slab (torch's scalar 3-D `grid_sample` on
//! `D = 1`, border, bitwise given the grid). A real input gives `|value|`, as the lifted gather.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::degrade::gradwarp::{GradwarpResidual, ResidualSetup, residual_setup};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Call, Ctx};

use super::b0::lifted_identity;
use super::{Dev, Io, Opts, Outcome, Ph, u};

pub(super) fn extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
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
