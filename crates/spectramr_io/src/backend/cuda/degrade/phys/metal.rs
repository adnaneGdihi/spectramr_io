//! D35 `metal_artifact` on the device: the host's checks and draws (`metal::metal_setup`) and its
//! per-sample offsets (`metal::sample_axes`), then `mt_map` builds each sample's kept fraction and
//! splat taps (bitwise the host's: the dipole's `sqrt` and divisions are correctly rounded; only
//! the gradient-echo `powf`/`sinf` are libm against CUDA), `mt_lists` orders each row's taps by
//! target in the host's `scatter_add_` order, and `mt_gather` sums them per output pixel, one
//! pass over `x`. No atomics: the sums are the host's, in its order.
//!
//! Extra workspace per sample: the axes `4 (1 + H + W)`, nine `H W` float tables, the row lists
//! `4 H (W + 1) + 16 H W`.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};
use crate::degrade::metal::{MetalArtifact, metal_setup, sample_axes};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Call, Ctx};

use super::{Dev, Io, Opts, Outcome, Ph, u};

struct Regions {
    geo: usize,
    keep: usize,
    tix: usize,
    twt: usize,
    off: usize,
    list: usize,
    bytes: usize,
}

fn regions([b, _, h, w]: [usize; 4]) -> Regions {
    let hw = h * w;
    let mut at = 0usize;
    let mut take = |bytes: usize| {
        let o = at;
        at += bytes.div_ceil(256) * 256;
        o
    };
    Regions {
        geo: take(4 * b * (1 + h + w) + 64),
        keep: take(4 * b * hw),
        tix: take(16 * b * hw),
        twt: take(16 * b * hw),
        off: take(4 * b * h * (w + 1)),
        list: take(16 * b * hw),
        bytes: at,
    }
}

pub(super) fn extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(regions(call.shape).bytes)
}

pub(super) fn run(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&MetalArtifact::SPEC, opts, MetalArtifact::read)?;
    let Some((p, r, z0, vox)) = metal_setup(&o, ctx)? else {
        return Ok(Outcome::Identity);
    };
    let [b, c, h, w] = dev.shape;
    let ph = Ph::new(dev)?;
    let g = regions(dev.shape);
    if dev.lay.extra_bytes < g.bytes {
        return Err(Error::Value(format!(
            "metal_artifact workspace region of {} bytes, the call needs {}",
            dev.lay.extra_bytes, g.bytes
        )));
    }
    // z[b], then ys[b][h], then xs[b][w].
    let mut geo = vec![0f32; b * (1 + h + w)];
    for (s, (r, &z0)) in r.iter().zip(&z0).enumerate() {
        let (z, ys, xs) = sample_axes(&p, r, z0, h, w, vox);
        geo[s] = z;
        geo[b + s * h..][..h].copy_from_slice(&ys);
        geo[b + b * h + s * w..][..w].copy_from_slice(&xs);
    }
    let base = ph.at(g.geo);
    dev.l.upload(base, &geo)?;
    let (keep, tix, twt) = (ph.at(g.keep), ph.at(g.tix), ph.at(g.twt));
    let (off, list) = (ph.at(g.off), ph.at(g.list));
    let thk = vox[0] as f32;
    let mut a = [
        Arg::P(base),
        Arg::P(base + 4 * b as u64),
        Arg::P(base + 4 * (b + b * h) as u64),
        u(b),
        u(h),
        u(w),
        Arg::F((p.a * p.a) as f32),
        Arg::F(p.scale),
        Arg::F(p.bw),
        Arg::F(p.te),
        Arg::F(p.rf),
        Arg::F(thk),
        Arg::U(p.gradient_echo.into()),
        Arg::P(keep),
        Arg::P(tix),
        Arg::P(twt),
    ];
    ph.run("mt_map", b * h * w, &mut a)?;
    let mut a = [Arg::P(tix), u(b), u(h), u(w), Arg::P(off), Arg::P(list)];
    let rows = u32::try_from((b * h).div_ceil(64))
        .map_err(|_| Error::Unsupported(format!("{} rows", b * h)))?;
    ph.l.run("mt_lists", (rows, 1), 64, &mut a)?;
    let mut a = [
        Arg::P(io.x),
        Arg::P(io.out),
        Arg::P(keep),
        Arg::P(twt),
        Arg::P(off),
        Arg::P(list),
        u(b),
        u(c),
        u(h),
        u(w),
        Arg::U(io.real.into()),
    ];
    ph.run("mt_gather", b * c * h * w, &mut a)?;
    Ok(Outcome::Written)
}
