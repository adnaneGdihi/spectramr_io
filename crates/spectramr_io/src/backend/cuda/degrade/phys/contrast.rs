//! D70 `field_contrast` on the device: the host's checks and constants (`contrast_setup`), the
//! two Ernst signal planes per map plane in one buffer, their FFT round trip as one batched cuFFT
//! pair (the owner's `|ifft2c(fft2c(M))|`; the centring shifts cancel, so the rounding is the FFT
//! pair's, as on the host), the ratio, then the support-preserving rescale: an exact atomic peak,
//! fixed-order float64 partials of `Σ |x|` and `Σ |y|` over the support, and one pass writing
//! `(x ratio) scale` in the input's dtype (a real image keeps its sign).
//!
//! The map stages run at the maps' batch extent `B'` (1 unless a map varies over the batch).
//!
//! Extra workspace, sized at the input's `B` and `C`: `T1` and `T2` (`4 B C' H W` each), the two
//! signal planes (`16 B C' H W`), the ratio (`4 B C' H W`), the partials and the cuFFT work area
//! of `2 B C'` planes; `C'` is sized at `C` because the maps' extent is known only from the inputs.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};
use crate::degrade::field_contrast::{Ernst, FieldContrast, Setup, contrast_setup};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Call, Ctx};

use super::{Dev, Io, Opts, Outcome, PRB, Ph, u};

struct Regions {
    e: usize,
    t1: usize,
    t2: usize,
    z: usize,
    ratio: usize,
    peak: usize,
    scale: usize,
    part: usize,
    work: usize,
    work_bytes: usize,
    bytes: usize,
}

fn regions([b, c, h, w]: [usize; 4], l: &Launch, ord: i32) -> Result<Regions> {
    let n = b * c * h * w;
    let mut need = 0;
    for items in [2 * b, 2 * b * c] {
        need = need.max(plan::work_bytes(l, ord, h, w, items)?);
    }
    let mut at = 0usize;
    let mut take = |bytes: usize| {
        let o = at;
        at += bytes.div_ceil(256) * 256;
        o
    };
    Ok(Regions {
        e: take(4 * 12),
        t1: take(4 * n),
        t2: take(4 * n),
        z: take(16 * n),
        ratio: take(4 * n),
        peak: take(4 * b),
        scale: take(4 * b),
        part: take(16 * b * PRB),
        work: take(need),
        work_bytes: need,
        bytes: at,
    })
}

pub(super) fn extra(call: &Call, _: Opts, l: &Launch, ws: &WsCtx) -> Result<usize> {
    let ord = ws.ordinal;
    Ok(regions(call.shape, l, ord)?.bytes)
}

fn ernst(e: &Ernst) -> [f32; 6] {
    [e.r1, e.r2, e.sin_a, e.cos_a, e.ntr, e.nte]
}

pub(super) fn run(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&FieldContrast::SPEC, opts, FieldContrast::read)?;
    let Some(Setup {
        bm,
        cm,
        t1,
        t2,
        tgt,
        src,
    }) = contrast_setup(&o, ctx, false)?
    else {
        return Ok(Outcome::Identity);
    };
    let [b, c, h, w] = dev.shape;
    let ph = Ph::new(dev)?;
    let g = regions(dev.shape, &dev.l, dev.ordinal)?;
    if dev.lay.extra_bytes < g.bytes {
        return Err(Error::Value(format!(
            "field_contrast workspace region of {} bytes, the call needs {}",
            dev.lay.extra_bytes, g.bytes
        )));
    }
    let at = |o: usize| ph.at(o);
    let mut e = ernst(&tgt).to_vec();
    e.extend(ernst(&src));
    dev.l.upload(at(g.e), &e)?;
    dev.l.upload(at(g.t1), &t1)?;
    dev.l.upload(at(g.t2), &t2)?;
    let (n, hw) = (bm * cm * h * w, (h * w) as u64);
    let z = at(g.z);
    let mut a = [
        Arg::P(at(g.t1)),
        Arg::P(at(g.t2)),
        Arg::L(n as u64),
        Arg::P(at(g.e)),
        Arg::P(z),
    ];
    ph.run("fc_mxy", 2 * n, &mut a)?;
    let work = (at(g.work), g.work_bytes);
    let items = 2 * bm * cm;
    plan::fft2(&dev.l, dev.ordinal, (h, w), items, z, z, work, false)?;
    plan::fft2(&dev.l, dev.ordinal, (h, w), items, z, z, work, true)?;
    let sf = (1.0 / (h * w) as f64) as f32;
    let ratio = at(g.ratio);
    let mut a = [
        Arg::P(z),
        Arg::P(at(g.t1)),
        Arg::P(at(g.t2)),
        Arg::L(n as u64),
        Arg::F(sf),
        Arg::P(ratio),
    ];
    ph.run("fc_ratio", n, &mut a)?;
    let per = c / cm;
    let cnt = (c * h * w) as u64;
    let total = b * c * h * w;
    let (peak, scale, part) = (at(g.peak), at(g.scale), at(g.part));
    dev.l.zero(peak, 4 * b)?;
    let real = Arg::U(io.real.into());
    let mut a = [
        Arg::P(io.x),
        real,
        Arg::L(cnt),
        Arg::L(total as u64),
        Arg::P(peak),
    ];
    ph.run("fc_peak", total, &mut a)?;
    let mut a = [
        Arg::P(io.x),
        real,
        Arg::P(ratio),
        Arg::L(hw),
        u(per),
        u(bm * cm),
        Arg::L(cnt),
        Arg::P(peak),
        Arg::P(part),
    ];
    ph.l.run("fc_sums", (PRB as u32, b as u32), 256, &mut a)?;
    ph.run("fc_scale", b, &mut [Arg::P(part), u(b), Arg::P(scale)])?;
    let mut a = [
        Arg::P(io.x),
        Arg::P(io.out),
        real,
        Arg::P(ratio),
        Arg::L(hw),
        u(per),
        u(bm * cm),
        Arg::L(cnt),
        Arg::L(total as u64),
        Arg::P(scale),
    ];
    ph.run("fc_apply", total, &mut a)?;
    Ok(Outcome::Written)
}
