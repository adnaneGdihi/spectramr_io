//! D56 `fov_foldover` on device batches (`fold.cu`), in the input's dtype: the support, padding,
//! replica filter and window run on the device from the host's option plan (`fold_shrink`);
//! nothing returns to the host. Workspace: the transposed `3 H` planes, the column transforms'
//! work area, the float64 profiles and the per-sample support.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::degrade::kart::{Opts, u};
use crate::backend::cuda::degrade::{Call, Dev};
use crate::backend::cuda::runtime::common::aligned;
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::degrade::Ctx;
use crate::degrade::fold::{FovFoldover, fold_shrink};
use crate::degrade::kspace::centred_freqs;
use crate::degrade::op::{OpSpec, bind};

/// `(transposed planes, fft work, profiles, support)` byte sizes.
fn regions([b, c, h, w]: [usize; 4], l: &Launch, ord: i32) -> Result<[usize; 4]> {
    let work = plan::work_bytes_n(l, ord, &[3 * h], b * c * w)?;
    Ok([
        aligned(24 * b * c * h * w),
        aligned(work),
        aligned(8 * b * h),
        aligned(12 * b),
    ])
}

pub(super) fn extra(call: &Call, _: Opts, l: &Launch, ws: &WsCtx) -> Result<usize> {
    let ord = ws.ordinal;
    Ok(regions(call.shape, l, ord)?.iter().sum())
}

/// D56 on `(x, out)` in the input's dtype (`real`: float32).
pub(super) fn run(
    dev: &Dev,
    ctx: &Ctx,
    opts: Opts,
    real: bool,
    (x, out): (u64, u64),
) -> Result<()> {
    let o = bind(&FovFoldover::SPEC, opts, FovFoldover::read)?;
    let [b, c, h, w] = dev.shape;
    let n = dev.elems();
    let Some(shrink) = fold_shrink(&o, ctx)? else {
        return dev.l.copy(out, x, n * if real { 4 } else { 8 });
    };
    let [tb, wb, pb, _] = regions(dev.shape, &dev.l, dev.ordinal)?;
    let t = dev.at(dev.lay.extra);
    let work = (t + tb as u64, wb);
    let prof = t + (tb + wb) as u64;
    let sup = prof + pb as u64;
    let rl = u32::from(real);
    let mut a = [Arg::P(x), Arg::P(prof), u(b), u(c), u(h), u(w), Arg::U(rl)];
    dev.run("fd_prof", b * h, &mut a)?;
    let mut a = [Arg::P(prof), Arg::P(sup), u(b), u(h), Arg::F(shrink)];
    dev.run("fd_sup", b, &mut a)?;
    let total3 = 3 * n as u64;
    let mut a = [Arg::P(x), Arg::P(t), u(h), u(w), Arg::L(total3), Arg::U(rl)];
    dev.run("fd_pad", total3 as usize, &mut a)?;
    plan::fftn(
        &dev.l,
        dev.ordinal,
        &[3 * h],
        b * c * w,
        (t, t),
        work,
        false,
    )?;
    let f = dev.table(&centred_freqs(3 * h))?;
    let s3 = (1.0 / (3 * h) as f64) as f32;
    let mut a = [
        Arg::P(t),
        Arg::P(f),
        Arg::P(sup),
        u(c),
        u(h),
        u(w),
        Arg::L(total3),
        Arg::F(s3),
    ];
    dev.run("fd_gain", total3 as usize, &mut a)?;
    plan::fftn(&dev.l, dev.ordinal, &[3 * h], b * c * w, (t, t), work, true)?;
    let mut a = [
        Arg::P(t),
        Arg::P(out),
        Arg::P(sup),
        u(c),
        u(h),
        u(w),
        Arg::L(n as u64),
        Arg::U(rl),
    ];
    dev.run("fd_crop", n, &mut a)
}
