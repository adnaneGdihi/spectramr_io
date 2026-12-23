//! D56 `fov_foldover` on device batches (`fold.cu`), in the input's dtype: the support, padding,
//! replica filter and window run on the device from the host's option plan (`fold_shrink`);
//! nothing returns to the host. Workspace: the transposed `3 H` planes, the column transforms'
//! work area, the float64 profiles and the per-sample support.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::degrade::kart::{Opts, u};
use crate::backend::cuda::degrade::{BLOCK, Call, Dev};
use crate::backend::cuda::runtime::common::{aligned, grid_checked};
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
    let shape @ [b, c, h, w] = dev.shape;
    let n = dev.elems();
    let Some(shrink) = fold_shrink(&o, ctx)? else {
        return dev.l.copy(out, x, n * if real { 4 } else { 8 });
    };
    let [tb, wb, pb, _] = regions(dev.shape, &dev.l, dev.ordinal)?;
    let t = dev.at(dev.lay.extra);
    let work = (t + tb as u64, wb);
    let prof = t + (tb + wb) as u64;
    let sup = prof + pb as u64;
    profile(&dev.l, shape, real, x, prof)?;
    support(&dev.l, (b, h), shrink, prof, sup)?;
    let f = dev.table(&centred_freqs(3 * h))?;
    let lines = Lines {
        shape: [b, c, h, w],
        real,
        t,
        work,
        sup,
        freqs: f,
    };
    filter(&dev.l, dev.ordinal, &lines, (x, out))
}

fn launch(l: &Launch, name: &str, n: usize, args: &mut [Arg]) -> Result<()> {
    l.run(name, grid_checked(n)?, BLOCK, args)
}

/// `prof[s h + y]`: each line's `sum |x|` over coils and columns, float64.
pub(super) fn profile(
    l: &Launch,
    [b, c, h, w]: [usize; 4],
    real: bool,
    x: u64,
    prof: u64,
) -> Result<()> {
    let rl = u32::from(real);
    let mut a = [Arg::P(x), Arg::P(prof), u(b), u(c), u(h), u(w), Arg::U(rl)];
    // One block per line.
    launch(l, "fd_prof", b * h * BLOCK as usize, &mut a)
}

/// Each sample's `(centre, fov, fov / 2)` into `sup` from its profile.
pub(super) fn support(
    l: &Launch,
    (b, h): (usize, usize),
    shrink: f32,
    prof: u64,
    sup: u64,
) -> Result<()> {
    let mut a = [Arg::P(prof), Arg::P(sup), u(b), u(h), Arg::F(shrink)];
    launch(l, "fd_sup", b, &mut a)
}

/// One fold along `H` of `(B, C, H, W)`: the padded planes `t` (`3 H` lines), the column FFTs'
/// `work`, the per-sample support and `centred_freqs(3 H)`.
pub(super) struct Lines {
    pub shape: [usize; 4],
    pub real: bool,
    pub t: u64,
    pub work: (u64, usize),
    pub sup: u64,
    pub freqs: u64,
}

/// The padded replica filter and window of `x` into `out` (which may be `x`).
pub(super) fn filter(l: &Launch, ordinal: i32, p: &Lines, (x, out): (u64, u64)) -> Result<()> {
    let &Lines {
        shape: [b, c, h, w],
        real,
        t,
        work,
        sup,
        freqs,
    } = p;
    let n = b * c * h * w;
    let total3 = 3 * n as u64;
    let rl = u32::from(real);
    let mut a = [Arg::P(x), Arg::P(t), u(h), u(w), Arg::L(total3), Arg::U(rl)];
    launch(l, "fd_pad", total3 as usize, &mut a)?;
    plan::fftn(l, ordinal, &[3 * h], b * c * w, (t, t), work, false)?;
    let s3 = (1.0 / (3 * h) as f64) as f32;
    let mut a = [
        Arg::P(t),
        Arg::P(freqs),
        Arg::P(sup),
        u(c),
        u(h),
        u(w),
        Arg::L(total3),
        Arg::F(s3),
    ];
    launch(l, "fd_gain", total3 as usize, &mut a)?;
    plan::fftn(l, ordinal, &[3 * h], b * c * w, (t, t), work, true)?;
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
    launch(l, "fd_crop", n, &mut a)
}
