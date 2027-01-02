//! Line-wise k-space ops on device batches (`kart.cu`): D45 `emi_burst` (noise on a run of lines,
//! from `burst_plan`) and `gradient_delay` (a readout ramp alternating with the line's parity in
//! the hybrid `(ky, x)` space, from `gradient_delay_c`; the phase-encode transform runs on the
//! transposed planes, so cuFFT sees contiguous columns).

use crate::backend::cuda::degrade::kart::{Opts, rms, u};
use crate::backend::cuda::degrade::kplan::native_only;
use crate::backend::cuda::degrade::{BLOCK, WsCtx};
use crate::backend::cuda::degrade::{Call, Dev, Outcome};
use crate::backend::cuda::runtime::common::grid_checked;
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::degrade::Ctx;
use crate::degrade::burst::{Burst, EmiBurst, burst_plan};
use crate::degrade::draws::Kind;
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::phase::{GradientDelay, gradient_delay_c};

/// D45 `emi_burst`.
pub(super) fn emi_burst(dev: &Dev, ctx: &Ctx, opts: Opts, (x, out): (u64, u64)) -> Result<Outcome> {
    let o = bind(&EmiBurst::SPEC, opts, EmiBurst::read)?;
    let Some(Burst {
        n_burst,
        span,
        g,
        starts,
        re,
        im,
    }) = burst_plan(&o, ctx)?
    else {
        return Ok(Outcome::Identity);
    };
    let (Some((st, Kind::Normal, stride, off_re)), Some((_, Kind::Normal, _, off_im))) =
        (re.counters(), im.counters())
    else {
        return Err(native_only());
    };
    let [_, c, h, w] = dev.shape;
    let t = dev.table(&starts.iter().map(|&v| v as f32).collect::<Vec<_>>())?;
    let buf = dev.at(dev.lay.buf);
    dev.fft(x, buf, false)?;
    let sigma = rms(dev, buf, g, 1e-8)?;
    let total = dev.elems();
    let s2 = (1.0 / (h * w) as f64) as f32;
    let unit = std::f64::consts::FRAC_1_SQRT_2 as f32;
    let mut a = [
        Arg::P(buf),
        Arg::P(t),
        Arg::P(sigma),
        u(c),
        u(h),
        u(w),
        Arg::L(total as u64),
        u(n_burst),
        u(span),
        Arg::F(dev.ortho()),
        Arg::F(s2),
        Arg::F(unit),
        Arg::L(st.seed()),
        Arg::L(stride),
        Arg::L(off_re),
        Arg::L(off_im),
    ];
    dev.run("ka_burst", total, &mut a)?;
    dev.fft(buf, out, true)?;
    Ok(Outcome::Computed)
}

/// The column transforms' work area (`B C W` transforms of length `H`).
pub(super) fn gdelay_extra(call: &Call, _: Opts, l: &Launch, ws: &WsCtx) -> Result<usize> {
    let ord = ws.ordinal;
    let [b, c, h, w] = call.shape;
    plan::work_bytes_n(l, ord, &[h], b * c * w)
}

/// `gradient_delay`.
pub(super) fn gradient_delay(
    dev: &Dev,
    ctx: &Ctx,
    opts: Opts,
    (x, out): (u64, u64),
) -> Result<Outcome> {
    let o = bind(&GradientDelay::SPEC, opts, GradientDelay::read)?;
    let Some(cc) = gradient_delay_c(&o, ctx)? else {
        return Ok(Outcome::Unchanged);
    };
    let [b, c, h, w] = dev.shape;
    let ws = (dev.at(dev.lay.extra), dev.lay.extra_bytes);
    let io = (x, dev.at(dev.lay.buf), out);
    delay_planes((&dev.l, dev.ordinal), [b * c, h, w], cc, io, ws)?;
    Ok(Outcome::Computed)
}

/// The ramp `cc` on every `h x w` plane of `x` into `out`, through the scratch `buf` (one complex
/// batch) and the work area `ws` of `planes w` transforms of length `h`.
pub(super) fn delay_planes(
    (l, ordinal): (&Launch, i32),
    [planes, h, w]: [usize; 3],
    cc: f32,
    (x, buf, out): (u64, u64, u64),
    ws: (u64, usize),
) -> Result<()> {
    let n = planes * h * w;
    let (total, blocks) = (n as u64, grid_checked(n)?);
    let mut a = [Arg::P(x), Arg::P(buf), u(h), u(w), Arg::L(total)];
    l.run("ka_transpose", blocks, BLOCK, &mut a)?;
    plan::fftn(l, ordinal, &[h], planes * w, (buf, buf), ws, false)?;
    let s = (1.0 / h as f64) as f32;
    let mut a = [
        Arg::P(buf),
        u(h),
        u(w),
        Arg::L(total),
        Arg::F(cc),
        Arg::F(s),
    ];
    l.run("ka_gdelay", blocks, BLOCK, &mut a)?;
    plan::fftn(l, ordinal, &[h], planes * w, (buf, buf), ws, true)?;
    let mut a = [Arg::P(buf), Arg::P(out), u(w), u(h), Arg::L(total)];
    l.run("ka_transpose", blocks, BLOCK, &mut a)
}
