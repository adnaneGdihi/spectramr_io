//! RF interference on device batches (`kart.cu`): D15 `spike` and the readout tones of D32 `emi`
//! (and the twin's `rf_zipper`), from the host plans `spike_p` and `emi_plan` / `zipper_plan`.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::degrade::kart::{Opts, rms, u, uniform};
use crate::backend::cuda::degrade::{Call, Dev, Outcome};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::degrade::Ctx;
use crate::degrade::draws::Kind;
use crate::degrade::interference::{self as itf, Emi, SpikeNoise, Tones};
use crate::degrade::op::{OpSpec, bind};
/// The hit flags of D15 (`B` u32 past the shared layout).
pub(super) fn spike_extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(4 * call.shape[0])
}

/// D15 `spike`: the hit test on the device draws; with no hit anywhere `x` is returned, as the
/// host's (decided on the device, so the call never waits).
pub(super) fn spike(dev: &Dev, ctx: &Ctx, opts: Opts, io: (u64, u64)) -> Result<Outcome> {
    spike_with(
        dev,
        ctx,
        &bind(&SpikeNoise::SPEC, opts, SpikeNoise::read)?,
        io,
    )
}

/// [`spike`] with bound options (the twin's `spike_noise` stage).
pub(super) fn spike_with(
    dev: &Dev,
    ctx: &Ctx,
    o: &SpikeNoise,
    (x, out): (u64, u64),
) -> Result<Outcome> {
    let p = itf::spike_p(o, ctx)?;
    let [b, c, h, w] = dev.shape;
    let (n, per) = (h * w, h * w + 2 * c * h * w);
    let (seed, stride, off) = uniform(&ctx.draw("rand", Kind::Uniform, b, per)?)?;
    let hit = dev.at(dev.lay.extra);
    dev.l.zero(hit, 4 * b)?;
    let mut a = [
        Arg::P(hit),
        u(b),
        Arg::L(n as u64),
        Arg::L(stride),
        Arg::L(off),
        Arg::F(p),
        Arg::L(seed),
    ];
    dev.run("ka_spike_hits", b * n, &mut a)?;
    let buf = dev.at(dev.lay.buf);
    dev.fft(x, buf, false)?;
    let scale = rms(dev, buf, itf::AMPLITUDE, 1e-8)?;
    let total = dev.elems();
    let mut a = [
        Arg::P(buf),
        Arg::P(scale),
        u(c),
        u(h),
        u(w),
        Arg::L(total as u64),
        Arg::L(stride),
        Arg::L(off),
        Arg::F(p),
        Arg::L(seed),
        Arg::F(dev.ortho()),
    ];
    dev.run("ka_spike_add", total, &mut a)?;
    dev.fft(buf, out, true)?;
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(hit),
        u(b),
        Arg::L(total as u64),
    ];
    dev.run("ka_keep_if_none", total, &mut a)?;
    Ok(Outcome::Computed)
}

/// The tone weights of [`tones`]: `B C H J` complex past the shared layout.
pub(super) fn emi_extra(call: &Call, opts: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    let o = bind(&Emi::SPEC, opts, Emi::read)?;
    let [b, c, h, _] = call.shape;
    let j = if o.n_tones.fract() == 0.0 && o.n_tones >= 1.0 {
        o.n_tones as usize
    } else {
        1
    };
    Ok(8 * b * c * h * j)
}

/// Readout tones: per-line and per-coil weights from the device draws, the tone sum on the
/// host's k-space scaled by the sample's RMS times the ratio.
pub(super) fn tones(dev: &Dev, t: &Tones, (x, out): (u64, u64)) -> Result<Outcome> {
    let [b, c, h, w] = dev.shape;
    let (seed, stride, off) = uniform(&t.u)?;
    let mut tab: Vec<f32> = t.tone.iter().flat_map(|z| [z.re, z.im]).collect();
    let a_at = tab.len();
    tab.extend(&t.a);
    let tt = dev.table(&tab)?;
    let wt = dev.at(dev.lay.extra);
    let mut a = [
        Arg::P(wt),
        Arg::P(tt + 4 * a_at as u64),
        u(b),
        u(c),
        u(h),
        u(t.j),
        Arg::L(stride),
        Arg::L(off),
        Arg::L(seed),
    ];
    dev.run("ka_tone_w", b * c * h * t.j, &mut a)?;
    let buf = dev.at(dev.lay.buf);
    dev.fft(x, buf, false)?;
    let g = rms(dev, buf, t.ratio as f32, f32::NEG_INFINITY)?;
    let total = dev.elems();
    let mut a = [
        Arg::P(buf),
        Arg::P(wt),
        Arg::P(tt),
        Arg::P(g),
        u(c),
        u(h),
        u(w),
        u(t.j),
        Arg::L(total as u64),
        Arg::F(dev.ortho()),
    ];
    dev.run("ka_tone_add", total, &mut a)?;
    dev.fft(buf, out, true)?;
    Ok(Outcome::Computed)
}

/// D32 `emi`.
pub(super) fn emi(dev: &Dev, ctx: &Ctx, opts: Opts, io: (u64, u64)) -> Result<Outcome> {
    let o = bind(&Emi::SPEC, opts, Emi::read)?;
    match itf::emi_plan(&o, ctx)? {
        Some(t) => tones(dev, &t, io),
        None => Ok(Outcome::Unchanged),
    }
}
