//! k-space artefacts on device batches (`kart.cu`): each op takes its host plan (`clip_factor`,
//! `quant_den`, `spike_p`, `emi_plan`, `iq_gains`, `dropout_plan`, `antialias_plan`,
//! `resolution_plan`) and runs forward FFT, one pass on the host's centred k-space, inverse FFT.
//! Per-sample statistics (RMS, peaks) are fixed-order partials, so a call is deterministic.

use crate::backend::cuda::degrade::kplan::native_only;
use crate::backend::cuda::degrade::{BLOCK, Call, Dev, Outcome, RBLK};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::core::meta::Meta;
use crate::degrade::draws::{Kind, Src};
use crate::degrade::interference::{self as itf, Emi, SpikeNoise, Tones};
use crate::degrade::kspace::centred_freqs;
use crate::degrade::noise::normal_pair;
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::receive::{Clipping, Quantization, clip_factor, quant_den};
use crate::degrade::{Ctx, coils, phase, windows};

type Opts<'a> = &'a [(String, Meta)];

fn u(v: usize) -> Arg {
    Arg::U(v as u32)
}

fn uniform(src: &Src) -> Result<(u64, u64)> {
    match src.counters() {
        Some((st, Kind::Uniform, _, off)) => Ok((st.seed(), off)),
        _ => Err(native_only()),
    }
}

/// Per-sample peak key of `y` (`kspace`: of the host's k-space) into `lay.sigma`, `f p` or `p / f`
/// after `floor_at(p, lo)`.
fn peaks(
    dev: &Dev,
    y: u64,
    mode: u32,
    kspace: bool,
    (lo, f, div): (f32, f32, bool),
) -> Result<u64> {
    let [b, c, h, w] = dev.shape;
    let (part, v) = (dev.at(dev.lay.part), dev.at(dev.lay.sigma));
    let per = (c * h * w) as u64;
    let o = dev.ortho();
    let mut a = [
        Arg::P(y),
        Arg::P(part),
        Arg::L(per),
        u(h),
        u(w),
        Arg::F(o),
        Arg::U(mode),
        Arg::U(kspace.into()),
    ];
    dev.l
        .run("ka_peak", (RBLK as u32, b as u32), BLOCK, &mut a)?;
    let mut a = [
        Arg::P(part),
        Arg::P(v),
        u(b),
        Arg::F(lo),
        Arg::F(f),
        Arg::U(div.into()),
    ];
    dev.run("ka_peak_fin", b, &mut a)?;
    Ok(v)
}

/// Per-sample k-space RMS of the FFT `y` into `lay.sigma`: `g max(rms, lo)` (`st_sigma`).
fn rms(dev: &Dev, y: u64, g: f32, lo: f32) -> Result<u64> {
    let b = dev.shape[0];
    let per = dev.elems() / b;
    let (part, sigma) = (dev.at(dev.lay.part), dev.at(dev.lay.sigma));
    let mut a = [
        Arg::P(y),
        Arg::P(part),
        Arg::L(per as u64),
        Arg::F(dev.ortho()),
    ];
    dev.l
        .run("st_sumsq", (RBLK as u32, b as u32), BLOCK, &mut a)?;
    let mut a = [
        Arg::P(part),
        Arg::P(sigma),
        u(b),
        Arg::D(per as f64),
        Arg::F(g),
        Arg::F(lo),
    ];
    dev.run("st_sigma", b, &mut a)?;
    Ok(sigma)
}

fn parts(dev: &Dev, x: u64, out: u64, mode: u32, scalars: (f32, f32, bool)) -> Result<Outcome> {
    let [_, c, h, w] = dev.shape;
    let buf = dev.at(dev.lay.buf);
    dev.fft(x, buf, false)?;
    let v = peaks(dev, buf, 0, true, scalars)?;
    let n = dev.elems();
    let mut a = [
        Arg::P(buf),
        Arg::P(v),
        u(h),
        u(w),
        Arg::L(n as u64),
        Arg::L((c * h * w) as u64),
        Arg::F(dev.ortho()),
        Arg::U(mode),
    ];
    dev.run("ka_parts", n, &mut a)?;
    dev.fft(buf, out, true)?;
    Ok(Outcome::Written)
}

/// D47 `adc_clipping`: Re and Im clamped to the sample's peak times the plan's factor.
pub(super) fn clipping(dev: &Dev, ctx: &Ctx, opts: Opts, (x, out): (u64, u64)) -> Result<Outcome> {
    let o = bind(&Clipping::SPEC, opts, Clipping::read)?;
    match clip_factor(&o, ctx)? {
        None => Ok(Outcome::Identity),
        Some(f) => parts(dev, x, out, 0, (f32::MIN_POSITIVE, f, false)),
    }
}

/// D48 `adc_quantization`: Re and Im rounded to the sample's peak over the plan's divisor.
pub(super) fn quantization(
    dev: &Dev,
    ctx: &Ctx,
    opts: Opts,
    (x, out): (u64, u64),
) -> Result<Outcome> {
    let o = bind(&Quantization::SPEC, opts, Quantization::read)?;
    match quant_den(&o, ctx) {
        None => Ok(Outcome::Identity),
        Some(d) => parts(dev, x, out, 1, (f32::MIN_POSITIVE, d, true)),
    }
}

/// The hit flags of D15 (`B` u32 past the shared layout).
pub(super) fn spike_extra(call: &Call, _: Opts, _: &Launch, _: i32) -> Result<usize> {
    Ok(4 * call.shape[0])
}

/// D15 `spike`: the hit test on the device draws; with no hit anywhere `x` is returned, as the
/// host's (decided on the device, so the call never waits).
pub(super) fn spike(dev: &Dev, ctx: &Ctx, opts: Opts, (x, out): (u64, u64)) -> Result<Outcome> {
    let o = bind(&SpikeNoise::SPEC, opts, SpikeNoise::read)?;
    let p = itf::spike_p(&o, ctx)?;
    let [b, c, h, w] = dev.shape;
    let (n, per) = (h * w, h * w + 2 * c * h * w);
    let (seed, off) = uniform(&ctx.draw("rand", Kind::Uniform, b, per)?)?;
    debug_assert_eq!(off, 0);
    let hit = dev.at(dev.lay.extra);
    dev.l.zero(hit, 4 * b)?;
    let mut a = [
        Arg::P(hit),
        u(b),
        Arg::L(n as u64),
        Arg::L(per as u64),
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
        Arg::L(per as u64),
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
    Ok(Outcome::Written)
}

/// The tone weights of [`tones`]: `B C H J` complex past the shared layout.
pub(super) fn emi_extra(call: &Call, opts: Opts, _: &Launch, _: i32) -> Result<usize> {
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
    let (seed, off) = uniform(&t.u)?;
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
        Arg::L(t.per as u64),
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
    Ok(Outcome::Written)
}

/// D32 `emi`.
pub(super) fn emi(dev: &Dev, ctx: &Ctx, opts: Opts, io: (u64, u64)) -> Result<Outcome> {
    let o = bind(&Emi::SPEC, opts, Emi::read)?;
    match itf::emi_plan(&o, ctx)? {
        Some(t) => tones(dev, &t, io),
        None => Ok(Outcome::Unchanged),
    }
}

/// D25 `iq_ghost`, in the image: the conjugate mirror, then the sample's peak `|y|` at the centre.
pub(super) fn iq_ghost(dev: &Dev, ctx: &Ctx, opts: Opts, (x, out): (u64, u64)) -> Result<Outcome> {
    let o = bind(&phase::IqGhost::SPEC, opts, phase::IqGhost::read)?;
    let (dc, iq) = phase::iq_gains(&o, ctx)?;
    let [b, c, h, w] = dev.shape;
    let total = dev.elems();
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        u(h),
        u(w),
        Arg::L(total as u64),
        Arg::F(iq),
    ];
    dev.run("ka_iq_mirror", total, &mut a)?;
    let peak = peaks(dev, out, 1, false, (0.0, 1.0, false))?;
    let mut a = [
        Arg::P(out),
        Arg::P(peak),
        u(b),
        u(c),
        u(h),
        u(w),
        Arg::F(dc),
    ];
    dev.run("ka_iq_centre", b * c, &mut a)?;
    Ok(Outcome::Written)
}

/// D50 `coil_dropout`: dead planes zeroed (`full`) or their lines from `first` on zeroed in
/// k-space (`partial`); live planes are `x`, untouched.
pub(super) fn dropout(dev: &Dev, ctx: &Ctx, opts: Opts, (x, out): (u64, u64)) -> Result<Outcome> {
    let o = bind(&coils::CoilDropout::SPEC, opts, coils::CoilDropout::read)?;
    let Some((dead, first, partial)) = coils::dropout_plan(&o, ctx)? else {
        return Ok(Outcome::Identity);
    };
    let [_, c, h, w] = dev.shape;
    let mut tab: Vec<f32> = dead.iter().map(|&d| f32::from(u8::from(d))).collect();
    tab.extend(first.iter().map(|&f| f.min(h) as f32));
    let t = dev.table(&tab)?;
    let total = dev.elems();
    let buf = dev.at(dev.lay.buf);
    if partial {
        dev.fft(x, buf, false)?;
        let s2 = (1.0 / (h * w) as f64) as f32;
        let mut a = [
            Arg::P(buf),
            Arg::P(t),
            u(c),
            u(h),
            u(w),
            Arg::L(total as u64),
            Arg::F(s2),
        ];
        dev.run("ka_dropout", total, &mut a)?;
        dev.fft(buf, buf, true)?;
    }
    let mut a = [
        Arg::P(x),
        Arg::P(buf),
        Arg::P(out),
        Arg::P(t),
        u(h * w),
        Arg::L(total as u64),
        Arg::U((!partial).into()),
    ];
    dev.run("ka_select", total, &mut a)?;
    Ok(Outcome::Written)
}

/// k-space noise `sigma n` (times `unit` when given) on the host's k-space of `buf`, after the
/// Gaussian window of exponent scale `gc` when given.
fn knoise(dev: &Dev, ctx: &Ctx, buf: u64, sigma: u64, gc: Option<f32>, unit: f32) -> Result<()> {
    let [_, c, h, w] = dev.shape;
    let (re, im) = normal_pair(ctx, "re", "im")?;
    let (Some((st, Kind::Normal, stride, off_re)), Some((_, Kind::Normal, _, off_im))) =
        (re.counters(), im.counters())
    else {
        return Err(native_only());
    };
    let t = match gc {
        Some(_) => {
            let mut f = centred_freqs(h);
            f.extend(centred_freqs(w));
            dev.table(&f)?
        }
        None => 0,
    };
    let total = dev.elems();
    let mut a = [
        Arg::P(buf),
        Arg::P(t),
        Arg::P(sigma),
        u(c),
        u(h),
        u(w),
        Arg::L(total as u64),
        Arg::F(dev.ortho()),
        Arg::U(gc.is_some().into()),
        Arg::F(gc.unwrap_or(0.0)),
        Arg::F(unit),
        Arg::L(st.seed()),
        Arg::L(stride),
        Arg::L(off_re),
        Arg::L(off_im),
    ];
    dev.run("ka_knoise", total, &mut a)
}

/// `antialias_rolloff`: optional k-space noise, then the readout column gains on the image.
pub(super) fn antialias(dev: &Dev, ctx: &Ctx, opts: Opts, (x, out): (u64, u64)) -> Result<Outcome> {
    let o = bind(&windows::Antialias::SPEC, opts, windows::Antialias::read)?;
    let (re, _) = normal_pair(ctx, "re", "im")?;
    if re.counters().is_none() {
        return Err(native_only());
    }
    let Some((noise, gain)) = windows::antialias_plan(&o, ctx)? else {
        return Ok(Outcome::Identity);
    };
    let src = match noise {
        Some(ns) => {
            let buf = dev.at(dev.lay.buf);
            dev.fft(x, buf, false)?;
            let sigma = rms(dev, buf, ns, 1e-8)?;
            knoise(
                dev,
                ctx,
                buf,
                sigma,
                None,
                std::f64::consts::FRAC_1_SQRT_2 as f32,
            )?;
            dev.fft(buf, out, true)?;
            out
        }
        None => x,
    };
    match gain {
        Some(g) => {
            use crate::backend::cuda::degrade::kplan::run;
            use crate::degrade::kplan::{Domain, Factors, KPlan};
            use crate::degrade::kspace::Per;
            run(
                dev,
                KPlan::Mul(Factors::Real(g), Per::Column, Domain::Image),
                (src, out),
            )
        }
        None if noise.is_some() => Ok(Outcome::Written),
        None => Ok(Outcome::Unchanged),
    }
}

/// `resolution_snr`: the Gaussian PSF window and k-space noise at the plan's SNR floor.
pub(super) fn resolution(
    dev: &Dev,
    ctx: &Ctx,
    opts: Opts,
    (x, out): (u64, u64),
) -> Result<Outcome> {
    let o = bind(
        &windows::ResolutionSnr::SPEC,
        opts,
        windows::ResolutionSnr::read,
    )?;
    let (re, _) = normal_pair(ctx, "re", "im")?;
    if re.counters().is_none() {
        return Err(native_only());
    }
    let Some((psf, (tf, den, root2))) = windows::resolution_plan(&o, ctx) else {
        return Ok(Outcome::Unchanged);
    };
    let b = dev.shape[0];
    let buf = dev.at(dev.lay.buf);
    dev.fft(x, buf, false)?;
    let sigma = rms(dev, buf, 1.0, 1e-8)?;
    let mut a = [Arg::P(sigma), u(b), Arg::F(tf), Arg::F(den), Arg::F(root2)];
    dev.run("ka_res_sigma", b, &mut a)?;
    knoise(dev, ctx, buf, sigma, psf.map(windows::gaussian_c), 0.0)?;
    dev.fft(buf, out, true)?;
    Ok(Outcome::Written)
}
