//! k-space artefacts on device batches (`kart.cu`; RF interference in `krf`, k-space noise in
//! `knoise`): each op takes its host plan (`clip_factor`, `quant_den`, `iq_gains`, `dropout_plan`)
//! and runs forward FFT, one pass on the host's centred k-space, inverse FFT.
//! Per-sample statistics (RMS, peaks) are fixed-order partials, so a call is deterministic.

use crate::backend::cuda::degrade::kplan::native_only;
use crate::backend::cuda::degrade::{BLOCK, Dev, Outcome, RBLK};
use crate::backend::cuda::runtime::common::grid_checked;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::core::meta::Meta;
use crate::degrade::draws::{Kind, Src};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::receive::{Clipping, Quantization, clip_factor, quant_den};
use crate::degrade::{Ctx, coils, phase};

pub(super) type Opts<'a> = &'a [(String, Meta)];

pub(super) use crate::backend::cuda::runtime::common::u;

/// `(seed, stride, offset)` of a natively drawn uniform source: value `j` of sample `s` is at
/// counter `s stride + offset + j`.
pub(super) fn uniform(src: &Src) -> Result<(u64, u64, u64)> {
    match src.counters() {
        Some((st, Kind::Uniform, stride, off)) => Ok((st.seed(), stride, off)),
        _ => Err(native_only()),
    }
}

/// Per-sample peak key of `y` (`kspace`: of the host's k-space) into `lay.sigma`, `f p` or `p / f`
/// after `floor_at(p, lo)`.
pub(super) fn peaks(
    dev: &Dev,
    y: u64,
    mode: u32,
    kspace: bool,
    (lo, f, div): (f32, f32, bool),
) -> Result<u64> {
    let [b, c, h, w] = dev.shape;
    let (part, v) = (dev.at(dev.lay.part), dev.at(dev.lay.sigma));
    let what = ((h, w), dev.ortho(), mode, kspace);
    peak_pass(&dev.l, (y, part, v), (b, c * h * w), what, (lo, f, div))?;
    Ok(v)
}

/// `ka_peak` then `ka_peak_fin`: the peak key of each of `b` samples of `per` values of `y`,
/// finished into `v`; `o` and the plane extents matter for `kspace` only.
pub(super) fn peak_pass(
    l: &Launch,
    (y, part, v): (u64, u64, u64),
    (b, per): (usize, usize),
    ((h, w), o, mode, kspace): ((usize, usize), f32, u32, bool),
    (lo, f, div): (f32, f32, bool),
) -> Result<()> {
    let mut a = [
        Arg::P(y),
        Arg::P(part),
        Arg::L(per as u64),
        u(h),
        u(w),
        Arg::F(o),
        Arg::U(mode),
        Arg::U(kspace.into()),
    ];
    l.run("ka_peak", (RBLK as u32, b as u32), BLOCK, &mut a)?;
    let mut a = [
        Arg::P(part),
        Arg::P(v),
        u(b),
        Arg::F(lo),
        Arg::F(f),
        Arg::U(div.into()),
    ];
    l.run("ka_peak_fin", grid_checked(b)?, BLOCK, &mut a)
}

/// Per-sample k-space RMS of the FFT `y` into `lay.sigma`: `g max(rms, lo)` (`st_sigma`).
pub(super) fn rms(dev: &Dev, y: u64, g: f32, lo: f32) -> Result<u64> {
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

pub(super) fn parts(
    dev: &Dev,
    x: u64,
    out: u64,
    mode: u32,
    scalars: (f32, f32, bool),
) -> Result<Outcome> {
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
    Ok(Outcome::Computed)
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

/// D25 `iq_ghost`, in the image: the conjugate mirror, then the sample's peak `|y|` at the centre.
pub(super) fn iq_ghost(dev: &Dev, ctx: &Ctx, opts: Opts, (x, out): (u64, u64)) -> Result<Outcome> {
    let o = bind(&phase::IqGhost::SPEC, opts, phase::IqGhost::read)?;
    let (dc, iq) = phase::iq_gains(&o, ctx)?;
    let [b, c, h, w] = dev.shape;
    let total = dev.elems();
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        u(1),
        u(h),
        u(w),
        Arg::F(iq),
        Arg::L(total as u64),
    ];
    // A slice is the volume mirror at D = 1.
    dev.run("vo_mirror", total, &mut a)?;
    let peak = peaks(dev, out, 1, false, (0.0, 1.0, false))?;
    let mut a = [
        Arg::P(out),
        Arg::P(peak),
        u(b * c),
        u(c),
        Arg::L((h * w) as u64),
        Arg::L(((h / 2) * w + w / 2) as u64),
        Arg::F(dc),
    ];
    dev.run("vo_centre", b * c, &mut a)?;
    Ok(Outcome::Computed)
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
