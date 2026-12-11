//! D66 `cs_recon_artifacts` on the device: the host's plan ([`crate::degrade::cs::cs_plan`]: the
//! checks, the drawn ky mask, the threshold scale), the per-sample p99 level ([`crate::backend::cuda::degrade::levels`],
//! bitwise), then the ISTA loop in the hybrid `(ky, x)` space on every `(sample, coil)` plane at
//! once. The planes are stored column-major with their rows in ifftshift order, so the centred
//! ky transform is one batched contiguous cuFFT with no shift pass, and the data consistency a
//! row test against the mask in FFT order. The Haar analysis, soft threshold and synthesis act
//! on independent `2^L x 2^L` tiles, one thread each, in the host's products and sums (bitwise
//! given the same input). A plane holding a non-finite value comes out NaN throughout, as the
//! whole-plane DFT of the owner makes it. Extra workspace: [`Sizes`].

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::degrade::levels::{Levels, signal_levels};
use crate::backend::cuda::degrade::{Dev, Outcome};
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::degrade::cs::{CsPlan, CsRecon, cs_plan};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Call, Ctx};

/// Haar levels a tile thread holds (`2^L x 2^L` complex values twice, in registers or local
/// memory); more is refused rather than run another way.
const MAX_LEVELS: usize = 4;

struct Sizes {
    x: usize,
    y: usize,
    munc: usize,
    lv: usize,
    work: usize,
    work_bytes: usize,
    bytes: usize,
}

fn sizes(shape: [usize; 4], hp: usize, wp: usize, l: &Launch, ord: i32) -> Result<Sizes> {
    let [b, c, _, _] = shape;
    let planes = b * c * hp * wp;
    let work_bytes = plan::work_bytes_n(l, ord, &[hp], b * c * wp)?;
    let mut at = 0usize;
    let mut take = |bytes: usize| {
        let o = at;
        at += bytes.div_ceil(256) * 256;
        o
    };
    let x = take(8 * planes);
    let y = take(8 * planes);
    let munc = take(4 * hp);
    let work = take(work_bytes);
    let lv = at;
    at += Levels::new(0, b, b * c).bytes;
    Ok(Sizes {
        x,
        y,
        munc,
        lv,
        work,
        work_bytes,
        bytes: at,
    })
}

/// The padded plane of `levels` Haar levels (`cs_plan`'s rule, without its draw).
fn padded(shape: [usize; 4], levels: usize) -> (usize, usize) {
    let step = 1usize << levels;
    (
        shape[2].div_ceil(step) * step,
        shape[3].div_ceil(step) * step,
    )
}

pub(super) fn extra(call: &Call, opts: &[(String, Meta)], l: &Launch, ws: &WsCtx) -> Result<usize> {
    let ord = ws.ordinal;
    let Ok(o) = bind(&CsRecon::SPEC, opts, CsRecon::read) else {
        return Ok(0);
    };
    let levels = match o.wavelet_levels {
        Ok(n) if (0..=16).contains(&n) => n as usize,
        _ => return Ok(0),
    };
    if call.theta <= 0.0 {
        return Ok(0);
    }
    let (hp, wp) = padded(call.shape, levels);
    Ok(sizes(call.shape, hp, wp, l, ord).map_or(0, |s| s.bytes))
}

fn u(v: usize) -> Arg {
    Arg::U(v as u32)
}

pub(super) fn run(
    dev: &Dev,
    ctx: &Ctx,
    opts: &[(String, Meta)],
    (x, out): (u64, u64),
) -> Result<Outcome> {
    let o = bind(&CsRecon::SPEC, opts, CsRecon::read)?;
    let Some(CsPlan {
        iterations,
        levels,
        hp,
        wp,
        mask,
        scale,
    }) = cs_plan(&o, ctx, false)?
    else {
        return Ok(Outcome::Unchanged);
    };
    if levels > MAX_LEVELS {
        return Err(Error::Unsupported(format!(
            "cs_recon_artifacts on CUDA runs wavelet_levels <= {MAX_LEVELS}, got {levels} \
             (degrade_into runs every level on the host)"
        )));
    }
    let [b, c, h, w] = dev.shape;
    let z = sizes(dev.shape, hp, wp, &dev.l, dev.ordinal)?;
    if dev.lay.extra_bytes < z.bytes {
        return Err(Error::Value(format!(
            "cs workspace region of {} bytes, the call needs {}",
            dev.lay.extra_bytes, z.bytes
        )));
    }
    let base = dev.lay.extra;
    let at = |off: usize| dev.at(base + off);
    let lv = Levels::new(base + z.lv, b, b * c);
    let munc: Vec<f32> = (0..hp)
        .map(|f| f32::from(u8::from(mask[(f + hp / 2) % hp])))
        .collect();
    let l = &dev.l;
    l.upload(at(z.munc), &munc)?;
    signal_levels(dev, &lv, x, dev.at(dev.lay.buf), scale as f32)?;
    let (xs, ys) = (at(z.x), at(z.y));
    let total = b * c * hp * wp;
    let work = (at(z.work), z.work_bytes);
    let fft =
        |inverse: bool| plan::fftn(l, dev.ordinal, &[hp], b * c * wp, (xs, xs), work, inverse);
    let n = Arg::L(total as u64);
    dev.run(
        "cs_pad",
        total,
        &mut [Arg::P(x), u(h), u(w), u(hp), u(wp), n, Arg::P(xs)],
    )?;
    fft(false)?;
    let m = Arg::P(at(z.munc));
    dev.run("cs_mask", total, &mut [Arg::P(xs), Arg::P(ys), m, u(hp), n])?;
    fft(true)?;
    let s = (1.0 / hp as f64) as f32;
    dev.run("cs_scale", total, &mut [Arg::P(xs), Arg::F(s), n])?;
    let lam = Arg::P(dev.ws + lv.lam as u64);
    let tiles = total >> (2 * levels);
    let tile = format!("cs_tile_l{levels}");
    for _ in 0..iterations {
        fft(false)?;
        dev.run("cs_dc", total, &mut [Arg::P(xs), Arg::P(ys), m, u(hp), n])?;
        fft(true)?;
        if levels == 0 {
            dev.run("cs_scale", total, &mut [Arg::P(xs), Arg::F(s), n])?;
        } else {
            let mut a = [
                Arg::P(xs),
                lam,
                u(c),
                u(hp),
                u(wp),
                Arg::F(s),
                Arg::L(tiles as u64),
            ];
            dev.run(&tile, tiles, &mut a)?;
        }
    }
    let bad = Arg::P(dev.ws + lv.bad as u64);
    let n_out = dev.elems();
    let mut a = [
        Arg::P(xs),
        bad,
        u(h),
        u(w),
        u(hp),
        u(wp),
        Arg::L(n_out as u64),
        Arg::P(out),
    ];
    dev.run("cs_crop", n_out, &mut a)?;
    Ok(Outcome::Written)
}
