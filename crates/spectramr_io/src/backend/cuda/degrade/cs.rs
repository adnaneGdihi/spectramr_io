//! D66 `cs_recon_artifacts` on the device: the host's plan ([`crate::degrade::cs::cs_plan`]: the
//! checks, the drawn ky mask, the threshold scale), the per-sample p99 level ([`crate::backend::cuda::degrade::levels`],
//! bitwise), then the ISTA loop in the hybrid `(ky, x)` space on every `(sample, coil)` plane at
//! once. The planes are stored column-major with their rows in ifftshift order, so the centred
//! ky transform is one batched contiguous cuFFT with no shift pass, and the data consistency a
//! row test against the mask in FFT order. The Haar analysis, soft threshold and synthesis act
//! on independent `2^L x 2^L` tiles, one thread each, in the host's products and sums (bitwise
//! given the same input); past [`TILE_LEVELS`] they run as whole-plane passes through a second
//! copy of the planes. A plane holding a non-finite value comes out NaN throughout, as the
//! whole-plane DFT of the owner makes it. Extra workspace: [`Sizes`].

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::degrade::levels::{Levels, signal_levels};
use crate::backend::cuda::degrade::{Dev, Outcome};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::degrade::cs::{CsPlan, CsRecon, cs_plan, haar_padded, wavelet_levels};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Call, Ctx};

/// Haar levels a tile thread holds (`2^L x 2^L` complex values twice, in registers or local
/// memory).
const TILE_LEVELS: usize = 4;

struct Sizes {
    x: usize,
    y: usize,
    /// The Haar passes' second buffer, empty when the tiles run.
    tmp: usize,
    munc: usize,
    lv: usize,
    work: usize,
    work_bytes: usize,
    bytes: usize,
}

fn sizes(
    shape: [usize; 4],
    (hp, wp, levels): (usize, usize, usize),
    l: &Launch,
    ord: i32,
) -> Result<Sizes> {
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
    let tmp = take(if levels > TILE_LEVELS { 8 * planes } else { 0 });
    let munc = take(4 * hp);
    let work = take(work_bytes);
    let lv = at;
    at += Levels::new(0, b, b * c).bytes;
    Ok(Sizes {
        x,
        y,
        tmp,
        munc,
        lv,
        work,
        work_bytes,
        bytes: at,
    })
}

/// A call the host would refuse raises here with the host's message, before any buffer is sized.
pub(super) fn extra(call: &Call, opts: &[(String, Meta)], l: &Launch, ws: &WsCtx) -> Result<usize> {
    let o = bind(&CsRecon::SPEC, opts, CsRecon::read)?;
    let levels = wavelet_levels(&o)?;
    if call.theta <= 0.0 {
        return Ok(0);
    }
    let (hp, wp) = haar_padded((call.shape[2], call.shape[3]), levels);
    Ok(sizes(call.shape, (hp, wp, levels), l, ws.ordinal)?.bytes)
}

/// `kernels::haar::plane` on every plane of `x`: each level is one pass per axis, `x` to `tmp` and
/// back, so the coefficients outside the level's block stay in `x`.
fn haar(
    dev: &Dev,
    (x, tmp): (u64, u64),
    (hp, wp, levels): (usize, usize, usize),
    inverse: bool,
) -> Result<()> {
    let planes = dev.shape[0] * dev.shape[1];
    for k in 0..levels {
        let l = if inverse { levels - 1 - k } else { k };
        let (rows, cols) = (hp >> l, wp >> l);
        let total = planes * rows * cols;
        for (src, dst, along_rows) in [(x, tmp, !inverse), (tmp, x, inverse)] {
            let mut a = [
                Arg::P(src),
                Arg::P(dst),
                u(hp),
                u(wp),
                u(rows),
                u(cols),
                Arg::U(along_rows.into()),
                Arg::U(inverse.into()),
                Arg::L(total as u64),
            ];
            dev.run("cs_haar", total, &mut a)?;
        }
    }
    Ok(())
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
    let [b, c, h, w] = dev.shape;
    let z = sizes(dev.shape, (hp, wp, levels), &dev.l, dev.ordinal)?;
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
        if levels == 0 || levels > TILE_LEVELS {
            dev.run("cs_scale", total, &mut [Arg::P(xs), Arg::F(s), n])?;
        }
        if levels > TILE_LEVELS {
            haar(dev, (xs, at(z.tmp)), (hp, wp, levels), false)?;
            let (hl, wl) = (u(hp >> levels), u(wp >> levels));
            let mut a = [Arg::P(xs), lam, u(c), u(hp), u(wp), hl, wl, n];
            dev.run("cs_soft", total, &mut a)?;
            haar(dev, (xs, at(z.tmp)), (hp, wp, levels), true)?;
        } else if levels > 0 {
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
    Ok(Outcome::Computed)
}
