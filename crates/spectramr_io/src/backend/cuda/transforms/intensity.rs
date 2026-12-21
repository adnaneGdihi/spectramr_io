//! `Noise`, `Gamma`, `RandomBrightness` / `RandomContrast` and `ZNormalization` on the device.
//! Each item's options are its twin's (a random stage's record) read through the stage's `Spec`;
//! the statistics (`reduce.rs`) stay on the device in the host's orders. `Noise` draws the
//! host's float32 normals at its counters, so it, the scales and the z-score are bitwise the host
//! stage's; `Gamma`'s general power is CUDA `powf`, within 1 ulp of the host's `pow_row`. The one behaviour the device cannot keep is a raise that depends on data:
//! `ZNormalization` (`zero_std = "refuse"`) of a constant item is written NaN where the host
//! raises, since raising would sync; the call's status word takes over once the dispatch carries one.

use super::common::{Opts, aligned, build_opts, built, same, u};
use super::compact;
use super::reduce::{self, Scratch};
use super::{Call, Dev};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::rng::Stream;
use crate::transforms::device::masked;
use crate::transforms::project::intensity_aug::{Brightness, Contrast};
use crate::transforms::stage::gamma_bias::Gamma;
use crate::transforms::stage::intensity::{Noise, ZNormalization};

/// The scratch over the whole table region.
pub(super) fn scratch(dev: &Dev) -> Scratch {
    Scratch::new(dev.at(dev.lay.tab), dev.lay.tab_bytes)
}

/// `t` uploaded into fresh scratch.
pub(super) fn up<T: Copy>(dev: &Dev, sc: &mut Scratch, t: &[T]) -> Result<u64> {
    let at = sc.take(std::mem::size_of_val(t))?;
    dev.l.upload(at, t)?;
    Ok(at)
}

/// Batch geometry: `(items, channels, per item, voxels per channel)`.
pub(super) fn dims(call: &Call) -> (usize, usize, usize, usize) {
    let [b, c, x, y, z] = call.shape;
    (b, c, c * x * y * z, x * y * z)
}

/// Table and scratch bytes of the ops in this file.
pub(super) fn table_bytes(call: &Call) -> Result<usize> {
    let (b, c, per, _) = dims(call);
    Ok(match call.name {
        "Noise" | "RandomNoise" => aligned(8 * b) + aligned(8 * b),
        "Gamma" | "RandomGamma" => aligned(8 * b * c) + aligned(8 * b * c),
        "RandomBrightness" | "RandomContrast" => {
            aligned(4 * b) + aligned(8 * b) + reduce::sum_bytes(b, per)
        }
        "ZNormalization" => {
            let masked = masked::flags(call.name, call.items)?.contains(&true);
            3 * aligned(8 * b)
                + aligned(24 * b)
                + 2 * reduce::sum_bytes(b, per)
                + if masked {
                    compact::masked_bytes(b, per)
                } else {
                    0
                }
        }
        _ => 0,
    })
}

/// `Noise` (`RandomNoise` with its record): `x + (z std + mean)` per item stream.
pub(super) fn noise(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let (b, _, per, _) = dims(call);
    let (mut seeds, mut ms, mut inv) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..b {
        let o = built::<Noise>(call, k)?;
        seeds.push(o.seed.get(call.image)?);
        ms.extend([
            o.mean.get(call.image)? as f32,
            o.std.get(call.image)? as f32,
        ]);
        inv.push(o.invert);
    }
    let neg = same(&inv, "Noise's invert")?;
    let mut sc = scratch(dev);
    let (ts, tm) = (up(dev, &mut sc, &seeds)?, up(dev, &mut sc, &ms)?);
    let n = dev.elems();
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(ts),
        Arg::P(tm),
        Arg::L(per as u64),
        Arg::L(n as u64),
        Arg::U(neg.into()),
    ];
    dev.runc("in_noise", n, &mut a)
}

/// Blocks per channel segment of Gamma's sign fix-up (grid-strided beyond).
const FIX_PARTS: usize = 256;

/// `Gamma` (`RandomGamma` with its record): one pass of x^p that also flags each channel's
/// negative and NaN lanes, then the fix-up of a signed channel's lanes that are not positive.
pub(super) fn gamma(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let (b, c, _, vox) = dims(call);
    let (mut p, mut inv) = (Vec::with_capacity(b * c), Vec::new());
    for k in 0..b {
        let o = built::<Gamma>(call, k)?;
        let g = o.gamma.get(call.image)?.values(c);
        if g.len() != c {
            return Err(Error::Value(format!("{} gammas for {c} channels", g.len())));
        }
        p.extend(g.iter().map(|&g| if o.invert { 1.0 - g } else { g }));
        inv.push(o.invert);
    }
    let invert = same(&inv, "Gamma's invert")?;
    let mut sc = scratch(dev);
    let tp = up(dev, &mut sc, &p)?;
    let flags = sc.take(8 * b * c)?;
    dev.l.zero(flags, 8 * b * c)?;
    let n = dev.elems();
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(tp),
        Arg::P(flags),
        Arg::L(vox as u64),
        Arg::L(n as u64),
        Arg::U(invert.into()),
    ];
    // Four lanes per thread: the blocks cover vox / 4, the segments stay n / vox.
    let (_, nseg) = seg_grid(n, vox)?;
    let blocks = u32::try_from(vox.div_ceil(4 * super::BLOCK as usize))
        .map_err(|_| Error::Unsupported(format!("{vox} voxels exceed one launch")))?;
    dev.c
        .run("in_gamma", (blocks, nseg), super::BLOCK, &mut a)?;
    let parts = vox.div_ceil(super::BLOCK as usize).clamp(1, FIX_PARTS) as u32;
    let mut f = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(tp),
        Arg::P(flags),
        Arg::L(vox as u64),
        Arg::U(invert.into()),
    ];
    dev.c.run(
        "in_gamma_fix",
        (parts, (b * c) as u32),
        super::BLOCK,
        &mut f,
    )
}

/// An item's `factor` option, removed from the stage options.
fn split_factor(opts: &[(String, Meta)]) -> Result<(Opts, Option<f64>)> {
    let (f, rest): (Vec<_>, Vec<_>) = opts.iter().cloned().partition(|(n, _)| n == "factor");
    let factor = match f.into_iter().next().map(|(_, m)| m) {
        None | Some(Meta::None) => None,
        Some(Meta::Float(v)) => Some(v),
        Some(Meta::Int(v)) => Some(v as f64),
        Some(_) => return Err(Error::Value("factor must be a number".into())),
    };
    Ok((rest, factor))
}

/// `RandomBrightness` / `RandomContrast`: each item's factor is its `factor` option (a replay) or
/// the host's draw from its stream key, `u (hi - lo) + lo`.
pub(super) fn scale(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let (b, _, per, _) = dims(call);
    let contrast = call.name == "RandomContrast";
    let mut f = Vec::with_capacity(b);
    for k in 0..b {
        let (opts, given) = split_factor(&call.items[k])?;
        let (lo, hi) = if contrast {
            build_opts::<Contrast>(opts)?.0.range
        } else {
            build_opts::<Brightness>(opts)?.0.range
        };
        let v = match given {
            Some(v) => v,
            None => {
                let seed = call.seeds.and_then(|s| s.get(k)).ok_or_else(|| {
                    Error::Value(format!(
                        "{} on the device needs each item's factor or stream key",
                        call.name
                    ))
                })?;
                let mut u = [0f64; 1];
                Stream::from_owner_seed(*seed).fill_uniform_f64(0, &mut u)?;
                u[0] * (hi - lo) + lo
            }
        };
        f.push(v as f32);
    }
    let mut sc = scratch(dev);
    let tf = up(dev, &mut sc, &f)?;
    let sum = sc.take(8 * b)?;
    if contrast {
        reduce::sum(dev, &mut sc, (x, per, b), None, sum)?;
    }
    let n = dev.elems();
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(tf),
        Arg::P(sum),
        Arg::L(per as u64),
        Arg::L(n as u64),
        Arg::U(contrast.into()),
    ];
    dev.runc("in_scale", n, &mut a)
}

/// The z-score step table `sv` of `nseg` segments of `per` floats at `x` (`eps` finite adds it to
/// the std; NaN copies a constant segment and, with a nonzero `status`, flags it there as 1).
pub(super) fn zscore_table(
    dev: &Dev,
    sc: &mut Scratch,
    seg: (u64, usize, usize),
    eps: f64,
    status: u64,
) -> Result<u64> {
    zscore_table_n(dev, sc, seg, 0, eps, status)
}

/// [`zscore_table`] over the first `count[s]` values of each segment (`count` 0: all).
pub(super) fn zscore_table_n(
    dev: &Dev,
    sc: &mut Scratch,
    (x, per, nseg): (u64, usize, usize),
    count: u64,
    eps: f64,
    status: u64,
) -> Result<u64> {
    let (sum, center, ss) = (sc.take(8 * nseg)?, sc.take(8 * nseg)?, sc.take(8 * nseg)?);
    let sv = sc.take(24 * nseg)?;
    reduce::sum_n(dev, sc, (x, per, nseg), count, None, sum)?;
    let n = Arg::L(per as u64);
    let mut a = [Arg::P(sum), n, Arg::P(count), u(nseg), Arg::P(center)];
    dev.runc("in_center", nseg, &mut a)?;
    reduce::sum_n(dev, sc, (x, per, nseg), count, Some(center), ss)?;
    let mut a = [
        Arg::P(center),
        Arg::P(ss),
        n,
        Arg::P(count),
        u(nseg),
        Arg::D(eps),
        Arg::P(status),
        Arg::P(sv),
    ];
    dev.runc("in_prep_z", nseg, &mut a)?;
    Ok(sv)
}

/// `out = steps(src)` by the table `sv`, a skipped segment copying `x`.
/// The (blocks over `per`, segments) grid of `n` floats in segments of `per`.
pub(super) fn seg_grid(n: usize, per: usize) -> Result<(u32, u32)> {
    let nseg = n / per.max(1);
    u32::try_from(per.div_ceil(super::BLOCK as usize))
        .ok()
        .filter(|_| nseg < 65536)
        .map(|b| (b, nseg as u32))
        .ok_or_else(|| Error::Unsupported(format!("{nseg} segments of {per} exceed one launch")))
}

pub(super) fn steps(dev: &Dev, (src, x, out): (u64, u64, u64), sv: u64, per: usize) -> Result<()> {
    let n = dev.elems();
    // float4 lanes when every segment start and the three buffers are 16-byte aligned.
    let vec = per.is_multiple_of(4) && [src, x, out].iter().all(|p| p.is_multiple_of(16));
    let nseg = n / per.max(1);
    let grid = u32::try_from(per.div_ceil(4 * super::BLOCK as usize))
        .ok()
        .filter(|_| nseg < 65536)
        .map(|b| (b, nseg as u32))
        .ok_or_else(|| Error::Unsupported(format!("{nseg} segments of {per} exceed one launch")))?;
    let mut a = [
        Arg::P(src),
        Arg::P(x),
        Arg::P(out),
        Arg::P(sv),
        Arg::L(per as u64),
        Arg::U(vec.into()),
    ];
    dev.c.run("in_steps", grid, super::BLOCK, &mut a)
}

/// `ZNormalization` of each item, its statistics over the mask's voxels for a masked item.
pub(super) fn znorm(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let (b, _, per, _) = dims(call);
    let flags = masked::flags(call.name, call.items)?;
    let mut eps = Vec::with_capacity(b);
    for (k, o) in call.items.iter().enumerate() {
        let built = build_opts::<ZNormalization>(masked::unmasked(o))?;
        // NaN is `in_prep_z`'s "refuse at std 0"; by bits so that NaN items agree
        eps.push(built.eps.unwrap_or(f64::NAN).to_bits());
        if built.masks.is_some() {
            return Err(Error::Unsupported(format!(
                "item {k}: ZNormalization's host masks are not device input; the device reads \
                 the batch entry <image>.mask"
            )));
        }
    }
    if dev.status == 0 {
        return Err(Error::Unsupported(
            "ZNormalization checks its data (a constant item raises on the host); run it as a \
             device stage (gpu_stage.stage), which reports that item in its status"
                .into(),
        ));
    }
    let eps = f64::from_bits(same(&eps, "ZNormalization's zero_std and eps")?);
    let mut sc = scratch(dev);
    let (src, count) = if flags.contains(&true) {
        compact::masked(dev, &mut sc, (x, per, b), &flags)?
    } else {
        (x, 0)
    };
    let sv = zscore_table_n(dev, &mut sc, (src, per, b), count, eps, dev.status)?;
    steps(dev, (x, x, out), sv, per)
}
