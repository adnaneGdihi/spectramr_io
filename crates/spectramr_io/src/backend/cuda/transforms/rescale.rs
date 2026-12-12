//! `RescaleIntensity`, `UnitRange` and `ImageNormalizationTransform` on real float32 device
//! batches, one item per image. The cut-offs are numpy's percentiles (`rescale.rs`) and the
//! normalization scale torch's quantile (`normalize.rs`), both from the radix selection at the
//! host's ranks, so every statistic is an exact order statistic or the host's fixed-tree sum and
//! the outputs are bitwise the host's. Data-dependent branches (a constant item, a NaN to repair)
//! run on the device from flags; nothing is read back. Where the host warns and leaves an item as
//! it is, `RescaleIntensity` writes a warning code into the call's status vector.

use super::common::{aligned, build_opts, built, u};
use super::intensity::{dims, scratch, steps, up, zscore_table};
use super::reduce::{self, Scratch};
use super::{Call, Dev};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::kernels::select::QUANTILE_MAX_ELEMS;
use crate::kernels::select::quantile::{decimated_len, index_numpy, ranks_of};
use crate::transforms::device::masked;
use crate::transforms::project::normalize::{ImageNormalization, Magnitude, Strategy, ZeroStd};
use crate::transforms::stage::filters::RescaleIntensity;
use crate::transforms::stage::source_scale::UnitRange;

/// Table and scratch bytes of the ops in this file.
pub(super) fn table_bytes(call: &Call) -> Result<usize> {
    let (b, _, per, _) = dims(call);
    let mm = aligned(8 * b) + reduce::mm_bytes(b);
    let sel = aligned(8 * b) + reduce::select_bytes(b, per);
    Ok(match call.name {
        // min_max_keys' exact key min/max adds one 8-byte-per-item region to the two min/maxes.
        "RescaleIntensity" => {
            let masked = masked::flags(call.name, call.items)?.contains(&true);
            2 * mm
                + aligned(8 * b)
                + 2 * sel
                + aligned(16 * b)
                + aligned(24 * b)
                + if masked {
                    super::rescale_masked::bytes(b, per)
                } else {
                    0
                }
        }
        "UnitRange" => mm + aligned(24 * b),
        "ImageNormalizationTransform" => {
            aligned(4 * b * per)
                + sel
                + mm
                + 3 * aligned(8 * b)
                + aligned(24 * b)
                + 2 * reduce::sum_bytes(b, per)
        }
        _ => 0,
    })
}

/// `in_prep_mm`'s table from the device min / max `mm`; `(count, st)` as `in_prep_mm` takes
/// them (0: none).
fn minmax_table(
    dev: &Dev,
    sc: &mut Scratch,
    (mm, nseg): (u64, usize),
    (mul, add): (f32, f32),
    (floor, strict): (f32, bool),
    (count, st): (u64, u64),
) -> Result<u64> {
    let sv = sc.take(24 * nseg)?;
    let mut a = [
        Arg::P(mm),
        u(nseg),
        Arg::F(mul),
        Arg::F(add),
        Arg::F(floor),
        Arg::U(strict.into()),
        Arg::P(count),
        Arg::P(sv),
        Arg::P(st),
    ];
    dev.runc("in_prep_mm", nseg, &mut a)?;
    Ok(sv)
}

/// The value every item of one call agrees on (`what` names it in the refusal).
fn one<T: PartialEq + Copy>(call: &Call, f: impl Fn(usize) -> Result<T>, what: &str) -> Result<T> {
    let v = (0..call.shape[0]).map(f).collect::<Result<Vec<T>>>()?;
    match v.split_first() {
        Some((first, rest)) if rest.iter().all(|x| x == first) => Ok(*first),
        _ => Err(Error::Value(format!(
            "the items of one device call must share {what}"
        ))),
    }
}

/// `RescaleIntensity` of each item, its percentiles over the mask's voxels for a masked item.
pub(super) fn rescale(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let (b, _, per, _) = dims(call);
    let opts = one(
        call,
        |k| {
            let o = build_opts::<RescaleIntensity>(masked::unmasked(&call.items[k]))?;
            if o.masks.is_some() {
                return Err(Error::Unsupported(format!(
                    "item {k}: RescaleIntensity's host masks are not device input; the device \
                     reads the batch entry <image>.mask"
                )));
            }
            Ok((o.percentiles, o.out_min_max, o.in_min_max))
        },
        "RescaleIntensity's options",
    )?;
    let (pcts, (omin, omax), given) = opts;
    let flags = masked::flags(call.name, call.items)?;
    let mut sc = scratch(dev);
    let (cut, count) = if flags.contains(&true) {
        super::rescale_masked::cut(dev, &mut sc, (x, per, b), &flags, pcts)?
    } else {
        (whole_cut(dev, &mut sc, (x, per, b), pcts)?, 0)
    };
    if let Some((lo, hi)) = given
        && (hi - lo) as f32 == 0.0
    {
        super::rescale_masked::skip_empty(dev, b, (count, 0), true)?;
        return dev.l.copy(out, x, 4 * dev.elems());
    }
    let n = dev.elems();
    let (mul, add) = ((omax - omin) as f32, omin as f32);
    let sv = match given {
        Some((lo, hi)) => {
            let mut a = [
                Arg::P(x),
                Arg::P(out),
                Arg::P(cut),
                Arg::L(per as u64),
                Arg::L(n as u64),
            ];
            let grid = super::intensity::seg_grid(n, per)?;
            dev.c.run("in_clip", grid, super::BLOCK, &mut a)?;
            let row = [lo as f32, (hi - lo) as f32, mul, add, 15.0, 0.0];
            up(dev, &mut sc, &row.repeat(b))?
        }
        None => {
            let mm1 = sc.take(8 * b)?;
            reduce::clip_min_max(dev, &mut sc, (x, out, per, b), cut, mm1)?;
            let fold = (count, dev.status);
            let sv = minmax_table(dev, &mut sc, (mm1, b), (mul, add), (0.0, true), fold)?;
            return steps(dev, (out, x, out), sv, per);
        }
    };
    super::rescale_masked::skip_empty(dev, b, (count, sv), false)?;
    steps(dev, (out, x, out), sv, per)
}

/// Each item's numpy percentile cut-offs `pcts` over all its values.
fn whole_cut(
    dev: &Dev,
    sc: &mut Scratch,
    (x, per, b): (u64, usize, usize),
    pcts: [f64; 2],
) -> Result<u64> {
    let mm = sc.take(8 * b)?;
    let plan = pcts.map(|p| index_numpy(per, p));
    // Extreme percentiles are the exact key min/max, taken in the same read as min_max.
    let kmm = reduce::min_max_keys(dev, sc, (x, per, b), mm)?;
    let st = [sc.take(8 * b)?, sc.take(8 * b)?];
    for (s, &(lo, hi, _)) in st.iter().zip(&plan) {
        match (lo, hi) {
            (0, 0) => reduce::key_pick(dev, (kmm, b), false, *s)?,
            (l, h) if l == per - 1 && h == per - 1 => reduce::key_pick(dev, (kmm, b), true, *s)?,
            _ => {
                reduce::order_stats(dev, sc, (x, per, b), (1, per), (lo, hi), *s)?;
            }
        }
    }
    let cut = sc.take(16 * b)?;
    let mut a = [
        Arg::P(st[0]),
        Arg::P(st[1]),
        Arg::P(mm),
        Arg::P(0),
        Arg::D(plan[0].2),
        Arg::D(plan[1].2),
        Arg::P(0),
        u(b),
        Arg::P(cut),
    ];
    dev.runc("in_cut", b, &mut a)?;
    Ok(cut)
}

/// `UnitRange`: `physical` copies, `normalized` maps each item's range onto [0, 1].
pub(super) fn unit_range(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let (b, _, per, _) = dims(call);
    let norm = one(
        call,
        |k| Ok(built::<UnitRange>(call, k)?.normalized()),
        "UnitRange's units",
    )?;
    if !norm {
        return dev.l.copy(out, x, 4 * dev.elems());
    }
    let mut sc = scratch(dev);
    let mm = sc.take(8 * b)?;
    reduce::min_max(dev, &mut sc, (x, per, b), mm)?;
    let sv = minmax_table(
        dev,
        &mut sc,
        (mm, b),
        (1.0, 0.0),
        (1e-9f64 as f32, false),
        (0, 0),
    )?;
    steps(dev, (x, x, out), sv, per)
}

/// The magnitude layout of one `(C, X, Y, Z)` item: `Some((pre, post))` stacked pairs, or abs.
fn layout(shape: [usize; 4], rule: Magnitude) -> Option<(usize, usize)> {
    let n: usize = shape.iter().product();
    let pre = match rule {
        Magnitude::OwnerLayouts if shape[1] == 2 => shape[0],
        Magnitude::OwnerLayouts if shape[0] == 2 => 1,
        Magnitude::OwnerLayouts if shape[0].is_multiple_of(2) && shape[0] > 0 => shape[0] / 2,
        _ => return None,
    };
    Some((pre, n / (2 * pre.max(1))))
}

/// `ImageNormalizationTransform` on real float32 items.
pub(super) fn image_norm(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let (b, c, per, _) = dims(call);
    let (strategy, (add_eps, abs)) = one(
        call,
        |k| {
            let o = built::<ImageNormalization>(call, k)?;
            Ok((
                o.strategy,
                (o.zero_std == ZeroStd::AddEps, o.magnitude == Magnitude::Abs),
            ))
        },
        "ImageNormalizationTransform's options",
    )?;
    let mut sc = scratch(dev);
    match strategy {
        Strategy::None => dev.l.copy(out, x, 4 * dev.elems()),
        Strategy::Zscore { eps } => {
            let e = if add_eps { eps } else { f64::NAN };
            let sv = zscore_table(dev, &mut sc, (x, per, b), e, 0)?;
            steps(dev, (x, x, out), sv, per)
        }
        Strategy::Minmax { out_range, eps } => {
            let mm = sc.take(8 * b)?;
            reduce::min_max(dev, &mut sc, (x, per, b), mm)?;
            let ma = ((out_range.1 - out_range.0) as f32, out_range.0 as f32);
            let sv = minmax_table(dev, &mut sc, (mm, b), ma, (eps as f32, false), (0, 0))?;
            steps(dev, (x, x, out), sv, per)
        }
        Strategy::Percentile {
            q,
            eps,
            out_range,
            clamp,
            min_scale,
        } => {
            let rule = if abs {
                Magnitude::Abs
            } else {
                Magnitude::OwnerLayouts
            };
            let sh = [c, call.shape[2], call.shape[3], call.shape[4]];
            let lay = layout(sh, rule);
            let mlen = if lay.is_some() { per / 2 } else { per };
            let m = sc.take(4 * mlen * b)?;
            let post = lay.map_or(1, |l| l.1);
            let mut a = [
                Arg::P(x),
                Arg::P(m),
                Arg::L(per as u64),
                Arg::L(mlen as u64),
                Arg::L(post as u64),
                u(b),
                Arg::F(eps as f32),
                Arg::U(lay.is_some().into()),
            ];
            dev.runc("in_mag", mlen * b, &mut a)?;
            let md = decimated_len(mlen, QUANTILE_MAX_ELEMS);
            let step = if mlen > QUANTILE_MAX_ELEMS {
                mlen.div_ceil(QUANTILE_MAX_ELEMS)
            } else {
                1
            };
            let (lo, hi, w) = ranks_of::<f32>(q, md)?;
            let st = sc.take(8 * b)?;
            let nan = reduce::order_stats(dev, &mut sc, (m, mlen, b), (step, md), (lo, hi), st)?;
            let scale = sc.take(4 * b)?;
            let floor = eps.max(min_scale) as f32;
            let mut a = [
                Arg::P(st),
                Arg::P(nan),
                Arg::F(w),
                Arg::F(floor),
                u(b),
                Arg::P(scale),
            ];
            dev.runc("in_qscale", b, &mut a)?;
            let (lo_r, hi_r) = out_range;
            let mode = match (lo_r != 0.0 || hi_r != 1.0, clamp) {
                (true, c) => 6 | u32::from(c),
                (false, true) => 1,
                (false, false) => 0,
            };
            let bad = sc.take(4 * b)?;
            dev.l.zero(bad, 4 * b)?;
            let n = dev.elems();
            let mut a = [
                Arg::P(x),
                Arg::P(out),
                Arg::P(scale),
                Arg::L(per as u64),
                Arg::L(n as u64),
                Arg::F((hi_r - lo_r) as f32),
                Arg::F(lo_r as f32),
                Arg::F(hi_r as f32),
                Arg::U(mode),
                Arg::P(bad),
            ];
            dev.runc("in_div", n, &mut a)?;
            let mut a = [
                Arg::P(out),
                Arg::P(bad),
                Arg::L(per as u64),
                Arg::L(n as u64),
                Arg::F(lo_r as f32),
            ];
            dev.runc("in_repair", n, &mut a)
        }
    }
}
