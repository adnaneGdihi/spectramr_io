//! `RescaleIntensity` and `UnitRange` on real float32 device batches, one item per image. The
//! cut-offs are numpy's percentiles (`rescale.rs`) from the radix selection at the host's ranks,
//! so every statistic is an exact order statistic and the outputs are bitwise the host's. A
//! constant item's branch runs on the device from flags; nothing is read back. Where the host
//! warns and leaves an item as it is, `RescaleIntensity` writes a warning code into the call's
//! status vector.

use super::common::{aligned, build_opts, built, u};
use super::intensity::{dims, scratch, steps, up};
use super::reduce::{self, Scratch};
use super::{Call, Dev};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::masked;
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
        "ImageNormalizationTransform" => super::image_norm::bytes(b, per),
        _ => 0,
    })
}

/// `in_prep_mm`'s table from the device min / max `mm`; `(count, st)` as `in_prep_mm` takes
/// them (0: none).
pub(super) fn minmax_table(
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
pub(super) fn one<T: PartialEq + Copy>(
    call: &Call,
    f: impl Fn(usize) -> Result<T>,
    what: &str,
) -> Result<T> {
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
        (
            super::rescale_masked::whole_cut(dev, &mut sc, (x, per, b), pcts)?,
            0,
        )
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
