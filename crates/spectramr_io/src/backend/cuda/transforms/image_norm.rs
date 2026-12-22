//! `ImageNormalizationTransform` on float32 or complex64 device batches, one item per image. The
//! scale is torch's quantile (`normalize.rs`) from the radix selection at the host's ranks, the
//! mean, std, min and max the host's fixed-tree and first-occurrence reductions, and a complex
//! item's modulus the host's correctly rounded one, so the outputs are bitwise the host's: real
//! under z-score and min-max, complex under the percentile. Data-dependent branches (a constant
//! item, a NaN to repair) run on the device from flags; nothing is read back. `zero_std = "refuse"`
//! flags a constant item in the call's status vector.

use super::common::{aligned, built, u};
use super::intensity::{dims, scratch, steps, zscore_table};
use super::reduce;
use super::rescale::{minmax_table, one};
use super::{Call, Dev};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::kernels::select::QUANTILE_MAX_ELEMS;
use crate::kernels::select::quantile::{decimated_len, ranks_of};
use crate::transforms::project::normalize::{ImageNormalization, Magnitude, Strategy};

/// Table and scratch bytes on `b` items of `per` elements, for any strategy.
pub(super) fn bytes(b: usize, per: usize) -> usize {
    aligned(4 * b * per)
        + aligned(8 * b)
        + reduce::select_bytes(b, per)
        + aligned(8 * b)
        + reduce::mm_bytes(b)
        + 3 * aligned(8 * b)
        + aligned(24 * b)
        + 2 * reduce::sum_bytes(b, per)
}

/// `ImageNormalizationTransform` on float32 or complex64 items.
pub(super) fn image_norm(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let (b, c, per, _) = dims(call);
    let (strategy, (refuse, abs)) = one(
        call,
        |k| {
            let o = built::<ImageNormalization>(call, k)?;
            Ok((
                o.strategy,
                (o.refuses_constant(), o.magnitude == Magnitude::Abs),
            ))
        },
        "ImageNormalizationTransform's options",
    )?;
    let mut sc = scratch(dev);
    let cplx = call.dtypes.0 == DType::C64;
    // A complex item's modulus goes to the real output, which the maps then rewrite in place.
    let real = || -> Result<u64> {
        if cplx {
            magnitude(dev, (x, out), (per, per), (COMPLEX, 1, 0.0))?;
        }
        Ok(if cplx { out } else { x })
    };
    match strategy {
        Strategy::None => dev.l.copy(out, x, call.dtypes.0.size() * dev.elems()),
        Strategy::Zscore { eps } => {
            if refuse && dev.status == 0 {
                return Err(Error::Unsupported(
                    "ImageNormalizationTransform with zero_std \"refuse\" checks its data; run it \
                     as a device stage (gpu_stage.stage), which reports a constant item in its status"
                        .into(),
                ));
            }
            // NaN is `in_prep_z`'s "refuse at std 0"
            let e = if refuse { f64::NAN } else { eps };
            let x = real()?;
            let sv = zscore_table(dev, &mut sc, (x, per, b), e, dev.status)?;
            steps(dev, (x, x, out), sv, per)
        }
        Strategy::Minmax { out_range, eps } => {
            let x = real()?;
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
            let (mlen, mode, post) = match rule.pairs(&sh) {
                _ if cplx => (per, COMPLEX, 1),
                Some(p) => (per / 2, PAIRS, p.post),
                None => (per, ABS, 1),
            };
            let m = sc.take(4 * mlen * b)?;
            magnitude(dev, (x, m), (per, mlen), (mode, post, eps as f32))?;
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
            let bad = sc.take(4 * b)?;
            dev.l.zero(bad, 4 * b)?;
            divide(dev, (x, out), (scale, bad), per, (cplx, out_range, clamp))
        }
    }
}

/// `in_mag`'s modes.
const ABS: u32 = 0;
const PAIRS: u32 = 1;
const COMPLEX: u32 = 2;

/// `m` = the magnitudes of `x`, `mlen` per item of `per` elements.
fn magnitude(
    dev: &Dev,
    (x, m): (u64, u64),
    (per, mlen): (usize, usize),
    (mode, post, eps): (u32, usize, f32),
) -> Result<()> {
    let b = dev.shape[0];
    let mut a = [
        Arg::P(x),
        Arg::P(m),
        Arg::L(per as u64),
        Arg::L(mlen as u64),
        Arg::L(post as u64),
        u(b),
        Arg::F(eps),
        Arg::U(mode),
    ];
    dev.runc("in_mag", mlen * b, &mut a)
}

/// `norm::divide` by each item's `scale`, then the NaN repair of an item flagged in `bad`.
fn divide(
    dev: &Dev,
    (x, out): (u64, u64),
    (scale, bad): (u64, u64),
    per: usize,
    (cplx, (lo, hi), clamp): (bool, (f64, f64), bool),
) -> Result<()> {
    let n = dev.elems();
    let shift = lo != 0.0 || hi != 1.0;
    let (len, total) = (Arg::L(per as u64), Arg::L(n as u64));
    let (mul, add) = (Arg::F((hi - lo) as f32), Arg::F(lo as f32));
    let (px, po, ps, pb) = (Arg::P(x), Arg::P(out), Arg::P(scale), Arg::P(bad));
    if cplx {
        let mut a = [px, po, ps, len, total, mul, add, Arg::U(shift.into()), pb];
        dev.runc("in_cdiv", n, &mut a)?;
    } else {
        let mode = match (shift, clamp) {
            (true, c) => 6 | u32::from(c),
            (false, true) => 1,
            (false, false) => 0,
        };
        let top = Arg::F(hi as f32);
        let mut a = [px, po, ps, len, total, mul, add, top, Arg::U(mode), pb];
        dev.runc("in_div", n, &mut a)?;
    }
    // The repair is per real number, so a complex item is its 2 `per` parts.
    let parts = if cplx { 2 } else { 1 };
    let mut a = [
        Arg::P(out),
        Arg::P(bad),
        Arg::L((parts * per) as u64),
        Arg::L((parts * n) as u64),
        Arg::F(lo as f32),
    ];
    dev.runc("in_repair", parts * n, &mut a)
}
