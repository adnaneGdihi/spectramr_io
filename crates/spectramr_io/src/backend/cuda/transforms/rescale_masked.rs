//! `RescaleIntensity` cut-offs. Unmasked: each item's numpy percentiles over all its values.
//! Masked: each masked item's numpy percentiles over the voxels its
//! `<image>.mask` selects (`compact.rs`), at ranks the device takes from each item's count, so
//! the cut-offs are the host's exact order statistics without a sync. An empty mask leaves the
//! item as it is, as the host does, and its warning goes through the status vector.

use super::common::{aligned, u};
use super::reduce::{self, Ranks, Scratch};
use super::{Dev, compact};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::kernels::select::quantile::index_numpy;

/// Scratch bytes beyond the unmasked call's.
pub(super) fn bytes(b: usize, per: usize) -> usize {
    compact::masked_bytes(b, per) + aligned(16 * b)
}

/// `(cut, count)`: the per-item cut-offs (2 float64 each) and the selected counts.
pub(super) fn cut(
    dev: &Dev,
    sc: &mut Scratch,
    (x, per, b): (u64, usize, usize),
    flags: &[bool],
    pcts: [f64; 2],
) -> Result<(u64, u64)> {
    let (sel, count) = compact::masked(dev, sc, (x, per, b), flags)?;
    let t = sc.take(16 * b)?;
    let st = [sc.take(8 * b)?, sc.take(8 * b)?];
    let ranks = |k: usize| Ranks::Counted {
        count,
        p: pcts[k],
        t: t + 8 * (k * b) as u64,
    };
    // Both percentiles read the same keys: one key pass, two selections.
    let keys = reduce::keys(dev, sc, (sel, per, b), (1, per), ranks(0))?;
    for (k, &s) in st.iter().enumerate() {
        reduce::select(dev, sc, &keys, ranks(k), s)?;
    }
    let nan = keys.nan;
    let cut = sc.take(16 * b)?;
    let mut a = [
        Arg::P(st[0]),
        Arg::P(st[1]),
        Arg::P(0),
        Arg::P(nan),
        Arg::D(0.0),
        Arg::D(0.0),
        Arg::P(t),
        u(b),
        Arg::P(cut),
    ];
    dev.runc("in_cut", b, &mut a)?;
    Ok((cut, count))
}

/// `mk_skip_empty` on the step rows `sv` (0: none) where it has work: an empty mask to skip
/// (`count`, 0 when unmasked) or warning codes to write (the call's status vector).
pub(super) fn skip_empty(
    dev: &Dev,
    b: usize,
    (count, sv): (u64, u64),
    all_const: bool,
) -> Result<()> {
    if count == 0 && dev.status == 0 {
        return Ok(());
    }
    let mut a = [
        Arg::P(count),
        u(b),
        Arg::P(sv),
        Arg::P(dev.status),
        Arg::U(all_const.into()),
    ];
    dev.runc("mk_skip_empty", b, &mut a)
}

/// Each item's numpy percentile cut-offs `pcts` over all its values.
pub(super) fn whole_cut(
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
    let mut keys = None; // one key pass, shared by both percentiles that need a selection
    for (s, &(lo, hi, _)) in st.iter().zip(&plan) {
        match (lo, hi) {
            (0, 0) => reduce::key_pick(dev, (kmm, b), false, *s)?,
            (l, h) if l == per - 1 && h == per - 1 => reduce::key_pick(dev, (kmm, b), true, *s)?,
            _ => {
                let ranks = Ranks::Fixed(lo, hi);
                if keys.is_none() {
                    keys = Some(reduce::keys(dev, sc, (x, per, b), (1, per), ranks)?);
                }
                if let Some(k) = &keys {
                    reduce::select(dev, sc, k, ranks, *s)?;
                }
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
