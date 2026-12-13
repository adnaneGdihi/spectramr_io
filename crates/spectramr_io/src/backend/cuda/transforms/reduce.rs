//! Per-segment reductions on the device in the host's orders, for the intensity ops: the float64
//! fixed-tree sum of `kernels/math/reduce.rs` (bitwise), first-occurrence min / max with the first
//! NaN winning (`kernels/select::min_max_by_threads`), and order statistics by the radix
//! selection of `kernels/cuda/select.cu` at host-computed ranks. Every result stays on the
//! device; the scratch is a region of the caller's workspace (`Scratch`).

use super::common::{aligned, u};
use super::{BLOCK, Dev};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};

const LEAF: usize = 4096;
/// Min / max partial blocks per segment.
const MM_PARTS: usize = 256;

/// A bump allocator over `[at, at + bytes)` of the workspace.
pub(super) struct Scratch {
    at: u64,
    used: usize,
    bytes: usize,
}

impl Scratch {
    pub fn new(at: u64, bytes: usize) -> Self {
        Scratch { at, used: 0, bytes }
    }

    pub fn take(&mut self, bytes: usize) -> Result<u64> {
        let o = self.used;
        self.used += aligned(bytes.max(1));
        if self.used > self.bytes {
            return Err(Error::Value(format!(
                "device scratch of {} bytes, the op needs more than {}",
                self.bytes, self.used
            )));
        }
        Ok(self.at + o as u64)
    }
}

/// Scratch bytes of `sum` on `nseg` segments of `per`.
pub(super) fn sum_bytes(nseg: usize, per: usize) -> usize {
    2 * aligned(8 * nseg * per.div_ceil(LEAF))
}

/// Scratch bytes of `min_max`.
pub(super) fn mm_bytes(nseg: usize) -> usize {
    aligned(24 * MM_PARTS * nseg)
}

/// Scratch bytes of `order_stats` over `m` keys per segment.
pub(super) fn select_bytes(nseg: usize, m: usize) -> usize {
    aligned(4 * m * nseg) + aligned(20 * nseg) + aligned(4 * 512 * nseg) + aligned(4 * nseg)
}

fn grid(n: usize) -> Result<u32> {
    u32::try_from(n.div_ceil(BLOCK as usize))
        .map_err(|_| Error::Unsupported(format!("{n} threads exceed one launch")))
}

/// `out[s]` = the float64 fixed-tree sum of segment `s` of `x` (`nseg` of `per` floats), of
/// `(v - center[s])^2` when `center` is given.
pub(super) fn sum(
    dev: &Dev,
    sc: &mut Scratch,
    seg: (u64, usize, usize),
    center: Option<u64>,
    out: u64,
) -> Result<()> {
    sum_n(dev, sc, seg, 0, center, out)
}

/// [`sum`] over the first `count[s]` values of each segment (`count` 0: all `per`).
pub(super) fn sum_n(
    dev: &Dev,
    sc: &mut Scratch,
    (x, per, nseg): (u64, usize, usize),
    count: u64,
    center: Option<u64>,
    out: u64,
) -> Result<()> {
    let nleaf = per.div_ceil(LEAF);
    let a = sc.take(8 * nseg * nleaf)?;
    let b = sc.take(8 * nseg * nleaf)?;
    let mut args = [
        Arg::P(x),
        Arg::L(per as u64),
        Arg::P(count),
        u(nleaf),
        u(nseg),
        Arg::P(center.unwrap_or(0)),
        Arg::U(center.is_some().into()),
        Arg::P(a),
    ];
    dev.c
        .run("rd_leaf", (grid(8 * nseg * nleaf)?, 1), BLOCK, &mut args)?;
    let mut args = [Arg::P(a), Arg::P(b), u(nleaf), Arg::P(out)];
    dev.c.run("rd_fold", (nseg as u32, 1), BLOCK, &mut args)
}

/// `mm[2 s], mm[2 s + 1]` = min and max of segment `s` (float32).
pub(super) fn min_max(
    dev: &Dev,
    sc: &mut Scratch,
    (x, per, nseg): (u64, usize, usize),
    mm: u64,
) -> Result<()> {
    let parts = per.div_ceil(BLOCK as usize).clamp(1, MM_PARTS);
    let part = sc.take(24 * parts * nseg)?;
    let mut a = [Arg::P(x), Arg::L(per as u64), Arg::P(part)];
    dev.c
        .run("rd_mm_part", (parts as u32, nseg as u32), BLOCK, &mut a)?;
    fold(dev, (x, per, nseg), (part, parts), mm)
}

fn key_init(dev: &Dev, sc: &mut Scratch, nseg: usize) -> Result<u64> {
    let kmm = sc.take(8 * nseg)?;
    let mut a = [Arg::P(kmm), u(nseg)];
    dev.runc("rd_kinit", nseg, &mut a)?;
    Ok(kmm)
}

/// The rank-0 (`hi` false) or rank-(n-1) order statistic of each segment, twice (as
/// `order_stats` gives a pair of equal ranks), from the key min/max `kmm` that `min_max_keys` left.
pub(super) fn key_pick(dev: &Dev, (kmm, nseg): (u64, usize), hi: bool, stats: u64) -> Result<()> {
    let mut a = [Arg::P(kmm), u(nseg), u(usize::from(hi)), Arg::P(stats)];
    dev.runc("rd_kpick", nseg, &mut a)
}

/// `min_max` and the exact key min/max (returned, for `key_pick`) in one read of `x`.
pub(super) fn min_max_keys(
    dev: &Dev,
    sc: &mut Scratch,
    (x, per, nseg): (u64, usize, usize),
    mm: u64,
) -> Result<u64> {
    let kmm = key_init(dev, sc, nseg)?;
    let parts = per.div_ceil(BLOCK as usize).clamp(1, MM_PARTS);
    let part = sc.take(24 * parts * nseg)?;
    let mut a = [Arg::P(x), Arg::L(per as u64), Arg::P(part), Arg::P(kmm)];
    dev.c
        .run("rd_mm_kpart", (parts as u32, nseg as u32), BLOCK, &mut a)?;
    fold(dev, (x, per, nseg), (part, parts), mm)?;
    Ok(kmm)
}

/// `in_clip` of `x` into `out` by `cut`, and `min_max` of `out`, in one pass.
pub(super) fn clip_min_max(
    dev: &Dev,
    sc: &mut Scratch,
    (x, out, per, nseg): (u64, u64, usize, usize),
    cut: u64,
    mm: u64,
) -> Result<()> {
    let parts = per.div_ceil(BLOCK as usize).clamp(1, MM_PARTS);
    let part = sc.take(24 * parts * nseg)?;
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(cut),
        Arg::L(per as u64),
        Arg::P(part),
    ];
    dev.c
        .run("rd_clip_part", (parts as u32, nseg as u32), BLOCK, &mut a)?;
    fold(dev, (out, per, nseg), (part, parts), mm)
}

fn fold(
    dev: &Dev,
    (x, per, nseg): (u64, usize, usize),
    (part, parts): (u64, usize),
    mm: u64,
) -> Result<()> {
    let mut a = [
        Arg::P(x),
        Arg::L(per as u64),
        Arg::P(part),
        u(parts),
        Arg::P(mm),
    ];
    dev.c.run("rd_mm_fold", (nseg as u32, 1), BLOCK, &mut a)
}

/// The ranks of an order-statistics call: the same pair for every segment, or numpy's indexes
/// of percentile `p` of each segment's first `count[s]` values (lerp weights into `t`).
#[derive(Clone, Copy)]
pub(super) enum Ranks {
    Fixed(usize, usize),
    Counted { count: u64, p: f64, t: u64 },
}

/// `stats[2 s], stats[2 s + 1]` = order statistics `ranks` (ascending, NaN keys last) of every
/// `step`-th element of segment `s`, `m` of them; returns the per-segment u32 NaN flags.
pub(super) fn order_stats(
    dev: &Dev,
    sc: &mut Scratch,
    seg: (u64, usize, usize),
    sm: (usize, usize),
    (r0, r1): (usize, usize),
    stats: u64,
) -> Result<u64> {
    order_stats_at(dev, sc, seg, sm, Ranks::Fixed(r0, r1), stats)
}

/// [`order_stats`] at [`Ranks`].
pub(super) fn order_stats_at(
    dev: &Dev,
    sc: &mut Scratch,
    seg: (u64, usize, usize),
    sm: (usize, usize),
    ranks: Ranks,
    stats: u64,
) -> Result<u64> {
    let k = keys(dev, sc, seg, sm, ranks)?;
    select(dev, sc, &k, ranks, stats)?;
    Ok(k.nan)
}

/// The value-order keys of one [`order_stats_at`] input, which several rank pairs over the same
/// values and counts share ([`select`]).
pub(super) struct Keys {
    keys: u64,
    m: u32,
    nseg: usize,
    count: u64,
    pub nan: u64,
}

/// The keys of every `step`-th element of each segment (`m` per segment; with counted ranks only
/// the first `count[s]` are written, and only those are read).
pub(super) fn keys(
    dev: &Dev,
    sc: &mut Scratch,
    (x, per, nseg): (u64, usize, usize),
    (step, m): (usize, usize),
    ranks: Ranks,
) -> Result<Keys> {
    let m32 = u32::try_from(m)
        .map_err(|_| Error::Unsupported(format!("a selection over {m} keys exceeds 2^32")))?;
    let count = match ranks {
        Ranks::Counted { count, .. } => count,
        Ranks::Fixed(..) => 0,
    };
    let keys = sc.take(4 * m * nseg)?;
    let nan = sc.take(4 * nseg)?;
    dev.l.zero(nan, 4 * nseg)?;
    let mut a = [
        Arg::P(x),
        Arg::L(per as u64),
        Arg::L(step as u64),
        Arg::L(m as u64),
        u(nseg),
        Arg::P(count),
        Arg::P(keys),
        Arg::P(nan),
    ];
    dev.runc("rd_keys", m * nseg, &mut a)?;
    Ok(Keys {
        keys,
        m: m32,
        nseg,
        count,
        nan,
    })
}

/// `stats[2 s], stats[2 s + 1]` = the order statistics `ranks` of segment `s` of `k`.
pub(super) fn select(
    dev: &Dev,
    sc: &mut Scratch,
    k: &Keys,
    ranks: Ranks,
    stats: u64,
) -> Result<()> {
    let nseg = k.nseg;
    let state = sc.take(20 * nseg)?;
    let hist = sc.take(4 * 512 * nseg)?;
    match ranks {
        Ranks::Fixed(r0, r1) => {
            let mut a = [Arg::P(state), Arg::P(hist), u(nseg), u(r0), u(r1)];
            dev.runc("q_init", 512 * nseg, &mut a)?;
        }
        Ranks::Counted { count, p, t } => {
            let mut a = [
                Arg::P(state),
                Arg::P(hist),
                u(nseg),
                Arg::P(count),
                Arg::D(p),
                Arg::P(t),
            ];
            dev.runc("rd_rank_init", 512 * nseg, &mut a)?;
        }
    }
    let blocks = (k.m as usize).div_ceil(BLOCK as usize * 8).clamp(1, 120) as u32;
    for shift in [24u32, 16, 8, 0] {
        let mut a = [
            Arg::P(k.keys),
            Arg::U(k.m),
            Arg::U(shift),
            Arg::P(state),
            Arg::P(hist),
            Arg::P(k.count),
        ];
        dev.c.run("rd_hist", (blocks, nseg as u32), BLOCK, &mut a)?;
        let mut a = [Arg::P(hist), Arg::P(state), u(nseg), Arg::U(shift)];
        dev.runc("rd_pick", 64 * nseg, &mut a)?;
    }
    let mut a = [Arg::P(state), u(nseg), Arg::P(stats)];
    dev.runc("rd_stats", nseg, &mut a)
}
