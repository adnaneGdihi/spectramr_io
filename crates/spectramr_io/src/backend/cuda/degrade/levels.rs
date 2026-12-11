//! `noise::signal_levels` on the device: per sample `scale floor_at(p99(|x|), 1e-12)` with torch's
//! quantile rule, every value bitwise the host's. `|x|` is the correctly rounded magnitude
//! (`hypot_cr`, `exact::hypotf`'s rule) as float bits; two order statistics are found by an 8-bit
//! radix selection (four passes of a shared-memory histogram and a pick), so nothing sorts and
//! nothing returns to the host. A NaN anywhere in a sample makes its level NaN, as on the host.
//! Workspace: [`Levels::bytes`].

use crate::backend::cuda::degrade::{BLOCK, Dev};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::kernels::select::quantile::{QUANTILE_MAX_ELEMS, torch_ranks_f32};

/// Offsets of the selection's buffers inside a caller region.
pub(super) struct Levels {
    pub state: usize,
    hist: usize,
    pub bad: usize,
    pub lam: usize,
    pub bytes: usize,
}

impl Levels {
    /// The layout for `b` samples of `planes` planes in all, from `base`.
    pub fn new(base: usize, b: usize, planes: usize) -> Self {
        let mut at = base;
        let mut take = |bytes: usize| {
            let o = at;
            at += bytes.div_ceil(256) * 256;
            o
        };
        Levels {
            state: take(20 * b),
            hist: take(2048 * b),
            bad: take(4 * planes),
            lam: take(4 * b),
            bytes: at - base,
        }
    }
}

/// `scale p99(|z|)` per sample of the complex batch `z` into `lv.lam`, the per-plane non-finite
/// flags into `lv.bad`; `keys` holds one u32 per element.
pub(super) fn signal_levels(dev: &Dev, lv: &Levels, z: u64, keys: u64, scale: f32) -> Result<()> {
    let [b, c, h, w] = dev.shape;
    let per = c * h * w;
    let at = |o: usize| dev.ws + o as u64;
    let n = dev.elems();
    let l = &dev.l;
    l.zero(at(lv.bad), 4 * b * c)?;
    let mut a = [
        Arg::P(z),
        Arg::L(n as u64),
        Arg::U((h * w) as u32),
        Arg::P(keys),
        Arg::P(at(lv.bad)),
    ];
    dev.run("cs_keys", n, &mut a)?;
    select_levels(dev, lv, keys, (b, per), scale)
}

/// `scale floor_at(p99, 1e-12)` of each of `groups` runs of `per` keys (`keys` filled, value
/// order) into `lv.lam`, by the radix selection; `lv` laid out for `groups` samples.
pub(super) fn select_levels(
    dev: &Dev,
    lv: &Levels,
    keys: u64,
    (b, per): (usize, usize),
    scale: f32,
) -> Result<()> {
    let (lo, hi, wt) = torch_ranks_f32(0.99, per, QUANTILE_MAX_ELEMS)?;
    let at = |o: usize| dev.ws + o as u64;
    let l = &dev.l;
    let mut a = [
        Arg::P(at(lv.state)),
        Arg::P(at(lv.hist)),
        Arg::U(b as u32),
        Arg::U(lo as u32),
        Arg::U(hi as u32),
    ];
    dev.run("q_init", 512 * b, &mut a)?;
    let blocks = (per.div_ceil(BLOCK as usize * 8).clamp(1, 120)) as u32;
    for shift in [24u32, 16, 8, 0] {
        let mut a = [
            Arg::P(keys),
            Arg::U(per as u32),
            Arg::U(shift),
            Arg::P(at(lv.state)),
            Arg::P(at(lv.hist)),
        ];
        l.run("q_hist", (blocks, b as u32), BLOCK, &mut a)?;
        let mut a = [
            Arg::P(at(lv.hist)),
            Arg::P(at(lv.state)),
            Arg::U(b as u32),
            Arg::U(shift),
        ];
        dev.run("q_pick", 2 * b, &mut a)?;
    }
    let mut a = [
        Arg::P(at(lv.state)),
        Arg::U(b as u32),
        Arg::F(wt),
        Arg::F(scale),
        Arg::P(at(lv.lam)),
    ];
    dev.run("q_level", b, &mut a)
}
