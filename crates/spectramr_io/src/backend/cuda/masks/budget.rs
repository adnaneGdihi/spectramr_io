//! Launches of `budget.cu`: the acquired-line budget on device pointers only. A ranking is
//! `(order int64 [n], kept int64 [t], core uint8 [n])`; a sample's lines come from `take`.
//! Nothing here synchronises; what the host raises on lands in the caller's `status`.

use crate::backend::cuda::masks::family::pad_of;
use crate::backend::cuda::runtime::common::{BLOCK, aligned, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::Result;

pub(crate) static MODULE: Module = Module {
    name: "budget.cu",
    source: concat!(include_str!("family_sort.cu"), include_str!("budget.cu")),
    kernels: &[
        "fm_sort",
        "bd_drops",
        "bd_keys",
        "bd_rank_out",
        "bd_acq",
        "bd_counts",
        "bd_take",
        "bd_dyn_keys",
        "bd_dyn_take",
    ],
};

fn blocks(n: usize) -> (u32, u32) {
    (n.div_ceil(BLOCK as usize) as u32, 1)
}

/// Scratch bytes of `rank` over `n` units: the first-drop map, then the sort keys and values.
pub fn rank_scratch(n: usize) -> usize {
    aligned(4 * n) + aligned(8 * pad_of(n)) + aligned(4 * pad_of(n))
}

/// Scratch bytes of `take` over `b` samples of `n` lines (flags and scan).
pub fn take_scratch(n: usize, b: usize) -> usize {
    2 * aligned(4 * n * b)
}

/// Scratch bytes of `dynamic` (keys, values, flags and scan).
pub fn dynamic_scratch(n: usize, b: usize) -> usize {
    let pad = pad_of(n);
    aligned(8 * pad * b) + aligned(4 * pad * b) + take_scratch(n, b)
}

/// `rank_lines` (`bins = false`, `h` lines) or `rank_bins` (an `(h, w)` plane) of the nested
/// uint8 cascade `(t, n)`: `order`, `kept` and `core` out; `core_in` the bins' guaranteed core
/// (0 for none).
#[allow(clippy::too_many_arguments)]
pub fn rank(
    l: &Launch,
    (cascade, core_in): (u64, u64),
    (t, h, w, bins): (usize, usize, usize, bool),
    (order, kept, core): (u64, u64, u64),
    scratch: u64,
) -> Result<()> {
    let n = if bins { h * w } else { h };
    let pad = pad_of(n);
    let fd = scratch;
    let keys = fd + aligned(4 * n) as u64;
    let vals = keys + aligned(8 * pad) as u64;
    let mut a = [Arg::P(cascade), u(t), u(n), Arg::P(fd)];
    l.run("bd_drops", blocks(n), BLOCK, &mut a)?;
    let mut a = [
        Arg::P(fd),
        Arg::P(core_in),
        u(t),
        u(h),
        u(w),
        Arg::U(u32::from(bins)),
        Arg::P(keys),
        Arg::P(vals),
        u(pad),
    ];
    l.run("bd_keys", blocks(pad), BLOCK, &mut a)?;
    let mut a = [Arg::P(keys), Arg::P(vals), u(pad)];
    l.run("fm_sort", (1, 1), BLOCK, &mut a)?;
    let mut a = [
        Arg::P(vals),
        Arg::P(cascade),
        Arg::P(core_in),
        u(t),
        u(n),
        Arg::U(u32::from(bins)),
        Arg::P(order),
        Arg::P(kept),
        Arg::P(core),
    ];
    l.run("bd_rank_out", (t as u32 + 1, 1), BLOCK, &mut a)
}

/// `n_acquired` of the `b` rows of `acquired` (uint8 `(b, n)`) into `nacq` (int64 `b`).
pub fn acquired(l: &Launch, acquired: u64, (n, b): (usize, usize), nacq: u64) -> Result<()> {
    let mut a = [Arg::P(acquired), u(n), Arg::P(nacq)];
    l.run("bd_acq", (b as u32, 1), BLOCK, &mut a)
}

/// `acquired_budget`: `table` (int64 `(b, t)`) from `kept` (int64 `t`) and `nacq` (int64 `b`).
pub fn counts(
    l: &Launch,
    (kept, nacq): (u64, u64),
    (n, t, b): (usize, usize, usize),
    strict: bool,
    table: u64,
) -> Result<()> {
    let mut a = [
        Arg::P(kept),
        Arg::P(nacq),
        Arg::L(n as u64),
        u(t),
        u(b),
        Arg::U(u32::from(strict)),
        Arg::P(table),
    ];
    l.run("bd_counts", blocks(b), BLOCK, &mut a)
}

/// `budget_lines`: sample `s` keeps its lines at rung `steps[s]` into `out` (uint8 `(b, n)`).
#[allow(clippy::too_many_arguments)]
pub fn take(
    l: &Launch,
    (order, table, steps, acquired): (u64, u64, u64, u64),
    (n, t, b): (usize, usize, usize),
    (out, status, aux): (u64, u64, u64),
    scratch: u64,
) -> Result<()> {
    let sc = scratch + aligned(4 * n * b) as u64;
    let mut a = [
        Arg::P(order),
        Arg::P(table),
        Arg::P(steps),
        Arg::P(acquired),
        Arg::P(out),
        Arg::P(status),
        Arg::P(aux),
        Arg::P(scratch),
        Arg::P(sc),
        u(n),
        u(t),
    ];
    l.run("bd_take", (b as u32, 1), BLOCK, &mut a)
}

/// `dynamic_lines` of `b` samples of `n` lines: `draws`, `acquired` uint8 `(b, n)`, `core`
/// uint8 `(n)`, `shuffle` int64 `(b, n)`, `budget` int64 `(b)`.
#[allow(clippy::too_many_arguments)]
pub fn dynamic(
    l: &Launch,
    (draws, acquired, core, shuffle, budget): (u64, u64, u64, u64, u64),
    (n, b): (usize, usize),
    out: u64,
    scratch: u64,
) -> Result<()> {
    let pad = pad_of(n);
    let keys = scratch;
    let vals = keys + aligned(8 * pad * b) as u64;
    let fl = vals + aligned(4 * pad * b) as u64;
    let sc = fl + aligned(4 * n * b) as u64;
    let mut a = [
        Arg::P(draws),
        Arg::P(core),
        Arg::P(shuffle),
        u(n),
        u(pad),
        Arg::P(keys),
        Arg::P(vals),
        u(b),
    ];
    l.run("bd_dyn_keys", (blocks(pad).0, b as u32), BLOCK, &mut a)?;
    let mut a = [Arg::P(keys), Arg::P(vals), u(pad)];
    l.run("fm_sort", (b as u32, 1), BLOCK, &mut a)?;
    let mut a = [
        Arg::P(vals),
        Arg::P(acquired),
        Arg::P(budget),
        Arg::P(out),
        Arg::P(fl),
        Arg::P(sc),
        u(n),
        u(pad),
    ];
    l.run("bd_dyn_take", (b as u32, 1), BLOCK, &mut a)
}
