//! Launches of `family.cu`: the accelerator families over a batch of `(timestep, draw index)`
//! items, on device pointers only. Nothing here synchronises or reads a value back; a datum the
//! host would raise on lands in the caller's `status` vector (`backend::cuda::status`).

use super::sort::sort;
use crate::backend::cuda::runtime::common::{BLOCK, aligned, grid_1d, grid_1to1, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};
use crate::masks::device_family::kind_code;

pub(crate) static MODULE: Module = Module {
    name: "family.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/rng.cu"),
        include_str!("family_sort.cu"),
        include_str!("family.cu"),
        include_str!("family_mask.cu"),
        include_str!("timestep.cu")
    ),
    kernels: &[
        "fm_plan",
        "fm_perm",
        "fm_keys",
        "fm_sort",
        "fm_sort_step",
        "fm_dart",
        "fm_mask",
        "tn_count",
        "tn_and",
        "tn_check",
    ],
};

/// The words of one plan row (`PW` in `family.cu`).
const PLAN_WORDS: usize = 8;

/// The kind of a family and the plane it runs on.
#[derive(Clone, Copy)]
pub struct Call {
    pub kind: u32,
    pub rows: bool,
    pub h: usize,
    pub w: usize,
    pub batch: usize,
    /// Timesteps of the schedule: the length of each half of the `tab` table.
    pub nsteps: usize,
    /// `[core_fraction, center_fraction, pf_fraction]`.
    pub scalars: [f64; 3],
}

/// Device buffers of a call. `tab` is `fraction[t]` then `center[t]` (float64, `2 nsteps`),
/// `table` the family's float64 weights (0 when it has none), `pattern` a learned pattern's
/// `(ph, pw, uint8 bits)` (`(0, 0, 0)` otherwise). `steps` and `indices` are int64 and uint64
/// of `batch`; `out` is uint8 `(batch, h, w)`; `status` int32 `batch` and `aux` float64
/// `2 batch`; `scratch` is `scratch_bytes` bytes.
#[derive(Clone, Copy)]
pub struct Buffers {
    pub seed: u64,
    pub steps: u64,
    pub indices: u64,
    pub tab: u64,
    pub table: u64,
    pub pattern: (usize, usize, u64),
    pub out: u64,
    pub status: u64,
    pub aux: u64,
    pub scratch: u64,
}

/// `pad`: the sort length of an `n`-unit plane, the next power of two.
pub fn pad_of(units: usize) -> usize {
    units.next_power_of_two()
}

/// The regions of the scratch of a call, as byte offsets (each aligned).
struct Layout {
    plan: u64,
    perm1: u64,
    perm2: u64,
    flags: [u64; 4],
    keys: u64,
    vals: u64,
    bytes: usize,
}

fn layout(h: usize, w: usize, batch: usize) -> Layout {
    let (total, pad) = (h * w, pad_of(h * w));
    let mut at = 0usize;
    let mut take = |bytes: usize| {
        let o = at as u64;
        at += aligned(bytes);
        o
    };
    Layout {
        plan: take(8 * PLAN_WORDS * batch),
        perm1: take(4 * total * batch),
        perm2: take(4 * total * batch),
        flags: [0; 4].map(|_| take(4 * total * batch)),
        keys: take(8 * pad * batch),
        vals: take(4 * pad * batch),
        bytes: 0,
    }
    .sealed(at)
}

impl Layout {
    fn sealed(mut self, bytes: usize) -> Self {
        self.bytes = bytes;
        self
    }
}

/// Bytes of scratch a call over `batch` planes of `(h, w)` needs.
pub fn scratch_bytes(h: usize, w: usize, batch: usize) -> usize {
    layout(h, w, batch).bytes
}

/// Whether `kind` ranks units through a sort (keys, then `fm_sort`).
fn sorted(kind: u32) -> bool {
    [
        "RANDOM",
        "VD1D",
        "VD2D",
        "VD",
        "DNESTED",
        "DNESTED_LINES",
        "CAVA",
    ]
    .iter()
    .any(|n| kind_code(n) == kind)
}

/// How many units `kind` ranks: the lines of a line family, else the bins of the plane.
fn units(c: &Call) -> usize {
    let lines = ["VD1D", "DNESTED_LINES"]
        .iter()
        .any(|n| kind_code(n) == c.kind);
    match (lines, c.rows) {
        (true, true) => c.h,
        (true, false) => c.w,
        (false, _) => c.h * c.w,
    }
}

/// Whether `kind` draws permutations.
fn permuted(kind: u32) -> bool {
    [
        "LINEAR", "NESTED", "UNIFORM", "VD1D", "VD2D", "CAVA", "POISSON",
    ]
    .iter()
    .any(|n| kind_code(n) == kind)
}

/// Enqueue the mask of every item: plan, permutations, keys, sort, plane.
pub fn run(l: &Launch, c: &Call, b: &Buffers, scratch_len: usize) -> Result<()> {
    let ly = layout(c.h, c.w, c.batch);
    if scratch_len < ly.bytes || c.h * c.w == 0 || c.batch == 0 {
        return Err(Error::Value(format!(
            "family masks: {} scratch bytes for {} needed, or an empty call",
            scratch_len, ly.bytes
        )));
    }
    // The scratch is sized for a plane; a line family sorts its lines alone.
    let (total, pad) = (c.h * c.w, pad_of(units(c)));
    let at = |o: u64| b.scratch + o;
    let (plan, status) = (at(ly.plan), b.status);
    let [s0, s1, s2] = c.scalars;
    // multi_mask is a uniform family whose axis alternates with the timestep: `rows` 2.
    let multi = c.kind == kind_code("MULTI");
    let kind = if multi { kind_code("UNIFORM") } else { c.kind };
    let rows = if multi { 2 } else { u32::from(c.rows) };
    let (h, w) = (u(c.h), u(c.w));
    let mut a = [
        Arg::P(b.steps),
        Arg::P(b.indices),
        Arg::P(b.tab),
        u(c.nsteps),
        Arg::U(c.kind),
        Arg::U(rows),
        h,
        w,
        Arg::D(s0),
        Arg::D(s1),
        Arg::D(s2),
        Arg::P(plan),
        Arg::P(status),
        Arg::P(b.aux),
        u(c.batch),
    ];
    l.run("fm_plan", grid_1d(c.batch), BLOCK, &mut a)?;
    if permuted(kind) {
        let mut a = [
            Arg::L(b.seed),
            Arg::P(b.indices),
            Arg::P(plan),
            Arg::P(status),
            Arg::P(at(ly.perm1)),
            Arg::P(at(ly.perm2)),
            u(total),
            u(c.batch),
        ];
        l.run("fm_perm", grid_1d(2 * c.batch), BLOCK, &mut a)?;
    }
    if c.kind == kind_code("POISSON") {
        let mut a = [
            Arg::L(b.seed),
            Arg::P(b.indices),
            Arg::P(plan),
            Arg::P(status),
            h,
            w,
            Arg::D(s0),
            Arg::D(s1),
            Arg::D(s2),
            Arg::P(at(ly.keys)),
            Arg::P(at(ly.vals)),
            Arg::P(at(ly.flags[3])),
            u(pad),
            u(c.batch),
        ];
        l.run("fm_dart", (c.batch as u32, 1), BLOCK, &mut a)?;
    }
    if sorted(kind) {
        let mut a = [
            Arg::L(b.seed),
            Arg::P(b.indices),
            Arg::P(plan),
            Arg::P(status),
            Arg::P(b.table),
            Arg::U(c.kind),
            Arg::U(rows),
            h,
            w,
            Arg::D(s0),
            Arg::P(at(ly.keys)),
            Arg::P(at(ly.vals)),
            u(pad),
            u(c.batch),
        ];
        let gx = grid_1to1(pad);
        l.run("fm_keys", (gx, c.batch as u32), BLOCK, &mut a)?;
        sort(l, (at(ly.keys), at(ly.vals)), pad, c.batch)?;
    }
    let mut a = [
        Arg::P(plan),
        Arg::P(status),
        Arg::P(at(ly.keys)),
        Arg::P(at(ly.vals)),
        Arg::P(at(ly.perm1)),
        Arg::P(at(ly.perm2)),
        Arg::P(at(ly.flags[0])),
        Arg::P(at(ly.flags[1])),
        Arg::P(at(ly.flags[2])),
        Arg::P(at(ly.flags[3])),
        Arg::P(b.out),
        Arg::U(c.kind),
        Arg::U(rows),
        h,
        w,
        u(pad),
        Arg::D(s0),
        Arg::D(s1),
        Arg::D(s2),
        Arg::P(b.pattern.2),
        u(b.pattern.0),
        u(b.pattern.1),
        Arg::P(b.table),
    ];
    l.run("fm_mask", (c.batch as u32, 1), BLOCK, &mut a)
}
