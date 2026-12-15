//! The device half of `ComplementaryRepMasking`'s `poisson_disk` pattern (`rep2d.cu`): the module
//! of the rest of `masks/` (Poisson, k-t, SLE, the rep pair), its launcher and the draw launch the
//! subject stage calls with its own workspace.

use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};

pub(crate) static MODULE: Module = Module {
    name: "masks_rest.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/rng.cu"),
        include_str!("../runtime/hypot64.cu"),
        include_str!("poisson.cu"),
        include_str!("kt.cu"),
        include_str!("sle.cu"),
        include_str!("rep2d.cu"),
        include_str!("../runtime/sincos.cu"),
        include_str!("../traj/traj.cu"),
        include_str!("rep_traj.cu")
    ),
    kernels: &[
        "po_masks",
        "po_radius",
        "kt_mask",
        "sle_budget",
        "r2_draw",
        "r2t_prep",
        "r2t_init",
        "r2t_first",
        "r2t_pick",
        "r2t_finish",
    ],
};

/// The Poisson, k-t, SLE and rep-pair kernels on `ordinal`, launched on torch's `stream`.
pub fn launch(ordinal: i32, stream: u64) -> Result<Launch> {
    Launch::new(&MODULE, ordinal, stream)
}

/// Threads per block: one slot per thread.
const BLOCK: u32 = 32;

/// `u32` words of scratch one `h x w` slot needs.
pub fn scratch_words(hw: usize) -> usize {
    2 * hw + (3 * hw).div_ceil(4)
}

/// `u32` words of scratch one `h x w` slot of `pattern` needs: the trajectory patterns add the
/// first-hit table.
pub fn scratch_words_for(pattern: Pattern, hw: usize) -> usize {
    scratch_words(hw) + if pattern == Pattern::Poisson { 0 } else { hw }
}

/// The 2-D repetition pattern a slot draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pattern {
    Poisson,
    Radial,
    Spiral,
}

impl Pattern {
    /// The plan's code (`Plan::params[9]`: 0 poisson_disk, 1 radial, 2 spiral).
    pub fn from_code(c: f64) -> Result<Self> {
        match c as u8 {
            0 => Ok(Pattern::Poisson),
            1 => Ok(Pattern::Radial),
            2 => Ok(Pattern::Spiral),
            _ => Err(Error::Value(format!("2-D repetition pattern code {c}"))),
        }
    }
}

/// The slot geometry and options of [`draw`].
pub struct Pair {
    pub pattern: Pattern,
    pub dims: (usize, usize, usize),
    pub acceleration: f64,
    pub mode: u32,
    /// Calibration window: rows then columns, each `[start, end)`.
    pub window: [usize; 4],
}

/// The `(M1, M2 | ~grid)` pair of every `(item, slice)` slot (`b * s` of them, `dims` is
/// `(b, s, h)` with `w` columns of `flags`): `m1`, `m2` are `slots * h * w` bytes, `ach` the
/// achieved R per slot, `status` 0 or 2 calibration fills the budget, 3 achieved R off by more
/// than 5%, 4 budget over the supported bins. `keys` holds the `m1` and `m2` stream seeds.
#[allow(clippy::too_many_arguments)]
pub fn draw(
    l: &Launch,
    (flags, keys): (u64, u64),
    (m1, m2, ach, status, scratch): (u64, u64, u64, u64, u64),
    p: &Pair,
    w: usize,
) -> Result<()> {
    if p.pattern != Pattern::Poisson {
        return super::rep_traj::draw(l, (flags, keys), (m1, m2, ach, status, scratch), p, w);
    }
    let (b, s, h) = p.dims;
    let [r0, r1, c0, c1] = p.window;
    let mut a = [
        Arg::P(flags),
        Arg::P(keys),
        Arg::P(m1),
        Arg::P(m2),
        Arg::P(ach),
        Arg::P(status),
        Arg::P(scratch),
        u(b),
        u(s),
        u(h),
        u(w),
        Arg::D(p.acceleration),
        u(p.mode as usize),
        u(r0),
        u(r1),
        u(c0),
        u(c1),
    ];
    l.run(
        "r2_draw",
        ((b * s).div_ceil(BLOCK as usize) as u32, 1),
        BLOCK,
        &mut a,
    )
}
