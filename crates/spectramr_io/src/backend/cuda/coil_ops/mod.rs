//! The per-pixel coil ops on CUDA tensors (`--features cuda`): `unit_coil_rss`, the coil mixing
//! `y = M x`, the coil RSS and the complex magnitude, the device twins of `coils::combine`,
//! `kernels::linalg::mix::mix_threads`, `math::reduce::rss_threads` and `complex_abs_into`. The
//! magnitude launches the coil stages' `wh_abs_c8`. Torch owns every buffer and the stream; this enqueues
//! `coil_ops.cu` and never synchronises, allocates or copies to the host.
//!
//! Equivalence with the host's native build (no MKL): bitwise on finite data. Each output is the
//! host's sequence of IEEE operations (correctly rounded magnitudes, coils summed in the host's
//! order and groups, no FMA); NaN outputs are the canonical NaN on both sides for the unit RSS, and
//! at the same elements, canonical on the device, for the mixing.

use crate::backend::cuda::runtime::common::{BLOCK, MAX_BLOCKS, blocks_1d, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::backend::cuda::subject::coils::MODULE as COILS;
use crate::core::error::{Error, Result};

pub use crate::backend::cuda::subject::coils::sense::combine as sense_combine;

pub(crate) static MODULE: Module = Module {
    name: "coil_ops.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/hypot.cu"),
        include_str!("../runtime/hypot64.cu"),
        include_str!("coil_ops.cu")
    ),
    kernels: &[
        "ucr_f4", "ucr_f8", "cmx_f4", "cmx_f8", "cmxt_f4", "cmxt_f8", "rss_f4",
    ],
};

/// The element type of coil data: its precision and whether it is complex (interleaved pairs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kind {
    pub wide: bool,
    pub complex: bool,
}

fn launch(name: &str, total: u64, frame: (i32, u64), args: &mut [Arg]) -> Result<()> {
    if total == 0 {
        return Ok(());
    }
    let grid = (blocks_1d(total, BLOCK, MAX_BLOCKS), 1);
    Launch::new(&MODULE, frame.0, frame.1)?.run(name, grid, BLOCK, args)
}

/// `unit_coil_rss` of the `(pre, c, post)` device maps at `maps` into `out`, same dtype; real maps
/// when `!kind.complex`.
pub fn unit_rss(
    frame: (i32, u64),
    (maps, out): (u64, u64),
    kind: Kind,
    (pre, c, post): (usize, usize, usize),
    eps: f64,
) -> Result<()> {
    let total = (pre as u64) * (post as u64);
    let e = if kind.wide {
        Arg::D(eps)
    } else {
        Arg::F(eps as f32)
    };
    let mut args = vec![
        Arg::P(maps),
        Arg::P(out),
        Arg::U(u32::from(kind.complex)),
        Arg::L(pre as u64),
        u(c),
        Arg::L(post as u64),
        e,
    ];
    let name = if kind.wide { "ucr_f8" } else { "ucr_f4" };
    launch(name, total, frame, &mut args)
}

/// `y = M x` along axis 1 of the `(pre, c, post)` device coil data at `x` into `(pre, k, post)` at
/// `y`; `m` complex `(k, c)`, or `(pre, k, c)` with `per_slice`. Complex data unless
/// `!kind.complex`, which is interleaved real `(pre, 2c, post)`.
#[allow(clippy::too_many_arguments)]
pub fn mix(
    frame: (i32, u64),
    (m, x, y): (u64, u64, u64),
    kind: Kind,
    per_slice: bool,
    (pre, c, post): (usize, usize, usize),
    k: usize,
) -> Result<()> {
    let (name, tile) = mix_kernel(kind.wide, k);
    let total = (pre as u64) * (k.div_ceil(tile) as u64) * (post as u64);
    let mut args = vec![
        Arg::P(m),
        Arg::P(x),
        Arg::P(y),
        Arg::U(u32::from(per_slice)),
        Arg::U(u32::from(!kind.complex)),
        Arg::L(pre as u64),
        u(c),
        u(k),
        Arg::L(post as u64),
    ];
    launch(name, total, frame, &mut args)
}

/// `sqrt(sum_c |x|^2)` of the `(pre, c, post)` device float32 or complex64 data at `x` into
/// float32 `(pre, post)` at `out`.
pub fn rss(
    frame: (i32, u64),
    (x, out): (u64, u64),
    complex: bool,
    (pre, c, post): (usize, usize, usize),
) -> Result<()> {
    let mut args = [
        Arg::P(x),
        Arg::P(out),
        Arg::U(u32::from(complex)),
        Arg::L(pre as u64),
        u(c),
        Arg::L(post as u64),
    ];
    launch("rss_f4", (pre as u64) * (post as u64), frame, &mut args)
}

/// `|x|` of the `n` complex64 elements at `x` into float32 `out`.
pub fn magnitude(frame: (i32, u64), (x, out): (u64, u64), n: usize) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let grid = (blocks_1d(n as u64, BLOCK, MAX_BLOCKS), 1);
    // wh_abs_c8 has no grid stride, so one launch covers `n`.
    if u64::from(grid.0) * u64::from(BLOCK) < n as u64 {
        return Err(Error::Unsupported(format!(
            "magnitude: {n} elements exceed one launch"
        )));
    }
    let mut args = [Arg::P(x), Arg::P(out), Arg::L(n as u64)];
    Launch::new(&COILS, frame.0, frame.1)?.run("wh_abs_c8", grid, BLOCK, &mut args)
}

/// Output rows from which `mix` runs the row-tiled kernel: below it the per-element kernel's
/// re-reads of x cost less than the tile's registers (crossover from the V100/P100 sweep).
pub const TILED_FROM_K: usize = 8;

/// The mixing kernel for `k` output rows and the rows one thread computes (`CMX_KT_F4` /
/// `CMX_KT_F8` of `coil_ops.cu` for the tiled kernel). Both sum every output identically.
pub fn mix_kernel(wide: bool, k: usize) -> (&'static str, usize) {
    match (k >= TILED_FROM_K, wide) {
        (false, false) => ("cmx_f4", 1),
        (false, true) => ("cmx_f8", 1),
        (true, false) => ("cmxt_f4", 16),
        (true, true) => ("cmxt_f8", 8),
    }
}

#[cfg(test)]
mod tests {
    use super::{MODULE, TILED_FROM_K, mix_kernel};

    #[test]
    fn few_output_rows_take_the_per_element_kernel_and_many_the_tiled_one() {
        for wide in [false, true] {
            let (old, tiled) = if wide {
                ("cmx_f8", ("cmxt_f8", 8))
            } else {
                ("cmx_f4", ("cmxt_f4", 16))
            };
            for k in [1, 2, TILED_FROM_K - 1] {
                assert_eq!(mix_kernel(wide, k), (old, 1), "k = {k}");
            }
            for k in [TILED_FROM_K, 16, 32, 33] {
                assert_eq!(mix_kernel(wide, k), tiled, "k = {k}");
            }
        }
    }

    #[test]
    fn the_row_tiles_are_the_kernel_sources_and_every_kernel_is_exported() {
        for d in ["#define CMX_KT_F4 16u", "#define CMX_KT_F8 8u"] {
            assert!(MODULE.source.contains(d), "{d}");
        }
        for k in [1, 64] {
            for wide in [false, true] {
                assert!(MODULE.kernels.contains(&mix_kernel(wide, k).0));
            }
        }
    }
}
