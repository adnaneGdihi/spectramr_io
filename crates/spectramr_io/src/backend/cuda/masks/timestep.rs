//! Launches of `timestep.cu`: the cascade's nesting over the `(T, h, w)` masks `family::run`
//! wrote, in place, on the device.

use crate::backend::cuda::runtime::common::{BLOCK, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;

/// Bytes of the two count vectors (`raw`, then `kept`, uint32 `steps` each).
pub fn counts_bytes(steps: usize) -> usize {
    8 * steps
}

/// Apply `enforce_nested` to `m` (uint8 `(steps, plane)`): the sampled counts before and after
/// the running AND go to `counts`, and a rung keeping under `tol` of its draw sets its `status`
/// (int32 `steps`, only where it is still 0) and its two `aux` slots (float64 `2 steps`).
pub fn nest(
    l: &Launch,
    m: u64,
    (steps, plane): (usize, usize),
    tol: f64,
    counts: u64,
    (status, aux): (u64, u64),
) -> Result<()> {
    let (raw, kept) = (counts, counts + 4 * steps as u64);
    let mut a = [Arg::P(m), u(plane), Arg::P(raw)];
    l.run("tn_count", (steps as u32, 1), BLOCK, &mut a)?;
    let mut a = [Arg::P(m), u(steps), u(plane)];
    l.run(
        "tn_and",
        (plane.div_ceil(BLOCK as usize) as u32, 1),
        BLOCK,
        &mut a,
    )?;
    let mut a = [Arg::P(m), u(plane), Arg::P(kept)];
    l.run("tn_count", (steps as u32, 1), BLOCK, &mut a)?;
    let mut a = [
        Arg::P(raw),
        Arg::P(kept),
        u(plane),
        Arg::D(tol),
        Arg::P(status),
        Arg::P(aux),
        u(steps),
    ];
    l.run(
        "tn_check",
        (steps.div_ceil(BLOCK as usize) as u32, 1),
        BLOCK,
        &mut a,
    )
}
