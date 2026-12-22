//! One solve on device tensors: the same generic method as the host's, measured and then run.

use super::{CudaSpace, DevScalars, DevVector, DevWeights, Need};
use crate::core::error::{Error, Result};
use crate::solvers::check::{Shape, solver};
use crate::solvers::methods::{Inputs, Record, STATS, run};
use crate::solvers::params::Params;

/// The device addresses of a call, each tensor contiguous in the shapes of its [`Shape`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Tensors {
    pub y: u64,
    pub maps: Option<u64>,
    /// Float32: the mask, times the square root of any weights.
    pub mask: u64,
    pub x_init: Option<u64>,
    pub x_ref: Option<u64>,
    pub x: u64,
    /// Float64 `(STATS, items)`.
    pub stats: u64,
}

fn launch(
    s: &CudaSpace,
    name: &str,
    shape: &Shape,
    p: &Params,
    (t, geometry): (Tensors, &[f32]),
) -> Result<()> {
    let (c, items) = (shape.coils, shape.coils.grid.items);
    let image = |ptr| DevVector::at(ptr, items * c.image());
    let y = DevVector::at(t.y, items * c.data());
    let (x_init, x_ref) = (t.x_init.map(image), t.x_ref.map(image));
    let mask = shape.mask.items * shape.mask.frames * c.grid.plane();
    let inputs = Inputs {
        coils: c,
        y: &y,
        maps: t.maps.map(|m| DevVector::at(m, c.maps_len())),
        mask: (DevWeights::at(t.mask, mask), shape.mask),
        x_init: x_init.as_ref(),
        x_ref: x_ref.as_ref(),
        geometry,
    };
    let stat = |k| DevScalars::at(t.stats + (8 * k * items) as u64);
    let rec = Record((0..STATS.len()).map(stat).collect());
    let mut x = DevVector::at(t.x, items * solver(name)?.output(&c));
    run(name, s, inputs, p, &mut x, &rec)
}

fn measure(
    ordinal: i32,
    name: &str,
    shape: &Shape,
    p: &Params,
    t: (Tensors, &[f32]),
) -> Result<Need> {
    let mask = shape.mask.items * shape.mask.frames * shape.coils.grid.plane();
    if t.1.len() != mask {
        return Err(Error::Value(format!(
            "{name}: the host mask holds {} elements, the call needs {mask}",
            t.1.len()
        )));
    }
    let s = CudaSpace::measuring(ordinal, shape.coils.grid.items);
    // Measured, a loop does the same thing in every round.
    launch(&s, name, shape, p, t)?;
    Ok(s.need())
}

/// Bytes of the 256-aligned workspace `solve` needs. `given` tells which optional tensors the call
/// carries; no address is read. `geometry` is the host's copy of the mask.
pub fn workspace_bytes(
    ordinal: i32,
    name: &str,
    shape: &Shape,
    p: &Params,
    (given, geometry): (Tensors, &[f32]),
) -> Result<usize> {
    measure(ordinal, name, shape, p, (given, geometry)).map(|n| n.bytes())
}

/// Solves `name` into `t.x` and `t.stats`, enqueued on `stream`. It waits for the device once per
/// input to refuse a NaN, and then only for an early exit the caller asked for.
pub fn solve(
    (ordinal, stream): (i32, u64),
    name: &str,
    shape: &Shape,
    p: &Params,
    (t, geometry): (Tensors, &[f32]),
    work: (u64, usize),
) -> Result<()> {
    if t.x == 0 || t.y == 0 || t.mask == 0 || t.stats == 0 {
        return Err(Error::Value(format!("{name}: a tensor has no address")));
    }
    let need = measure(ordinal, name, shape, p, (t, geometry))?;
    let s = CudaSpace::running((ordinal, stream), shape.coils.grid.items, need, work)?;
    launch(&s, name, shape, p, (t, geometry))
}
