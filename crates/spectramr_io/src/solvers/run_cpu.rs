//! One solve on host slices.

use super::check::{Shape, solver};
use super::methods::{Inputs, Record, STATS, run};
use super::params::Params;
use super::space::{C32, Space};
use super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use crate::core::error::{Error, Result};

/// The host arrays of a call, in the shapes of its [`Shape`].
pub struct Slices<'a> {
    pub y: &'a [C32],
    pub maps: Option<&'a [C32]>,
    /// The mask, times the square root of any weights.
    pub mask: &'a [f32],
    pub x_init: Option<&'a [C32]>,
    pub x_ref: Option<&'a [C32]>,
}

/// Solves `name` into `x` and returns the `(STATS, items)` record. The result does not depend on
/// `threads`.
pub fn solve(
    name: &str,
    shape: &Shape,
    params: &Params,
    a: &Slices,
    x: &mut [C32],
    threads: usize,
) -> Result<Vec<f64>> {
    let (c, items) = (shape.coils, shape.coils.grid.items);
    let mask = shape.mask.items * shape.mask.frames * c.grid.plane();
    let image = items * c.image();
    let lens = [
        ("kspace", Some(a.y.len()), items * c.data()),
        ("maps", a.maps.map(<[_]>::len), c.maps_len()),
        ("mask", Some(a.mask.len()), mask),
        ("x_init", a.x_init.map(<[_]>::len), image),
        ("x_ref", a.x_ref.map(<[_]>::len), image),
        (
            "the output",
            Some(x.len()),
            items * solver(name)?.output(&c),
        ),
    ];
    if let Some((what, got, want)) = lens.iter().find(|l| l.1.is_some_and(|n| n != l.2)) {
        return Err(Error::Value(format!(
            "{name}: {what} holds {} elements, the call needs {want}",
            got.unwrap_or(0)
        )));
    }
    let s = CpuSpace::new(items, threads);
    let (y, x_init, x_ref) = (
        CpuVector::In(a.y),
        a.x_init.map(CpuVector::In),
        a.x_ref.map(CpuVector::In),
    );
    let inputs = Inputs {
        coils: c,
        y: &y,
        maps: a.maps.map(CpuVector::In),
        mask: (CpuWeights::In(a.mask), shape.mask),
        x_init: x_init.as_ref(),
        x_ref: x_ref.as_ref(),
        geometry: a.mask,
    };
    let rec = Record(
        (STATS.iter())
            .map(|_| s.scalars(0.0))
            .collect::<Result<_>>()?,
    );
    run(name, &s, inputs, params, &mut CpuVector::Out(x), &rec)?;
    Ok(rec.0.iter().flat_map(|v| v.get()).collect())
}
