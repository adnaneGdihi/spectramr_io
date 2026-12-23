//! One solve on host slices.

use super::check::{Shape, solver};
use super::meta::ArraySpec;
use super::methods::{Array, Inputs, Named, Record, STATS, run};
use super::params::Params;
use super::space::{C32, Given, Space};
use super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use crate::core::error::{Error, Result};

/// The host arrays of a call, in the shapes of its [`Shape`].
pub struct Slices<'a> {
    pub y: Given<&'a [C32]>,
    pub maps: Option<&'a [C32]>,
    /// The mask, times the square root of any weights.
    pub mask: &'a [f32],
    pub x_init: Option<&'a [C32]>,
    pub x_ref: Option<&'a [C32]>,
    /// In the order of the shape's `arrays`.
    pub arrays: Vec<Data<'a>>,
}

#[derive(Clone, Copy)]
pub enum Data<'a> {
    Complex(&'a [C32]),
    Real(&'a [f32]),
}

impl<'a> Data<'a> {
    fn on(self, name: &str, spec: &ArraySpec, dims: &[usize]) -> Result<Named<CpuSpace<'a>>> {
        let (n, data) = match self {
            Data::Complex(v) if !spec.real => (v.len(), Array::Complex(CpuVector::In(v))),
            Data::Real(v) if spec.real => (v.len(), Array::Real(CpuWeights::In(v))),
            _ => (usize::MAX, Array::Real(CpuWeights::In(&[]))),
        };
        if n != dims.iter().product::<usize>() {
            let ty = if spec.real { "float32" } else { "complex64" };
            return Err(Error::Value(format!(
                "{name}: {} must be {ty} {dims:?}",
                spec.name
            )));
        }
        Ok(Named {
            name: spec.name,
            items: if spec.per_item { dims[0] } else { 1 },
            dims: dims[usize::from(spec.per_item)..].to_vec(),
            data,
        })
    }
}

/// Refuses an array that does not hold what the call's shape says.
pub fn fits(name: &str, shape: &Shape, a: &Slices) -> Result<()> {
    let m = solver(name)?;
    let (c, items) = (shape.coils, shape.coils.grid.items);
    let mask = shape.mask.items * shape.mask.frames * shape.mask_plane(m);
    let image = items * c.image();
    let data = match a.y {
        Given::Kspace(_) => items * shape.data(m),
        Given::Adjoint(_) => image,
    };
    let lens = [
        ("the data", Some(a.y.any().len()), data),
        ("maps", a.maps.map(<[_]>::len), c.maps_len()),
        ("mask", Some(a.mask.len()), mask),
        ("x_init", a.x_init.map(<[_]>::len), image),
        ("x_ref", a.x_ref.map(<[_]>::len), image),
    ];
    match lens.iter().find(|l| l.1.is_some_and(|n| n != l.2)) {
        Some((what, got, want)) => Err(Error::Value(format!(
            "{name}: {what} holds {} elements, the call needs {want}",
            got.unwrap_or(0)
        ))),
        None => Ok(()),
    }
}

/// Solves `name` into `out`, one slice per output of its row, and returns the `(STATS, items)`
/// record. The result does not depend on `threads`.
pub fn solve(
    name: &str,
    shape: &Shape,
    params: &Params,
    a: &Slices,
    out: Vec<&mut [C32]>,
    threads: usize,
) -> Result<Vec<f64>> {
    let (c, items) = (shape.coils, shape.coils.grid.items);
    fits(name, shape, a)?;
    let m = solver(name)?;
    let dims = m.output_dims(shape, params)?;
    let sizes = dims.iter().map(|d| items * d.iter().product::<usize>());
    if !sizes.eq(out.iter().map(|x| x.len())) {
        return Err(Error::Value(format!(
            "{name}: the outputs of {items} items have the dims {dims:?}"
        )));
    }
    let spec = |n: &str| m.arrays.iter().find(|a| a.name == n);
    let arrays: Result<Vec<_>> = (shape.arrays.iter().zip(&a.arrays))
        .map(|((n, dims), data)| {
            let spec = spec(n).ok_or_else(|| Error::Value(format!("{name}: no array {n}")))?;
            data.on(name, spec, dims)
        })
        .collect();
    let s = CpuSpace::new(items, threads);
    let (y, x_init, x_ref) = (
        CpuVector::In(a.y.any()),
        a.x_init.map(CpuVector::In),
        a.x_ref.map(CpuVector::In),
    );
    let inputs = Inputs {
        coils: c,
        y: a.y.map(|_| &y),
        maps: a.maps.map(CpuVector::In),
        mask: (CpuWeights::In(a.mask), shape.mask),
        x_init: x_init.as_ref(),
        x_ref: x_ref.as_ref(),
        geometry: a.mask,
        values: &shape.values,
        axes: &shape.axes,
        arrays: arrays?,
    };
    let rec = Record(
        (STATS.iter())
            .map(|_| s.scalars(0.0))
            .collect::<Result<_>>()?,
    );
    let mut out: Vec<CpuVector> = out.into_iter().map(CpuVector::Out).collect();
    run(name, &s, inputs, params, &mut out, &rec)?;
    Ok(rec.0.iter().flat_map(|v| v.get()).collect())
}
