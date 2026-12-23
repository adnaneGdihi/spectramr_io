//! One solve on device tensors: the same generic method as the host's, measured and then run.

use super::{CudaSpace, DevScalars, DevVector, DevWeights, Need};
use crate::core::error::{Error, Result};
use crate::solvers::check::{Shape, solver};
use crate::solvers::methods::{Array, Inputs, Named, Record, STATS, run};
use crate::solvers::params::Params;
use crate::solvers::space::Given;

/// The device addresses of a call, each tensor contiguous in the shapes of its [`Shape`].
#[derive(Clone, Debug)]
pub struct Tensors {
    pub y: Given<u64>,
    pub maps: Option<u64>,
    /// Float32: the mask, times the square root of any weights.
    pub mask: u64,
    pub x_init: Option<u64>,
    pub x_ref: Option<u64>,
    /// The method's own arrays, in the order of the shape's `arrays`.
    pub arrays: Vec<u64>,
    /// Complex64, in the order of the row's `outputs`.
    pub outputs: Vec<u64>,
    /// Float64 `(STATS, items)`.
    pub stats: u64,
}

impl Default for Tensors {
    fn default() -> Self {
        Tensors {
            y: Given::Kspace(0),
            maps: None,
            mask: 0,
            x_init: None,
            x_ref: None,
            arrays: vec![],
            outputs: vec![],
            stats: 0,
        }
    }
}

fn launch(
    s: &CudaSpace,
    name: &str,
    shape: &Shape,
    p: &Params,
    (t, geometry): (&Tensors, &[f32]),
) -> Result<()> {
    let m = solver(name)?;
    let (c, items) = (shape.coils, shape.coils.grid.items);
    let image = |ptr| DevVector::at(ptr, items * c.image());
    let y = match t.y {
        Given::Kspace(p) => DevVector::at(p, items * shape.data(m)),
        Given::Adjoint(p) => image(p),
    };
    let (x_init, x_ref) = (t.x_init.map(image), t.x_ref.map(image));
    let mask = shape.mask.items * shape.mask.frames * shape.mask_plane(m);
    let dims = m.output_dims(shape, p)?;
    if dims.len() != t.outputs.len() || shape.arrays.len() != t.arrays.len() {
        return Err(Error::Value(format!(
            "{name}: outputs of the dims {dims:?} and arrays {:?}, got {} and {} tensors",
            shape.arrays,
            t.outputs.len(),
            t.arrays.len()
        )));
    }
    let arrays = (shape.arrays.iter().zip(&t.arrays))
        .filter_map(|((n, dims), &ptr)| {
            let spec = m.arrays.iter().find(|a| a.name == n)?;
            let len = dims.iter().product();
            Some(Named {
                name: spec.name,
                items: if spec.per_item { dims[0] } else { 1 },
                dims: dims[usize::from(spec.per_item)..].to_vec(),
                data: if spec.real {
                    Array::Real(DevWeights::at(ptr, len))
                } else {
                    Array::Complex(DevVector::at(ptr, len))
                },
            })
        })
        .collect();
    let inputs = Inputs {
        coils: c,
        y: t.y.map(|_| &y),
        maps: t.maps.map(|m| DevVector::at(m, c.maps_len())),
        mask: (DevWeights::at(t.mask, mask), shape.mask),
        x_init: x_init.as_ref(),
        x_ref: x_ref.as_ref(),
        geometry,
        values: &shape.values,
        axes: &shape.axes,
        arrays,
    };
    let stat = |k| DevScalars::at(t.stats + (8 * k * items) as u64);
    let rec = Record((0..STATS.len()).map(stat).collect());
    let mut out: Vec<DevVector> = (t.outputs.iter().zip(&dims))
        .map(|(&ptr, d)| DevVector::at(ptr, items * d.iter().product::<usize>()))
        .collect();
    run(name, s, inputs, p, &mut out, &rec)
}

use crate::solvers::meta::Input;

fn measure(
    ordinal: i32,
    name: &str,
    shape: &Shape,
    p: &Params,
    t: (&Tensors, &[f32]),
) -> Result<Need> {
    let mask = shape.mask.items * shape.mask.frames * shape.coils.grid.plane();
    if solver(name)?.takes(Input::Mask) && t.1.len() != mask {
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
/// carries; no address is read.
pub fn workspace_bytes(
    ordinal: i32,
    name: &str,
    shape: &Shape,
    p: &Params,
    (given, geometry): (&Tensors, &[f32]),
) -> Result<usize> {
    measure(ordinal, name, shape, p, (given, geometry)).map(|n| n.bytes())
}

/// Solves `name` into `t.outputs` and `t.stats`, enqueued on `stream`. It waits for the device
/// several times in setup, once per read: the screen's (data with mask, and each of x_init, x_ref
/// and maps), a given `lipschitz` against the closed bound, a NUFFT plan's trajectory check and an
/// off-resonance field and times. After that only for an early exit the caller asked for.
pub fn solve(
    (ordinal, stream): (i32, u64),
    name: &str,
    shape: &Shape,
    p: &Params,
    (t, geometry): (&Tensors, &[f32]),
    work: (u64, usize),
) -> Result<()> {
    if t.outputs.contains(&0)
        || t.arrays.contains(&0)
        || t.y.any() == 0
        || t.mask == 0
        || t.stats == 0
    {
        return Err(Error::Value(format!("{name}: a tensor has no address")));
    }
    let need = measure(ordinal, name, shape, p, (t, geometry))?;
    let s = CudaSpace::running((ordinal, stream), shape.coils.grid.items, need, work)?;
    launch(&s, name, shape, p, (t, geometry))
}
