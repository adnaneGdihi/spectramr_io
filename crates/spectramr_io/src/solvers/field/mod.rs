//! Lane: field maps. A method maps one or two real or complex volumes to another with a spatial
//! operator: phase unwrapping, dipole inversion, background removal. An item is one plane
//! (`(h, w)`), or one volume where the row couples `slice` (`(d, h, w)`).
//!
//! The data is complex64, as every solver's. A method of a real field reads the real part and
//! refuses a nonzero imaginary one; unwrapping reads the argument. The region of interest is the
//! `mask` input.

use super::algo::{Algorithm, Takes};
use super::meta::*;
use super::methods::{Inputs, Record, Stat};
use super::space::{Coef, Coils, Grid, Lead, Norm, Op, Space, num};
use crate::core::error::{Error, Result};

mod cpu;
mod dipole;
mod kernels;
mod pc;
mod pdf;
mod qsm;
mod unwrap;
mod vsharp;

/// `(d, h, w)`.
pub type Dims = [usize; 3];

/// Which element of the source a destination element `q` of one axis reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Remap {
    /// Even extension about the half sample: `q < n ? q : 2 n - 1 - q`.
    Mirror,
    /// Edge replication around the source shifted by `pad`.
    Replicate(Dims),
    /// The window of the source that starts at `pad`.
    Crop(Dims),
}

/// An elementwise map `y = f(x)`.
#[derive(Clone, Copy)]
pub enum Pixel<'a, S: Space> {
    Real,
    Imag,
    /// `exp(i k Re x)`.
    Phasor(f64),
    /// `x` where the weights are 0, else 0: the complement of a region.
    Outside(&'a S::Weights, Lead, usize),
    /// The same value in every element, from each item's scalar.
    Set(Coef<'a, S::Scalars>),
}

/// The monomial `z^a y^b x^c` on coordinates `linspace(-1, 1, n)` of each axis.
pub type Exps = [u32; 3];

/// What this lane needs from a backend beyond [`Space`].
pub trait Ops: Space {
    /// `y[q] = x[p(q)]` for volumes of `from` and `to` in every item.
    fn remap(
        &self,
        mode: Remap,
        from: Dims,
        to: Dims,
        x: &Self::Vector,
        y: &mut Self::Vector,
    ) -> Result<()>;
    fn pixel(&self, op: Pixel<Self>, x: &Self::Vector, y: &mut Self::Vector) -> Result<()>
    where
        Self: Sized;
    /// `x = IDFT(w DFT x)` over every volume, `w` in the DFT's order.
    fn vfilter(&self, dims: Dims, w: &Self::Weights, x: &mut Self::Vector) -> Result<()>;
    /// `y = D^T d`, `d` the forward differences of `arg z` wrapped to `[-pi, pi)`, zero past the
    /// last sample of an axis.
    fn wrapped_div(&self, dims: Dims, z: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// The number of faces of the lattice with a residue whose lowest corner each voxel is.
    fn residues(&self, dims: Dims, z: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// `y = Im(l conj(z / |z|))`: the Laplacian of the phase from that of the phasor.
    fn lap_phase(&self, z: &Self::Vector, l: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// `y = exp(i (arg z - Re theta))`.
    fn mismatch(&self, z: &Self::Vector, theta: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// `theta = arg z + 2 pi round((theta + atan2(im, re) - arg z) / 2 pi)`.
    fn congruent(
        &self,
        z: &Self::Vector,
        offset: (&Self::Scalars, &Self::Scalars),
        theta: &mut Self::Vector,
    ) -> Result<()>;
    /// `y = field.re left.re + i left.re`.
    fn pack(&self, field: &Self::Vector, left: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// One radius of V-SHARP: `conv` holds `smv(field r) + i smv(r)`, `r` the region left
    /// (`left`, updated). Where the sphere lies inside it (`smv(r) > 0.999`), a voxel of the region
    /// not yet set takes `field - smv(field r) / (smv(r) + 1e-8)` and leaves the region. `local`
    /// holds the values in its real part and 1 where set in its imaginary one.
    fn vsharp_step(
        &self,
        conv: &Self::Vector,
        field: &Self::Vector,
        left: &mut Self::Vector,
        local: &mut Self::Vector,
    ) -> Result<()>;
    /// `out = sum root^2 m_p m_q v` per item, `v` the real part of `x`, or 1 without it.
    fn moment(
        &self,
        dims: Dims,
        exps: (Exps, Exps),
        root: (&Self::Weights, Lead),
        x: Option<&Self::Vector>,
        out: &Self::Scalars,
    ) -> Result<()>;
    /// `x += c m_p`.
    fn add_monomial(
        &self,
        dims: Dims,
        exps: Exps,
        c: Coef<Self::Scalars>,
        x: &mut Self::Vector,
    ) -> Result<()>;
}

const DIRECT: Algorithm = Algorithm {
    name: "direct",
    takes: Takes::Nothing,
};

/// What the rows of the lane share.
const FIELD: SolverMeta = SolverMeta {
    name: "",
    doc: "",
    citation: "",
    family: Family::Field,
    algorithm: DIRECT,
    operator: "none",
    regularisers: &[],
    tier: 2,
    input_domain: Domain::Image,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none",
    workflows: &[Workflow::Quantitative],
    task: Task::ParameterMapping,
    signal_model: None,
    voxelwise: false,
    coupled: &["slice"],
    map_sets: Axis::One,
    required: &[Input::Mask],
    optional: &[],
    arrays: &[],
    outputs: &[],
    quality: &[],
    linear: true,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[],
    refuse: nothing,
};

/// A float32 output volume.
const fn volume(name: &'static str, unit: &'static str) -> OutputSpec {
    OutputSpec {
        name,
        real: true,
        unit,
        dims: &[Dim::Coupled, Dim::Plane],
    }
}

/// The volumes of one call.
fn dims(g: Grid) -> Dims {
    [g.frames, g.h, g.w]
}

fn voxels(d: Dims) -> usize {
    d[0] * d[1] * d[2]
}

/// The data is `(..., [d,] 1, h, w)`: one value per voxel.
fn one_channel(name: &str, c: &Coils) -> Result<()> {
    if c.coils != 1 {
        return Err(Error::Value(format!(
            "{name}: takes one value per voxel, got {} coils; combine them first",
            c.coils
        )));
    }
    Ok(())
}

/// A single channel of coil data, so that [`Space::weigh`] applies a mask to a volume.
fn channel(g: Grid) -> Coils {
    Coils {
        grid: g,
        sets: 1,
        coils: 1,
        maps: Lead {
            items: 1,
            frames: 1,
        },
    }
}

/// Raises for the items whose `out` is not above 0 (a sync on CUDA, in setup).
fn refuse_zero<S: Space>(s: &S, name: &str, what: &str, out: &S::Scalars) -> Result<()> {
    match s.read(out)?.and_then(|v| v.iter().position(|v| !(*v > 0.0))) {
        Some(item) => Err(Error::Value(format!("{name}: item {item} has {what}"))),
        None => Ok(()),
    }
}

/// Refuses an item whose region of interest holds no voxel.
fn region<S: Ops>(s: &S, name: &str, i: &Inputs<S>) -> Result<()> {
    let n = voxels(dims(i.coils.grid));
    let mut one = s.vector(n)?;
    s.pixel(Pixel::Set(num(1.0)), i.y.kspace()?, &mut one)?;
    s.weigh(&channel(i.coils.grid), (&i.mask.0, i.mask.1), &mut one)?;
    let count = s.scalars(1.0)?;
    let plane = (i.coils.grid.h, i.coils.grid.w);
    s.measure(Norm::Peak, plane, (0, 0), &one, &count)?;
    refuse_zero(s, name, "an empty mask", &count)
}

/// Refuses data with an imaginary part: the method reads a real field.
fn real_part_only<S: Ops>(s: &S, name: &str, i: &Inputs<S>) -> Result<()> {
    let mut x = s.vector(voxels(dims(i.coils.grid)))?;
    s.pixel(Pixel::Imag, i.y.kspace()?, &mut x)?;
    let peak = s.scalars(0.0)?;
    let plane = (i.coils.grid.h, i.coils.grid.w);
    s.measure(Norm::Peak, plane, (0, 0), &x, &peak)?;
    if s.read(&peak)?.is_some_and(|v| v.iter().any(|v| *v != 0.0)) {
        return Err(Error::Value(format!(
            "{name}: the data is a real field held as complex64; its imaginary part must be 0"
        )));
    }
    Ok(())
}

/// The real part of the data times the mask, refusing an imaginary part and an item that is zero
/// inside the mask.
fn real_field<S: Ops>(s: &S, name: &str, i: &Inputs<S>) -> Result<S::Vector> {
    one_channel(name, &i.coils)?;
    region(s, name, i)?;
    real_part_only(s, name, i)?;
    let n = voxels(dims(i.coils.grid));
    let plane = (i.coils.grid.h, i.coils.grid.w);
    let mut x = s.vector(n)?;
    s.pixel(Pixel::Real, i.y.kspace()?, &mut x)?;
    s.weigh(&channel(i.coils.grid), (&i.mask.0, i.mask.1), &mut x)?;
    let peak = s.scalars(1.0)?;
    s.measure(Norm::Peak, plane, (0, 0), &x, &peak)?;
    refuse_zero(s, name, "a field that is zero everywhere in the mask", &peak)?;
    Ok(x)
}

/// A direct method's record: converged, no iteration.
fn done<S: Space>(s: &S, rec: &Record<S>) -> Result<()> {
    rec.put(s, Stat::Status, num(super::space::status::CONVERGED))?;
    s.map(Op::Add, num(0.0), num(0.0), rec.at(Stat::Iterations))
}

super::methods::methods! {
    qsm_tkd,
    qsm_l2,
    unwrap_ls,
    unwrap_ls_3d,
    pc_unwrap,
    pdf,
    vsharp,
    pc_background,
    pc_background_3d,
}

use pc::{pc_background, pc_background_3d};
use qsm::{qsm_l2, qsm_tkd};
use unwrap::{pc_unwrap, unwrap_ls, unwrap_ls_3d};

#[cfg(test)]
mod tests;
