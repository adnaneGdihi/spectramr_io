//! Lane: field maps. A method maps one or two real or complex volumes to another with a spatial
//! operator: phase unwrapping, dipole inversion, background removal. An item is one plane
//! (`(h, w)`), or one volume where the row couples `slice` (`(d, h, w)`).
//!
//! The data is complex64, as every solver's. A method of a real field reads the real part and
//! refuses a nonzero imaginary one; unwrapping reads the argument. The region of interest is the
//! `mask` input.

use super::algo::{Algorithm, Takes};
use super::meta::*;
use super::methods::{Inputs, Record};
use super::space::{Coils, Grid, Lead, Norm, Op, Space, num};
use crate::core::error::{Error, Result};

mod b0_tikhonov;
mod cpu;
mod cpu_moments;
mod cpu_regions;
mod dipole;
pub(crate) mod kernels;
mod medi;
mod ops;
mod pc;
mod pdf;
mod qsm;
mod qsm_tv;
mod quality;
mod regions;
mod tv3;
mod unwrap;
mod vsharp;

pub(in crate::solvers) use cpu::lattice::held;
#[cfg(feature = "cuda")]
pub(crate) use ops::products;
pub use ops::{Dims, Exps, Ops, Pixel, Remap};
pub use regions::{Regions, Trust};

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
    needs_phase: PhaseNeed::Unstated,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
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
        maps: Lead::ONE,
    }
}

/// Raises for the items whose `out` is not above 0 (a sync on CUDA, in setup).
fn refuse_zero<S: Space>(s: &S, name: &str, what: &str, out: &S::Scalars) -> Result<()> {
    match s
        .read(out)?
        .and_then(|v| v.iter().position(|v| v.is_nan() || *v <= 0.0))
    {
        Some(item) => Err(Error::Value(format!("{name}: item {item} has {what}"))),
        None => Ok(()),
    }
}

/// Refuses data with an imaginary part: the method reads a real field.
fn real_part_only<S: Ops>(s: &S, name: &str, i: &Inputs<S>) -> Result<()> {
    let peak = imaginary_peak(s, i)?;
    refuse_imaginary(name, s.read(&peak)?.as_deref())
}

/// The largest imaginary part of the data per item.
fn imaginary_peak<S: Ops>(s: &S, i: &Inputs<S>) -> Result<S::Scalars> {
    let mut x = s.vector(voxels(dims(i.coils.grid)))?;
    s.pixel(Pixel::Imag, i.y.kspace()?, &mut x)?;
    let peak = s.scalars(0.0)?;
    let plane = (i.coils.grid.h, i.coils.grid.w);
    s.measure(Norm::Peak, plane, (0, 0), &x, &peak)?;
    Ok(peak)
}

fn refuse_imaginary(name: &str, peak: Option<&[f64]>) -> Result<()> {
    if peak.is_some_and(|v| v.iter().any(|v| *v != 0.0)) {
        return Err(Error::Value(format!(
            "{name}: the data is a real field held as complex64; its imaginary part must be 0"
        )));
    }
    Ok(())
}

/// The real part of the one channel of the data, refusing an imaginary one.
fn real_data<S: Ops>(s: &S, name: &str, i: &Inputs<S>) -> Result<S::Vector> {
    one_channel(name, &i.coils)?;
    real_part_only(s, name, i)?;
    let mut x = s.vector(voxels(dims(i.coils.grid)))?;
    s.pixel(Pixel::Real, i.y.kspace()?, &mut x)?;
    Ok(x)
}

/// The real part of the data times the mask.
fn real_field<S: Ops>(s: &S, name: &str, i: &Inputs<S>) -> Result<S::Vector> {
    let mut x = real_data(s, name, i)?;
    s.weigh(&channel(i.coils.grid), (&i.mask.0, i.mask.1), &mut x)?;
    Ok(x)
}

/// The number of voxels per item where the real or imaginary part of `x` is not 0, from 0 and 1.
fn total<S: Ops>(s: &S, g: Grid, x: &S::Vector) -> Result<S::Scalars> {
    let out = s.scalars(0.0)?;
    s.measure(Norm::One, (g.h, g.w), (0, 0), x, &out)?;
    Ok(out)
}

/// The voxels per item outside the region; `like` gives the length.
fn outside_count<S: Ops>(
    s: &S,
    g: Grid,
    like: &S::Vector,
    root: (&S::Weights, Lead),
) -> Result<S::Scalars> {
    let n = voxels(dims(g));
    let (mut ones, mut outside) = (s.vector(n)?, s.vector(n)?);
    s.pixel(Pixel::Set(num(1.0)), like, &mut ones)?;
    s.pixel(
        Pixel::Outside(root.0, root.1, g.h * g.w),
        &ones,
        &mut outside,
    )?;
    total(s, g, &outside)
}

super::methods::methods! {
    qsm_tkd,
    qsm_l2,
    qsm_tv,
    medi,
    b0_tikhonov,
    unwrap_ls,
    unwrap_ls_3d,
    pc_unwrap,
    unwrap_quality,
    unwrap_quality_3d,
    pdf,
    vsharp,
    pc_background,
    pc_background_3d,
}

use pc::{pc_background, pc_background_3d};
use qsm::{qsm_l2, qsm_tkd};
use quality::{unwrap_quality, unwrap_quality_3d};
use unwrap::{pc_unwrap, unwrap_ls, unwrap_ls_3d};

#[cfg(test)]
mod tests;
